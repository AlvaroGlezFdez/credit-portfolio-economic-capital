"""Step 11 (our extension): beyond the Gaussian copula, with a Student-t copula and importance sampling.

Steps 5-10 assume a Gaussian copula: given the correlations, joint extreme
moves are as rare as a normal distribution says, and in the far tail defaults
decouple (no tail dependence). This step:

* (A) replaces it by a **Student-t copula** with the same factor structure,
  correlations and PDs (``A_i = sqrt(W) X_i``, ``W = nu / chi2_nu``, thresholds
  ``t_nu^-1(PD_i)``), with ``nu = 8`` as the central assumption and a grid of
  ``nu`` on common random numbers;
* (B) estimates the 99.9% tail with **importance sampling** (a defensive mixture
  that shifts the factors and tilts the chi-square towards "panic" years,
  :mod:`bc4.importance`) and validates it against plain Monte Carlo;
* re-runs the business conclusions of Steps 8-10 under the t copula.

All simulations use Step 6's random stream (5, 0): the factors and the
idiosyncratic draws are those of Step 6, and the chi-square uniforms come from
its so far unused mixing stream. Pilot runs for the importance-sampling design
and the replications for the variance-reduction factors use their own streams.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import f as f_dist
from scipy.stats import t as student_t

from bc4 import allocation as al
from bc4 import config, plotting
from bc4 import importance as imp
from bc4 import risk_measures as rm
from bc4.data import PortfolioData, load_data
from bc4.reporting import metric_table, read_table, save_table
from bc4.simulation import (ENGINE_VERSION, FactorModel, GaussianCopula, ImportanceSampling, SimulationPortfolio,
                            SimulationResult, StudentTCopula, SystemLosses, simulate_cached, simulate_systems,
                            simulate_systems_cached)
from bc4.steps import step05_monte_carlo as s5
from bc4.steps import step06_sectors as s6
from bc4.steps import step07_sensitivity as s7
from bc4.steps import step09_raroc as s9
from bc4.utils import rng_stream

LOG = logging.getLogger(__name__)

STEP: str = "step11"
EUR_PRECISION_TABLES: frozenset[str] = frozenset()

NU_CENTRAL: float = 8.0
#: The statement's grid of degrees of freedom, plus 100 and 200 to locate the break-even (decision 11.3).
NU_GRID: tuple[float, ...] = (4.0, 6.0, 8.0, 12.0, 20.0, 50.0, 100.0, 200.0)
NU_STATEMENT: tuple[float, ...] = (4.0, 6.0, 8.0, 12.0, 20.0, 50.0)
STRESS_MULTIPLIER: float = 2.0

N_SCENARIOS: int = s6.N_SCENARIOS
BLOCK_SIZE: int = s6.BLOCK_SIZE
ALPHA: float = s6.ALPHA
ALPHA_99: float = 0.99
BUDGET: float = config.POLICY.capital_budget_eur
TARGET_PROBABILITY: float = 1.0 - ALPHA  # 0.1%

SIM_KEY: tuple[int, ...] = s6.SIM_KEY  # Step 6's stream: same factors and idiosyncratic draws
PILOT_KEY: tuple[int, ...] = (11, 0)
TUNE_KEY: tuple[int, ...] = (11, 1)
REPLICATION_KEY: tuple[int, ...] = (11, 2)
BOOTSTRAP_KEY: tuple[int, ...] = (11, 3)
N_BOOTSTRAP: int = s6.N_BOOTSTRAP
N_PILOT: int = 100_000
N_TUNE: int = 25_000
N_REPLICATIONS: int = 20
REPLICATION_SIZE: int = 50_000
IS_SHARE: float = imp.DEFAULT_SHARE

CACHE_FILES: dict[str, str] = {"t_is": f"{STEP}_t8_six_sectors_is.npz", "t_plain": f"{STEP}_t8_six_sectors_plain.npz",
                               "systems": f"{STEP}_systems.npz", "replications": f"{STEP}_replications.npz",
                               "designs": f"{STEP}_designs.json"}

REGULATORY_COLOR: str = "#8e7cc3"
_M = config.EUR_PER_MILLION

#: The importance-sampling designs: (key, factor model, label).
DESIGNS: tuple[tuple[str, str, str], ...] = (
    ("t_six", "six", "Student-t nu = 8, six sectors"),
    ("gauss_six", "six", "Gaussian, six sectors"),
    ("t_one", "one", "Student-t nu = 8, one factor"),
)


def _nu_label(nu: float) -> str:
    return f"{nu:g}"


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------


@dataclass
class Runs:
    """Every simulation of Step 11 (amounts in EUR)."""

    book: SimulationPortfolio
    t_is: SimulationResult  # headline: t nu = 8, six sectors, importance sampling
    t_plain: SimulationResult  # t nu = 8, six sectors, plain Monte Carlo (validation)
    gauss: SimulationResult  # Step 6 (Gaussian, six sectors, plain)
    gauss_one: SimulationResult  # Step 5 (Gaussian, one factor, plain)
    systems: SystemLosses  # nu grid (plain), IS checks, one-factor t, stress k = 2
    replications: np.ndarray  # (R, 4 systems, 5 statistics)
    replication_size: int
    designs: dict[str, dict[str, object]]
    samplers: dict[str, ImportanceSampling]
    from_cache: dict[str, bool] = field(default_factory=dict)

    def variant(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """``(losses, weights)`` of a variant of the systems run."""
        return self.systems.variant(name)


def factor_models(data: PortfolioData, book: SimulationPortfolio) -> dict[str, FactorModel]:
    """The six-sector model of Step 6 and the one-factor model of Step 5."""
    return {"six": s6.sector_factor_model(book, data.correlations), "one": FactorModel.single_factor(book.rho)}


def _base_copula(key: str) -> GaussianCopula | StudentTCopula:
    return GaussianCopula() if key.startswith("gauss") else StudentTCopula(NU_CENTRAL)


def _designs_key(book: SimulationPortfolio, fms: dict[str, FactorModel], n_pilot: int, n_tune: int) -> str:
    parts = [ENGINE_VERSION, book.fingerprint(), {k: fm.fingerprint() for k, fm in fms.items()}, [d[0] for d in DESIGNS],
             NU_CENTRAL, n_pilot, n_tune, PILOT_KEY, TUNE_KEY, IS_SHARE, imp.DEFAULT_MULTIPLIERS, imp.ROUND_DECIMALS, ALPHA,
             BLOCK_SIZE, config.SEED]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def importance_designs(book: SimulationPortfolio, fms: dict[str, FactorModel], n_pilot: int, n_tune: int,
                       force: bool = False, write_cache: bool = True) -> tuple[dict[str, dict[str, object]], bool]:
    """Pilot run, design point and tuned sampler for each design (cached as JSON).

    Returns
    -------
    (designs, from_cache)
        ``designs[key]`` holds the pilot VaR (target), the design point, the
        chosen sampler's parameters and the tuning table (as records).
    """
    path = config.CACHE_DIR / CACHE_FILES["designs"]
    key = _designs_key(book, fms, n_pilot, n_tune)
    if not force and path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return cached["designs"], True
    out: dict[str, dict[str, object]] = {}
    for name, fm_key, _ in DESIGNS:
        fm, cop = fms[fm_key], _base_copula(name)
        pilot = simulate_systems(book, [(fm, cop)], n_pilot, PILOT_KEY, block_size=BLOCK_SIZE)
        target = rm.weighted_var(pilot.total_loss[0], ALPHA)
        point = imp.design_point(book, fm, cop, target)
        sampler, tuning = imp.tune_sampler(book, fm, cop, point, n_tune, TUNE_KEY, IS_SHARE, block_size=BLOCK_SIZE)
        out[name] = {"target_loss": target, "design_u": point.u.tolist(), "design_v": point.v,
                     "design_conditional_loss": point.conditional_loss, "factor_shift": list(sampler.factor_shift),
                     "mixing_scale": sampler.mixing_scale, "share": sampler.share,
                     "tuning": tuning.to_dict(orient="records")}
        LOG.info("Step 11 IS design %s: pilot VaR %.1f M, |u*| %.2f, chosen %s", name, target / _M, point.norm, sampler.name)
    if write_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": key, "designs": out}, indent=1), encoding="utf-8")
    return out, False


def sampler_from_record(name: str, record: dict[str, object]) -> ImportanceSampling:
    """Rebuild a sampler from its design record."""
    return ImportanceSampling(_base_copula(name), tuple(float(m) for m in record["factor_shift"]),  # type: ignore[union-attr]
                              float(record["mixing_scale"]), float(record["share"]))  # type: ignore[arg-type]


def _system_layout(fms: dict[str, FactorModel], samplers: dict[str, ImportanceSampling], book: SimulationPortfolio):
    """Systems, variants and names of the one-pass run."""
    systems, names = [], []
    for nu in NU_GRID:
        systems.append((fms["six"], StudentTCopula(nu)))
        names.append(f"t{_nu_label(nu)}_plain")
    for label, fm_key, cop in (("t8_is", "six", samplers["t_six"]), ("gauss_is", "six", samplers["gauss_six"]),
                               ("t8_one_plain", "one", StudentTCopula(NU_CENTRAL)), ("t8_one_is", "one", samplers["t_one"])):
        systems.append((fms[fm_key], cop))
        names.append(label)
    variants = [(m, book.pd) for m in range(len(systems))]
    v_names = list(names)
    stressed = np.minimum(STRESS_MULTIPLIER * book.pd, 0.999)
    for label in ("t8_is", "gauss_is"):
        variants.append((names.index(label), stressed))
        v_names.append(f"{label}_k{STRESS_MULTIPLIER:g}")
    return systems, variants, names, v_names


def _replication_stats(losses: np.ndarray, weights: np.ndarray, threshold: float) -> np.ndarray:
    el, var, es, ec = rm.tail_statistics(losses, ALPHA, weights)
    return np.array([el, var, es, ec, float(weights @ (losses > threshold)) / float(weights.sum())])


def replications(book: SimulationPortfolio, fm: FactorModel, samplers: dict[str, ImportanceSampling], threshold: float,
                 n_rep: int, size: int, force: bool = False, write_cache: bool = True) -> tuple[np.ndarray, bool]:
    """Independent replications of plain and IS runs (Gaussian and t nu = 8, six sectors), for variance reduction.

    Replication ``r`` uses the stream ``(*REPLICATION_KEY, r)``; within it the
    four runs share their random numbers. Returns an array
    ``(n_rep, 4, 5)``: runs (Gaussian plain, Gaussian IS, t plain, t IS) x
    ``[EL, VaR, ES, EC, P(L > threshold)]``.
    """
    systems = [(fm, GaussianCopula()), (fm, samplers["gauss_six"]), (fm, StudentTCopula(NU_CENTRAL)), (fm, samplers["t_six"])]
    path = config.CACHE_DIR / CACHE_FILES["replications"]
    h = hashlib.sha256(repr([ENGINE_VERSION, book.fingerprint(), fm.fingerprint(), [c.name for _, c in systems], n_rep, size,
                             REPLICATION_KEY, threshold, BLOCK_SIZE, config.SEED, ALPHA]).encode()).hexdigest()
    if not force and path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) == h:
                return z["stats"], True
    stats = np.empty((n_rep, len(systems), 5))
    for r in range(n_rep):
        res = simulate_systems(book, systems, size, (*REPLICATION_KEY, r), block_size=BLOCK_SIZE)
        for j in range(len(systems)):
            stats[r, j] = _replication_stats(res.total_loss[j], res.weights[j], threshold)
    if write_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, stats=stats, key=np.array(h))
    return stats, False


def run_simulations(data: PortfolioData, force: bool = False, write_cache: bool = True, n_scenarios: int = N_SCENARIOS,
                    n_pilot: int = N_PILOT, n_tune: int = N_TUNE, n_replications: int = N_REPLICATIONS,
                    replication_size: int = REPLICATION_SIZE) -> Runs:
    """Designs, the two full t runs, the one-pass systems run and the replications (each cached)."""
    gauss_sims, gauss_cached = s6.run_simulations(data, force=force, write_cache=write_cache, n_scenarios=n_scenarios)
    book = s5.actual_portfolio(data.loans)
    fms = factor_models(data, book)
    designs, d_hit = importance_designs(book, fms, n_pilot, n_tune, force=force, write_cache=write_cache)
    samplers = {name: sampler_from_record(name, designs[name]) for name, _, _ in DESIGNS}
    track = np.flatnonzero(s5.large_loan_mask(book))
    groups = {"rating_grade": book.rating_grade - 1}
    full = {}
    hits = {"designs": d_hit, **{f"gauss_{k}": v for k, v in gauss_cached.items()}}
    for key, cop in (("t_is", samplers["t_six"]), ("t_plain", StudentTCopula(NU_CENTRAL))):
        res, hit = simulate_cached(config.CACHE_DIR / CACHE_FILES[key], book, fms["six"], cop, n_scenarios, SIM_KEY,
                                   BLOCK_SIZE, group_codes=groups, track=track, force=force, write=write_cache)
        full[key], hits[key] = res, hit
        LOG.info("Step 11 %s: %s (%s s of simulation)", key, "reused cache" if hit else "simulated", res.meta["runtime_seconds"])
    systems, variants, s_names, v_names = _system_layout(fms, samplers, book)
    pass_, hit = simulate_systems_cached(config.CACHE_DIR / CACHE_FILES["systems"], book, systems, n_scenarios, SIM_KEY,
                                         variants, BLOCK_SIZE, system_names=s_names, variant_names=v_names,
                                         force=force, write=write_cache)
    hits["systems"] = hit
    LOG.info("Step 11 systems run (%d systems, %d variants): %s (%s s of simulation)", len(systems), len(variants),
             "reused cache" if hit else "simulated", pass_.meta["runtime_seconds"])
    # The one-pass run must reproduce the full runs exactly (same random numbers, same operations).
    for key, name in (("t_is", "t8_is"), ("t_plain", f"t{_nu_label(NU_CENTRAL)}_plain")):
        x, w = pass_.variant(name)
        if not (np.array_equal(x, full[key].total_loss) and np.array_equal(w, full[key].weights)):
            raise RuntimeError(f"systems run does not reproduce the full {key} run")
    threshold = BUDGET + rm.weighted_mean(gauss_sims["six_sectors"].total_loss)
    reps, r_hit = replications(book, fms["six"], samplers, threshold, n_replications, replication_size, force=force,
                               write_cache=write_cache)
    hits["replications"] = r_hit
    LOG.info("Step 11 replications (%d x %d scenarios): %s", n_replications, replication_size,
             "reused cache" if r_hit else "simulated")
    return Runs(book=book, t_is=full["t_is"], t_plain=full["t_plain"], gauss=gauss_sims["six_sectors"],
                gauss_one=gauss_sims["one_factor"], systems=pass_, replications=reps, replication_size=replication_size,
                designs=designs, samplers=samplers,
                from_cache=hits)


def baseline_el(runs: Runs) -> float:
    """Step 6's simulated EL (the Step 10 baseline), EUR."""
    return rm.weighted_mean(runs.gauss.total_loss)


def threshold(runs: Runs) -> float:
    """The exceedance threshold of Step 10: EUR 40 M budget + baseline EL."""
    return BUDGET + baseline_el(runs)


# ---------------------------------------------------------------------------
# Intervals: asymptotic for every run, bootstrap for the nu grid and the Euler contributions
# ---------------------------------------------------------------------------

#: The labelled runs of the headline and validation tables.
LABELS: tuple[str, ...] = ("t_is", "t_plain", "gauss_is", "gauss", "t_one_is", "t_one_plain", "gauss_one",
                           "t_is_k2", "gauss_is_k2")
#: Resamples of the weighted bootstrap of the Euler contributions (a tail of several hundred thousand weighted years).
N_BOOTSTRAP_WEIGHTED: int = 500


def series(runs: Runs, label: str) -> tuple[np.ndarray, np.ndarray]:
    """``(losses, weights)`` of a labelled run."""
    if label == "t_is":
        return runs.t_is.total_loss, runs.t_is.weights
    if label == "t_plain":
        return runs.t_plain.total_loss, runs.t_plain.weights
    if label == "gauss":
        return runs.gauss.total_loss, runs.gauss.weights
    if label == "gauss_one":
        return runs.gauss_one.total_loss, runs.gauss_one.weights
    name = {"gauss_is": "gauss_is", "t_one_is": "t8_one_is", "t_one_plain": "t8_one_plain",
            "t_is_k2": f"t8_is_k{STRESS_MULTIPLIER:g}", "gauss_is_k2": f"gauss_is_k{STRESS_MULTIPLIER:g}"}[label]
    return runs.variant(name)


def intervals(runs: Runs, label: str, alpha: float = ALPHA) -> dict[str, float]:
    """EL, VaR, ES and EC with asymptotic 95% intervals (:func:`bc4.risk_measures.tail_intervals`)."""
    x, w = series(runs, label)
    return rm.tail_intervals(x, alpha, w)


@dataclass
class Draws:
    """Bootstrap draws (EUR)."""

    grid: np.ndarray  # (B, len(NU_GRID) + 1, 4): plain t grid, then Gaussian (Step 6); EL, VaR, ES, EC
    tail: al.WeightedTailDraws  # headline run: contributions of the six sectors and of the six large loans


def large_loan_losses(runs: Runs, sim: SimulationResult) -> np.ndarray:
    """Loss of the six large loans per scenario (from their tracked default indicators)."""
    track = np.flatnonzero(s5.large_loan_mask(runs.book))
    return sim.tracked_defaults.astype(np.float64) @ runs.book.exposure[track]


def bootstrap(runs: Runs, n_resamples: int = N_BOOTSTRAP, n_weighted: int = N_BOOTSTRAP_WEIGHTED) -> Draws:
    """Paired plain bootstrap of the nu grid, and weighted bootstrap of the headline run's Euler contributions."""
    rng = rng_stream(*BOOTSTRAP_KEY)
    grid_series = [runs.variant(f"t{_nu_label(nu)}_plain")[0] for nu in NU_GRID] + [runs.gauss.total_loss]
    grid = rm.bootstrap_tail_statistics_paired(grid_series, ALPHA, n_resamples, rng)
    comp = np.column_stack([runs.t_is.sector_loss, large_loan_losses(runs, runs.t_is)])
    tail = al.bootstrap_weighted_tails([runs.t_is.total_loss], [runs.t_is.weights], (ALPHA,), n_weighted, rng, {0: comp})
    return Draws(grid=grid, tail=tail)


def _ci(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

MODEL_ROWS: dict[str, tuple[str, str]] = {
    "t_is": ("Student-t nu = 8, six sectors (headline)", "importance sampling"),
    "t_plain": ("Student-t nu = 8, six sectors", "plain Monte Carlo (check)"),
    "gauss_is": ("Gaussian, six sectors", "importance sampling (check)"),
    "gauss": ("Gaussian, six sectors (Step 6)", "plain Monte Carlo"),
    "t_one_is": ("Student-t nu = 8, one factor", "importance sampling"),
    "t_one_plain": ("Student-t nu = 8, one factor", "plain Monte Carlo (check)"),
    "gauss_one": ("Gaussian, one factor (Step 5)", "plain Monte Carlo"),
}


def _probability(x: np.ndarray, w: np.ndarray, c: float) -> tuple[float, float, float, float]:
    """``(p, low, high, se)``: Clopper-Pearson for equal weights, delta method otherwise."""
    p, lo, hi, se = rm.weighted_exceedance_probability(x, c, w)
    if rm.is_uniform(w):
        p, lo, hi = rm.exceedance_probability(x, c)
    return p, lo, hi, se


def headline_table(runs: Runs) -> pd.DataFrame:
    """EL, VaR 99%, VaR 99.9%, ES 99.9% and EC with 95% intervals for every model, plus Steps 4c and 3 and the budget."""
    c = threshold(runs)
    rows = []
    for label in MODEL_ROWS:
        x, w = series(runs, label)
        ti = rm.tail_intervals(x, ALPHA, w)
        v99_lo, v99_hi = rm.weighted_var_interval(x, ALPHA_99, w)
        p, plo, phi, _ = _probability(x, w, c)
        model, method = MODEL_ROWS[label]
        rows.append({"key": label, "model": model, "method": method,
                     "el_eur": ti["el"], "el_ci95_low_eur": ti["el_low"], "el_ci95_high_eur": ti["el_high"],
                     "var99_eur": rm.weighted_var(x, ALPHA_99, w), "var99_ci95_low_eur": v99_lo, "var99_ci95_high_eur": v99_hi,
                     "var_eur": ti["var"], "var_ci95_low_eur": ti["var_low"], "var_ci95_high_eur": ti["var_high"],
                     "es_eur": ti["es"], "es_ci95_low_eur": ti["es_low"], "es_ci95_high_eur": ti["es_high"],
                     "ec_eur": ti["ec"], "ec_ci95_low_eur": ti["ec_low"], "ec_ci95_high_eur": ti["ec_high"],
                     "prob_loss_above_budget_plus_el_pct": 100 * p, "prob_ci95_low_pct": 100 * plo,
                     "prob_ci95_high_pct": 100 * phi})
    s4 = read_table("step04_headline").set_index("metric")["value"]
    s3 = read_table("step03_headline").set_index("metric")["value"]
    rows.append({"key": "analytic", "model": "Analytic ASRF, one factor (Step 4c)", "method": "Vasicek formula",
                 "el_eur": float(s4["Expected loss (Step 2)"]) * _M, "var_eur": float(s4["Analytic VaR (ASRF, 99.9%)"]) * _M,
                 "ec_eur": float(s4["Analytic economic capital (VaR - EL)"]) * _M})
    rows.append({"key": "regulatory", "model": "Regulatory capital, Basel IRB (Step 3)", "method": "IRB formula",
                 "ec_eur": float(s3["Regulatory capital (8% x RWA)"]) * _M})
    rows.append({"key": "budget", "model": "Board capital budget", "method": "-", "ec_eur": BUDGET})
    out = pd.DataFrame(rows)
    out["ec_of_budget_pct"] = 100.0 * out["ec_eur"] / BUDGET
    out["ec_minus_budget_eur"] = out["ec_eur"] - BUDGET
    gauss_ec = float(out.loc[out["key"] == "gauss", "ec_eur"].iloc[0])
    out["ec_to_step6_x"] = out["ec_eur"] / gauss_ec
    return out


def validation_table(runs: Runs) -> pd.DataFrame:
    """Importance sampling against plain Monte Carlo on 1,000,000 years each (Gaussian and t nu = 8).

    The two runs share the idiosyncratic draws and, in the unshifted years, the
    factors; treating them as independent in the z-score is conservative.
    """
    c = threshold(runs)
    rows = []
    stats = (("EL", "el"), ("VaR 99.9%", "var"), ("ES 99.9%", "es"), ("EC = VaR - EL", "ec"))
    for copula, is_lab, plain_lab in (("Student-t nu = 8", "t_is", "t_plain"), ("Gaussian", "gauss_is", "gauss")):
        ti, tp = intervals(runs, is_lab), intervals(runs, plain_lab)
        for stat, k in stats:
            half_i = (ti[f"{k}_high"] - ti[f"{k}_low"]) / 2
            half_p = (tp[f"{k}_high"] - tp[f"{k}_low"]) / 2
            diff = ti[k] - tp[k]
            z = diff / np.hypot(half_i / rm.Z95, half_p / rm.Z95)
            rows.append({"copula": copula, "statistic": stat, "unit": "EUR M",
                         "plain_value": tp[k] / _M, "plain_ci95_low": tp[f"{k}_low"] / _M, "plain_ci95_high": tp[f"{k}_high"] / _M,
                         "is_value": ti[k] / _M, "is_ci95_low": ti[f"{k}_low"] / _M, "is_ci95_high": ti[f"{k}_high"] / _M,
                         "difference": diff / _M, "z_score": z, "is_inside_plain_ci": bool(tp[f"{k}_low"] <= ti[k] <= tp[f"{k}_high"]),
                         "agree_at_95pct": bool(abs(z) < rm.Z95)})
        xi, wi = series(runs, is_lab)
        xp, wp = series(runs, plain_lab)
        p_i, lo_i, hi_i, se_i = _probability(xi, wi, c)
        p_p, lo_p, hi_p, se_p = _probability(xp, wp, c)
        z = (p_i - p_p) / np.hypot(se_i, se_p)
        rows.append({"copula": copula, "statistic": "P(L > EUR 40 M + baseline EL)", "unit": "%",
                     "plain_value": 100 * p_p, "plain_ci95_low": 100 * lo_p, "plain_ci95_high": 100 * hi_p,
                     "is_value": 100 * p_i, "is_ci95_low": 100 * lo_i, "is_ci95_high": 100 * hi_i,
                     "difference": 100 * (p_i - p_p), "z_score": z, "is_inside_plain_ci": bool(lo_p <= p_i <= hi_p),
                     "agree_at_95pct": bool(abs(z) < rm.Z95)})
    return pd.DataFrame(rows)


def variance_reduction_table(runs: Runs) -> pd.DataFrame:
    """Variance-reduction factors: (1) independent replications at equal size; (2) interval widths at 1,000,000 years."""
    reps = runs.replications
    n_rep = reps.shape[0]
    f_lo, f_hi = f_dist.ppf(0.025, n_rep - 1, n_rep - 1), f_dist.ppf(0.975, n_rep - 1, n_rep - 1)
    names = (("EL", "el"), ("VaR 99.9%", "var"), ("ES 99.9%", "es"), ("EC = VaR - EL", "ec"),
             ("P(L > EUR 40 M + baseline EL)", "p"))
    c = threshold(runs)
    rows = []
    for copula, plain_j, is_j, b_is, b_plain in (("Gaussian", 0, 1, "gauss_is", "gauss"), ("Student-t nu = 8", 2, 3, "t_is", "t_plain")):
        ti, tp = intervals(runs, b_is), intervals(runs, b_plain)
        for k, (stat, key) in enumerate(names):
            vp = float(np.var(reps[:, plain_j, k], ddof=1))
            vi = float(np.var(reps[:, is_j, k], ddof=1))
            vrf = vp / vi if vi > 0 else np.nan
            if key == "p":
                wp = 2 * rm.Z95 * _probability(*series(runs, b_plain), c)[3]
                wi = 2 * rm.Z95 * _probability(*series(runs, b_is), c)[3]
            else:
                wp, wi = tp[f"{key}_high"] - tp[f"{key}_low"], ti[f"{key}_high"] - ti[f"{key}_low"]
            scale = 100.0 if key == "p" else 1.0 / _M
            rows.append({"copula": copula, "statistic": stat, "unit": "%" if key == "p" else "EUR M",
                         "replications": n_rep, "replication_size": runs.replication_size,
                         "mean_plain": scale * float(reps[:, plain_j, k].mean()), "mean_is": scale * float(reps[:, is_j, k].mean()),
                         "sd_plain": scale * np.sqrt(vp), "sd_is": scale * np.sqrt(vi),
                         # second, independent validation: the replication means of the two methods agree
                         "means_difference_z": float((reps[:, is_j, k].mean() - reps[:, plain_j, k].mean())
                                                     / np.sqrt((vp + vi) / n_rep)),
                         "variance_reduction_x": vrf,
                         "variance_reduction_ci95_low_x": vrf / f_hi, "variance_reduction_ci95_high_x": vrf / f_lo,
                         "equivalent_plain_scenarios_for_1m_is": vrf * runs.t_is.n_scenarios,
                         "ci95_width_plain_1m": scale * wp, "ci95_width_is_1m": scale * wi, "ci_width_ratio_x": wp / wi,
                         "ci_width_ratio_squared_x": (wp / wi) ** 2})
    return pd.DataFrame(rows)


def is_diagnostics_table(runs: Runs) -> pd.DataFrame:
    """Design, sampler and weight diagnostics of each importance-sampling run (1,000,000 years)."""
    runs_by_design = {"t_six": series(runs, "t_is"), "gauss_six": series(runs, "gauss_is"), "t_one": series(runs, "t_one_is")}
    lr_means = dict(zip(runs.systems.system_names, runs.systems.meta["likelihood_ratio_mean"], strict=True))  # type: ignore[arg-type]
    lr_by_design = {"t_six": runs.t_is.meta.get("likelihood_ratio_mean"), "gauss_six": lr_means["gauss_is"],
                    "t_one": lr_means["t8_one_is"]}
    rows = []
    for name, _, label in DESIGNS:
        d = runs.designs[name]
        smp = runs.samplers[name]
        x, w = runs_by_design[name]
        diag = imp.weight_diagnostics(x, w, lr_by_design[name], ALPHA)  # type: ignore[arg-type]
        tuning = pd.DataFrame(d["tuning"])  # type: ignore[arg-type]
        chosen = tuning[tuning["chosen"]].iloc[0]
        v = d["design_v"]
        rows.append({
            "design": label, "pilot_var_target_eur": float(d["target_loss"]),  # type: ignore[arg-type]
            "design_point_norm": float(np.linalg.norm(d["design_u"])),  # type: ignore[arg-type]
            "design_point_v": np.nan if v is None else float(v),  # type: ignore[arg-type]
            "design_point_w": np.nan if v is None else NU_CENTRAL / float(v),  # type: ignore[arg-type]
            "shift_multiplier": float(chosen["multiplier"]), "shift_norm": float(np.linalg.norm(smp.factor_shift)),
            "mixing_scale": smp.mixing_scale, "share_shifted_pct": 100.0 * smp.share,
            "max_likelihood_ratio": 1.0 / (1.0 - smp.share) if smp.share < 1 else np.inf,
            "pilot_variance_reduction_x": float(chosen["variance_reduction_x"]),
            "likelihood_ratio_mean": diag["likelihood_ratio_mean"], "ess_pct": diag["ess_pct"],
            "max_weight_x": diag["max_weight_x"], "var_eur": diag["var"],
            "scenarios_beyond_var": diag["scenarios_beyond_var"], "scenarios_beyond_var_pct": diag["scenarios_beyond_var_pct"],
            "weight_beyond_var_pct": diag["weight_beyond_var_pct"],
            "plain_scenarios_beyond_var": int(round((1 - ALPHA) * x.size)),
        })
    return pd.DataFrame(rows)


def is_tuning_table(runs: Runs) -> pd.DataFrame:
    """The pilot grid of shift multipliers for each design."""
    parts = [pd.DataFrame(runs.designs[name]["tuning"]).assign(design=label)  # type: ignore[arg-type]
             for name, _, label in DESIGNS]
    t = pd.concat(parts, ignore_index=True)
    return t[["design"] + [c for c in t.columns if c != "design"]]


def pd_check_table(runs: Runs) -> pd.DataFrame:
    """Simulated default rates per grade under the t copula (plain and IS) against the PDs."""
    book = runs.book
    grade = book.rating_grade
    rows = []
    for g in sorted(np.unique(grade)):
        mask = grade == g
        expected = float(book.pd[mask].sum())  # expected defaults per year
        row = {"rating_grade": int(g), "n_loans": int(mask.sum()), "average_pd_pct": 100.0 * float(book.pd[mask].mean())}
        for tag, sim in (("plain", runs.t_plain), ("is", runs.t_is)):
            counts = sim.group_default_counts["rating_grade"][:, g - 1].astype(np.float64)
            mean, se = rm.weighted_mean(counts, sim.weights), rm.mean_standard_error(counts, sim.weights)
            row[f"default_rate_{tag}_pct"] = 100.0 * mean / mask.sum()
            row[f"default_rate_{tag}_se_pct"] = 100.0 * se / mask.sum()
            row[f"z_{tag}"] = (mean - expected) / se
        rows.append(row)
    out = pd.DataFrame(rows)
    freq = runs.t_plain.loan_default_counts / runs.t_plain.n_scenarios
    z = (freq - book.pd) / np.sqrt(book.pd * (1 - book.pd) / runs.t_plain.n_scenarios)
    all_row = {"rating_grade": "All loans", "n_loans": book.n_loans, "average_pd_pct": 100.0 * float(book.pd.mean()),
               "default_rate_plain_pct": 100.0 * float(freq.mean()),
               "loans_within_1_96_se_pct": 100.0 * float(np.mean(np.abs(z) < rm.Z95)),
               "largest_abs_z_loan": float(np.abs(z).max())}
    return pd.concat([out, pd.DataFrame([all_row])], ignore_index=True)


def tail_dependence(nu: float, r: float) -> float:
    """Upper (= lower) tail-dependence coefficient of a bivariate t copula with correlation ``r``.

    ``lambda = 2 t_{nu+1}(-sqrt((nu + 1)(1 - r) / (1 + r)))``; zero for the Gaussian copula (``nu`` infinite).
    """
    if not np.isfinite(nu):
        return 0.0
    return float(2.0 * student_t.cdf(-np.sqrt((nu + 1.0) * (1.0 - r) / (1.0 + r)), nu + 1.0))


def representative_correlations(data: PortfolioData, book: SimulationPortfolio) -> dict[str, float]:
    """EAD-weighted latent correlation of two loans in the same sector and in two different sectors."""
    rho = float(np.average(book.rho, weights=book.ead))
    c = data.correlations.loc[list(book.sector_names), list(book.sector_names)].to_numpy(float)
    ead_s = np.bincount(book.sector, weights=book.ead, minlength=len(book.sector_names))
    w = np.outer(ead_s, ead_s)
    np.fill_diagonal(w, 0.0)
    c_cross = float((w * c).sum() / w.sum())
    return {"within_sector": rho, "across_sectors": rho * c_cross, "sector_correlation_across": c_cross}


def nu_sensitivity_table(data: PortfolioData, runs: Runs, draws: Draws) -> pd.DataFrame:
    """EC and the exceedance probability for every nu (plain Monte Carlo, common random numbers), and nu = infinity."""
    c = threshold(runs)
    corr = representative_correlations(data, runs.book)
    lo, hi = _ci(draws.grid)
    rows = []
    grid = list(NU_GRID) + [np.inf]
    for j, nu in enumerate(grid):
        x = runs.variant(f"t{_nu_label(nu)}_plain")[0] if np.isfinite(nu) else runs.gauss.total_loss
        el, var, es, ec = rm.tail_statistics(x, ALPHA)
        p, plo, phi = rm.exceedance_probability(x, c)
        rows.append({"nu": nu, "nu_label": _nu_label(nu) if np.isfinite(nu) else "infinity (Gaussian, Step 6)",
                     "in_statement_grid": bool(nu in NU_STATEMENT or not np.isfinite(nu)),
                     "tail_dependence_within_sector_pct": 100.0 * tail_dependence(nu, corr["within_sector"]),
                     "tail_dependence_across_sectors_pct": 100.0 * tail_dependence(nu, corr["across_sectors"]),
                     "el_eur": el, "var_eur": var, "var_ci95_low_eur": lo[j, 1], "var_ci95_high_eur": hi[j, 1],
                     "es_eur": es, "es_ci95_low_eur": lo[j, 2], "es_ci95_high_eur": hi[j, 2],
                     "ec_eur": ec, "ec_ci95_low_eur": lo[j, 3], "ec_ci95_high_eur": hi[j, 3],
                     "ec_of_budget_pct": 100.0 * ec / BUDGET, "ec_to_gaussian_x": np.nan,
                     "prob_loss_above_budget_plus_el_pct": 100 * p, "prob_ci95_low_pct": 100 * plo, "prob_ci95_high_pct": 100 * phi,
                     "prob_to_target_x": p / TARGET_PROBABILITY})
    out = pd.DataFrame(rows)
    out["ec_to_gaussian_x"] = out["ec_eur"] / float(out["ec_eur"].iloc[-1])
    return out


def break_even_table(runs: Runs, draws: Draws) -> pd.DataFrame:
    """The nu at which EC reaches EUR 40 M, and at which P(L > EUR 40 M + EL) reaches 0.1% (interpolated in 1/nu)."""
    grid = np.array(list(NU_GRID) + [np.inf])
    x = np.where(np.isfinite(grid), 1.0 / grid, 0.0)
    order = np.argsort(x)  # from the Gaussian (1/nu = 0) to nu = 4
    c = threshold(runs)
    rows = []
    for target, k, level, text in (
            ("EC = EUR 40 M", 3, BUDGET, "EC exceeds EUR 40 M for every nu below the break-even"),
            ("P(L > EUR 40 M + baseline EL) = 0.1% (VaR = EUR 40 M + EL)", 1, c,
             "losses beat the budget more often than 1 year in 1,000 for every nu below the break-even")):
        est = np.array([rm.tail_statistics(runs.variant(f"t{_nu_label(nu)}_plain")[0] if np.isfinite(nu)
                                           else runs.gauss.total_loss, ALPHA)[k] for nu in grid])
        xs = s7.crossing(x[order], est[order], level)
        boot = np.array([s7.crossing(x[order], d[order, k], level) for d in draws.grid])
        finite = boot[np.isfinite(boot) & (boot > 0)]
        nu_star = 1.0 / xs if np.isfinite(xs) and xs > 0 else np.nan
        rows.append({"target": target, "level_eur": level, "break_even_nu": nu_star,
                     # a larger 1/nu is a smaller nu, so the bounds swap
                     "break_even_nu_ci95_low": 1.0 / np.percentile(finite, 97.5) if finite.size else np.nan,
                     "break_even_nu_ci95_high": 1.0 / np.percentile(finite, 2.5) if finite.size else np.nan,
                     "resamples_with_crossing_pct": 100.0 * finite.size / boot.size,
                     "interpretation": text})
    return pd.DataFrame(rows)


def tail_years_table(runs: Runs) -> pd.DataFrame:
    """What the worst 0.1% of years look like: Gaussian (Step 6) against t nu = 8 (plain, same factors and draws)."""
    ead_s = np.bincount(runs.book.sector, weights=runs.book.ead, minlength=len(runs.book.sector_names))
    share = ead_s / ead_s.sum()
    rows = []
    w_all = 1.0 / runs.t_plain.mixing
    for label, sim in (("Gaussian (Step 6)", runs.gauss), ("Student-t nu = 8", runs.t_plain)):
        x = sim.total_loss
        var = rm.weighted_var(x, ALPHA)
        tail = x > var
        economy = sim.factors @ share  # EAD-weighted average of the sector factors (same draws in both runs)
        row = {"model": label, "var_eur": var, "tail_years": int(tail.sum()),
               "mean_economy_all_years": float(economy.mean()), "mean_economy_tail_years": float(economy[tail].mean()),
               "mean_defaults_tail_years": float(sim.n_defaults[tail].mean()),
               "mean_loss_tail_years_eur": float(x[tail].mean())}
        if sim is runs.t_plain:
            q99 = float(np.quantile(w_all, 0.99))
            row.update({"median_w_all_years": float(np.median(w_all)), "median_w_tail_years": float(np.median(w_all[tail])),
                        "w_99th_percentile_all_years": q99,
                        "tail_years_with_w_above_its_99th_percentile_pct": 100.0 * float(np.mean(w_all[tail] > q99)),
                        "tail_years_with_w_above_1_pct": 100.0 * float(np.mean(w_all[tail] > 1.0))})
        rows.append(row)
    # Same scenarios, two copulas: the Gaussian tail years in the t run.
    gauss_tail = runs.gauss.total_loss > rm.weighted_var(runs.gauss.total_loss, ALPHA)
    t_tail = runs.t_plain.total_loss > rm.weighted_var(runs.t_plain.total_loss, ALPHA)
    rows.append({"model": "Overlap: years in both tails", "tail_years": int(np.sum(gauss_tail & t_tail))})
    return pd.DataFrame(rows)


# --- Business conclusions under the t copula ---------------------------------


def sector_business_table(data: PortfolioData, runs: Runs, draws: Draws) -> pd.DataFrame:
    """Euler allocation (headline VaR - EL version, weighted), RAROC on EC and the Step 9 action, t against Gaussian."""
    book = runs.book
    sim = runs.t_is
    table, totals = al.allocation_table(sim.total_loss, sim.sector_loss, book.sector_names, ALPHA, sim.weights)
    k = len(book.sector_names)
    shares = draws.tail.contributions[0][:, :k] / draws.tail.es[0][:, None]
    boot_ec = draws.tail.stats[ALPHA][:, 0, 3]
    head = shares * boot_ec[:, None]
    h_lo, h_hi = _ci(head)
    s_lo, s_hi = _ci(100.0 * shares)
    ec_t = pd.Series(table["headline_ec_eur"].to_numpy(), index=list(book.sector_names))
    total_t = totals["var_minus_el"]
    tot_lo, tot_hi = _ci(boot_ec)
    t9 = s9.raroc_table(data.loans, "sector", pd.concat([ec_t, pd.Series({s9.TOTAL: total_t})]),
                        pd.concat([pd.Series(h_lo, index=ec_t.index), pd.Series({s9.TOTAL: tot_lo})]),
                        pd.concat([pd.Series(h_hi, index=ec_t.index), pd.Series({s9.TOTAL: tot_hi})]))
    g8 = read_table("step08_sector_capital").set_index("sector")
    g9 = read_table("step09_sector_raroc").set_index("sector")
    ead = np.bincount(book.sector, weights=book.ead, minlength=len(book.sector_names))
    out = pd.DataFrame({
        "sector": list(book.sector_names) + [s9.TOTAL],
        "ead_share_pct": list(100.0 * ead / ead.sum()) + [100.0],
        "ec_share_gaussian_pct": list(g8["ec_share_pct"].reindex(book.sector_names)) + [100.0],
        "ec_share_t_pct": list(table["tail_share_pct"]) + [100.0],
        "ec_share_t_ci95_low_pct": list(s_lo) + [np.nan], "ec_share_t_ci95_high_pct": list(s_hi) + [np.nan],
        "ec_gaussian_eur": list(g8["headline_ec_eur"].reindex(book.sector_names)) + [float(g8["headline_ec_eur"].sum())],
        "ec_t_eur": list(ec_t) + [total_t], "ec_t_ci95_low_eur": list(h_lo) + [tot_lo], "ec_t_ci95_high_eur": list(h_hi) + [tot_hi],
    }).set_index("sector")
    out["ec_t_to_gaussian_x"] = out["ec_t_eur"] / out["ec_gaussian_eur"]
    out["share_change_pp"] = out["ec_share_t_pct"] - out["ec_share_gaussian_pct"]
    out["regulatory_capital_eur"] = t9["regulatory_capital_eur"]
    out["ec_t_to_regulatory_x"] = out["ec_t_eur"] / out["regulatory_capital_eur"]
    out["net_income_eur"] = t9["net_income_eur"]
    out["raroc_econ_gaussian_pct"] = g9["raroc_econ_pct"]
    out["raroc_econ_t_pct"] = t9["raroc_econ_pct"]
    out["raroc_econ_t_ci95_low_pct"] = t9.get("raroc_econ_ci95_low_pct")
    out["raroc_econ_t_ci95_high_pct"] = t9.get("raroc_econ_ci95_high_pct")
    out["raroc_reg_pct"] = t9["raroc_reg_pct"]
    out["required_spread_econ_t_bps"] = t9["required_spread_econ_bps"]
    out["repricing_econ_t_bps"] = t9["repricing_econ_bps"]
    out["action_gaussian"] = g9["action"]
    out["action_t"] = t9["action"]
    out["action_changes"] = out["action_gaussian"] != out["action_t"]
    out["action_t_robust_to_ec_ci"] = t9.get("action_robust_to_ec_ci")
    order = list(g9.index)  # Step 9 order (by RAROC on regulatory capital)
    return out.loc[order].reset_index()


def large_loans_table(runs: Runs, draws: Draws) -> pd.DataFrame:
    """Share of EC taken by the six large loans: Gaussian (Step 8) against t (headline run, tracked defaults)."""
    sim = runs.t_is
    large = large_loan_losses(runs, sim)
    q, var = al.tail_weights(sim.total_loss, ALPHA, sim.weights)
    share = float(q @ large) / float(q @ sim.total_loss)
    boot = 100.0 * draws.tail.contributions[0][:, -1] / draws.tail.es[0]
    lo, hi = _ci(boot)
    g_row = read_table("step08_large_loans").set_index("group").iloc[0]
    track = np.flatnonzero(s5.large_loan_mask(runs.book))
    ead_share = 100.0 * float(runs.book.ead[track].sum() / runs.book.ead.sum())
    el = rm.weighted_mean(sim.total_loss, sim.weights)
    out = pd.DataFrame([
        {"model": "Gaussian, six sectors (Step 8)", "ead_share_pct": ead_share, "ec_share_pct": float(g_row["ec_share_pct"]),
         "ec_share_ci95_low_pct": float(g_row["ec_share_ci95_low_pct"]), "ec_share_ci95_high_pct": float(g_row["ec_share_ci95_high_pct"]),
         "ec_eur": float(g_row["headline_ec_eur"])},
        {"model": "Student-t nu = 8, six sectors (Step 11)", "ead_share_pct": ead_share, "ec_share_pct": 100.0 * share,
         "ec_share_ci95_low_pct": lo, "ec_share_ci95_high_pct": hi, "ec_eur": share * (var - el)},
    ])
    out["ec_share_to_ead_share_x"] = out["ec_share_pct"] / out["ead_share_pct"]
    return out


def stress_table(runs: Runs) -> pd.DataFrame:
    """The Step 10 combined stress (PD x 2) under the t copula (IS) against the Gaussian."""
    c = threshold(runs)
    s10 = read_table("step10_stress_reported").set_index("pd_multiplier_x")
    rows = []
    for k, label, key, method in ((1.0, "Gaussian (Step 6 / Step 10)", "gauss", "plain"),
                                  (1.0, "Gaussian", "gauss_is", "IS"),
                                  (1.0, "Student-t nu = 8", "t_is", "IS"),
                                  (STRESS_MULTIPLIER, "Gaussian (Step 10)", None, "plain"),
                                  (STRESS_MULTIPLIER, "Gaussian", "gauss_is_k2", "IS"),
                                  (STRESS_MULTIPLIER, "Student-t nu = 8", "t_is_k2", "IS")):
        reg = float(s10.loc[k, "regulatory_capital_eur"])
        if key is None:
            r = s10.loc[k]
            rows.append({"pd_multiplier_x": k, "model": label, "method": method, "el_eur": r["el_eur"], "var_eur": r["var_eur"],
                         "es_eur": r["es_eur"], "ec_eur": r["ec_eur"], "ec_ci95_low_eur": r["ec_ci95_low_eur"],
                         "ec_ci95_high_eur": r["ec_ci95_high_eur"],
                         "prob_pct": r["prob_loss_above_budget_plus_baseline_el_pct"],
                         "prob_ci95_low_pct": r["prob_loss_above_budget_plus_baseline_el_ci95_low_pct"],
                         "prob_ci95_high_pct": r["prob_loss_above_budget_plus_baseline_el_ci95_high_pct"],
                         "regulatory_capital_eur": reg})
            continue
        x, w = series(runs, key)
        ti = rm.tail_intervals(x, ALPHA, w)
        p, plo, phi, _ = _probability(x, w, c)
        rows.append({"pd_multiplier_x": k, "model": label, "method": method, "el_eur": ti["el"], "var_eur": ti["var"],
                     "es_eur": ti["es"], "ec_eur": ti["ec"], "ec_ci95_low_eur": ti["ec_low"], "ec_ci95_high_eur": ti["ec_high"],
                     "prob_pct": 100 * p,
                     "prob_ci95_low_pct": 100 * plo, "prob_ci95_high_pct": 100 * phi, "regulatory_capital_eur": reg})
    out = pd.DataFrame(rows)
    out["ec_of_budget_pct"] = 100.0 * out["ec_eur"] / BUDGET
    out["ec_to_regulatory_x"] = out["ec_eur"] / out["regulatory_capital_eur"]
    out["prob_to_target_x"] = out["prob_pct"] / (100.0 * TARGET_PROBABILITY)
    out["one_year_in"] = 100.0 / out["prob_pct"]
    return out


def conclusions_table(headline: pd.DataFrame, sectors: pd.DataFrame, large: pd.DataFrame, stress: pd.DataFrame,
                      breakeven: pd.DataFrame) -> pd.DataFrame:
    """Which business conclusions survive the t copula (generated from the tables)."""
    h = headline.set_index("key")
    s = sectors.set_index("sector")
    body = s.drop(index=s9.TOTAL)
    g_ec, t_ec = float(h.loc["gauss", "ec_eur"]), float(h.loc["t_is", "ec_eur"])
    reg = float(h.loc["regulatory", "ec_eur"])
    g_p, t_p = float(h.loc["gauss", "prob_loss_above_budget_plus_el_pct"]), float(h.loc["t_is", "prob_loss_above_budget_plus_el_pct"])
    rank_g = list(body.sort_values("ec_share_gaussian_pct", ascending=False).index)
    rank_t = list(body.sort_values("ec_share_t_pct", ascending=False).index)
    top2_same = set(rank_g[:2]) == set(rank_t[:2])
    over_g = set(body.index[body["ec_share_gaussian_pct"] > body["ead_share_pct"]])
    over_t = set(body.index[body["ec_share_t_pct"] > body["ead_share_pct"]])
    act_g = body["action_gaussian"].value_counts().to_dict()
    act_t = body["action_t"].value_counts().to_dict()
    st = stress.set_index(["pd_multiplier_x", "model"])
    t_k2 = st.loc[(STRESS_MULTIPLIER, "Student-t nu = 8")]
    g_k2 = st.loc[(STRESS_MULTIPLIER, "Gaussian (Step 10)")]
    lg = large.set_index("model")["ec_share_pct"]
    best_g, worst_g = body["raroc_econ_gaussian_pct"].idxmax(), body["raroc_econ_gaussian_pct"].idxmin()
    best_t, worst_t = body["raroc_econ_t_pct"].idxmax(), body["raroc_econ_t_pct"].idxmin()
    nu_star = float(breakeven["break_even_nu"].iloc[0])

    def fmt_actions(d: dict) -> str:
        return ", ".join(f"{v} x {k}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))

    rows = [
        ("Is EUR 40 M enough (EC <= budget)?", f"Yes: EC EUR {g_ec / _M:.1f} M", f"No: EC EUR {t_ec / _M:.1f} M",
         "changes"),
        ("Probability that losses exceed EUR 40 M + EL", f"{g_p:.3f}% (1 year in {100 / g_p:,.0f})",
         f"{t_p:.3f}% (1 year in {100 / t_p:,.0f})", "changes"),
        ("Regulatory capital covers the 1-in-1,000 loss", f"Yes (EUR {reg / _M:.1f} M vs EC {g_ec / _M:.1f} M)",
         f"{'Yes' if reg >= t_ec else 'No'} (EUR {reg / _M:.1f} M vs EC {t_ec / _M:.1f} M)",
         "robust" if reg >= t_ec else "changes"),
        ("Tail dependence needed to break the budget", "-", f"any nu below about {nu_star:.0f}", "-"),
        ("Sectors that use more cushion than their EAD share", ", ".join(sorted(over_g)), ", ".join(sorted(over_t)),
         "robust" if over_g == over_t else "changes"),
        ("Two largest users of the cushion", ", ".join(rank_g[:2]), ", ".join(rank_t[:2]), "robust" if top2_same else "changes"),
        ("Six large loans' share of EC", f"{lg.iloc[0]:.1f}%", f"{lg.iloc[1]:.1f}%",
         "robust" if abs(lg.iloc[1] - lg.iloc[0]) < 5 else "changes"),
        ("Best / worst sector on RAROC on economic capital", f"{best_g} / {worst_g}", f"{best_t} / {worst_t}",
         "robust" if (best_g, worst_g) == (best_t, worst_t) else "changes"),
        ("Step 9 actions by sector", fmt_actions(act_g), fmt_actions(act_t),
         "robust" if (body["action_gaussian"] == body["action_t"]).all() else "changes"),
        ("Portfolio RAROC on economic capital", f"{float(s.loc[s9.TOTAL, 'raroc_econ_gaussian_pct']):.1f}%",
         f"{float(s.loc[s9.TOTAL, 'raroc_econ_t_pct']):.1f}%", "changes"
         if (float(s.loc[s9.TOTAL, "raroc_econ_t_pct"]) < 15) != (float(s.loc[s9.TOTAL, "raroc_econ_gaussian_pct"]) < 15) else "robust"),
        ("Defaults doubled (PD x 2): EC", f"EUR {g_k2['ec_eur'] / _M:.1f} M", f"EUR {t_k2['ec_eur'] / _M:.1f} M", "worse"),
        ("Defaults doubled: budget beaten", f"1 year in {g_k2['one_year_in']:,.0f}", f"1 year in {t_k2['one_year_in']:,.0f}",
         "worse"),
    ]
    return pd.DataFrame(rows, columns=["conclusion", "gaussian", "student_t_nu8", "verdict"])


def settings_table(runs: Runs) -> pd.DataFrame:
    """Settings of Step 11."""
    smp = runs.samplers
    rows: list[tuple[str, float | int | str, str]] = [
        ("Model", "Step 6 factor structure (six correlated sectors, same C, same rho_i, same PDs, LGD fixed)", "-"),
        ("Copula (headline)", f"Student-t, nu = {NU_CENTRAL:g} (assumption, not estimated)", "-"),
        ("Mixing variable", "W = nu / V, V ~ chi2_nu, one per year, shared by all loans; A_i = sqrt(W) X_i", "-"),
        ("Default threshold", "t_nu^-1(PD_i): each loan keeps its PD", "-"),
        ("Grid of nu (plain Monte Carlo)", ", ".join(_nu_label(n) for n in NU_GRID) + ", infinity (Step 6)", "-"),
        ("Scenarios per run", runs.t_is.n_scenarios, "count"),
        ("Random numbers", "Step 6's stream (5, 0): same factors and idiosyncratic draws; chi-square by inversion of "
                           "one uniform per year (shared across nu)", "-"),
        ("Importance sampling", f"defensive mixture: {100 * IS_SHARE:.0f}% of years shifted, likelihood ratio <= "
                                f"{1 / (1 - IS_SHARE):g}; factors N(mu, I), chi-square scaled by s", "-"),
        ("IS design", "design point (most likely systematic scenario with E[L | u, V] = pilot VaR 99.9%); "
                      "s = V* / (nu - 2); shift multiplier chosen on a pilot by minimum relative variance of P(L > VaR)", "-"),
        ("Pilot runs", f"VaR target: {N_PILOT:,} years, stream {PILOT_KEY}; tuning: {N_TUNE:,} years, stream {TUNE_KEY}", "-"),
        ("Headline sampler, t nu = 8", smp["t_six"].name.split("|")[1], "-"),
        ("Gaussian sampler", smp["gauss_six"].name.split("|")[1], "-"),
        ("Estimators", "self-normalised weighted EL, VaR, ES and Euler contributions (the weights sum to one)", "-"),
        ("Intervals", "asymptotic, valid for weights: EL +/- 1.96 SE (delta method); VaR by inverting the weighted CDF; "
                      "ES by its influence function; EC = VaR interval and EL error in quadrature; "
                      "P: Clopper-Pearson (plain), delta method (IS)", "-"),
        ("Bootstrap", f"nu grid: paired, {N_BOOTSTRAP:,} resamples; Euler contributions under t: weighted, "
                      f"{N_BOOTSTRAP_WEIGHTED:,} resamples; stream {BOOTSTRAP_KEY}", "-"),
        ("Variance reduction", f"{runs.replications.shape[0]} independent replications of plain and IS at equal size, "
                               f"stream {REPLICATION_KEY}; interval from the F distribution", "-"),
        ("Exceedance threshold", threshold(runs) / _M, "EUR M"),
        ("Stress (Step 10 method)", f"PD x {STRESS_MULTIPLIER:g}, baseline rho, same random numbers", "-"),
    ]
    return metric_table(rows)


def compute_tables(data: PortfolioData, runs: Runs, draws: Draws) -> dict[str, pd.DataFrame]:
    """Compute every Step 11 table (analysis units)."""
    headline = headline_table(runs)
    sectors = sector_business_table(data, runs, draws)
    large = large_loans_table(runs, draws)
    stress = stress_table(runs)
    breakeven = break_even_table(runs, draws)
    return {
        "headline": headline,
        "nu_sensitivity": nu_sensitivity_table(data, runs, draws),
        "break_even": breakeven,
        "validation": validation_table(runs),
        "variance_reduction": variance_reduction_table(runs),
        "is_diagnostics": is_diagnostics_table(runs),
        "is_tuning": is_tuning_table(runs),
        "pd_check": pd_check_table(runs),
        "tail_years": tail_years_table(runs),
        "sector_business": sectors,
        "large_loans": large,
        "stress": stress,
        "conclusions": conclusions_table(headline, sectors, large, stress, breakeven),
        "settings": settings_table(runs),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_INF_POSITION: float = 600.0  # where nu = infinity is drawn on the log axis


def _nu_x(nu: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(nu), nu, _INF_POSITION)


def fig_ec_vs_nu(nu_table: pd.DataFrame, breakeven: pd.DataFrame, headline: pd.DataFrame) -> Figure:
    """EC against nu with 95% bands, the budget, the regulatory capital and the break-even nu."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    nu = nu_table["nu"].to_numpy(float)
    x = _nu_x(nu)
    ec = nu_table["ec_eur"] / _M
    ax.fill_between(x[:-1], nu_table["ec_ci95_low_eur"].iloc[:-1] / _M, nu_table["ec_ci95_high_eur"].iloc[:-1] / _M,
                    color=plotting.NEUTRAL, alpha=0.18, linewidth=0)
    ax.plot(x[:-1], ec.iloc[:-1], color=plotting.NEUTRAL, marker="o", markersize=5)
    ax.plot([x[-2], x[-1]], [ec.iloc[-2], ec.iloc[-1]], color=plotting.NEUTRAL, linestyle=":", linewidth=1.2)
    ax.plot([x[-1]], [ec.iloc[-1]], marker="s", color=plotting.NEUTRAL, markersize=7)
    for xi, v in zip(x, ec, strict=True):
        # values near the budget line are labelled below their marker so the text never crosses the line
        offset = (5, -14) if v < BUDGET / _M + 2.0 else (5, 6)
        ax.annotate(f"{v:.1f}", xy=(xi, v), xytext=offset, textcoords="offset points", fontsize=8.5,
                    color=plotting.TEXT_PRIMARY)
    reg = float(headline.loc[headline["key"] == "regulatory", "ec_eur"].iloc[0]) / _M
    ax.axhline(BUDGET / _M, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax.annotate("Board budget EUR 40 M", xy=(4.2, BUDGET / _M), xytext=(0, -12), textcoords="offset points", fontsize=9,
                color=plotting.TEXT_PRIMARY)
    ax.axhline(reg, color=REGULATORY_COLOR, linestyle="--", linewidth=1.4)
    ax.annotate(f"Regulatory capital EUR {reg:.1f} M", xy=(_INF_POSITION * 1.25, reg), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=9, color=plotting.TEXT_PRIMARY)
    nu_star = float(breakeven["break_even_nu"].iloc[0])
    if np.isfinite(nu_star):
        ax.plot([nu_star], [BUDGET / _M], marker="v", color=plotting.TEXT_PRIMARY, markersize=9, zorder=5)
        ax.annotate(f"break-even nu = {nu_star:.0f}", xy=(nu_star, BUDGET / _M), xytext=(0, -36), textcoords="offset points",
                    ha="center", fontsize=9, color=plotting.TEXT_PRIMARY, fontweight="bold")
    ax.axvline(NU_CENTRAL, color=plotting.NEUTRAL_LIGHT, linewidth=1.0)
    ax.annotate("central\nnu = 8", xy=(NU_CENTRAL, 0.98), xycoords=("data", "axes fraction"), xytext=(4, 0),
                textcoords="offset points", va="top", fontsize=8.5, color=plotting.TEXT_SECONDARY)
    ax.set_xscale("log")
    ticks = list(NU_GRID) + [_INF_POSITION]
    ax.set_xticks(ticks, [_nu_label(n) for n in NU_GRID] + ["inf\n(Gaussian)"])
    ax.minorticks_off()
    ax.set_xlim(3.5, _INF_POSITION * 1.3)
    ax.set_xlabel("Degrees of freedom nu (fatter joint tails to the left)")
    ax.set_ylabel("Economic capital, EUR M (VaR 99.9% - EL)")
    ax.set_ylim(0, None)
    ec8 = float(nu_table.loc[nu_table["nu"] == NU_CENTRAL, "ec_eur"].iloc[0]) / _M
    ax.set_title(f"With fat joint tails the cushion needed more than doubles: EUR {ec8:.0f} M at nu = 8", loc="left")
    plotting.add_source_note(fig, "Six-sector simulation, 1,000,000 years per nu, the same random numbers for every nu "
                                  "(plain Monte Carlo). Band: 95% bootstrap interval.")
    return fig


def fig_loss_tails(runs: Runs) -> Figure:
    """Probability that the annual loss exceeds x: Gaussian against t copulas (log scale)."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    curves = [("Gaussian (Step 6)", runs.gauss.total_loss, runs.gauss.weights, plotting.NEUTRAL, "-")]
    cmap_vals = plotting.SEQUENTIAL_CMAP(np.linspace(0.35, 1.0, 4))
    for nu, col in zip((50.0, 20.0, 8.0, 4.0), cmap_vals, strict=True):
        if nu == NU_CENTRAL:
            x, w = series(runs, "t_is")
            label = "Student-t nu = 8 (importance sampling)"
        else:
            x, w = runs.variant(f"t{_nu_label(nu)}_plain")
            label = f"Student-t nu = {nu:g}"
        curves.append((label, x, w, col, "-"))
    for label, x, w, col, ls in curves:
        order = np.argsort(x)
        xs, ws = x[order], w[order]
        surv = 1.0 - np.cumsum(ws) + ws  # P(L >= x_(i))
        keep = (surv <= 0.05) & (surv > 2e-6)
        ax.plot(xs[keep] / _M, 100.0 * surv[keep], color=col, linestyle=ls, linewidth=2, label=label)
    c = threshold(runs) / _M
    ax.axvline(c, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax.annotate(f"EUR 40 M budget + EL\n= EUR {c:.1f} M", xy=(c, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -4),
                textcoords="offset points", va="top", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.axhline(100.0 * TARGET_PROBABILITY, color=plotting.NEUTRAL_LIGHT, linestyle="--", linewidth=1.2)
    ax.annotate("0.1% (1 year in 1,000)", xy=(1.0, 100.0 * TARGET_PROBABILITY), xycoords=("axes fraction", "data"),
                xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=9, color=plotting.TEXT_SECONDARY)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax.set_xlabel("Annual loss x, EUR M")
    ax.set_ylabel("Probability the loss exceeds x (log scale)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=9, frameon=False)
    p_g = rm.weighted_exceedance_probability(runs.gauss.total_loss, threshold(runs))[0]
    x_t, w_t = series(runs, "t_is")
    p_t = rm.weighted_exceedance_probability(x_t, threshold(runs), w_t)[0]
    ax.set_title(f"Fat joint tails make a budget-breaking year {p_t / p_g:.0f} times more likely", loc="left", pad=48)
    plotting.add_source_note(fig, "Six-sector model, 1,000,000 years per curve, the same factors and idiosyncratic draws.")
    return fig


def fig_tail_mixing(runs: Runs) -> Figure:
    """The mixing variable W in all years and in the worst 0.1% of years (t nu = 8, plain)."""
    sim = runs.t_plain
    w_mix = 1.0 / sim.mixing
    x = sim.total_loss
    tail = x > rm.weighted_var(x, ALPHA)
    ead_s = np.bincount(runs.book.sector, weights=runs.book.ead, minlength=len(runs.book.sector_names))
    economy = sim.factors @ (ead_s / ead_s.sum())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    bins = np.geomspace(0.2, 30, 60)
    ax1.hist(w_mix, bins=bins, density=True, color=plotting.NEUTRAL_LIGHT, label="All years")
    ax1.hist(w_mix[tail], bins=bins, density=True, color=plotting.NEUTRAL, alpha=0.85, label="Worst 0.1% of years")
    ax1.set_xscale("log")
    ax1.axvline(1.0, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.2)
    ax1.annotate("W = 1: no panic\n(the Gaussian case)", xy=(1.0, 0.97), xycoords=("data", "axes fraction"), xytext=(4, 0),
                 textcoords="offset points", va="top", fontsize=8.5, color=plotting.TEXT_SECONDARY)
    ax1.set_xlabel("Mixing variable W = nu / chi2 (log scale): all shocks are scaled by sqrt(W)")
    ax1.set_ylabel("Density")
    ax1.legend(loc="upper right", fontsize=9, frameon=False)
    ax1.set_title(f"Tail years are panic years: median W {np.median(w_mix[tail]):.1f} vs {np.median(w_mix):.2f}",
                  loc="left", fontsize=11)
    rng = np.random.default_rng(0)
    sub = rng.choice(x.size, size=20_000, replace=False)
    ax2.scatter(economy[sub], w_mix[sub], s=3, color=plotting.NEUTRAL_LIGHT, alpha=0.5, linewidths=0, label="All years (sample)")
    ax2.scatter(economy[tail], w_mix[tail], s=7, color=plotting.NEUTRAL, linewidths=0, label="Worst 0.1% of years")
    ax2.set_yscale("log")
    ax2.set_xlabel("Average sector factor (EAD-weighted); negative = bad economy")
    ax2.set_ylabel("W (log scale)")
    ax2.legend(loc="upper right", fontsize=9, frameon=False, markerscale=2)
    g_tail = runs.gauss.total_loss > rm.weighted_var(runs.gauss.total_loss, ALPHA)
    ax2.set_title(f"Milder economies suffice: average factor {economy[tail].mean():.2f} vs {economy[g_tail].mean():.2f} "
                  "(Gaussian)", loc="left", fontsize=11)
    fig.suptitle("In the t copula, the worst years combine a bad economy with a common 'panic' shock",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plotting.add_source_note(fig, "Student-t nu = 8, six sectors, 1,000,000 years (plain Monte Carlo; the same factor draws "
                                  "as Step 6).")
    return fig


def fig_ci_widths(vr: pd.DataFrame) -> Figure:
    """95% interval half-widths at 1,000,000 years, plain Monte Carlo against importance sampling."""
    stats = ["VaR 99.9%", "ES 99.9%", "EC = VaR - EL", "P(L > EUR 40 M + baseline EL)"]
    labels = ["VaR 99.9%", "ES 99.9%", "EC", "P(L > 40 M + EL)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
    for ax, copula in zip(axes, ("Gaussian", "Student-t nu = 8"), strict=True):
        t = vr[vr["copula"] == copula].set_index("statistic").loc[stats]
        hw_p = 100.0 * t["ci95_width_plain_1m"] / 2 / t["mean_plain"].abs()
        hw_i = 100.0 * t["ci95_width_is_1m"] / 2 / t["mean_is"].abs()
        y = np.arange(len(stats))
        h = 0.38
        bp = ax.barh(y + h / 2, hw_p, height=h, color=plotting.NEUTRAL_LIGHT, label="Plain Monte Carlo")
        bi = ax.barh(y - h / 2, hw_i, height=h, color=plotting.NEUTRAL, label="Importance sampling")
        for rect, v in zip(bp, hw_p, strict=True):
            ax.annotate(f"+/-{v:.2f}%", xy=(rect.get_width(), rect.get_y() + h / 2), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=plotting.TEXT_SECONDARY)
        for rect, v, f in zip(bi, hw_i, t["variance_reduction_x"], strict=True):
            ax.annotate(f"+/-{v:.2f}%  (variance / {f:.0f})", xy=(rect.get_width(), rect.get_y() + h / 2), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=plotting.TEXT_PRIMARY)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.5)
        ax.set_xlabel("95% interval half-width, % of the estimate")
        ax.set_title(copula, loc="left", fontsize=11)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Importance sampling narrows the tail intervals several-fold at the same number of years",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plotting.add_source_note(fig, "Half-widths: asymptotic 95% intervals of the 1,000,000-year runs. Variance reduction: "
                                  f"{int(vr['replications'].iloc[0])} independent replications of "
                                  f"{int(vr['replication_size'].iloc[0]):,} years per method.")
    return fig


def fig_sector_shares(sectors: pd.DataFrame) -> Figure:
    """Share of EC by sector: Gaussian (Step 8) against t nu = 8 (EAD share as reference)."""
    body = sectors[sectors["sector"] != s9.TOTAL].sort_values("ec_share_t_pct")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = np.arange(len(body))
    h = 0.27
    ax.barh(y + h, body["ead_share_pct"], height=h, color=plotting.EAD_REFERENCE_COLOR, label="Share of EAD")
    ax.barh(y, body["ec_share_gaussian_pct"], height=h, color=[plotting.sector_color(s) for s in body["sector"]], alpha=0.45,
            label="Share of EC, Gaussian (Step 8)")
    bt = ax.barh(y - h, body["ec_share_t_pct"], height=h, color=[plotting.sector_color(s) for s in body["sector"]],
                 label="Share of EC, Student-t nu = 8")
    for rect, g, t_ in zip(bt, body["ec_share_gaussian_pct"], body["ec_share_t_pct"], strict=True):
        ax.annotate(f"{t_:.1f}%  ({t_ - g:+.1f} pp)", xy=(rect.get_width(), rect.get_y() + h / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=plotting.TEXT_PRIMARY)
    ax.set_yticks(y, body["sector"])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plotting.percent_formatter())
    ax.margins(x=0.2)
    # neutral legend swatches: bar colour identifies the sector, shade identifies the model
    handles = [Patch(color=plotting.EAD_REFERENCE_COLOR, label="Share of EAD"),
               Patch(color=plotting.NEUTRAL, alpha=0.45, label="Share of EC, Gaussian (Step 8)"),
               Patch(color=plotting.NEUTRAL, label="Share of EC, Student-t nu = 8")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=9, frameon=False)
    ax.set_title("Fat tails spread the cushion more evenly across sectors", loc="left", pad=30)
    plotting.add_source_note(fig, "Euler (expected-shortfall) shares of the worst 0.1% of years; t: importance-sampling run, "
                                  "weighted. Bar colour = sector; faded = Gaussian, solid = t.")
    return fig


def fig_ec_comparison(headline: pd.DataFrame) -> Figure:
    """Capital under every model, with the budget."""
    keys = ["t_is", "t_one_is", "regulatory", "gauss_one", "analytic", "gauss"]
    labels = {"t_is": "Student-t nu = 8, six sectors\n(Step 11 headline)", "t_one_is": "Student-t nu = 8, one factor",
              "regulatory": "Regulatory, Basel IRB (Step 3)", "gauss_one": "Gaussian, one factor (Step 5)",
              "analytic": "Analytic ASRF (Step 4c)", "gauss": "Gaussian, six sectors (Step 6)"}
    h = headline.set_index("key").loc[keys]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    y = np.arange(len(keys))[::-1]
    colors = [plotting.NEUTRAL if k.startswith("t_") else REGULATORY_COLOR if k == "regulatory" else plotting.NEUTRAL_LIGHT
              for k in keys]
    bars = ax.barh(y, h["ec_eur"] / _M, color=colors, height=0.6)
    has_ci = h["ec_ci95_low_eur"].notna().to_numpy()
    ax.errorbar((h["ec_eur"] / _M)[has_ci], y[has_ci],
                xerr=[((h["ec_eur"] - h["ec_ci95_low_eur"]) / _M)[has_ci], ((h["ec_ci95_high_eur"] - h["ec_eur"]) / _M)[has_ci]],
                fmt="none", ecolor=plotting.TEXT_PRIMARY, elinewidth=1, capsize=3)
    ends = (h["ec_ci95_high_eur"].fillna(h["ec_eur"]) / _M).to_numpy()
    for rect, v, end in zip(bars, h["ec_eur"] / _M, ends, strict=True):
        yc = rect.get_y() + rect.get_height() / 2
        if v < BUDGET / _M:  # inside the bar, so the label does not cross the budget line
            ax.annotate(f"EUR {v:.1f} M", xy=(rect.get_x(), yc), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=plotting.TEXT_PRIMARY)
        else:
            ax.annotate(f"EUR {v:.1f} M", xy=(end, yc), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.axvline(BUDGET / _M, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax.annotate("Board budget EUR 40 M", xy=(BUDGET / _M, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                textcoords="offset points", va="bottom", ha="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.set_yticks(y, [labels[k] for k in keys])
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    ax.set_xlabel("Capital, EUR M (economic capital = VaR 99.9% - EL)")
    ax.set_title("Only the Gaussian six-sector model fits the EUR 40 M budget", loc="left", pad=22)
    plotting.add_source_note(fig, "Monte Carlo rows: 1,000,000 years, 95% intervals. Steps 3-6 as published.")
    return fig


def make_figures(tables: dict[str, pd.DataFrame], runs: Runs) -> dict[str, Figure]:
    """Build every Step 11 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "ec_comparison": fig_ec_comparison(tables["headline"]),
            "ec_vs_nu": fig_ec_vs_nu(tables["nu_sensitivity"], tables["break_even"], tables["headline"]),
            "loss_tails": fig_loss_tails(runs),
            "tail_mixing": fig_tail_mixing(runs),
            "ci_widths": fig_ci_widths(tables["variance_reduction"]),
            "sector_shares": fig_sector_shares(tables["sector_business"]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@dataclass
class Step11Results:
    """All Step 11 outputs."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    runs: Runs | None = None


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False, force_simulation: bool = False,
        n_scenarios: int = N_SCENARIOS, n_pilot: int = N_PILOT, n_tune: int = N_TUNE,
        n_replications: int = N_REPLICATIONS, replication_size: int = REPLICATION_SIZE,
        n_resamples: int = N_BOOTSTRAP, n_weighted: int = N_BOOTSTRAP_WEIGHTED) -> Step11Results:
    """Run Step 11 end to end (arguments as in :func:`bc4.steps.step05_monte_carlo.run`; sizes reducible for tests)."""
    data = data if data is not None else load_data()
    runs = run_simulations(data, force=force_simulation, write_cache=save, n_scenarios=n_scenarios, n_pilot=n_pilot,
                           n_tune=n_tune, n_replications=n_replications, replication_size=replication_size)
    draws = bootstrap(runs, n_resamples, n_weighted)
    tables = compute_tables(data, runs, draws)
    figures = make_figures(tables, runs)
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step11Results(data=data, tables=tables, figures=figures, runs=runs)

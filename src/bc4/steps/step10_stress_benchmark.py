"""Step 10 - Stress test and real-world check.

(a) Stress test: every PD multiplied by k (capped at 99.9%) and Step 6's
six-sector simulation re-run on the *same* random numbers (common random
numbers: only the default thresholds move). Each loan keeps its baseline
asset correlation. Reported for each k: EL, VaR 99.9%, ES 99.9% and EC with
95% intervals, the probability that the loss exceeds the Board's EUR 40 M
budget plus the baseline EL (exact binomial interval), and, for context, the
regulatory capital with stressed PDs. A reverse stress test finds the k at
which EC reaches EUR 40 M and at which that probability reaches 0.1%.

(b) Real-world check: Banco Santander's Q2 2026 Pillar 3 report, table CR6
(F-IRB, "Corporates - Other", page 53), against Meridian's regulatory figures
of Step 3, with a counterfactual decomposition of the RWA-density gap.

Called by ``pipeline.py`` and ``notebooks/10_stress_benchmark.ipynb``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from bc4 import basel as bs
from bc4 import config, plotting
from bc4 import risk_measures as rm
from bc4.data import PortfolioData, load_data
from bc4.reporting import metric_table, save_table
from bc4.simulation import GaussianCopula, MultiModelLosses, SimulationPortfolio, simulate_variants_cached
from bc4.steps import step05_monte_carlo as s5
from bc4.steps import step06_sectors as s6
from bc4.steps import step07_sensitivity as s7
from bc4.utils import rng_stream

LOG = logging.getLogger(__name__)

STEP: str = "step10"
EUR_PRECISION_TABLES: frozenset[str] = frozenset()

ALPHA: float = s5.ALPHA
PD_CAP: float = 0.999
#: The statement's multipliers.
REPORTED_MULTIPLIERS: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
#: Grid for the curve and the reverse stress test: 1.0 to 2.0 in steps of 0.1, then 2.5 and 3.0.
STRESS_GRID: tuple[float, ...] = tuple(float(k) for k in np.round(np.r_[np.arange(10, 21) / 10, 2.5, 3.0], 2))
#: Sensitivity only: rho recomputed from the stressed PD (the Basel formula lowers it).
RHO_SENSITIVITY_MULTIPLIERS: tuple[float, ...] = (1.5, 2.0, 3.0)
TARGET_PROBABILITY: float = 1.0 - ALPHA  # 0.1%
BUDGET: float = config.POLICY.capital_budget_eur

SIM_KEY: tuple[int, ...] = s6.SIM_KEY  # Step 6's random numbers
BLOCK_SIZE: int = s6.BLOCK_SIZE
N_SCENARIOS: int = s6.N_SCENARIOS
BOOTSTRAP_KEY: tuple[int, ...] = (10, 1)
N_BOOTSTRAP: int = s6.N_BOOTSTRAP
CACHE_FILE: str = f"{STEP}_stress.npz"

SANTANDER_CSV = config.PROJECT_ROOT / "data" / "external" / "santander_p3_2q2026_cr6_firb_corporates_other.csv"
SANTANDER_SOURCE: dict[str, str] = {
    "document": "Banco Santander, S.A., Q2 2026 Pillar 3 Disclosures Report",
    "reference_date": "30 June 2026",
    "page": "53",
    "table": "CR6 - FIRB approach - Credit risk exposures by exposure class and PD range",
    "row": "Corporates - Other",
    "url": ("https://www.santander.com/content/dam/santander-com/en/documentos/informe-con-relevancia-prudencial/"
            "2026/Santander_P3_2Q_2026_EN_v260831.pdf"),
}
#: The report rounds to EUR 1 M and 0.01 pp; checks of its sums allow for that.
SANTANDER_SUM_TOLERANCE_EUR_M: float = 5.0
SANTANDER_RW_TOLERANCE_PP: float = 0.06
#: Sensitivity to the report's maturity, printed as a whole number of years.
MATURITY_SENSITIVITY_YEARS: tuple[float, ...] = (1.5, 2.5)

_M = config.EUR_PER_MILLION
REGULATORY_COLOR: str = "#8e7cc3"  # regulatory measures, as in Step 9 (not a sector colour)


# ---------------------------------------------------------------------------
# (a) Stress test: simulations
# ---------------------------------------------------------------------------


def stressed_pd(pd_: np.ndarray | pd.Series, k: float, cap: float = PD_CAP) -> np.ndarray:
    """``min(k x PD, cap)``: the stressed PD of every loan."""
    if k <= 0:
        raise ValueError("the PD multiplier must be positive")
    if not 0 < cap < 1:
        raise ValueError("the PD cap must lie in (0, 1)")
    return np.minimum(k * np.asarray(pd_, dtype=np.float64), cap)


@dataclass
class StressRuns:
    """Total losses of every stress variant, on Step 6's random numbers."""

    losses: MultiModelLosses
    grid: tuple[float, ...]
    rho_multipliers: tuple[float, ...]
    book: SimulationPortfolio
    from_cache: bool = False

    def main(self, k: float) -> np.ndarray:
        """Losses with PD x k and baseline rho."""
        return self.losses.total_loss[self.grid.index(k)]

    def rho_stressed(self, k: float) -> np.ndarray:
        """Losses with PD x k and rho recomputed from the stressed PD (sensitivity)."""
        return self.losses.total_loss[len(self.grid) + self.rho_multipliers.index(k)]


def run_simulations(data: PortfolioData, force: bool = False, write_cache: bool = True, n_scenarios: int = N_SCENARIOS,
                    grid: tuple[float, ...] = STRESS_GRID,
                    rho_multipliers: tuple[float, ...] = RHO_SENSITIVITY_MULTIPLIERS) -> StressRuns:
    """Simulate (or load) every stress variant in one pass over Step 6's random numbers."""
    if 1.0 not in grid:
        raise ValueError("the grid must contain k = 1 (the baseline)")
    book = s5.actual_portfolio(data.loans)
    base_model = s6.sector_factor_model(book, data.correlations)
    models = [base_model]
    variants: list[tuple[int, np.ndarray]] = [(0, stressed_pd(book.pd, k)) for k in grid]
    names = [f"PD x {k:g}" for k in grid]
    for k in rho_multipliers:
        stressed_book = replace(book, rho=bs.asset_correlation(stressed_pd(book.pd, k)))
        models.append(s6.sector_factor_model(stressed_book, data.correlations))
        variants.append((len(models) - 1, stressed_pd(book.pd, k)))
        names.append(f"PD x {k:g}, rho from stressed PD")
    losses, hit = simulate_variants_cached(config.CACHE_DIR / CACHE_FILE, book, models, variants, GaussianCopula(),
                                           n_scenarios, SIM_KEY, BLOCK_SIZE, names=names, force=force,
                                           write=write_cache)
    LOG.info("Step 10 stress runs (%d variants): %s (%s s of simulation)", len(variants),
             "reused cache" if hit else "simulated", losses.meta["runtime_seconds"])
    runs = StressRuns(losses=losses, grid=tuple(grid), rho_multipliers=tuple(rho_multipliers), book=book, from_cache=hit)
    if n_scenarios == s6.N_SCENARIOS:
        sims, _ = s6.run_simulations(data, write_cache=write_cache)
        if not np.array_equal(runs.main(1.0), sims["six_sectors"].total_loss):
            raise RuntimeError("the k = 1 stress run does not reproduce Step 6's simulation")
    return runs


def bootstrap(runs: StressRuns, n_resamples: int = N_BOOTSTRAP) -> np.ndarray:
    """Paired bootstrap of ``[EL, VaR, ES, EC]`` over every variant: shape ``(B, n_variants, 4)``."""
    return rm.bootstrap_tail_statistics_paired(list(runs.losses.total_loss), ALPHA, n_resamples,
                                               rng_stream(*BOOTSTRAP_KEY))


# ---------------------------------------------------------------------------
# (a) Stress test: tables
# ---------------------------------------------------------------------------


def baseline_el(runs: StressRuns) -> float:
    """The simulated EL of the baseline (k = 1): the EL the Board's budget sits on."""
    return rm.weighted_mean(runs.main(1.0))


def stress_table(data: PortfolioData, runs: StressRuns, draws: np.ndarray) -> pd.DataFrame:
    """Risk measures, exceedance probabilities and regulatory capital for every k of the grid."""
    loans, book = data.loans, runs.book
    ead = float(book.ead.sum())
    el_base = baseline_el(runs)
    rows = []
    for i, k in enumerate(runs.grid):
        x = runs.main(k)
        el, var, es, ec = rm.tail_statistics(x, ALPHA)
        se = rm.mean_standard_error(x)
        var_lo, var_hi = rm.quantile_ci(x, ALPHA)
        es_lo, es_hi = np.percentile(draws[:, i, 2], [2.5, 97.5])
        ec_lo, ec_hi = np.percentile(draws[:, i, 3], [2.5, 97.5])
        p, p_lo, p_hi = rm.exceedance_probability(x, BUDGET + el_base)
        q, q_lo, q_hi = rm.exceedance_probability(x, BUDGET + el)
        pd_k = stressed_pd(book.pd, k)
        irb = bs.irb_capital(loans.assign(pd=pd_k))
        rows.append({
            "pd_multiplier_x": k, "reported": k in REPORTED_MULTIPLIERS,
            "loans_at_pd_cap": int(np.count_nonzero(k * book.pd > PD_CAP)),
            "pd_ead_weighted_pct": 100.0 * float(book.ead @ pd_k) / ead,
            "el_analytic_eur": float(np.sum(pd_k * book.exposure)),
            "el_eur": el, "el_ci95_low_eur": el - rm.Z95 * se, "el_ci95_high_eur": el + rm.Z95 * se,
            "var_eur": var, "var_ci95_low_eur": var_lo, "var_ci95_high_eur": var_hi,
            "es_eur": es, "es_ci95_low_eur": es_lo, "es_ci95_high_eur": es_hi,
            "ec_eur": ec, "ec_ci95_low_eur": ec_lo, "ec_ci95_high_eur": ec_hi,
            "ec_of_budget_pct": 100.0 * ec / BUDGET, "ec_minus_budget_eur": ec - BUDGET,
            "prob_loss_above_budget_plus_baseline_el_pct": 100.0 * p,
            "prob_loss_above_budget_plus_baseline_el_ci95_low_pct": 100.0 * p_lo,
            "prob_loss_above_budget_plus_baseline_el_ci95_high_pct": 100.0 * p_hi,
            "prob_to_target_x": p / TARGET_PROBABILITY,
            "prob_loss_above_budget_plus_stressed_el_pct": 100.0 * q,
            "prob_loss_above_budget_plus_stressed_el_ci95_low_pct": 100.0 * q_lo,
            "prob_loss_above_budget_plus_stressed_el_ci95_high_pct": 100.0 * q_hi,
            "ec_within_budget": bool(ec <= BUDGET), "prob_within_target": bool(p <= TARGET_PROBABILITY),
            "regulatory_capital_eur": float(irb["capital_eur"].sum()),
            "regulatory_rwa_density_pct": 100.0 * float(irb["rwa_eur"].sum()) / ead,
        })
    out = pd.DataFrame(rows)
    base = out.loc[out["pd_multiplier_x"] == 1.0].iloc[0]
    for col in ("el_eur", "var_eur", "ec_eur", "regulatory_capital_eur"):
        out[col.replace("_eur", "_to_baseline_x")] = out[col] / base[col]
    return out


def reverse_stress(runs: StressRuns, draws: np.ndarray, table: pd.DataFrame) -> pd.DataFrame:
    """The PD multiplier at which (i) EC = EUR 40 M and (ii) P(L > EUR 40 M + baseline EL) = 0.1%.

    (ii) is equivalent to VaR 99.9% = EUR 40 M + baseline EL (the empirical
    VaR is the smallest x with P(L <= x) >= 99.9%), so both multipliers are
    linear interpolations of a VaR-based curve on the grid, and their
    intervals come from the same paired bootstrap. A direct interpolation of
    the probability curve is shown as a check.
    """
    kk = np.array(runs.grid)
    el_base = baseline_el(runs)
    threshold = BUDGET + el_base
    cases = (
        ("EC = EUR 40 M (VaR - stressed EL reaches the budget)", "ec_eur", 3, BUDGET),
        ("P(L > EUR 40 M + baseline EL) = 0.1% (VaR reaches EUR 40 M + baseline EL)", "var_eur", 1, threshold),
    )
    rows = []
    for label, col, j, level in cases:
        k_star = s7.crossing(kk, table[col].to_numpy(), level)
        boot = np.array([s7.crossing(kk, draws[b, :len(kk), j], level) for b in range(draws.shape[0])])
        finite = boot[np.isfinite(boot)]
        lo, hi = (np.percentile(finite, [2.5, 97.5]) if finite.size else (np.nan, np.nan))
        rows.append({"target": label, "level_eur": level, "pd_multiplier_x": k_star,
                     "pd_multiplier_ci95_low_x": lo, "pd_multiplier_ci95_high_x": hi,
                     "resamples_with_crossing_pct": 100.0 * finite.size / boot.size,
                     "pd_increase_pct": 100.0 * (k_star - 1.0),
                     "pd_ead_weighted_pct": 100.0 * float(runs.book.ead @ stressed_pd(runs.book.pd, k_star))
                     / float(runs.book.ead.sum()) if np.isfinite(k_star) else np.nan})
    prob = table["prob_loss_above_budget_plus_baseline_el_pct"].to_numpy() / 100.0
    rows[1]["check_interpolating_probability_x"] = s7.crossing(kk, prob, TARGET_PROBABILITY)
    rows[0]["check_interpolating_probability_x"] = np.nan
    return pd.DataFrame(rows)


def rho_sensitivity(runs: StressRuns) -> pd.DataFrame:
    """EC with baseline rho (our choice) against rho recomputed from the stressed PD."""
    book = runs.book
    w = book.ead / book.ead.sum()
    el_base = baseline_el(runs)
    rows = []
    for k in runs.rho_multipliers:
        a, b = runs.main(k), runs.rho_stressed(k)
        ec_a, ec_b = rm.tail_statistics(a, ALPHA)[3], rm.tail_statistics(b, ALPHA)[3]
        rows.append({"pd_multiplier_x": k,
                     "rho_baseline_ead_weighted_pct": 100.0 * float(w @ book.rho),
                     "rho_from_stressed_pd_ead_weighted_pct": 100.0 * float(w @ bs.asset_correlation(stressed_pd(book.pd, k))),
                     "ec_baseline_rho_eur": ec_a, "ec_rho_from_stressed_pd_eur": ec_b,
                     "ec_difference_eur": ec_b - ec_a, "ec_difference_pct": 100.0 * (ec_b / ec_a - 1.0),
                     "prob_baseline_rho_pct": 100.0 * rm.exceedance_probability(a, BUDGET + el_base)[0],
                     "prob_rho_from_stressed_pd_pct": 100.0 * rm.exceedance_probability(b, BUDGET + el_base)[0]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# (b) Real-world check: Santander
# ---------------------------------------------------------------------------


def load_santander(path=SANTANDER_CSV) -> pd.DataFrame:
    """The transcribed CR6 rows, checked for internal consistency (fails loudly)."""
    if not path.is_file():
        raise FileNotFoundError(f"Santander CR6 extract not found at {path}")
    t = pd.read_csv(path)
    expected = {"band": 7, "sub_band": 9, "default": 1, "subtotal": 1, "total_firb": 1}
    counts = t["row_type"].value_counts().to_dict()
    if counts != expected:
        raise ValueError(f"unexpected rows in the Santander extract: {counts}")
    sub = t.loc[t["row_type"] == "subtotal"].iloc[0]
    main = t[t["row_type"].isin(["band", "default"])]
    for col in ("ead_eur_m", "rwa_eur_m", "original_on_balance_eur_m"):
        if abs(main[col].sum() - sub[col]) > SANTANDER_SUM_TOLERANCE_EUR_M:
            raise ValueError(f"Santander bands do not add up to the subtotal in {col}")
    # sub-bands add up to the band they split (they follow it in the table)
    band = None
    parts: dict[int, list[int]] = {}
    for i, rt in enumerate(t["row_type"]):
        if rt == "band":
            band = i
        elif rt == "sub_band":
            parts.setdefault(band, []).append(i)
    for b, idx in parts.items():
        if abs(t.loc[idx, "ead_eur_m"].sum() - t.loc[b, "ead_eur_m"]) > SANTANDER_SUM_TOLERANCE_EUR_M:
            raise ValueError(f"sub-bands of {t.loc[b, 'pd_range']} do not add up")
    ok = t["rw_pct"].notna()
    rw = 100.0 * t.loc[ok, "rwa_eur_m"] / t.loc[ok, "ead_eur_m"]
    if (rw - t.loc[ok, "rw_pct"]).abs().max() > SANTANDER_RW_TOLERANCE_PP:
        raise ValueError("Santander RW column is inconsistent with RWA / EAD")
    for col in ("pd_pct", "lgd_pct"):
        avg = float(main["ead_eur_m"] @ main[col]) / main["ead_eur_m"].sum()
        if abs(avg - sub[col]) > 0.02:
            raise ValueError(f"Santander subtotal {col} differs from the EAD-weighted bands")
    return t


def _summary_row(label: str, g: pd.DataFrame) -> dict[str, object]:
    ead = g["ead_eur_m"].sum()
    return {"population": label, "ead_eur": ead * _M, "n_obligors": int(g["n_obligors"].sum()),
            "pd_pct": float(g["ead_eur_m"] @ g["pd_pct"]) / ead, "lgd_pct": float(g["ead_eur_m"] @ g["lgd_pct"]) / ead,
            "maturity_years": float(g["ead_eur_m"] @ g["maturity_years"]) / ead, "rwa_eur": g["rwa_eur_m"].sum() * _M,
            "rwa_density_pct": 100.0 * g["rwa_eur_m"].sum() / ead}


def santander_summary(t: pd.DataFrame) -> pd.DataFrame:
    """Santander's corporate figures: as reported, and for non-defaulted exposures (our book has no defaults)."""
    sub = t.loc[t["row_type"] == "subtotal"].iloc[0]
    reported = {"population": "As reported (subtotal, includes defaulted)", "ead_eur": sub["ead_eur_m"] * _M,
                "n_obligors": int(sub["n_obligors"]), "pd_pct": sub["pd_pct"], "lgd_pct": sub["lgd_pct"],
                "maturity_years": float(sub["maturity_years"]), "rwa_eur": sub["rwa_eur_m"] * _M,
                "rwa_density_pct": sub["rw_pct"]}
    rows = [reported,
            _summary_row("Recomputed from the PD bands, including defaulted", t[t["row_type"].isin(["band", "default"])]),
            _summary_row("Non-defaulted (the seven PD bands below 100%)", t[t["row_type"] == "band"])]
    return pd.DataFrame(rows)


def meridian_regulatory(loans: pd.DataFrame, assumptions: bs.IRBAssumptions = bs.HEADLINE) -> dict[str, float]:
    """EAD-weighted regulatory PD, LGD, maturity and the RWA density of a loan book (Step 3 functions)."""
    irb = bs.irb_capital(loans, assumptions)
    ead = loans["ead"].to_numpy(float)
    w = ead / ead.sum()
    return {"ead_eur": float(ead.sum()), "n_obligors": int(len(loans)), "pd_pct": 100.0 * float(w @ irb["pd_reg"]),
            "lgd_pct": 100.0 * float(w @ loans["lgd"]), "maturity_years": float(w @ irb["maturity_reg"]),
            "rwa_eur": float(irb["rwa_eur"].sum()), "rwa_density_pct": 100.0 * float(irb["rwa_eur"].sum()) / ead.sum()}


def benchmark_table(data: PortfolioData, santander: pd.DataFrame) -> pd.DataFrame:
    """Meridian (Step 3 regulatory basis, and its raw inputs) against Santander's corporate F-IRB book."""
    loans = data.loans
    reg = meridian_regulatory(loans)
    w = loans["ead"] / loans["ead"].sum()
    raw = {"pd_pct": 100.0 * float(w @ loans["pd"]), "lgd_pct": reg["lgd_pct"], "maturity_years": float(w @ loans["maturity"])}
    s = santander_summary(santander).set_index("population")
    nd, rep = s.iloc[2], s.iloc[0]
    metrics = (("EAD", "ead_eur", "EUR"), ("Number of obligors", "n_obligors", "count"),
               ("Average EAD per obligor", None, "EUR"), ("Average PD (EAD-weighted)", "pd_pct", "%"),
               ("Average LGD (EAD-weighted)", "lgd_pct", "%"), ("Average maturity (EAD-weighted)", "maturity_years", "years"),
               ("RWA", "rwa_eur", "EUR"), ("RWA density (RWA / EAD)", "rwa_density_pct", "%"))
    rows = []
    for name, key, unit in metrics:
        if key is None:
            vals = (reg["ead_eur"] / reg["n_obligors"], np.nan, nd["ead_eur"] / nd["n_obligors"], rep["ead_eur"] / rep["n_obligors"])
        else:
            vals = (reg[key], raw.get(key, np.nan) if key in raw else np.nan, nd[key], rep[key])
        rows.append({"metric": name, "unit": unit, "meridian_regulatory": vals[0], "meridian_own_inputs": vals[1],
                     "santander_non_defaulted": vals[2], "santander_as_reported": vals[3]})
    out = pd.DataFrame(rows)
    money = out["unit"] == "EUR"  # mixed-unit columns: show amounts in EUR M
    value_cols = ["meridian_regulatory", "meridian_own_inputs", "santander_non_defaulted", "santander_as_reported"]
    out.loc[money, value_cols] = out.loc[money, value_cols] / _M
    out.loc[money, "unit"] = "EUR M"
    out["meridian_regulatory_minus_santander_non_defaulted"] = out["meridian_regulatory"] - out["santander_non_defaulted"]
    return out


def density_bridge(data: PortfolioData, santander: pd.DataFrame) -> pd.DataFrame:
    """Meridian's RWA density recomputed with Santander's average LGD and/or maturity (Step 3 formula)."""
    loans = data.loans
    nd = santander_summary(santander).iloc[2]
    lgd_s, m_s = float(nd["lgd_pct"]) / 100.0, float(nd["maturity_years"])
    cases = [
        ("Meridian, Step 3 (own LGD and maturity)", loans, "main"),
        ("(i) with Santander's average LGD", loans.assign(lgd=lgd_s), "main"),
        ("(ii) with Santander's average maturity", loans.assign(maturity=m_s), "main"),
        ("(iii) with both", loans.assign(lgd=lgd_s, maturity=m_s), "main"),
    ] + [(f"(iii) with both, maturity {m:g} years", loans.assign(lgd=lgd_s, maturity=m), "maturity sensitivity")
         for m in MATURITY_SENSITIVITY_YEARS]
    base = meridian_regulatory(loans)["rwa_density_pct"]
    rows = []
    for label, book, kind in cases:
        r = meridian_regulatory(book)
        rows.append({"case": label, "kind": kind, "lgd_pct": r["lgd_pct"], "maturity_years": r["maturity_years"],
                     "pd_pct": r["pd_pct"], "rwa_density_pct": r["rwa_density_pct"],
                     "change_from_meridian_pp": r["rwa_density_pct"] - base,
                     "gap_to_santander_pp": r["rwa_density_pct"] - float(nd["rwa_density_pct"])})
    rows.append({"case": "Santander, non-defaulted (reported RWA)", "kind": "main", "lgd_pct": nd["lgd_pct"],
                 "maturity_years": nd["maturity_years"], "pd_pct": nd["pd_pct"], "rwa_density_pct": nd["rwa_density_pct"],
                 "change_from_meridian_pp": float(nd["rwa_density_pct"]) - base, "gap_to_santander_pp": 0.0})
    out = pd.DataFrame(rows)
    gap = base - float(nd["rwa_density_pct"])
    out["share_of_gap_explained_pct"] = -100.0 * out["change_from_meridian_pp"] / gap
    return out


def band_formula_check(santander: pd.DataFrame) -> pd.DataFrame:
    """Our IRB formula applied to each Santander PD band's averages, against the RW Santander reports."""
    b = santander[santander["row_type"] == "band"].copy()
    m = bs.bounded_maturity(b["maturity_years"].to_numpy(float), config.MATURITY_FLOOR_YEARS, config.MATURITY_CAP_YEARS)
    pd_reg = bs.floored_pd(b["pd_pct"].to_numpy(float) / 100.0)
    k = bs.capital_k(pd_reg, b["lgd_pct"].to_numpy(float) / 100.0, m)
    b["rw_formula_on_band_averages_pct"] = 100.0 * config.RWA_MULTIPLIER * k
    b["rw_reported_minus_formula_pp"] = b["rw_pct"] - b["rw_formula_on_band_averages_pct"]
    out = b[["pd_range", "ead_eur_m", "pd_pct", "lgd_pct", "maturity_years", "rw_pct", "rw_formula_on_band_averages_pct",
             "rw_reported_minus_formula_pp"]].rename(columns={"ead_eur_m": "ead_eur", "rw_pct": "rw_reported_pct"})
    out["ead_eur"] = out["ead_eur"] * _M
    w = out["ead_eur"] / out["ead_eur"].sum()
    total = {"pd_range": "Non-defaulted total", "ead_eur": out["ead_eur"].sum(), "pd_pct": float(w @ out["pd_pct"]),
             "lgd_pct": float(w @ out["lgd_pct"]), "maturity_years": float(w @ out["maturity_years"]),
             "rw_reported_pct": float(w @ out["rw_reported_pct"]),
             "rw_formula_on_band_averages_pct": float(w @ out["rw_formula_on_band_averages_pct"])}
    total["rw_reported_minus_formula_pp"] = total["rw_reported_pct"] - total["rw_formula_on_band_averages_pct"]
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


def source_table() -> pd.DataFrame:
    """The citation of the Santander figures."""
    return metric_table([(k.replace("_", " ").capitalize(), v, "-") for k, v in SANTANDER_SOURCE.items()])


def settings_table(runs: StressRuns, n_resamples: int) -> pd.DataFrame:
    """Settings of the stress test."""
    return metric_table([
        ("Model", "Step 6: six correlated sector factors, Gaussian copula", "-"),
        ("Scenarios (simulated years)", runs.losses.n_scenarios, "count"),
        ("Random numbers", f"Step 6's stream {SIM_KEY}: the same economies and idiosyncratic draws for every k", "-"),
        ("Stressed PD", f"min(k x PD, {100 * PD_CAP:.1f}%)", "-"),
        ("Asset correlation", "each loan keeps its baseline Basel rho (from the unstressed PD)", "-"),
        ("Grid of k", ", ".join(f"{k:g}" for k in runs.grid), "-"),
        ("Exceedance threshold", "EUR 40 M budget + baseline simulated EL", "-"),
        ("Exceedance threshold", (BUDGET + baseline_el(runs)) / _M, "EUR M"),
        ("Target probability", 100.0 * TARGET_PROBABILITY, "%"),
        ("Exceedance interval", "exact binomial (Clopper-Pearson), 95%", "-"),
        ("EL interval", "mean +/- 1.96 standard errors", "-"),
        ("VaR interval", "order statistics", "-"),
        ("ES, EC and reverse-stress intervals", f"paired bootstrap over all variants, {n_resamples:,} resamples", "-"),
        ("Regulatory capital", bs.HEADLINE.label + " (Step 3), with stressed PDs", "-"),
    ])


def compute_tables(data: PortfolioData, runs: StressRuns, draws: np.ndarray) -> dict[str, pd.DataFrame]:
    """Compute every Step 10 table (analysis units)."""
    stress = stress_table(data, runs, draws)
    santander = load_santander()
    return {
        "stress_grid": stress,
        "stress_reported": stress[stress["reported"]].drop(columns="reported").reset_index(drop=True),
        "reverse_stress": reverse_stress(runs, draws, stress),
        "rho_sensitivity": rho_sensitivity(runs),
        "santander_cr6_corporates_other": santander,
        "santander_summary": santander_summary(santander),
        "benchmark": benchmark_table(data, santander),
        "density_bridge": density_bridge(data, santander),
        "band_formula_check": band_formula_check(santander),
        "source": source_table(),
        "settings": settings_table(runs, draws.shape[0]),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_stress_curve(stress: pd.DataFrame, reverse: pd.DataFrame) -> Figure:
    """EC (left) and P(L > budget + baseline EL) (right) against the PD multiplier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    k = stress["pd_multiplier_x"]
    color = plotting.NEUTRAL
    ax1.fill_between(k, stress["ec_ci95_low_eur"] / _M, stress["ec_ci95_high_eur"] / _M, color=color, alpha=0.18, linewidth=0)
    ax1.plot(k, stress["ec_eur"] / _M, color=color, marker="o", markersize=4)
    ax1.axhline(BUDGET / _M, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax1.annotate("Board budget EUR 40 M", xy=(k.iloc[-1], BUDGET / _M), xytext=(0, -12), textcoords="offset points",
                 ha="right", fontsize=9, color=plotting.TEXT_PRIMARY)
    k1 = reverse.iloc[0]["pd_multiplier_x"]
    if np.isfinite(k1):
        ax1.plot([k1], [BUDGET / _M], marker="v", color=plotting.TEXT_PRIMARY, markersize=9, zorder=5)
        ax1.annotate(f"k* = {k1:.2f}", xy=(k1, BUDGET / _M), xytext=(-6, 10), textcoords="offset points", ha="right",
                     fontsize=9, color=plotting.TEXT_PRIMARY, fontweight="bold")
    for _, r in stress[stress["reported"]].iterrows():
        ax1.annotate(f"{r['ec_eur'] / _M:.1f}", xy=(r["pd_multiplier_x"], r["ec_eur"] / _M), xytext=(4, -12),
                     textcoords="offset points", fontsize=8.5, color=plotting.TEXT_PRIMARY)
    ax1.set_xlabel("PD multiplier k")
    ax1.set_ylabel("Economic capital, EUR M (VaR 99.9% - EL)")
    ax1.set_title("Economic capital", loc="left", fontsize=11)

    p = stress["prob_loss_above_budget_plus_baseline_el_pct"]
    ax2.fill_between(k, stress["prob_loss_above_budget_plus_baseline_el_ci95_low_pct"].clip(lower=1e-4),
                     stress["prob_loss_above_budget_plus_baseline_el_ci95_high_pct"], color=color, alpha=0.18, linewidth=0)
    ax2.plot(k, p, color=color, marker="o", markersize=4)
    ax2.set_yscale("log")
    ax2.axhline(100.0 * TARGET_PROBABILITY, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax2.annotate("Target 0.1% (1 year in 1,000)", xy=(k.iloc[-1], 100.0 * TARGET_PROBABILITY), xytext=(0, -12),
                 textcoords="offset points", ha="right", fontsize=9, color=plotting.TEXT_PRIMARY)
    k2 = reverse.iloc[1]["pd_multiplier_x"]
    if np.isfinite(k2):
        ax2.plot([k2], [100.0 * TARGET_PROBABILITY], marker="v", color=plotting.TEXT_PRIMARY, markersize=9, zorder=5)
        ax2.annotate(f"k* = {k2:.2f}", xy=(k2, 100.0 * TARGET_PROBABILITY), xytext=(-6, 10), textcoords="offset points",
                     ha="right", fontsize=9, color=plotting.TEXT_PRIMARY, fontweight="bold")
    for _, r in stress[stress["reported"]].iterrows():
        v = r["prob_loss_above_budget_plus_baseline_el_pct"]
        ax2.annotate(f"{v:.2f}%", xy=(r["pd_multiplier_x"], v), xytext=(4, -12), textcoords="offset points",
                     fontsize=8.5, color=plotting.TEXT_PRIMARY)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax2.set_xlabel("PD multiplier k")
    ax2.set_ylabel("P(loss > EUR 40 M + baseline EL), log scale")
    ax2.set_title("Probability that the cushion is not enough", loc="left", fontsize=11)
    ks = sorted(v for v in (k1, k2) if np.isfinite(v))
    title = (f"A {100 * (ks[0] - 1):.0f}-{100 * (ks[-1] - 1):.0f}% rise in default rates uses up the EUR 40 M cushion"
             if ks else "Stress test: the EUR 40 M cushion holds over the whole grid")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plotting.add_source_note(fig, "Six-sector simulation (Step 6), 1,000,000 years, the same random numbers for every k; "
                                  "each loan keeps its baseline rho. Bands: 95% intervals.")
    return fig


def fig_loss_exceedance(runs: StressRuns) -> Figure:
    """Probability that the annual loss exceeds x, for each statement multiplier."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    colors = plotting.SEQUENTIAL_CMAP(np.linspace(0.35, 1.0, len(REPORTED_MULTIPLIERS)))
    s = runs.losses.n_scenarios
    surv = np.arange(s, 0, -1) / s  # P(L >= x_(i)) at the sorted losses
    for k, c in zip(REPORTED_MULTIPLIERS, colors, strict=True):
        x = np.sort(runs.main(k)) / _M
        keep = surv <= 0.2
        ax.plot(x[keep], 100.0 * surv[keep], color=c, linewidth=2, label=f"PD x {k:g}")
    threshold = (BUDGET + baseline_el(runs)) / _M
    ax.axvline(threshold, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax.annotate(f"EUR 40 M budget + baseline EL\n= EUR {threshold:.1f} M", xy=(threshold, 1.0), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", va="top", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.axhline(100.0 * TARGET_PROBABILITY, color=plotting.NEUTRAL_LIGHT, linestyle="--", linewidth=1.2)
    ax.annotate("0.1%", xy=(0.0, 100.0 * TARGET_PROBABILITY), xycoords=("axes fraction", "data"), xytext=(4, 3),
                textcoords="offset points", fontsize=9, color=plotting.TEXT_SECONDARY)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax.set_xlabel("Annual loss x, EUR M")
    ax.set_ylabel("Probability the loss exceeds x (log scale)")
    ax.legend(loc="upper right", fontsize=9)
    p2 = rm.exceedance_probability(runs.main(2.0), threshold * _M)[0] if 2.0 in runs.grid else np.nan
    ax.set_title(f"When defaults double, the cushion is beaten about one year in {round(1 / p2, -1):,.0f}" if p2 > 0
                 else "Loss exceedance under PD stress", loc="left")
    plotting.add_source_note(fig, "Six-sector simulation (Step 6), 1,000,000 years per curve, common random numbers.")
    return fig


def fig_density_bridge(bridge: pd.DataFrame) -> Figure:
    """Meridian's RWA density with Santander's LGD and maturity, against Santander's."""
    d = bridge[bridge["kind"] == "main"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = [REGULATORY_COLOR if c.startswith("Santander") else
              (plotting.NEUTRAL if c.startswith("Meridian") else plotting.NEUTRAL_LIGHT) for c in d["case"]]
    bars = ax.barh(np.arange(len(d)), d["rwa_density_pct"], color=colors, height=0.6)
    for rect, v, ch in zip(bars, d["rwa_density_pct"], d["change_from_meridian_pp"], strict=True):
        txt = f"{v:.1f}%" + (f"  ({ch:+.1f} pp)" if abs(ch) > 1e-9 else "")
        ax.annotate(txt, xy=(rect.get_width(), rect.get_y() + rect.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.set_yticks(np.arange(len(d)), d["case"])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plotting.percent_formatter(0))
    ax.margins(x=0.2)
    ax.set_xlabel("RWA density = RWA / EAD")
    ax.set_title("Shorter maturities and lower LGDs explain most of Santander's lower density", loc="left")
    plotting.add_source_note(fig, "Meridian: Step 3 IRB (PD floor 0.05%, maturity in [1, 5] years). Santander: Q2 2026 Pillar 3, "
                                  "p. 53, CR6 F-IRB 'Corporates - Other', non-defaulted bands.")
    return fig


def make_figures(tables: dict[str, pd.DataFrame], runs: StressRuns) -> dict[str, Figure]:
    """Build every Step 10 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "stress_curve": fig_stress_curve(tables["stress_grid"], tables["reverse_stress"]),
            "loss_exceedance": fig_loss_exceedance(runs),
            "density_bridge": fig_density_bridge(tables["density_bridge"]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@dataclass
class Step10Results:
    """All Step 10 outputs."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    runs: StressRuns | None = None


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False,
        force_simulation: bool = False) -> Step10Results:
    """Run Step 10 end to end (arguments as in :func:`bc4.steps.step05_monte_carlo.run`)."""
    data = data if data is not None else load_data()
    runs = run_simulations(data, force=force_simulation, write_cache=save)
    draws = bootstrap(runs)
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
    return Step10Results(data=data, tables=tables, figures=figures, runs=runs)

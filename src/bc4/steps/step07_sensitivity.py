"""Step 7 - How sensitive is the answer to correlation?

Re-runs Step 5's simulation with the *same* asset correlation ``rho`` for every
loan, on a grid from 0% to 30% in steps of 2%. The grid contains the
statement's 8%, 12%, 18% and 24%, plus 16% for the "rho doubles" ratios. As an
extension, the same grid is also run in Step 6's six-sector model, with the
common ``rho`` as each loan's loading on its sector factor.

Every run uses the same random numbers as Steps 5 and 6 (spawn key
:data:`SIM_KEY`): the same economies ``Y`` and the same idiosyncratic draws.
The curves therefore differ only because ``rho`` differs. Called by
``pipeline.py`` and ``notebooks/07_sensitivity.ipynb``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from bc4 import basel as bs
from bc4 import config, plotting
from bc4 import risk_measures as rm
from bc4 import vasicek as vs
from bc4.data import PortfolioData, load_data
from bc4.reporting import metric_table, save_table
from bc4.simulation import FactorModel, GaussianCopula, MultiModelLosses, SimulationPortfolio, simulate_many_cached
from bc4.steps import step05_monte_carlo as s5
from bc4.steps import step06_sectors as s6
from bc4.utils import rng_stream

LOG = logging.getLogger(__name__)

STEP: str = "step07"
EUR_PRECISION_TABLES: frozenset[str] = frozenset()

#: Common-rho grid: 0%, 2%, ..., 30%.
RHO_GRID: tuple[float, ...] = tuple(round(0.02 * i, 2) for i in range(16))
#: The statement's grid, plus 16% so that "rho doubles" can be read off directly (8% -> 16%).
STATEMENT_RHOS: tuple[float, ...] = (0.08, 0.12, 0.18, 0.24)
REPORTED_RHOS: tuple[float, ...] = (0.08, 0.12, 0.16, 0.18, 0.24)
DOUBLING_PAIRS: tuple[tuple[float, float], ...] = ((0.08, 0.16), (0.12, 0.24))

MODELS: tuple[str, ...] = ("one_factor", "six_sectors")
MODEL_LABELS: dict[str, str] = {
    "one_factor": "One factor (Step 5 setting)",
    "six_sectors": "Six sectors (Step 6 model; our extension)",
}

ALPHA: float = s5.ALPHA
N_SCENARIOS: int = s5.N_SCENARIOS
BLOCK_SIZE: int = s5.BLOCK_SIZE
#: Same random numbers as Steps 5 and 6 (common random numbers).
SIM_KEY: tuple[int, ...] = s5.SIM_KEY
BOOTSTRAP_KEY: tuple[int, ...] = (7, 1)
N_BOOTSTRAP: int = s5.N_BOOTSTRAP
CACHE_FILE: str = "step07_common_rho.npz"

_M = config.EUR_PER_MILLION
_BUDGET = config.POLICY.capital_budget_eur


@dataclass
class CommonRhoRuns:
    """Simulated total losses: the common-rho grid in both models, and the Basel-rho runs of Steps 5 and 6."""

    grid: MultiModelLosses
    rhos: tuple[float, ...]
    basel: dict[str, np.ndarray]
    basel_rho: np.ndarray
    ead: np.ndarray

    def row(self, model: str, rho: float) -> int:
        """Row of ``grid.total_loss`` holding ``(model, rho)``."""
        return MODELS.index(model) * len(self.rhos) + self.rhos.index(rho)

    def losses(self, model: str, rho: float) -> np.ndarray:
        """Total loss per scenario of ``model`` with common ``rho``."""
        return self.grid.total_loss[self.row(model, rho)]


@dataclass
class Step07Results:
    """All Step 7 outputs."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    runs: CommonRhoRuns | None = None
    from_cache: dict[str, bool] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Models and simulations
# ---------------------------------------------------------------------------


def common_rho_model(model: str, rho: float, book: SimulationPortfolio, correlations: np.ndarray) -> FactorModel:
    """Factor model with the same ``rho`` for every loan: one factor, or six sector factors with correlation ``C``."""
    r = np.full(book.n_loans, rho)
    if model == "one_factor":
        return FactorModel.single_factor(r)
    if model == "six_sectors":
        return FactorModel.sector_factors(r, book.sector, correlations, book.sector_names)
    raise ValueError(f"unknown model {model!r}")


def run_simulations(data: PortfolioData, force: bool = False, write_cache: bool = True,
                    n_scenarios: int = N_SCENARIOS, rhos: tuple[float, ...] = RHO_GRID) -> tuple[CommonRhoRuns, dict[str, bool]]:
    """Simulate the common-rho grid (cached) and load the Basel-rho runs of Steps 5 and 6.

    ``force`` re-simulates the grid only; the Basel-rho runs are read from the
    Step 5 and Step 6 caches whenever their keys match (they are keyed, so a
    stale file is never used).
    """
    book = s5.actual_portfolio(data.loans)
    c = data.correlations.loc[list(book.sector_names), list(book.sector_names)].to_numpy(float)
    models = [common_rho_model(m, r, book, c) for m in MODELS for r in rhos]
    names = [f"{m} rho={r:.2f}" for m in MODELS for r in rhos]
    grid, hit = simulate_many_cached(config.CACHE_DIR / CACHE_FILE, book, models, GaussianCopula(), n_scenarios,
                                     SIM_KEY, BLOCK_SIZE, model_names=names, force=force, write=write_cache)
    LOG.info("Step 7 common-rho grid (%d runs): %s (%s s of simulation)", len(models),
             "reused cache" if hit else "simulated", grid.meta["runtime_seconds"])
    sims, cached = s6.run_simulations(data, force=False, write_cache=write_cache, n_scenarios=n_scenarios)
    runs = CommonRhoRuns(grid=grid, rhos=tuple(rhos), basel={k: v.total_loss for k, v in sims.items()},
                         basel_rho=book.rho, ead=book.ead)
    return runs, {"common_rho_grid": hit, **{f"basel_{k}": v for k, v in cached.items()}}


def bootstrap_all(runs: CommonRhoRuns, n_resamples: int = N_BOOTSTRAP) -> np.ndarray:
    """Paired bootstrap over every grid run and the two Basel runs: shape ``(B, n_grid + 2, 4)``.

    Order of the series: the grid rows, then Basel one factor, then Basel six sectors.
    """
    series = [*runs.grid.total_loss, runs.basel["one_factor"], runs.basel["six_sectors"]]
    return rm.bootstrap_tail_statistics_paired(series, ALPHA, n_resamples, rng_stream(*BOOTSTRAP_KEY))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """First ``x`` at which the piecewise-linear curve ``y(x)`` reaches ``level`` from below (NaN if never).

    Returns NaN as well if the curve already starts at or above ``level``,
    because then the crossing lies below the grid.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    above = np.flatnonzero(y >= level)
    if above.size == 0 or above[0] == 0:
        return float("nan")
    i = above[0]
    return float(x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))


def independent_loss_variance(ead: np.ndarray, lgd: np.ndarray, pd_: np.ndarray) -> float:
    """Variance of the portfolio loss when defaults are independent (rho = 0): sum (EAD LGD)^2 PD (1 - PD)."""
    w = np.asarray(ead, dtype=float) * np.asarray(lgd, dtype=float)
    p = np.asarray(pd_, dtype=float)
    return float(np.sum(w**2 * p * (1.0 - p)))


def _nan_percentile(x: np.ndarray, q: float) -> float:
    """Percentile of the finite values (NaN if there are none)."""
    finite = x[np.isfinite(x)]
    return float(np.percentile(finite, q)) if finite.size else float("nan")


def _el_ci(x: np.ndarray) -> tuple[float, float, float]:
    el, se = rm.weighted_mean(x), rm.mean_standard_error(x)
    return el, el - rm.Z95 * se, el + rm.Z95 * se


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def results_by_rho(runs: CommonRhoRuns, paired: np.ndarray, total_ead: float) -> pd.DataFrame:
    """EL, VaR 99.9%, ES 99.9% and EC with 95% intervals for every (model, rho)."""
    lo, hi = rm.percentile_interval(paired)  # (n_series, 4)
    rows = []
    for m in MODELS:
        for r in runs.rhos:
            j = runs.row(m, r)
            x = runs.grid.total_loss[j]
            el, el_lo, el_hi = _el_ci(x)
            _, var, es, ec = rm.tail_statistics(x, ALPHA)
            var_lo, var_hi = rm.quantile_ci(x, ALPHA)
            rows.append({
                "model": m, "rho_pct": 100.0 * r, "statement_grid": r in STATEMENT_RHOS,
                "el_eur": el, "el_ci95_low_eur": el_lo, "el_ci95_high_eur": el_hi,
                "var999_eur": var, "var999_ci95_low_eur": var_lo, "var999_ci95_high_eur": var_hi,
                "es999_eur": es, "es999_ci95_low_eur": lo[j, 2], "es999_ci95_high_eur": hi[j, 2],
                "ec_eur": ec, "ec_ci95_low_eur": lo[j, 3], "ec_ci95_high_eur": hi[j, 3],
                "ec_of_ead_pct": 100.0 * ec / total_ead, "ec_of_budget_pct": 100.0 * ec / _BUDGET,
            })
    return pd.DataFrame(rows)


def reported_grid(results: pd.DataFrame) -> pd.DataFrame:
    """The statement's rho values plus 16%: the main results table."""
    keep = results["rho_pct"].round(6).isin([round(100 * r, 6) for r in REPORTED_RHOS])
    return results.loc[keep].reset_index(drop=True)


def basel_reference(runs: CommonRhoRuns, paired: np.ndarray, results: pd.DataFrame, total_ead: float) -> pd.DataFrame:
    """The Basel-rho runs of Steps 5 and 6, and the common rho that gives the same EC."""
    n_grid = runs.grid.total_loss.shape[0]
    lo, hi = rm.percentile_interval(paired)
    x = np.array(runs.rhos) * 100.0
    w = runs.ead / runs.ead.sum()
    rows = []
    for k, m in enumerate(MODELS):
        j = n_grid + k
        ec = rm.tail_statistics(runs.basel[m], ALPHA)[3]
        curve = results.loc[results["model"] == m, "ec_eur"].to_numpy()
        rows_m = [runs.row(m, r) for r in runs.rhos]
        boot = np.array([crossing(x, paired[b, rows_m, 3], paired[b, j, 3]) for b in range(paired.shape[0])])
        rows.append({
            "model": m, "run": "Step 5 (one factor, Basel rho)" if m == "one_factor" else "Step 6 (six sectors, Basel rho)",
            "ead_weighted_mean_basel_rho_pct": 100.0 * float(w @ runs.basel_rho),
            "simple_mean_basel_rho_pct": 100.0 * float(runs.basel_rho.mean()),
            "ec_eur": ec, "ec_ci95_low_eur": lo[j, 3], "ec_ci95_high_eur": hi[j, 3],
            "ec_of_ead_pct": 100.0 * ec / total_ead,
            "equivalent_common_rho_pct": crossing(x, curve, ec),
            "equivalent_common_rho_ci95_low_pct": _nan_percentile(boot, 2.5),
            "equivalent_common_rho_ci95_high_pct": _nan_percentile(boot, 97.5),
        })
    return pd.DataFrame(rows)


def analytic_curve(book: SimulationPortfolio, rhos: tuple[float, ...]) -> pd.DataFrame:
    """ASRF (one factor, infinitely many small loans) VaR and EC for each common rho."""
    el = book.expected_loss
    rows = []
    for r in rhos:
        # rho = 0: no systematic risk, the conditional PD is the PD itself and the ASRF VaR equals EL
        var = el if r == 0 else vs.asrf_var(book.ead, book.lgd, book.pd, np.full(book.n_loans, r), ALPHA)
        rows.append({"rho_pct": 100.0 * r, "analytic_var999_eur": var, "analytic_ec_eur": var - el})
    return pd.DataFrame(rows)


def doubling_table(runs: CommonRhoRuns, paired: np.ndarray, results: pd.DataFrame, analytic: pd.DataFrame) -> pd.DataFrame:
    """EC(2 rho) / EC(rho) for every rho whose double is on the grid, with paired 95% intervals."""
    out = []
    an = analytic.set_index(analytic["rho_pct"].round(6))["analytic_ec_eur"]
    for m in MODELS:
        res = results[results["model"] == m].set_index(results.loc[results["model"] == m, "rho_pct"].round(6))
        for r in runs.rhos:
            r2 = round(2 * r, 2)
            if r == 0 or r2 not in runs.rhos:
                continue
            j1, j2 = runs.row(m, r), runs.row(m, r2)
            ratio_boot = paired[:, j2, 3] / paired[:, j1, 3]
            ec1, ec2 = res.loc[round(100 * r, 6), "ec_eur"], res.loc[round(100 * r2, 6), "ec_eur"]
            var1, var2 = res.loc[round(100 * r, 6), "var999_eur"], res.loc[round(100 * r2, 6), "var999_eur"]
            out.append({
                "model": m, "rho_from_pct": 100 * r, "rho_to_pct": 100 * r2, "highlighted": (r, r2) in DOUBLING_PAIRS,
                "ec_from_eur": ec1, "ec_to_eur": ec2, "ec_ratio_x": ec2 / ec1,
                "ec_ratio_ci95_low_x": float(np.percentile(ratio_boot, 2.5)),
                "ec_ratio_ci95_high_x": float(np.percentile(ratio_boot, 97.5)),
                "var999_ratio_x": var2 / var1,
                "analytic_ec_ratio_x": (an[round(100 * r2, 6)] / an[round(100 * r, 6)]) if m == "one_factor" else np.nan,
            })
    return pd.DataFrame(out)


def break_even_table(runs: CommonRhoRuns, paired: np.ndarray, results: pd.DataFrame) -> pd.DataFrame:
    """Common rho at which EC equals the Board budget, per model, with a bootstrap 95% interval."""
    x = np.array(runs.rhos) * 100.0
    rows = []
    for m in MODELS:
        curve = results.loc[results["model"] == m, "ec_eur"].to_numpy()
        rows_m = [runs.row(m, r) for r in runs.rhos]
        boot = np.array([crossing(x, paired[b, rows_m, 3], _BUDGET) for b in range(paired.shape[0])])
        be = crossing(x, curve, _BUDGET)
        i = int(np.searchsorted(x, be)) if np.isfinite(be) else -1
        rows.append({
            "model": m, "budget_eur": _BUDGET, "break_even_rho_pct": be,
            "ci95_low_pct": _nan_percentile(boot, 2.5), "ci95_high_pct": _nan_percentile(boot, 97.5),
            "resamples_without_crossing": int((~np.isfinite(boot)).sum()),
            "bracket_low_rho_pct": x[i - 1] if i > 0 else np.nan, "bracket_high_rho_pct": x[i] if i > 0 else np.nan,
            "ec_at_bracket_low_eur": curve[i - 1] if i > 0 else np.nan, "ec_at_bracket_high_eur": curve[i] if i > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def el_invariance_table(results: pd.DataFrame, analytic_el: float) -> pd.DataFrame:
    """EL of every run against the analytic EL (Step 2): correlation moves the tail, not the mean."""
    t = results[["model", "rho_pct", "el_eur", "el_ci95_low_eur", "el_ci95_high_eur"]].copy()
    se = (t["el_ci95_high_eur"] - t["el_ci95_low_eur"]) / (2 * rm.Z95)
    t["analytic_el_eur"] = analytic_el
    t["difference_eur"] = t["el_eur"] - analytic_el
    t["difference_in_standard_errors"] = t["difference_eur"] / se
    t["analytic_inside_ci95"] = (t["el_ci95_low_eur"] <= analytic_el) & (analytic_el <= t["el_ci95_high_eur"])
    return t


def input_doubling_table(book: SimulationPortfolio) -> pd.DataFrame:
    """Analytic (ASRF) EC of the actual book when one input is halved or doubled, the others unchanged.

    Basel rho is held at its base value when PD changes, so each row moves one input only.
    """
    def ec(pd_: np.ndarray, lgd: np.ndarray, rho: np.ndarray) -> float:
        return vs.asrf_var(book.ead, lgd, pd_, rho, ALPHA) - float(np.sum(book.ead * lgd * pd_))

    base = ec(book.pd, book.lgd, book.rho)
    rows = [("Base: estimated PD, LGD, Basel rho", base)]
    for f in (0.5, 2.0):
        rows += [
            (f"PD x {f:g}", ec(np.minimum(book.pd * f, 1.0), book.lgd, book.rho)),
            (f"LGD x {f:g}", ec(book.pd, np.minimum(book.lgd * f, 1.0), book.rho)),
            (f"rho x {f:g}", ec(book.pd, book.lgd, book.rho * f)),
        ]
    out = pd.DataFrame(rows, columns=["scenario", "analytic_ec_eur"])
    out["ec_ratio_to_base_x"] = out["analytic_ec_eur"] / base
    return out


def settings_table(runs: CommonRhoRuns) -> pd.DataFrame:
    """How the grid was simulated, and what the runs share."""
    meta = runs.grid.meta
    return metric_table([
        ("Scenarios (simulated years) per run", int(meta["n_scenarios"]), "count"),
        ("Block size", int(meta["block_size"]), "scenarios"),
        ("Seed and spawn key", f"SEED={meta['seed']}, key={tuple(meta['spawn_key'])} (same as Steps 5 and 6)", "-"),
        ("Common rho grid", ", ".join(f"{100 * r:g}%" for r in runs.rhos), "-"),
        ("Models", "one factor (statement); six correlated sector factors with C of Step 6 (extension)", "-"),
        ("Shared by every run (common random numbers)",
         "every idiosyncratic eps_i and the first factor normal u_1 (= Step 5's Y); u_2..u_6 shared by the six-sector runs", "-"),
        ("Runs", runs.grid.total_loss.shape[0], "count"),
        ("Simulation runtime, whole grid", float(meta["runtime_seconds"]), "seconds"),
        ("Bootstrap resamples (paired across all runs)", N_BOOTSTRAP, "count"),
        ("Break-even and equivalent rho", "linear interpolation of EC between adjacent grid points", "-"),
    ])


def compute_tables(data: PortfolioData, runs: CommonRhoRuns, paired: np.ndarray) -> dict[str, pd.DataFrame]:
    """Compute every Step 7 table (analysis units)."""
    book = s5.actual_portfolio(data.loans)
    total_ead = float(data.loans["ead"].sum())
    results = results_by_rho(runs, paired, total_ead)
    analytic = analytic_curve(book, runs.rhos)
    return {
        "results_by_rho": results,
        "results_reported_grid": reported_grid(results),
        "doubling_ratios": doubling_table(runs, paired, results, analytic),
        "break_even": break_even_table(runs, paired, results),
        "basel_reference": basel_reference(runs, paired, results, total_ead),
        "el_invariance": el_invariance_table(results, book.expected_loss),
        "analytic_curve": analytic,
        "input_doubling_analytic": input_doubling_table(book),
        "settings": settings_table(runs),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_MODEL_COLORS: dict[str, str] = {"one_factor": plotting.NEUTRAL, "six_sectors": "#7b5ea7"}


def fig_ec_vs_rho(tables: dict[str, pd.DataFrame], regulatory_eur: float) -> Figure:
    """EC against the common rho in both models, with intervals, budget, regulatory capital and Basel-rho points."""
    res, be, basel, an = tables["results_by_rho"], tables["break_even"], tables["basel_reference"], tables["analytic_curve"]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.plot(an["rho_pct"], an["analytic_ec_eur"] / _M, color=plotting.NEUTRAL_LIGHT, linestyle=":", linewidth=1.6,
            label="Analytic ASRF, one factor (infinitely many small loans)")
    for m in MODELS:
        d = res[res["model"] == m]
        c = _MODEL_COLORS[m]
        ax.fill_between(d["rho_pct"], d["ec_ci95_low_eur"] / _M, d["ec_ci95_high_eur"] / _M, color=c, alpha=0.18, linewidth=0)
        ax.plot(d["rho_pct"], d["ec_eur"] / _M, color=c, linewidth=2, label=f"Monte Carlo: {MODEL_LABELS[m]}")
        st = d[d["statement_grid"]]
        ax.plot(st["rho_pct"], st["ec_eur"] / _M, "o", color=c, markersize=6, markeredgecolor="white", zorder=4)
    ax.axhline(_BUDGET / _M, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.3)
    ax.annotate(f"Board budget EUR {_BUDGET / _M:.0f} M", xy=(0.3, _BUDGET / _M), xytext=(0, 4), textcoords="offset points",
                fontsize=8.5, color=plotting.TEXT_PRIMARY)
    ax.axhline(regulatory_eur / _M, color=plotting.TEXT_SECONDARY, linestyle="-.", linewidth=1.1)
    ax.annotate(f"Regulatory capital, Basel IRB (Step 3): EUR {regulatory_eur / _M:.1f} M", xy=(0.3, regulatory_eur / _M),
                xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=plotting.TEXT_SECONDARY)
    for _, row in be.iterrows():
        if np.isfinite(row["break_even_rho_pct"]):
            c = _MODEL_COLORS[row["model"]]
            ax.plot(row["break_even_rho_pct"], _BUDGET / _M, "v", color=c, markersize=8, zorder=5)
            ax.annotate(f"{row['break_even_rho_pct']:.1f}%", xy=(row["break_even_rho_pct"], _BUDGET / _M), xytext=(4, -15),
                        textcoords="offset points", fontsize=8.5, color=plotting.TEXT_PRIMARY, fontweight="bold")
    for _, row in basel.iterrows():
        c = _MODEL_COLORS[row["model"]]
        x, y = row["ead_weighted_mean_basel_rho_pct"], row["ec_eur"] / _M
        ax.errorbar(x, y, yerr=[[y - row["ec_ci95_low_eur"] / _M], [row["ec_ci95_high_eur"] / _M - y]], fmt="D", color=c,
                    markersize=7, markerfacecolor="white", markeredgewidth=1.8, capsize=3, zorder=5)
        off = (-8, 10) if row["model"] == "one_factor" else (8, -16)
        ax.annotate(f"{'Step 5' if row['model'] == 'one_factor' else 'Step 6'}: Basel rho\n(EAD-weighted mean {x:.1f}%)",
                    xy=(x, y), xytext=off, textcoords="offset points", ha="right" if off[0] < 0 else "left",
                    fontsize=8, color=plotting.TEXT_PRIMARY)
    ax.set_xlim(0, 30.5)
    ax.set_ylim(0, None)
    ax.set_xlabel("Common asset correlation rho for every loan (%)")
    ax.set_ylabel("Economic capital, EC = VaR 99.9% - EL (EUR M)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Economic capital more than doubles between rho = 8% and rho = 24%", loc="left")
    plotting.add_source_note(fig, "Monte Carlo, 1,000,000 years per point, common random numbers; bands = 95% bootstrap "
                                  "intervals; dots = the statement's grid; triangles = break-even rho; own calculations.")
    return fig


def fig_measures_vs_rho(results: pd.DataFrame) -> Figure:
    """EL, VaR 99.9% and ES 99.9% against rho: correlation moves the tail, not the mean."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    styles = {"es999_eur": ("ES 99.9%", "#7f7f7f", "--"), "var999_eur": ("VaR 99.9%", plotting.NEUTRAL, "-"),
              "el_eur": ("Expected loss", plotting.NEUTRAL_LIGHT, "-")}
    for ax, m in zip(axes, MODELS, strict=True):
        d = results[results["model"] == m]
        for col, (label, color, ls) in styles.items():
            ax.plot(d["rho_pct"], d[col] / _M, color=color, linestyle=ls, linewidth=2)
            ax.annotate(f"{label}\nEUR {d[col].iloc[-1] / _M:.1f} M", xy=(d["rho_pct"].iloc[-1], d[col].iloc[-1] / _M),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=plotting.TEXT_PRIMARY)
        ax.set_title(MODEL_LABELS[m], loc="left", fontsize=11)
        ax.set_xlim(0, 30)
        ax.set_xlabel("Common rho (%)")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}%"))
    axes[0].set_ylabel("EUR M")
    axes[0].set_ylim(0, None)
    fig.subplots_adjust(wspace=0.32)
    fig.suptitle("Correlation moves the tail, not the mean: EL stays at EUR 4.5 M at every rho", x=0.01, ha="left",
                 fontweight="bold")
    plotting.add_source_note(fig, "Monte Carlo, 1,000,000 years per point, common random numbers; own calculations.")
    return fig


def fig_loss_exceedance(runs: CommonRhoRuns) -> Figure:
    """Exceedance probability of the annual loss for the statement's rho values (one factor)."""
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    shades = [plotting.SEQUENTIAL_CMAP(v) for v in np.linspace(0.4, 1.0, len(STATEMENT_RHOS))]
    for r, color in zip(STATEMENT_RHOS, shades, strict=True):
        x = np.sort(runs.losses("one_factor", r)) / _M
        p = 1.0 - np.arange(1, x.size + 1) / x.size
        keep = p > 0
        var = rm.weighted_var(x, ALPHA)
        ax.plot(x[keep], p[keep], color=color, linewidth=2, label=f"rho = {100 * r:g}%: VaR 99.9% EUR {var:.1f} M")
        ax.plot(var, 1 - ALPHA, "o", color=color, markersize=6, markeredgecolor="white", zorder=4)
    ax.axhline(1 - ALPHA, color=plotting.TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.annotate("1 year in 1,000", xy=(1, 1 - ALPHA), xycoords=("axes fraction", "data"), xytext=(-4, -12),
                textcoords="offset points", ha="right", fontsize=8, color=plotting.TEXT_SECONDARY)
    ax.legend(loc="upper right", fontsize=9, title="Common rho (one factor)", title_fontsize=9)
    ax.set_yscale("log")
    ax.set_xlim(0, 150)
    ax.set_ylim(1e-6, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.set_xlabel("Annual credit loss x (EUR M)")
    ax.set_ylabel("Probability the loss exceeds x (log scale)")
    ax.set_title("Higher correlation fattens the tail: same book, same average loss", loc="left")
    plotting.add_source_note(fig, "One-factor model, common rho for every loan; Monte Carlo, 1,000,000 years each, "
                                  "common random numbers; own calculations.")
    return fig


def make_figures(runs: CommonRhoRuns, tables: dict[str, pd.DataFrame], regulatory_eur: float) -> dict[str, Figure]:
    """Build every Step 7 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "ec_vs_rho": fig_ec_vs_rho(tables, regulatory_eur),
            "measures_vs_rho": fig_measures_vs_rho(tables["results_by_rho"]),
            "loss_exceedance": fig_loss_exceedance(runs),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False,
        force_simulation: bool = False) -> Step07Results:
    """Run Step 7 end to end (arguments as in :func:`bc4.steps.step05_monte_carlo.run`)."""
    data = data if data is not None else load_data()
    runs, cached = run_simulations(data, force=force_simulation, write_cache=save)
    paired = bootstrap_all(runs)
    tables = compute_tables(data, runs, paired)
    figures = make_figures(runs, tables, bs.total_capital(data.loans, bs.HEADLINE))
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step07Results(data=data, tables=tables, figures=figures, runs=runs, from_cache=cached)

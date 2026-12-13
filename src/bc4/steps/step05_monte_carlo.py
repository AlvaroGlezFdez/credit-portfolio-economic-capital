"""Step 5 - First Monte Carlo (one economy for everybody).

Simulates one million years of the actual loan book under the Step 4(c)
assumptions (estimated PDs, Basel rho, one year, fixed LGD, one factor). It
reports EL, VaR, ES and EC with 95% intervals. It compares the result with
Step 4's analytic VaR, isolates the granularity effect by re-simulating a
book in which the six large loans are split into small pieces, and studies
the tail years and convergence. Called by ``pipeline.py`` and
``notebooks/05_monte_carlo.ipynb``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from bc4 import basel as bs
from bc4 import config, plotting
from bc4 import risk_measures as rm
from bc4 import vasicek as vs
from bc4.data import PortfolioData, load_data
from bc4.reporting import metric_table, save_table
from bc4.simulation import FactorModel, GaussianCopula, SimulationPortfolio, SimulationResult, simulate_cached
from bc4.steps import step04_vasicek
from bc4.utils import rng_stream

LOG = logging.getLogger(__name__)

STEP: str = "step05"

#: Tables saved in EUR rather than EUR M.
EUR_PRECISION_TABLES: frozenset[str] = frozenset()

#: Number of simulated years (statement minimum 200,000).
N_SCENARIOS: int = 1_000_000
BLOCK_SIZE: int = 10_000
#: Random stream of the simulations. Both books use the same key, so they share the same economies.
SIM_KEY: tuple[int, ...] = (5, 0)
BOOTSTRAP_KEY: tuple[int, ...] = (5, 1)
N_BOOTSTRAP: int = 1_000
#: Pieces each large loan is cut into for the granular book (EUR 0.20-0.38 M each).
N_PIECES: int = 100
#: Scenario counts for the convergence study (first n scenarios of the main run).
CONVERGENCE_SIZES: tuple[int, ...] = (50_000, 100_000, 200_000, 500_000, 1_000_000)

ALPHA_99: float = 0.99
ALPHA: float = config.POLICY.confidence_level  # 99.9%

CACHE_FILES: dict[str, str] = {"actual": f"{STEP}_actual_book.npz", "granular": f"{STEP}_granular_book.npz"}


@dataclass
class Step05Results:
    """All Step 5 outputs: tables (analysis units), figures and the two simulations."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    simulations: dict[str, SimulationResult] = field(default_factory=dict)
    from_cache: dict[str, bool] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Portfolios and simulations
# ---------------------------------------------------------------------------


def actual_portfolio(loans: pd.DataFrame) -> SimulationPortfolio:
    """The loan book with each loan's Basel rho computed from its estimated PD (Step 4(c) assumptions)."""
    return SimulationPortfolio.from_loans(loans, bs.asset_correlation(loans["pd"].to_numpy(float)))


def large_loan_mask(portfolio: SimulationPortfolio) -> np.ndarray:
    """Loans with ``EAD >= config.LARGE_EXPOSURE_THRESHOLD_EUR`` (the six large tickets)."""
    return portfolio.ead >= config.LARGE_EXPOSURE_THRESHOLD_EUR


def granular_portfolio(portfolio: SimulationPortfolio) -> SimulationPortfolio:
    """The same book with every large loan split into :data:`N_PIECES` equal pieces."""
    return portfolio.split_loans(large_loan_mask(portfolio), N_PIECES)


def run_simulations(
    loans: pd.DataFrame, force: bool = False, write_cache: bool = True, n_scenarios: int = N_SCENARIOS,
    books: tuple[str, ...] = ("actual", "granular"),
) -> tuple[dict[str, SimulationResult], dict[str, bool]]:
    """Simulate (or reload from ``outputs/cache``) the actual and/or the granular book."""
    portfolios = {"actual": actual_portfolio(loans)}
    portfolios["granular"] = granular_portfolio(portfolios["actual"])
    sims, cached = {}, {}
    for name in books:
        book = portfolios[name]
        result, hit = simulate_cached(
            config.CACHE_DIR / CACHE_FILES[name], book, FactorModel.single_factor(book.rho), GaussianCopula(),
            n_scenarios, SIM_KEY, BLOCK_SIZE, group_codes={"rating_grade": book.rating_grade - 1},
            track=np.flatnonzero(large_loan_mask(book)) if name == "actual" else None,
            force=force, write=write_cache,
        )
        LOG.info("Step 5 %s book: %s (%s s of simulation)", name, "reused cache" if hit else "simulated",
                 result.meta["runtime_seconds"])
        sims[name], cached[name] = result, hit
    return sims, cached


def analytic_reference(loans: pd.DataFrame) -> dict[str, float]:
    """Step 4(c) analytic VaR, EL and EC (EUR): read from Step 4's table, or recomputed if absent."""
    try:
        return step04_vasicek.load_saved_analytic_var()
    except FileNotFoundError:
        tbl = step04_vasicek.analytic_var_summary(loans)
        return dict(zip(tbl["key"], tbl["amount_eur"], strict=True))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def risk_measures_table(sim: SimulationResult, total_ead: float, boot: np.ndarray) -> pd.DataFrame:
    """EL, VaR 99%, VaR 99.9%, ES 99.9% and EC with 95% intervals (EUR and % of EAD)."""
    x, w = sim.total_loss, sim.weights
    xs = np.sort(x)
    el, se = rm.weighted_mean(x, w), rm.mean_standard_error(x, w)
    var99, var999 = rm.weighted_var(x, ALPHA_99, w), rm.weighted_var(x, ALPHA, w)
    es = rm.weighted_es(x, ALPHA, w)
    lo, hi = rm.percentile_interval(boot)
    rows = [
        ("Expected loss (EL)", el, el - rm.Z95 * se, el + rm.Z95 * se, "mean +/- 1.96 standard errors"),
        ("VaR 99%", var99, *rm.quantile_ci(xs, ALPHA_99, assume_sorted=True), "order statistics"),
        ("VaR 99.9%", var999, *rm.quantile_ci(xs, ALPHA, assume_sorted=True), "order statistics"),
        ("ES 99.9%", es, lo[2], hi[2], f"bootstrap, {boot.shape[0]:,} resamples"),
        ("Economic capital EC = VaR 99.9% - EL", var999 - el, lo[3], hi[3], f"bootstrap, {boot.shape[0]:,} resamples"),
    ]
    out = pd.DataFrame([{"measure": m, "estimate_eur": v, "ci95_low_eur": a, "ci95_high_eur": b,
                         "estimate_pct_of_ead": 100.0 * v / total_ead, "ci_method": meth} for m, v, a, b, meth in rows])
    out["ci95_half_width_pct_of_estimate"] = 100.0 * (out["ci95_high_eur"] - out["ci95_low_eur"]) / 2.0 / out["estimate_eur"]
    return out.rename(columns={"estimate_pct_of_ead": "estimate_of_ead_pct",
                               "ci95_half_width_pct_of_estimate": "ci95_half_width_of_estimate_pct"})


def analytic_comparison_table(measures: pd.DataFrame, analytic: dict[str, float]) -> pd.DataFrame:
    """Simulated vs analytic VaR 99.9% and EC, with the simulation interval."""
    m = measures.set_index("measure")
    rows = []
    for label, sim_key, an_key in (("VaR 99.9%", "VaR 99.9%", "analytic_var"),
                                   ("Economic capital (VaR 99.9% - EL)", "Economic capital EC = VaR 99.9% - EL", "analytic_ec")):
        s, a = m.loc[sim_key], analytic[an_key]
        rows.append({
            "measure": label,
            "analytic_eur": a,
            "simulated_eur": s["estimate_eur"],
            "ci95_low_eur": s["ci95_low_eur"],
            "ci95_high_eur": s["ci95_high_eur"],
            "difference_eur": s["estimate_eur"] - a,
            "difference_pct": 100.0 * (s["estimate_eur"] / a - 1.0),
            "analytic_outside_ci95": bool(a < s["ci95_low_eur"] or a > s["ci95_high_eur"]),
        })
    return pd.DataFrame(rows)


def granularity_tables(sims: dict[str, SimulationResult], loans: pd.DataFrame,
                       analytic: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """VaR 99.9% of the analytic model, the granular book and the actual book; and the bridge between them."""
    book = actual_portfolio(loans)
    gran = granular_portfolio(book)
    rows = [{
        "model": "Analytic ASRF (infinitely many small loans)",
        "n_loans": np.nan,
        "largest_loan_eur": 0.0,
        "var_999_eur": analytic["analytic_var"], "ci95_low_eur": np.nan, "ci95_high_eur": np.nan,
        "el_eur": analytic["expected_loss"], "ec_eur": analytic["analytic_ec"],
    }]
    for name, label, pf in (("granular", f"Simulated, six large loans split into {N_PIECES} pieces", gran),
                            ("actual", "Simulated, actual book", book)):
        s = sims[name]
        xs = np.sort(s.total_loss)
        var = rm.weighted_var(s.total_loss, ALPHA, s.weights)
        lo, hi = rm.quantile_ci(xs, ALPHA, assume_sorted=True)
        el = rm.weighted_mean(s.total_loss, s.weights)
        rows.append({"model": label, "n_loans": pf.n_loans, "largest_loan_eur": float(pf.ead.max()),
                     "var_999_eur": var, "ci95_low_eur": lo, "ci95_high_eur": hi, "el_eur": el, "ec_eur": var - el})
    out = pd.DataFrame(rows)
    out["analytic_var_of_this_book_eur"] = [analytic["analytic_var"],
                                            vs.asrf_var(gran.ead, gran.lgd, gran.pd, gran.rho, ALPHA),
                                            vs.asrf_var(book.ead, book.lgd, book.pd, book.rho, ALPHA)]
    out["var_vs_analytic_pct"] = 100.0 * (out["var_999_eur"] / analytic["analytic_var"] - 1.0)
    v = out["var_999_eur"].to_numpy()
    bridge = pd.DataFrame([
        {"step": "Analytic VaR 99.9% (ASRF)", "amount_eur": v[0], "cumulative_eur": v[0]},
        {"step": "+ Rest of the book is not infinitely granular (granular simulation - analytic)",
         "amount_eur": v[1] - v[0], "cumulative_eur": v[1]},
        {"step": "+ Six large loans of EUR 20-38 M (actual simulation - granular simulation)",
         "amount_eur": v[2] - v[1], "cumulative_eur": v[2]},
        {"step": "Simulated VaR 99.9%, actual book", "amount_eur": v[2], "cumulative_eur": v[2]},
    ])
    bridge["share_of_gap_pct"] = np.nan
    gap = v[2] - v[0]
    bridge.loc[[1, 2], "share_of_gap_pct"] = 100.0 * bridge.loc[[1, 2], "amount_eur"] / gap
    return out, bridge


def tail_indices(sim: SimulationResult, alpha: float = ALPHA) -> np.ndarray:
    """Positions of the worst ``(1 - alpha)`` scenarios (equal weights: the ``ceil(S (1 - alpha))`` largest losses)."""
    if not rm.is_uniform(sim.weights):
        raise NotImplementedError("tail selection with unequal weights is not needed before Step 11")
    k = int(np.ceil(sim.n_scenarios * (1.0 - alpha) - 1e-9))
    order = np.argsort(sim.total_loss, kind="stable")
    return order[-k:]


def tail_large_loans_table(sim: SimulationResult, loans: pd.DataFrame) -> pd.DataFrame:
    """How often each large loan defaults in the worst 0.1% of years, and its share of the tail loss."""
    book = actual_portfolio(loans)
    idx = np.flatnonzero(large_loan_mask(book))
    tail = tail_indices(sim)
    d_all, d_tail = sim.tracked_defaults, sim.tracked_defaults[tail]
    tail_loss = sim.total_loss[tail].sum()
    y_star = vs.worst_economy(ALPHA)
    rows = []
    for j, i in enumerate(idx):
        expo = book.exposure[i]
        rows.append({
            "loan_id": book.loan_id[i], "sector": book.sector_names[book.sector[i]],
            "rating_grade": int(book.rating_grade[i]), "ead_eur": book.ead[i], "lgd_pct": 100.0 * book.lgd[i],
            "loss_if_default_eur": expo, "pd_pct": 100.0 * book.pd[i],
            "simulated_default_rate_all_years_pct": 100.0 * d_all[:, j].mean(),
            "conditional_pd_at_y_star_pct": 100.0 * float(vs.conditional_pd(book.pd[i], book.rho[i], y_star)),
            "default_rate_in_tail_years_pct": 100.0 * d_tail[:, j].mean(),
            "tail_multiplier_vs_pd_x": d_tail[:, j].mean() / book.pd[i],
            "ead_share_pct": 100.0 * book.ead[i] / book.ead.sum(),
            "share_of_tail_loss_pct": 100.0 * expo * d_tail[:, j].sum() / tail_loss,
        })
    out = pd.DataFrame(rows).sort_values("ead_eur", ascending=False, kind="mergesort").reset_index(drop=True)
    total = {
        "loan_id": "Six large loans together", "sector": "", "rating_grade": np.nan,
        "ead_eur": out["ead_eur"].sum(), "lgd_pct": np.nan, "loss_if_default_eur": out["loss_if_default_eur"].sum(),
        "pd_pct": np.nan, "simulated_default_rate_all_years_pct": np.nan, "conditional_pd_at_y_star_pct": np.nan,
        "default_rate_in_tail_years_pct": np.nan, "tail_multiplier_vs_pd_x": np.nan,
        "ead_share_pct": out["ead_share_pct"].sum(), "share_of_tail_loss_pct": out["share_of_tail_loss_pct"].sum(),
    }
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


def tail_default_count_table(sim: SimulationResult) -> pd.DataFrame:
    """Distribution of the number of large-loan defaults: all years vs the worst 0.1%."""
    n_all = sim.tracked_defaults.sum(axis=1)
    n_tail = n_all[tail_indices(sim)]
    rows = []
    for k, label in ((0, "0"), (1, "1"), (2, "2"), (3, "3 or more")):
        sel_all = n_all >= k if k == 3 else n_all == k
        sel_tail = n_tail >= k if k == 3 else n_tail == k
        rows.append({"large_loan_defaults": label, "share_of_all_years_pct": 100.0 * sel_all.mean(),
                     "share_of_worst_0_1pct_years_pct": 100.0 * sel_tail.mean()})
    return pd.DataFrame(rows)


def convergence_table(sim: SimulationResult, analytic_var: float) -> pd.DataFrame:
    """VaR 99.9% and its 95% interval using the first ``n`` scenarios of the main run."""
    rows = []
    for n in CONVERGENCE_SIZES:
        n = min(n, sim.n_scenarios)
        sub = sim.head(n)
        xs = np.sort(sub.total_loss)
        var = rm.weighted_var(xs, ALPHA)
        lo, hi = rm.quantile_ci(xs, ALPHA, assume_sorted=True)
        rows.append({"n_scenarios": n, "scenarios_beyond_var": int(round(n * (1 - ALPHA))), "var_999_eur": var,
                     "ci95_low_eur": lo, "ci95_high_eur": hi, "ci95_width_eur": hi - lo,
                     "ci95_half_width_of_estimate_pct": 100.0 * (hi - lo) / 2.0 / var,
                     "analytic_inside_ci95": bool(lo <= analytic_var <= hi)})
    return pd.DataFrame(rows).drop_duplicates("n_scenarios")


def sanity_checks_table(sim: SimulationResult, loans: pd.DataFrame, analytic_el: float) -> pd.DataFrame:
    """Simulated EL vs the analytic EL, and the simulated default rate of each grade vs its PD."""
    book = actual_portfolio(loans)
    el, se = rm.weighted_mean(sim.total_loss, sim.weights), rm.mean_standard_error(sim.total_loss, sim.weights)
    rows = [{"check": "Expected loss (EUR M)", "analytic": analytic_el / config.EUR_PER_MILLION,
             "simulated": el / config.EUR_PER_MILLION, "ci95_low": (el - rm.Z95 * se) / config.EUR_PER_MILLION,
             "ci95_high": (el + rm.Z95 * se) / config.EUR_PER_MILLION}]
    counts = sim.group_default_counts["rating_grade"]
    for g in range(counts.shape[1]):
        in_g = book.rating_grade == g + 1
        n_g = int(in_g.sum())
        if n_g == 0:
            continue
        rate = counts[:, g] / n_g  # default rate of the grade in each scenario
        m, s = rm.weighted_mean(rate, sim.weights), rm.mean_standard_error(rate, sim.weights)
        rows.append({"check": f"Default rate, grade {g + 1} ({n_g} loans) (%)", "analytic": 100.0 * book.pd[in_g][0],
                     "simulated": 100.0 * m, "ci95_low": 100.0 * (m - rm.Z95 * s), "ci95_high": 100.0 * (m + rm.Z95 * s)})
    out = pd.DataFrame(rows)
    out["analytic_inside_ci95"] = (out["analytic"] >= out["ci95_low"]) & (out["analytic"] <= out["ci95_high"])
    return out


def settings_table(sims: dict[str, SimulationResult], cached: dict[str, bool]) -> pd.DataFrame:
    """Simulation settings and runtimes."""
    a, g = sims["actual"].meta, sims["granular"].meta
    return metric_table([
        ("Scenarios (simulated years)", a["n_scenarios"], "count"),
        ("Block size", a["block_size"], "scenarios"),
        ("Seed and spawn key", f"SEED={a['seed']}, key={tuple(a['spawn_key'])}", "-"),
        ("Dependence model", a["copula"], "-"),
        ("Factor model", a["factor_model"], "-"),
        ("Loans, actual book", a["n_loans"], "count"),
        ("Loans, granular book", g["n_loans"], "count"),
        ("Simulation runtime, actual book", a["runtime_seconds"], "seconds"),
        ("Simulation runtime, granular book", g["runtime_seconds"], "seconds"),
        ("Bootstrap resamples (ES, EC)", N_BOOTSTRAP, "count"),
    ])


def compute_tables(data: PortfolioData, sims: dict[str, SimulationResult], cached: dict[str, bool],
                   boot: np.ndarray) -> dict[str, pd.DataFrame]:
    """Compute every Step 5 table (analysis units)."""
    loans = data.loans
    analytic = analytic_reference(loans)
    measures = risk_measures_table(sims["actual"], float(loans["ead"].sum()), boot)
    gran, bridge = granularity_tables(sims, loans, analytic)
    return {
        "risk_measures": measures,
        "analytic_comparison": analytic_comparison_table(measures, analytic),
        "granularity": gran,
        "granularity_bridge": bridge,
        "tail_large_loans": tail_large_loans_table(sims["actual"], loans),
        "tail_large_default_counts": tail_default_count_table(sims["actual"]),
        "convergence": convergence_table(sims["actual"], analytic["analytic_var"]),
        "sanity_checks": sanity_checks_table(sims["actual"], loans, analytic["expected_loss"]),
        "settings": settings_table(sims, cached),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_M = config.EUR_PER_MILLION


def _risk_lines(ax: plt.Axes, measures: pd.DataFrame, label_y: float, include_el: bool = True) -> None:
    """Vertical lines at EL, VaR 99.9% and ES 99.9%. VaR is labelled on its left, the others on their right."""
    m = measures.set_index("measure")["estimate_eur"] / _M
    lines = [("Expected loss (EL)", "EL", plotting.NEUTRAL_LIGHT, "--", "left")] if include_el else []
    lines += [("VaR 99.9%", "VaR 99.9%", plotting.NEUTRAL, "-", "right"),
              ("ES 99.9%", "ES 99.9%", plotting.TEXT_PRIMARY, ":", "left")]
    for key, text, color, ls, side in lines:
        ax.axvline(m[key], color=color, linestyle=ls, linewidth=1.6)
        y = label_y - (0.2 if key == "Expected loss (EL)" else 0.0)  # EL sits close to VaR's label on a 0-175 axis
        ax.annotate(f"{text}\nEUR {m[key]:.1f} M", xy=(m[key], y), xycoords=("data", "axes fraction"),
                    xytext=(5 if side == "left" else -5, 0), textcoords="offset points", ha=side, va="top", fontsize=8,
                    color=plotting.TEXT_PRIMARY, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})


def fig_loss_distribution(sim: SimulationResult, measures: pd.DataFrame) -> Figure:
    """Histogram of simulated annual losses: whole distribution (log counts) and the tail."""
    x = sim.total_loss / _M
    width = 0.5
    edges = np.arange(0.0, x.max() + width, width)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2))
    ax1.hist(x, bins=edges, color=plotting.EAD_REFERENCE_COLOR, linewidth=0)
    ax1.set_yscale("log")
    ax1.set_xlabel("Annual credit loss (EUR M)")
    ax1.set_ylabel(f"Number of years out of {sim.n_scenarios:,} (log scale)")
    ax1.set_title("Whole distribution", fontsize=11)
    _risk_lines(ax1, measures, 0.97)
    var99 = measures.set_index("measure").loc["VaR 99%", "estimate_eur"] / _M
    tail = x[x >= var99]
    ax2.hist(tail, bins=np.arange(np.floor(var99), x.max() + width, width), color=plotting.EAD_REFERENCE_COLOR, linewidth=0)
    ax2.set_xlabel("Annual credit loss (EUR M)")
    ax2.set_ylabel("Number of years")
    ax2.set_xlim(np.floor(var99) - 2, x.max() + 2)
    ax2.set_title(f"Zoom on the worst 1% of years (losses above VaR 99% = EUR {var99:.1f} M)", fontsize=11)
    _risk_lines(ax2, measures, 0.97, include_el=False)
    fig.suptitle("Simulated annual losses of Banco Meridian (one-factor model, one million years)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    plotting.add_source_note(fig, "Monte Carlo, estimated PDs, Basel ρ, one-year default mode; bins of EUR 0.5 M; own calculations.")
    return fig


def fig_granularity(gran: pd.DataFrame) -> Figure:
    """VaR 99.9%: analytic vs granular-book simulation vs actual-book simulation, with 95% intervals."""
    labels = ["Analytic formula\n(infinitely many small loans)", f"Simulation, large loans\nsplit into {N_PIECES} pieces",
              "Simulation,\nactual book"]
    v = gran["var_999_eur"].to_numpy() / _M
    lo, hi = gran["ci95_low_eur"].to_numpy() / _M, gran["ci95_high_eur"].to_numpy() / _M
    colors = [plotting.NEUTRAL_LIGHT, "#7f7f7f", plotting.NEUTRAL]
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    y = np.arange(3)[::-1]
    ax.barh(y, v, color=colors, height=0.6)
    for yi, vi, l, h in zip(y, v, lo, hi):
        if np.isfinite(l):
            ax.errorbar(vi, yi, xerr=[[vi - l], [h - vi]], color=plotting.TEXT_PRIMARY, capsize=5, linewidth=1.2)
        txt = f"EUR {vi:.1f} M" + (f"  (95% CI {l:.1f}-{h:.1f})" if np.isfinite(l) else "  (closed form)")
        ax.annotate(txt, xy=(max(vi, h if np.isfinite(h) else vi), yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, v.max() * 1.45)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("VaR 99.9% (EUR M)")
    ax.grid(axis="y", visible=False)
    ax.set_title("The large loans are what the formula cannot see: VaR 99.9% under three views")
    plotting.add_source_note(fig, "Same one-factor model and the same simulated economies in both simulations; own calculations.")
    return fig


def fig_tail_large_loans(tbl: pd.DataFrame) -> Figure:
    """Default probability of each large loan: unconditional PD vs frequency in the worst 0.1% of years."""
    t = tbl[tbl["loan_id"] != "Six large loans together"].iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(y + 0.2, t["pd_pct"], height=0.38, color=plotting.EAD_REFERENCE_COLOR, label="PD (any year)")
    ax.barh(y - 0.2, t["default_rate_in_tail_years_pct"], height=0.38,
            color=[plotting.sector_color(s) for s in t["sector"]], label="Default frequency in the worst 0.1% of years")
    for yi, (_, r) in zip(y, t.iterrows()):
        ax.annotate(f"{r['pd_pct']:.2g}%", xy=(r["pd_pct"], yi + 0.2), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=plotting.TEXT_SECONDARY)
        ax.annotate(f"{r['default_rate_in_tail_years_pct']:.1f}%  (x{r['tail_multiplier_vs_pd_x']:.0f}; "
                    f"{r['share_of_tail_loss_pct']:.1f}% of tail loss)",
                    xy=(r["default_rate_in_tail_years_pct"], yi - 0.2), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, fontweight="bold", color=plotting.TEXT_PRIMARY)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 600)
    ax.set_ylim(-0.6, len(t) + 0.15)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1%", "0.3%", "1%", "3%", "10%", "30%", "100%"])
    ax.minorticks_off()
    ax.set_yticks(y, [f"{r['loan_id']}  {r['sector']}, G{r['rating_grade']:.0f}\nEUR {r['ead_eur'] / _M:.0f} M"
                      for _, r in t.iterrows()])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Probability of default (log scale)")
    ax.set_title("In the worst years, the large loans default far more often than their PD")
    ax.legend(handles=[Patch(color=plotting.EAD_REFERENCE_COLOR, label="PD (any year)"),
                       Patch(color=plotting.NEUTRAL, label="Default frequency in the worst 0.1% of years (sector colour)")],
              loc="upper center", ncols=2, fontsize=9)
    plotting.add_source_note(fig, "Monte Carlo, one million years; worst 0.1% = the 1,000 years with the largest losses; own calculations.")
    return fig


def fig_convergence(conv: pd.DataFrame, analytic_var: float) -> Figure:
    """VaR 99.9% and its 95% interval as the number of scenarios grows."""
    n = conv["n_scenarios"].to_numpy()
    v, lo, hi = (conv[c].to_numpy() / _M for c in ("var_999_eur", "ci95_low_eur", "ci95_high_eur"))
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.fill_between(n, lo, hi, color=plotting.EAD_REFERENCE_COLOR, alpha=0.8, linewidth=0, label="95% confidence interval")
    ax.plot(n, v, color=plotting.NEUTRAL, marker="o", markersize=6, label="Simulated VaR 99.9%")
    for ni, vi, l, h in zip(n, v, lo, hi):
        ax.annotate(f"{vi:.1f}\n[{l:.1f}, {h:.1f}]", xy=(ni, h), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=plotting.TEXT_PRIMARY)
    ax.axhline(analytic_var / _M, color=plotting.NEUTRAL_LIGHT, linestyle="--", linewidth=1.2)
    ax.annotate(f"Analytic VaR (Step 4): EUR {analytic_var / _M:.1f} M", xy=(n[0], analytic_var / _M), xytext=(0, -12),
                textcoords="offset points", fontsize=8, color=plotting.TEXT_SECONDARY)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{k / 1000:,.0f}k" if k < 1_000_000 else "1M" for k in n])
    ax.minorticks_off()
    ax.set_ylim(min(lo.min(), analytic_var / _M) - 2, hi.max() + 3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Number of simulated years (log scale)")
    ax.set_ylabel("VaR 99.9% (EUR M)")
    ax.set_title("Tail estimates converge slowly: the 95% interval shrinks like 1/√n")
    ax.legend(loc="upper right")
    plotting.add_source_note(fig, "First n years of the same simulation; distribution-free order-statistics intervals; own calculations.")
    return fig


def make_figures(sims: dict[str, SimulationResult], tables: dict[str, pd.DataFrame], analytic_var: float) -> dict[str, Figure]:
    """Build every Step 5 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "loss_distribution": fig_loss_distribution(sims["actual"], tables["risk_measures"]),
            "granularity": fig_granularity(tables["granularity"]),
            "tail_large_loans": fig_tail_large_loans(tables["tail_large_loans"]),
            "convergence": fig_convergence(tables["convergence"], analytic_var),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False,
        force_simulation: bool = False) -> Step05Results:
    """Run Step 5 end to end.

    Parameters
    ----------
    data, save, close_figures
        As in :func:`bc4.steps.step01_portfolio.run`. ``save=False`` also
        means the simulation cache is read but never written.
    force_simulation : bool
        Re-simulate even if ``outputs/cache`` holds a matching simulation.
    """
    data = data if data is not None else load_data()
    sims, cached = run_simulations(data.loans, force=force_simulation, write_cache=save)
    boot = rm.bootstrap_tail_statistics(sims["actual"].total_loss, ALPHA, N_BOOTSTRAP, rng_stream(*BOOTSTRAP_KEY),
                                        sims["actual"].weights)
    tables = compute_tables(data, sims, cached, boot)
    figures = make_figures(sims, tables, analytic_reference(data.loans)["analytic_var"])
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step05Results(data=data, tables=tables, figures=figures, simulations=sims, from_cache=cached)


def cache_paths() -> list[Path]:
    """Paths of the Step 5 simulation cache files."""
    return [config.CACHE_DIR / f for f in CACHE_FILES.values()]

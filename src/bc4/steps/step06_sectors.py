"""Step 6 - Sectors do not suffer equally (six correlated sector factors).

Replaces Step 5's single economy with six sector economies ``Z ~ N(0, C)``
(``C`` = ``sector_correlations.csv``, drawn as ``Z = L u`` with ``C = L L'``).
Every other assumption is the same as Step 5. With common random numbers
(see :data:`SIM_KEY`), the difference from Step 5 reflects the change of
model, not sampling noise. Called by ``pipeline.py`` and
``notebooks/06_sectors.ipynb``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from bc4 import basel as bs
from bc4 import config, plotting
from bc4 import risk_measures as rm
from bc4.data import PortfolioData, load_data
from bc4.reporting import metric_table, save_table
from bc4.simulation import FactorModel, GaussianCopula, SimulationPortfolio, SimulationResult, cholesky_factor, simulate_cached
from bc4.steps import step05_monte_carlo as s5
from bc4.utils import rng_stream

LOG = logging.getLogger(__name__)

STEP: str = "step06"
EUR_PRECISION_TABLES: frozenset[str] = frozenset()

#: Same spawn key as Step 5. Shared with Step 5: every idiosyncratic eps_i (same loans, same stream),
#: and the first independent factor normal u_1 = Step 5's economy Y. Since L[0, 0] = 1, Z_Energy = Y exactly.
SIM_KEY: tuple[int, ...] = s5.SIM_KEY
BOOTSTRAP_KEY: tuple[int, ...] = (6, 1)
N_SCENARIOS: int = s5.N_SCENARIOS
BLOCK_SIZE: int = s5.BLOCK_SIZE
N_BOOTSTRAP: int = s5.N_BOOTSTRAP
ALPHA: float = s5.ALPHA
CACHE_FILE: str = f"{STEP}_sector_book.npz"

_M = config.EUR_PER_MILLION


@dataclass
class Step06Results:
    """All Step 6 outputs."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    simulations: dict[str, SimulationResult] = field(default_factory=dict)
    from_cache: dict[str, bool] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Model and simulations
# ---------------------------------------------------------------------------


def sector_factor_model(book: SimulationPortfolio, correlations: pd.DataFrame) -> FactorModel:
    """Six correlated sector factors; each loan loads ``sqrt(rho_i)`` on its own sector."""
    c = correlations.loc[list(book.sector_names), list(book.sector_names)].to_numpy(float)
    return FactorModel.sector_factors(book.rho, book.sector, c, book.sector_names)


def run_simulations(data: PortfolioData, force: bool = False, write_cache: bool = True,
                    n_scenarios: int = N_SCENARIOS) -> tuple[dict[str, SimulationResult], dict[str, bool]]:
    """Step 5's one-factor simulation (from its cache) and the six-sector simulation."""
    s5_sims, s5_cached = s5.run_simulations(data.loans, force=force, write_cache=write_cache,
                                           n_scenarios=n_scenarios, books=("actual",))
    book = s5.actual_portfolio(data.loans)
    sectors, hit = simulate_cached(
        config.CACHE_DIR / CACHE_FILE, book, sector_factor_model(book, data.correlations), GaussianCopula(),
        n_scenarios, SIM_KEY, BLOCK_SIZE, group_codes={"rating_grade": book.rating_grade - 1},
        track=np.flatnonzero(s5.large_loan_mask(book)), force=force, write=write_cache,
    )
    LOG.info("Step 6 six-sector book: %s (%s s of simulation)", "reused cache" if hit else "simulated",
             sectors.meta["runtime_seconds"])
    return {"one_factor": s5_sims["actual"], "six_sectors": sectors}, {"one_factor": s5_cached["actual"], "six_sectors": hit}


def step05_reference(data: PortfolioData, sim5: SimulationResult) -> pd.DataFrame:
    """Step 5's risk measures with their published intervals (EUR).

    Read from Step 5's table when it belongs to this very simulation (its
    point estimates match ``sim5`` to the table's rounding); otherwise, e.g. in
    a reduced test run, recomputed with Step 5's own bootstrap stream.
    """
    path = config.TABLES_DIR / f"{s5.STEP}_risk_measures.csv"
    if path.is_file():
        t = pd.read_csv(path)
        for c in ("estimate", "ci95_low", "ci95_high"):
            t[f"{c}_eur"] = t[f"{c}_eur_m"] * _M
        t = t.set_index("measure")
        el, var, es, ec = rm.tail_statistics(sim5.total_loss, ALPHA)
        published = t.loc[["Expected loss (EL)", "VaR 99.9%", "ES 99.9%", "Economic capital EC = VaR 99.9% - EL"],
                          "estimate_eur"].to_numpy()
        if np.allclose(published, [el, var, es, ec], rtol=0, atol=0.001 * _M):
            return t
        LOG.info("Step 5 table does not match this simulation; recomputing its intervals")
    boot = rm.bootstrap_tail_statistics(sim5.total_loss, ALPHA, N_BOOTSTRAP, rng_stream(*s5.BOOTSTRAP_KEY))
    return s5.risk_measures_table(sim5, float(data.loans["ead"].sum()), boot).set_index("measure")


# ---------------------------------------------------------------------------
# (a) The correlation matrix
# ---------------------------------------------------------------------------


def correlation_tables(correlations: pd.DataFrame, factors: np.ndarray) -> dict[str, pd.DataFrame]:
    """Eigenvalues, Cholesky factor, checks, and the empirical correlation of the simulated factors."""
    names = list(correlations.index)
    c = correlations.to_numpy(float)
    eig = np.linalg.eigvalsh(c)[::-1]
    low = cholesky_factor(c)
    emp = np.corrcoef(factors.T)
    eigen = pd.DataFrame({"rank": np.arange(1, eig.size + 1), "eigenvalue": eig, "share_of_variance_pct": 100 * eig / eig.sum(),
                          "positive": eig > 0})
    checks = metric_table([
        ("Smallest eigenvalue", float(eig.min()), "-"),
        ("Largest eigenvalue", float(eig.max()), "-"),
        ("All eigenvalues > 0 (positive definite)", bool(eig.min() > 0), "-"),
        ("Condition number (largest / smallest eigenvalue)", float(eig.max() / eig.min()), "x"),
        ("L is lower triangular", bool(np.allclose(np.triu(low, 1), 0.0)), "-"),
        ("max |L L' - C|", float(np.abs(low @ low.T - c).max()), "-"),
        ("max |corr(simulated Z) - C|, off-diagonal", float(np.abs(emp - c)[~np.eye(len(names), dtype=bool)].max()), "-"),
        ("max |std(simulated Z) - 1|", float(np.abs(factors.std(axis=0) - 1.0).max()), "-"),
        ("max |mean(simulated Z)|", float(np.abs(factors.mean(axis=0)).max()), "-"),
        ("Standard error of a sample correlation, (1 - c^2) / sqrt(S), at c = 0.6", (1 - 0.36) / np.sqrt(factors.shape[0]), "-"),
    ])
    frame = lambda a: pd.DataFrame(a, index=pd.Index(names, name="sector"), columns=names)  # noqa: E731
    return {"correlation_eigenvalues": eigen, "cholesky_factor": frame(low), "correlation_checks": checks,
            "simulated_factor_correlation": frame(emp)}


# ---------------------------------------------------------------------------
# (b), (c) Risk measures and comparisons
# ---------------------------------------------------------------------------


def comparison_tables(data: PortfolioData, sims: dict[str, SimulationResult], measures6: pd.DataFrame,
                      paired: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """EC across the four measures plus the budget; and the Step 5 vs Step 6 differences with paired intervals."""
    loans = data.loans
    ead = float(loans["ead"].sum())
    budget = config.POLICY.capital_budget_eur
    analytic = s5.analytic_reference(loans)
    ref5 = step05_reference(data, sims["one_factor"])
    m6 = measures6.set_index("measure")
    ec_key = "Economic capital EC = VaR 99.9% - EL"
    rows = [
        ("Analytic ASRF, one factor (Step 4c)", analytic["analytic_ec"], np.nan, np.nan),
        ("Monte Carlo, one factor (Step 5)", *ref5.loc[ec_key, ["estimate_eur", "ci95_low_eur", "ci95_high_eur"]]),
        ("Monte Carlo, six sectors (Step 6)", *m6.loc[ec_key, ["estimate_eur", "ci95_low_eur", "ci95_high_eur"]]),
        ("Regulatory capital, Basel IRB (Step 3)", bs.total_capital(loans, bs.HEADLINE), np.nan, np.nan),
        ("Board capital budget", budget, np.nan, np.nan),
    ]
    ec = pd.DataFrame([{"measure": m, "capital_eur": v, "ci95_low_eur": lo, "ci95_high_eur": hi} for m, v, lo, hi in rows])
    ec["capital_of_ead_pct"] = 100.0 * ec["capital_eur"] / ead
    ec["capital_of_budget_pct"] = 100.0 * ec["capital_eur"] / budget
    ec["minus_budget_eur"] = ec["capital_eur"] - budget

    labels = {0: "Expected loss (EL)", 1: "VaR 99.9%", 2: "ES 99.9%", 3: ec_key}
    s5x, s6x = sims["one_factor"].total_loss, sims["six_sectors"].total_loss
    point5, point6 = rm.tail_statistics(s5x, ALPHA), rm.tail_statistics(s6x, ALPHA)
    diff = paired[:, 1, :] - paired[:, 0, :]
    lo, hi = rm.percentile_interval(diff)
    out = []
    for j, label in labels.items():
        d = point6[j] - point5[j]
        out.append({
            "measure": label, "step5_one_factor_eur": point5[j], "step6_six_sectors_eur": point6[j],
            "difference_eur": d, "difference_pct": 100.0 * d / point5[j],
            "difference_ci95_low_eur": lo[j], "difference_ci95_high_eur": hi[j],
            "difference_ci_excludes_zero": bool(lo[j] > 0 or hi[j] < 0),
            "step6_outside_step5_ci95": bool(point6[j] < ref5.loc[label, "ci95_low_eur"] or point6[j] > ref5.loc[label, "ci95_high_eur"]),
            "step5_outside_step6_ci95": bool(point5[j] < m6.loc[label, "ci95_low_eur"] or point5[j] > m6.loc[label, "ci95_high_eur"]),
        })
    return ec, pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Additional analysis
# ---------------------------------------------------------------------------


def implied_correlation(book: SimulationPortfolio, c: np.ndarray) -> pd.DataFrame:
    """Average implied asset correlation between two distinct loans of sectors s and t: mean of sqrt(rho_i rho_j) C_st."""
    k = len(book.sector_names)
    a = np.sqrt(book.rho)
    out = np.empty((k, k))
    for s in range(k):
        a_s = a[book.sector == s]
        for t in range(k):
            a_t = a[book.sector == t]
            if s == t:
                n = a_s.size
                mean_prod = (a_s.sum() ** 2 - (a_s**2).sum()) / (n * (n - 1))
            else:
                mean_prod = a_s.mean() * a_t.mean()
            out[s, t] = mean_prod * c[s, t]
    names = list(book.sector_names)
    return pd.DataFrame(100.0 * out, index=pd.Index(names, name="sector"), columns=names)  # in %


def implied_correlation_summary(book: SimulationPortfolio, six: pd.DataFrame, one: pd.DataFrame) -> pd.DataFrame:
    """Average implied correlation over all pairs of distinct loans, within and across sectors."""
    n = np.bincount(book.sector, minlength=len(book.sector_names)).astype(float)
    pairs = np.outer(n, n) - np.diag(n)  # ordered pairs of distinct loans
    within = np.eye(len(n), dtype=bool)

    def avg(m: pd.DataFrame, mask: np.ndarray) -> float:
        return float((m.to_numpy() * pairs)[mask].sum() / pairs[mask].sum())

    rows = []
    for label, mask in (("All pairs of loans", np.ones_like(within)), ("Same sector", within), ("Different sectors", ~within)):
        rows.append({"pairs": label, "one_factor_pct": avg(one, mask), "six_sectors_pct": avg(six, mask)})
    out = pd.DataFrame(rows)
    out["six_over_one_factor_ratio"] = out["six_sectors_pct"] / out["one_factor_pct"]
    return out


def tail_sector_drivers(sims: dict[str, SimulationResult], book: SimulationPortfolio) -> pd.DataFrame:
    """Average sector factor and share of tail loss by sector in the worst 0.1% of years, Step 5 vs Step 6."""
    s5sim, s6sim = sims["one_factor"], sims["six_sectors"]
    t5, t6 = s5.tail_indices(s5sim, ALPHA), s5.tail_indices(s6sim, ALPHA)
    rows = []
    for j, name in enumerate(book.sector_names):
        in_s = book.sector == j
        rows.append({
            "sector": name, "n_loans": int(in_s.sum()), "ead_share_pct": 100.0 * book.ead[in_s].sum() / book.ead.sum(),
            "el_share_pct": 100.0 * (book.pd * book.exposure)[in_s].sum() / book.expected_loss,
            "step5_mean_economy_y_in_tail": float(s5sim.factors[t5, 0].mean()),
            "step6_mean_sector_factor_in_tail": float(s6sim.factors[t6, j].mean()),
            "step6_share_of_tail_years_with_factor_below_minus_3_pct": 100.0 * float((s6sim.factors[t6, j] < -3.0).mean()),
            "step5_share_of_tail_loss_pct": 100.0 * s5sim.sector_loss[t5, j].sum() / s5sim.total_loss[t5].sum(),
            "step6_share_of_tail_loss_pct": 100.0 * s6sim.sector_loss[t6, j].sum() / s6sim.total_loss[t6].sum(),
        })
    out = pd.DataFrame(rows).set_index("sector")
    return out


def standalone_sector_ec(sims: dict[str, SimulationResult], book: SimulationPortfolio) -> pd.DataFrame:
    """Stand-alone EC of each sector, from its own loss column (the sector "simulated alone").

    A sector's loss depends only on its own factor and its own loans, so its
    column in the portfolio simulation *is* a stand-alone simulation of that
    sector. No re-simulation is needed. Its law is the same in both
    models (each Z_s is standard normal); both are shown as a check.
    """
    rows = []
    for j, name in enumerate(book.sector_names):
        row: dict[str, float | str] = {"sector": name}
        for tag, sim in (("step6", sims["six_sectors"]), ("step5", sims["one_factor"])):
            x = sim.sector_loss[:, j]
            el, var = rm.weighted_mean(x), rm.weighted_var(x, ALPHA)
            row[f"{tag}_el_eur"] = el
            row[f"{tag}_standalone_var_eur"] = var
            row[f"{tag}_standalone_ec_eur"] = var - el
            if tag == "step6":
                lo, hi = rm.quantile_ci(x, ALPHA)
                row["step6_standalone_var_ci95_low_eur"], row["step6_standalone_var_ci95_high_eur"] = lo, hi
        rows.append(row)
    out = pd.DataFrame(rows).set_index("sector")
    out.loc["Sum of sectors"] = out.sum(numeric_only=True)
    out.loc["Sum of sectors", ["step6_standalone_var_ci95_low_eur", "step6_standalone_var_ci95_high_eur"]] = np.nan
    return out


def diversification_table(standalone: pd.DataFrame, measures5: pd.Series, measures6: pd.Series) -> pd.DataFrame:
    """Diversification: sum of stand-alone sector ECs vs portfolio EC in each model."""
    total = float(standalone.loc["Sum of sectors", "step6_standalone_ec_eur"])
    ec5, ec6 = float(measures5["ec"]), float(measures6["ec"])
    return metric_table([
        ("Sum of stand-alone sector ECs", total / _M, "EUR M"),
        ("Portfolio EC, one factor (Step 5)", ec5 / _M, "EUR M"),
        ("Portfolio EC, six sectors (Step 6)", ec6 / _M, "EUR M"),
        ("Diversification ratio, one factor = portfolio EC / sum of stand-alone ECs", ec5 / total, "ratio"),
        ("Diversification ratio, six sectors", ec6 / total, "ratio"),
        ("Diversification benefit, one factor (1 - ratio)", 100.0 * (1 - ec5 / total), "%"),
        ("Diversification benefit, six sectors (1 - ratio)", 100.0 * (1 - ec6 / total), "%"),
        ("Sector diversification: EC Step 5 - EC Step 6", (ec5 - ec6) / _M, "EUR M"),
        ("  as % of Step 5 EC", 100.0 * (ec5 - ec6) / ec5, "%"),
    ])


def tail_large_loans_comparison(sims: dict[str, SimulationResult]) -> pd.DataFrame:
    """Large-loan defaults in the worst 0.1% of years, Step 5 vs Step 6."""
    a = s5.tail_default_count_table(sims["one_factor"]).set_index("large_loan_defaults")
    b = s5.tail_default_count_table(sims["six_sectors"]).set_index("large_loan_defaults")
    out = pd.DataFrame({
        "share_of_all_years_pct": b["share_of_all_years_pct"],
        "step5_share_of_tail_years_pct": a["share_of_worst_0_1pct_years_pct"],
        "step6_share_of_tail_years_pct": b["share_of_worst_0_1pct_years_pct"],
    })
    return out.reset_index()


def tail_large_loans_detail(sims: dict[str, SimulationResult], loans: pd.DataFrame) -> pd.DataFrame:
    """Per large loan: default frequency in the tail years and share of tail loss, Step 5 vs Step 6."""
    a = s5.tail_large_loans_table(sims["one_factor"], loans).set_index("loan_id")
    b = s5.tail_large_loans_table(sims["six_sectors"], loans).set_index("loan_id")
    return pd.DataFrame({
        "sector": b["sector"], "ead_eur": b["ead_eur"], "pd_pct": b["pd_pct"],
        "step5_default_rate_in_tail_years_pct": a["default_rate_in_tail_years_pct"],
        "step6_default_rate_in_tail_years_pct": b["default_rate_in_tail_years_pct"],
        "step5_share_of_tail_loss_pct": a["share_of_tail_loss_pct"],
        "step6_share_of_tail_loss_pct": b["share_of_tail_loss_pct"],
    }).reset_index()


def settings_table(sims: dict[str, SimulationResult]) -> pd.DataFrame:
    """Simulation settings, the common random numbers, and runtimes."""
    m = sims["six_sectors"].meta
    return metric_table([
        ("Scenarios (simulated years)", m["n_scenarios"], "count"),
        ("Block size", m["block_size"], "scenarios"),
        ("Seed and spawn key", f"SEED={m['seed']}, key={tuple(m['spawn_key'])} (same as Step 5)", "-"),
        ("Factor model", m["factor_model"], "-"),
        ("Dependence model", m["copula"], "-"),
        ("Shared with Step 5 (common random numbers)",
         "every idiosyncratic eps_i; first independent factor normal u_1 = Step 5's Y (so Z_Energy = Y)", "-"),
        ("Not shared", "u_2..u_6, hence the other five sector factors", "-"),
        ("Simulation runtime, six-sector book", m["runtime_seconds"], "seconds"),
        ("Bootstrap resamples (paired with Step 5)", N_BOOTSTRAP, "count"),
    ])


def compute_tables(data: PortfolioData, sims: dict[str, SimulationResult], paired: np.ndarray) -> dict[str, pd.DataFrame]:
    """Compute every Step 6 table (analysis units)."""
    loans = data.loans
    book = s5.actual_portfolio(loans)
    c = data.correlations.loc[list(book.sector_names), list(book.sector_names)].to_numpy(float)
    sim6 = sims["six_sectors"]
    measures6 = s5.risk_measures_table(sim6, float(loans["ead"].sum()), paired[:, 1, :])
    ec, diff = comparison_tables(data, sims, measures6, paired)
    six, one = implied_correlation(book, c), implied_correlation(book, np.ones_like(c))
    standalone = standalone_sector_ec(sims, book)
    point = lambda s: pd.Series(rm.tail_statistics(s.total_loss, ALPHA), index=["el", "var", "es", "ec"])  # noqa: E731
    tables = correlation_tables(data.correlations.loc[list(book.sector_names), list(book.sector_names)], sim6.factors)
    tables.update({
        "risk_measures": measures6,
        "ec_comparison": ec,
        "step5_vs_step6": diff,
        "implied_correlation_six_sectors": six,
        "implied_correlation_one_factor": one,
        "implied_correlation_summary": implied_correlation_summary(book, six, one),
        "tail_sector_drivers": tail_sector_drivers(sims, book),
        "standalone_sector_ec": standalone,
        "diversification": diversification_table(standalone, point(sims["one_factor"]), point(sim6)),
        "tail_large_loans": tail_large_loans_comparison(sims),
        "tail_large_loans_detail": tail_large_loans_detail(sims, loans),
        "settings": settings_table(sims),
    })
    return tables


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_STEP5_STYLE = {"color": plotting.NEUTRAL_LIGHT, "linestyle": "--"}
_STEP6_STYLE = {"color": plotting.NEUTRAL, "linestyle": "-"}


def fig_loss_tail_comparison(sims: dict[str, SimulationResult]) -> Figure:
    """Tail of the loss distribution, one factor vs six sectors: histogram (left) and exceedance probability (right)."""
    x5, x6 = sims["one_factor"].total_loss / _M, sims["six_sectors"].total_loss / _M
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2))
    lo = 20.0
    edges = np.arange(lo, max(x5.max(), x6.max()) + 1.0, 1.0)
    for x, label, st in ((x5, "One factor (Step 5)", _STEP5_STYLE), (x6, "Six sectors (Step 6)", _STEP6_STYLE)):
        ax1.hist(x[x >= lo], bins=edges, histtype="step", linewidth=1.8, label=label, **st)
    ax1.set_yscale("log")
    ax1.set_xlim(lo, 120)
    ax1.set_xlabel("Annual credit loss (EUR M)")
    ax1.set_ylabel("Number of years out of 1,000,000 (log scale)")
    ax1.set_title(f"Years with losses above EUR {lo:g} M (bins of EUR 1 M)", fontsize=11)
    ax1.legend(loc="upper right")
    for x, label, st, off, ha in ((x5, "One factor (Step 5)", _STEP5_STYLE, (6, 6), "left"),
                                  (x6, "Six sectors (Step 6)", _STEP6_STYLE, (-8, -26), "right")):
        xs = np.sort(x)
        surv = 1.0 - np.arange(1, xs.size + 1) / xs.size
        keep = (surv > 0) & (xs >= 5)
        ax2.plot(xs[keep], surv[keep], linewidth=2.0, label=label, **st)
        var = rm.weighted_var(x, ALPHA)
        ax2.plot([var], [1 - ALPHA], marker="o", color=st["color"], markersize=7, zorder=5)
        ax2.annotate(f"VaR 99.9%\nEUR {var:.1f} M", xy=(var, 1 - ALPHA), xytext=off, textcoords="offset points",
                     ha=ha, fontsize=8, color=plotting.TEXT_PRIMARY)
    ax2.axhline(1 - ALPHA, color=plotting.GRID, linewidth=1.0)
    ax2.set_yscale("log")
    ax2.set_xlim(5, 120)
    ax2.set_ylim(1e-6, 0.3)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax2.set_xlabel("Annual credit loss x (EUR M)")
    ax2.set_ylabel("Probability the loss exceeds x (log scale)")
    ax2.set_title("Exceedance probability", fontsize=11)
    ax2.legend(loc="upper right")
    fig.suptitle("Separate sector economies thin the tail: one factor vs six correlated sectors",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    plotting.add_source_note(fig, "Monte Carlo, 1,000,000 years each, common random numbers; own calculations.")
    return fig


def fig_ec_comparison(ec: pd.DataFrame) -> Figure:
    """EC under the four measures, with 95% intervals and the Board budget."""
    t = ec[ec["measure"] != "Board capital budget"]
    budget = float(ec.loc[ec["measure"] == "Board capital budget", "capital_eur"].iloc[0]) / _M
    labels = ["Analytic formula\none factor (Step 4)", "Monte Carlo\none factor (Step 5)", "Monte Carlo\nsix sectors (Step 6)",
              "Regulatory capital\nBasel IRB (Step 3)"]
    colors = [plotting.NEUTRAL_LIGHT, "#7f7f7f", plotting.NEUTRAL, plotting.EAD_REFERENCE_COLOR]
    v = t["capital_eur"].to_numpy() / _M
    lo, hi = t["ci95_low_eur"].to_numpy() / _M, t["ci95_high_eur"].to_numpy() / _M
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    y = np.arange(len(v))[::-1]
    ax.barh(y, v, color=colors, height=0.6)
    for yi, vi, l, h in zip(y, v, lo, hi):
        right = vi
        if np.isfinite(l):
            ax.errorbar(vi, yi, xerr=[[vi - l], [h - vi]], color=plotting.TEXT_PRIMARY, capsize=5, linewidth=1.2)
            right = h
        ax.annotate(f"EUR {vi:.1f} M ({100 * vi / budget:.0f}% of budget)", xy=(right, yi), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.axvline(budget, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax.annotate(f"Board budget\nEUR {budget:.0f} M", xy=(budget, 1.0), xycoords=("data", "axes fraction"), xytext=(-4, -2),
                textcoords="offset points", ha="right", va="top", fontsize=8, color=plotting.TEXT_PRIMARY)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, v.max() * 1.45)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:g}"))
    ax.set_xlabel("Capital (EUR M)")
    ax.grid(axis="y", visible=False)
    ax.set_title("How big a cushion? Economic capital under each view, against the Board budget")
    plotting.add_source_note(fig, "Economic capital = VaR 99.9% - EL; bars show 95% intervals for simulated values; own calculations.")
    return fig


def fig_implied_correlation(six: pd.DataFrame, one: pd.DataFrame) -> Figure:
    """Heatmaps of the average implied asset correlation between sectors: one factor vs six sectors."""
    vmax = float(max(six.to_numpy().max(), one.to_numpy().max()))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    for ax, m, title in ((axes[0], one, "One factor (Step 5): C_st = 1"),
                         (axes[1], six, "Six sectors (Step 6): C_st from the data")):
        im = ax.imshow(m.to_numpy(), cmap=plotting.SEQUENTIAL_CMAP, vmin=0, vmax=vmax)
        ax.set_xticks(range(len(m.columns)), m.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(m.index)), m.index if ax is axes[0] else [""] * len(m.index))
        ax.grid(False)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                val = m.iat[i, j]
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if val > 0.6 * vmax else plotting.TEXT_PRIMARY)
        ax.set_title(title, fontsize=11)
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("Implied asset correlation (%)")
    fig.suptitle("Two loans in different sectors move together less than the one-factor model assumes",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    plotting.add_source_note(fig, "Implied asset correlation √(ρ_i ρ_j)·C_st, averaged over pairs of distinct loans; own calculations.")
    return fig


def fig_tail_sector_drivers(drivers: pd.DataFrame) -> Figure:
    """Average sector factor in the worst 0.1% of years (left) and each sector's share of the tail loss (right)."""
    d = drivers.iloc[::-1]
    y = np.arange(len(d))
    colors = [plotting.sector_color(s) for s in d.index]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    ax1.barh(y, d["step6_mean_sector_factor_in_tail"], color=colors, height=0.6)
    y5 = float(d["step5_mean_economy_y_in_tail"].iloc[0])
    ax1.axvline(y5, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax1.annotate(f"Step 5: the single\neconomy averages\n{y5:.2f} in its\ntail years", xy=(y5, 1.0),
                 xycoords=("data", "axes fraction"), xytext=(-5, -2), textcoords="offset points", ha="right", va="top",
                 fontsize=8, color=plotting.TEXT_PRIMARY)
    for yi, v in zip(y, d["step6_mean_sector_factor_in_tail"]):
        ax1.annotate(f"{v:.2f}", xy=(v, yi), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                     fontsize=8, color=plotting.TEXT_PRIMARY)
    ax1.set_xlim(min(y5, d["step6_mean_sector_factor_in_tail"].min()) * 1.45, 0)
    ax1.set_yticks(y, d.index)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Average sector factor Z_s in the worst 0.1% of years")
    ax1.set_title("How bad is each sector's economy in the tail years?", fontsize=11)
    ax2.barh(y + 0.2, d["step5_share_of_tail_loss_pct"], height=0.38, color=plotting.EAD_REFERENCE_COLOR)
    ax2.barh(y - 0.2, d["step6_share_of_tail_loss_pct"], height=0.38, color=colors)
    for yi, (_, r) in zip(y, d.iterrows()):
        ax2.annotate(f"{r['step5_share_of_tail_loss_pct']:.1f}%", xy=(r["step5_share_of_tail_loss_pct"], yi + 0.2),
                     xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=plotting.TEXT_SECONDARY)
        ax2.annotate(f"{r['step6_share_of_tail_loss_pct']:.1f}%", xy=(r["step6_share_of_tail_loss_pct"], yi - 0.2),
                     xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, fontweight="bold",
                     color=plotting.TEXT_PRIMARY)
    ax2.set_xlim(0, d[["step5_share_of_tail_loss_pct", "step6_share_of_tail_loss_pct"]].to_numpy().max() * 1.25)
    ax2.xaxis.set_major_formatter(plotting.percent_formatter())
    ax2.set_xlabel("Share of the loss in the worst 0.1% of years")
    ax2.set_title("Who causes the tail loss?", fontsize=11)
    ax2.grid(axis="y", visible=False)
    ax2.legend(handles=[Patch(color=plotting.EAD_REFERENCE_COLOR, label="One factor (Step 5)"),
                        Patch(color=plotting.NEUTRAL, label="Six sectors (Step 6), sector colour")], loc="lower right")
    fig.suptitle("In the worst years not every sector is in crisis at once", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    plotting.add_source_note(fig, "Worst 0.1% = the 1,000 years with the largest portfolio loss in each simulation; own calculations.")
    return fig


def fig_diversification(standalone: pd.DataFrame, diversification: pd.DataFrame) -> Figure:
    """Sum of stand-alone sector ECs (stacked) vs portfolio EC under each model, with the budget."""
    sectors = [s for s in standalone.index if s != "Sum of sectors"]
    vals = standalone.loc[sectors, "step6_standalone_ec_eur"].to_numpy() / _M
    dv = diversification.set_index("metric")["value"]
    ec5, ec6 = float(dv["Portfolio EC, one factor (Step 5)"]), float(dv["Portfolio EC, six sectors (Step 6)"])
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    left = 0.0
    for s, v in zip(sectors, vals):
        ax.barh(2, v, left=left, color=plotting.sector_color(s), height=0.6, edgecolor="white", linewidth=2)
        ax.text(left + v / 2, 2, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white")
        left += v
    ax.annotate(f"EUR {left:.1f} M", xy=(left, 2), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                color=plotting.TEXT_PRIMARY)
    for yi, v, lab in ((1, ec5, "one factor"), (0, ec6, "six sectors")):
        ax.barh(yi, v, color="#7f7f7f" if yi == 1 else plotting.NEUTRAL, height=0.6)
        ax.annotate(f"EUR {v:.1f} M  ({100 * v / left:.0f}% of the sum; benefit {100 * (1 - v / left):.0f}%)", xy=(v, yi),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    budget = config.POLICY.capital_budget_eur / _M
    ax.axvline(budget, color=plotting.TEXT_PRIMARY, linestyle=":", linewidth=1.4)
    ax.annotate(f"Board budget EUR {budget:.0f} M", xy=(budget, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", va="top", fontsize=8, color=plotting.TEXT_PRIMARY)
    ax.legend(handles=[Patch(color=plotting.sector_color(sec), label=sec) for sec in sectors], loc="upper left",
              bbox_to_anchor=(1.01, 1.0), fontsize=8, title="Stand-alone EC\nby sector (EUR M)", title_fontsize=8)
    ax.set_yticks([2, 1, 0], ["Sum of stand-alone\nsector ECs", "Portfolio EC,\none factor (Step 5)",
                              "Portfolio EC,\nsix sectors (Step 6)"])
    ax.set_xlim(0, left * 1.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:g}"))
    ax.set_xlabel("Economic capital (EUR M)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Diversification: the portfolio needs less than the sum of its sectors")
    plotting.add_source_note(fig, "Stand-alone EC of a sector = VaR 99.9% - EL of that sector's own losses; own calculations.")
    return fig


def make_figures(sims: dict[str, SimulationResult], tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Build every Step 6 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "loss_tail_comparison": fig_loss_tail_comparison(sims),
            "ec_comparison": fig_ec_comparison(tables["ec_comparison"]),
            "implied_correlation": fig_implied_correlation(tables["implied_correlation_six_sectors"],
                                                           tables["implied_correlation_one_factor"]),
            "tail_sector_drivers": fig_tail_sector_drivers(tables["tail_sector_drivers"]),
            "diversification": fig_diversification(tables["standalone_sector_ec"], tables["diversification"]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False,
        force_simulation: bool = False) -> Step06Results:
    """Run Step 6 end to end (arguments as in :func:`bc4.steps.step05_monte_carlo.run`)."""
    data = data if data is not None else load_data()
    sims, cached = run_simulations(data, force=force_simulation, write_cache=save)
    paired = rm.bootstrap_tail_statistics_paired([sims["one_factor"].total_loss, sims["six_sectors"].total_loss],
                                                 ALPHA, N_BOOTSTRAP, rng_stream(*BOOTSTRAP_KEY))
    tables = compute_tables(data, sims, paired)
    figures = make_figures(sims, tables)
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step06Results(data=data, tables=tables, figures=figures, simulations=sims, from_cache=cached)

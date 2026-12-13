"""Step 4 - Where the formula comes from (Vasicek one-factor model).

(a) Conditional PD of the statement's example loan in three economies, and
the check against the Basel bracket of Step 3. (b) The Vasicek default-rate
distribution of a homogeneous portfolio for several correlations, with a
loan-level Monte Carlo check. (c) The bank's analytic (ASRF) 99.9% VaR and
economic capital under our own economic model (estimated PDs, Basel rho from
the estimated PD, one-year default mode), reconciled with Step 3's
regulatory capital. Called by ``pipeline.py`` and ``notebooks/04_vasicek.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm

from bc4 import basel as bs
from bc4 import config, plotting
from bc4 import risk_measures as rm
from bc4 import vasicek as vs
from bc4.data import PortfolioData, load_data
from bc4.expected_loss import expected_loss
from bc4.reporting import metric_table, save_table
from bc4.utils import aggregate_with_total, rng_stream, sort_groups, weighted_average

STEP: str = "step04"

#: Loan-level / small-amount tables saved in EUR rather than EUR M.
EUR_PRECISION_TABLES: frozenset[str] = frozenset({"analytic_var", "loan_analytic_var", "reconciliation_waterfall"})

#: (a) The statement's example loan: PD 1%, rho from the Basel function (19.3%).
EXAMPLE_PD: float = 0.01
#: (a) Economies: label and value of the systematic factor ``y``.
ECONOMIES: tuple[tuple[str, float], ...] = (
    ("Normal economy", 0.0),
    ("Recession", -2.0),
    ("1-in-1,000 economy (statement, y rounded)", -3.09),
    ("1-in-1,000 economy (exact y* = N^-1(0.001))", vs.worst_economy(config.REGULATORY_CONFIDENCE_LEVEL)),
)
#: Tolerance for "approximately 14%" in the statement (percentage points).
STATEMENT_TOLERANCE_PCT: float = 0.05
STATEMENT_STRESSED_PD_PCT: float = 14.0

#: (b) Homogeneous portfolio.
HOMOGENEOUS_PD: float = 0.01
RHO_CASES: tuple[float, ...] = (0.05, 0.12, 0.24)
SUMMARY_QUANTILES: tuple[float, ...] = (0.5, 0.99, 0.999)
RHO_GRID: np.ndarray = np.round(np.arange(0.01, 0.4001, 0.005), 4)

#: Monte Carlo check of (b).
MC_RHO: float = 0.12
MC_LOANS: int = 10_000
MC_YEARS: int = 50_000
MC_STREAM: tuple[int, ...] = (4, 0)

#: Line styles of the rho cases (ordinal neutral ramp + dash pattern; no sector hue).
RHO_STYLES: dict[float, tuple[str, str]] = {0.05: ("#9a9a9a", ":"), 0.12: ("#5e5e5e", "--"), 0.24: (plotting.TEXT_PRIMARY, "-")}

#: Economic model with the estimated PD and M as given (reconciliation only).
ESTIMATED_PD_M_AS_GIVEN = bs.IRBAssumptions(pd_floor=0.0, maturity_floor=None, maturity_cap=None,
                                            label="Estimated PD, M as given")


@dataclass
class Step04Results:
    """All Step 4 outputs (tables in analysis units, figures, MC sample)."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    mc_default_rates: np.ndarray | None = None


# ---------------------------------------------------------------------------
# (a) Conditional PD of the example loan
# ---------------------------------------------------------------------------


def example_rho() -> float:
    """Basel asset correlation of a PD-1% loan (19.28%)."""
    return float(bs.asset_correlation(EXAMPLE_PD))


def conditional_pd_example() -> pd.DataFrame:
    """Conditional PD of the PD-1% loan in each economy of :data:`ECONOMIES`."""
    rho = example_rho()
    rows = []
    for label, y in ECONOMIES:
        p_y = float(norm.cdf(y))
        cpd = float(vs.conditional_pd(EXAMPLE_PD, rho, y))
        rows.append({
            "economy": label,
            "y": y,
            "prob_economy_this_bad_or_worse_pct": 100.0 * p_y,
            "return_period_years": 1.0 / p_y,
            "pd_pct": 100.0 * EXAMPLE_PD,
            "rho_pct": 100.0 * rho,
            "conditional_pd_pct": 100.0 * cpd,
            "multiplier_vs_pd_x": cpd / EXAMPLE_PD,
        })
    return pd.DataFrame(rows)


def basel_bracket_check() -> pd.DataFrame:
    """Conditional PD at ``y*`` vs the Basel bracket, computed three independent ways."""
    rho = example_rho()
    q = config.REGULATORY_CONFIDENCE_LEVEL
    conditional = float(vs.conditional_pd(EXAMPLE_PD, rho, vs.worst_economy(q)))
    written_out = float(norm.cdf((norm.ppf(EXAMPLE_PD) + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1.0 - rho)))
    example = pd.DataFrame([{"case": "Statement worked example", "pd": EXAMPLE_PD, "lgd": 0.45, "maturity": 2.5,
                             "ead": 1_000_000.0}])
    step3 = float(bs.k_anatomy(example, bs.HEADLINE)["stressed_pd_pct"].iloc[0]) / 100.0
    rows = [
        ("Vasicek conditional PD at y* = N^-1(0.001)", conditional, 1e-12),
        ("Basel bracket N((N^-1(PD) + sqrt(rho) N^-1(0.999)) / sqrt(1 - rho)), written out", written_out, 1e-12),
        ("Step 3 K anatomy, statement worked example (stressed PD)", step3, 1e-12),
        ("Case statement (approx. 14%)", STATEMENT_STRESSED_PD_PCT / 100.0, STATEMENT_TOLERANCE_PCT / 100.0),
    ]
    return pd.DataFrame([{
        "source": src,
        "value_pct": 100.0 * v,
        "abs_diff_vs_conditional_pct": 100.0 * abs(v - conditional),
        "tolerance_pct": 100.0 * tol,
        "matches": bool(abs(v - conditional) <= tol),
    } for src, v, tol in rows])


# ---------------------------------------------------------------------------
# (b) Default-rate distribution of a homogeneous portfolio
# ---------------------------------------------------------------------------


def default_rate_quantiles_table() -> pd.DataFrame:
    """Mean, std, median, 99% and 99.9% quantiles of the default rate for :data:`RHO_CASES`."""
    return vs.default_rate_summary(HOMOGENEOUS_PD, RHO_CASES, SUMMARY_QUANTILES)


def q999_vs_rho_table() -> pd.DataFrame:
    """99.9% default rate (PD 1%) on a grid of rho from 1% to 40%."""
    q = config.REGULATORY_CONFIDENCE_LEVEL
    rate = vs.default_rate_quantile(q, HOMOGENEOUS_PD, RHO_GRID)
    return pd.DataFrame({"rho_pct": 100.0 * RHO_GRID, "q99_9_default_rate_pct": 100.0 * rate,
                         "multiplier_vs_pd_x": rate / HOMOGENEOUS_PD})


def simulate_mc_check() -> np.ndarray:
    """Loan-level simulation of the homogeneous portfolio (fixed stream :data:`MC_STREAM`)."""
    return vs.simulate_default_rates(HOMOGENEOUS_PD, MC_RHO, MC_LOANS, MC_YEARS, rng_stream(*MC_STREAM))


def ks_distance(rates: np.ndarray, pd_: float, rho: float, n_loans: int) -> float:
    """Kolmogorov-Smirnov distance between the simulated rates and the Vasicek CDF.

    Simulated rates are multiples of ``1 / n_loans``; both CDFs are compared
    midway between those values (continuity correction), so the discreteness
    of a finite portfolio does not inflate the distance.
    """
    grid = (np.arange(0, n_loans) + 0.5) / n_loans
    ecdf = np.searchsorted(np.sort(rates), grid, side="right") / rates.size
    return float(np.max(np.abs(ecdf - vs.default_rate_cdf(grid, pd_, rho))))


def mc_check_table(rates: np.ndarray) -> pd.DataFrame:
    """Simulated vs analytic mean, std and quantiles, with 95% Monte Carlo intervals."""
    x = np.sort(rates)
    n = x.size
    rows = [{
        "statistic": "Mean",
        "analytic_pct": 100.0 * HOMOGENEOUS_PD,
        "simulated_pct": 100.0 * x.mean(),
        "ci95_low_pct": 100.0 * (x.mean() - rm.Z95 * x.std(ddof=1) / np.sqrt(n)),
        "ci95_high_pct": 100.0 * (x.mean() + rm.Z95 * x.std(ddof=1) / np.sqrt(n)),
    }, {
        "statistic": "Standard deviation",
        "analytic_pct": 100.0 * vs.default_rate_std(HOMOGENEOUS_PD, MC_RHO),
        "simulated_pct": 100.0 * x.std(ddof=1),
        "ci95_low_pct": np.nan,
        "ci95_high_pct": np.nan,
    }]
    for q in SUMMARY_QUANTILES:
        lo, hi = rm.quantile_ci(x, q, assume_sorted=True)
        rows.append({
            "statistic": f"{q:.1%} quantile" if q != 0.5 else "Median",
            "analytic_pct": 100.0 * float(vs.default_rate_quantile(q, HOMOGENEOUS_PD, MC_RHO)),
            "simulated_pct": 100.0 * rm.weighted_var(x, q),
            "ci95_low_pct": 100.0 * lo,
            "ci95_high_pct": 100.0 * hi,
        })
    out = pd.DataFrame(rows)
    out["diff_pct"] = out["simulated_pct"] - out["analytic_pct"]
    has_ci = out["ci95_low_pct"].notna()
    out["analytic_within_ci95"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[has_ci, "analytic_within_ci95"] = (
        (out.loc[has_ci, "analytic_pct"] >= out.loc[has_ci, "ci95_low_pct"])
        & (out.loc[has_ci, "analytic_pct"] <= out.loc[has_ci, "ci95_high_pct"])
    )
    return out


def mc_settings_table(rates: np.ndarray) -> pd.DataFrame:
    """Settings of the Monte Carlo check and its goodness-of-fit summary."""
    ks = ks_distance(rates, HOMOGENEOUS_PD, MC_RHO, MC_LOANS)
    ks_crit = 1.358 / np.sqrt(rates.size)
    # With n loans, given Y the default count is Binomial(n, PD(Y)): the
    # variance gains E[PD(Y)(1 - PD(Y))] / n on top of the Vasicek variance.
    var_inf = vs.default_rate_std(HOMOGENEOUS_PD, MC_RHO) ** 2
    var_finite = var_inf + (HOMOGENEOUS_PD - HOMOGENEOUS_PD**2 - var_inf) / MC_LOANS
    return metric_table([
        ("PD of every loan", 100.0 * HOMOGENEOUS_PD, "%"),
        ("Asset correlation rho", 100.0 * MC_RHO, "%"),
        ("Loans in the portfolio", MC_LOANS, "count"),
        ("Simulated years", rates.size, "count"),
        ("Random stream (SeedSequence spawn key)", f"SEED={config.SEED}, key={MC_STREAM}", "-"),
        ("Std of the default rate, Vasicek (infinitely many loans)", 100.0 * np.sqrt(var_inf), "%"),
        (f"Std expected with {MC_LOANS:,} loans (Vasicek + binomial noise)", 100.0 * np.sqrt(var_finite), "%"),
        ("Std of the simulated default rates", 100.0 * rates.std(ddof=1), "%"),
        ("Kolmogorov-Smirnov distance to the Vasicek CDF", ks, "-"),
        ("KS 5% critical value, 1.358 / sqrt(years)", ks_crit, "-"),
        ("Years with default rate above the analytic 99.9% quantile",
         int((rates > vs.default_rate_quantile(0.999, HOMOGENEOUS_PD, MC_RHO)).sum()), "count"),
        ("  expected under the model (0.1% of years)", 0.001 * rates.size, "count"),
    ])


# ---------------------------------------------------------------------------
# (c) Analytic VaR and economic capital of the bank
# ---------------------------------------------------------------------------


def loan_analytic_var(loans: pd.DataFrame, confidence_level: float = config.POLICY.confidence_level) -> pd.DataFrame:
    """Per-loan ASRF loss quantile under our economic model.

    Estimated PD (no regulatory floor), Basel rho computed from that PD, no
    maturity adjustment (one-year default mode).

    Returns
    -------
    pandas.DataFrame
        ``loan_id``, ``sector``, ``rating_grade``, ``ead_eur``, ``lgd``, ``pd``,
        ``rho``, ``stressed_pd`` (= PD_i(y*)), ``analytic_var_eur``
        (= EAD LGD PD_i(y*)), ``el_eur`` and ``analytic_ec_eur``.
    """
    pd_ = loans["pd"].to_numpy(float)
    rho = bs.asset_correlation(pd_)
    spd = vs.stressed_pd(pd_, rho, confidence_level)
    var = vs.asrf_conditional_loss(loans["ead"], loans["lgd"], pd_, rho, confidence_level)
    el = expected_loss(loans).to_numpy(float)
    return pd.DataFrame({
        "loan_id": loans["loan_id"].to_numpy(),
        "sector": loans["sector"].to_numpy(),
        "rating_grade": loans["rating_grade"].to_numpy(),
        "ead_eur": loans["ead"].to_numpy(float),
        "lgd": loans["lgd"].to_numpy(float),
        "pd": pd_,
        "rho": rho,
        "stressed_pd": spd,
        "analytic_var_eur": var,
        "el_eur": el,
        "analytic_ec_eur": var - el,
    }, index=loans.index)


def analytic_var_summary(loans: pd.DataFrame, confidence_level: float = config.POLICY.confidence_level) -> pd.DataFrame:
    """Total EAD, analytic VaR, EL and analytic EC (EUR and % of EAD), the table Step 5 reads."""
    lv = loan_analytic_var(loans, confidence_level)
    ead = lv["ead_eur"].sum()
    items = [
        ("total_ead", "Total exposure at default", ead),
        ("analytic_var", f"Analytic (ASRF) loss quantile at {confidence_level:.1%}", lv["analytic_var_eur"].sum()),
        ("expected_loss", "Expected loss (Step 2)", lv["el_eur"].sum()),
        ("analytic_ec", "Analytic economic capital = VaR - EL", lv["analytic_ec_eur"].sum()),
    ]
    return pd.DataFrame([{"key": k, "measure": m, "amount_eur": float(v), "share_of_ead_pct": 100.0 * v / ead,
                          "confidence_level_pct": 100.0 * confidence_level} for k, m, v in items])


def load_saved_analytic_var(tables_dir: Path = config.TABLES_DIR) -> dict[str, float]:
    """Read ``step04_analytic_var.csv`` (written by the pipeline) as ``key -> amount in EUR``."""
    path = tables_dir / f"{STEP}_analytic_var.csv"
    tbl = pd.read_csv(path)
    return dict(zip(tbl["key"], tbl["amount_eur"].astype(float), strict=True))


def analytic_var_by_sector(loans: pd.DataFrame) -> pd.DataFrame:
    """Each sector's contribution to the analytic VaR and EC, next to its Step 3 regulatory capital."""
    lv = loan_analytic_var(loans)
    lv["regulatory_capital_eur"] = bs.irb_capital(loans, bs.HEADLINE)["capital_eur"].to_numpy()
    tot = lv[["ead_eur", "analytic_var_eur", "analytic_ec_eur"]].sum()

    def row(g: pd.DataFrame) -> dict[str, float]:
        ead, var, ec, reg = g["ead_eur"].sum(), g["analytic_var_eur"].sum(), g["analytic_ec_eur"].sum(), g["regulatory_capital_eur"].sum()
        return {
            "n_loans": len(g),
            "ead_eur": ead,
            "ead_share_pct": 100.0 * ead / tot["ead_eur"],
            "pd_ead_weighted_pct": 100.0 * weighted_average(g["pd"], g["ead_eur"]),
            "rho_ead_weighted_pct": 100.0 * weighted_average(g["rho"], g["ead_eur"]),
            "stressed_pd_ead_weighted_pct": 100.0 * weighted_average(g["stressed_pd"], g["ead_eur"]),
            "analytic_var_eur": var,
            "var_share_pct": 100.0 * var / tot["analytic_var_eur"],
            "el_eur": g["el_eur"].sum(),
            "analytic_ec_eur": ec,
            "ec_share_pct": 100.0 * ec / tot["analytic_ec_eur"],
            "ec_rate_pct": 100.0 * ec / ead,
            "ec_to_ead_share_ratio": (ec / tot["analytic_ec_eur"]) / (ead / tot["ead_eur"]),
            "regulatory_capital_eur": reg,
            "ec_to_regulatory_capital_pct": 100.0 * ec / reg,
        }

    return sort_groups(aggregate_with_total(lv, "sector", row), "analytic_var_eur")


def reconciliation_waterfall(loans: pd.DataFrame) -> pd.DataFrame:
    """Bridge from analytic EC to Step 3 regulatory capital (EUR).

    Analytic EC equals the Basel formula with estimated PDs and maturity
    factor 1 (M = 1 year). Adding, in order: the maturity adjustment with M as
    given; the statement's 0.03% PD floor; the 0.05% PD floor; the [1, 5]
    maturity bounds (cap), including its interaction with the floor. The
    bridge is evaluated at the regulatory confidence level.
    """
    ec = float(loan_analytic_var(loans, config.REGULATORY_CONFIDENCE_LEVEL)["analytic_ec_eur"].sum())
    caps = {
        "m_given": bs.total_capital(loans, ESTIMATED_PD_M_AS_GIVEN),
        "statement": bs.total_capital(loans, bs.STATEMENT),
        "floor": bs.total_capital(loans, bs.FLOOR_ONLY),
        "headline": bs.total_capital(loans, bs.HEADLINE),
    }
    n_stmt = int((loans["pd"] < config.STATEMENT_PD_FLOOR).sum())
    n_reg = int((loans["pd"] < config.REGULATORY_PD_FLOOR).sum())
    n_cap = int((loans["maturity"] > config.MATURITY_CAP_YEARS).sum())
    steps = [
        ("Analytic EC: estimated PD, Basel rho, one year, no maturity factor", ec, ec),
        (f"+ Maturity adjustment, M as given ({loans['maturity'].min():g}-{loans['maturity'].max():g} years)",
         caps["m_given"] - ec, caps["m_given"]),
        (f"+ PD floor 0.03% (case statement; {n_stmt} loans below it)", caps["statement"] - caps["m_given"], caps["statement"]),
        ("= Regulatory capital, case-statement assumptions (Step 3 (a))", caps["statement"], caps["statement"]),
        (f"+ PD floor 0.03% -> 0.05% ({n_reg} loans)", caps["floor"] - caps["statement"], caps["floor"]),
        (f"+ Maturity capped at 5 years ({n_cap} loans; incl. interaction with the floor)", caps["headline"] - caps["floor"], caps["headline"]),
        ("= Regulatory capital, headline (Step 3 (d))", caps["headline"], caps["headline"]),
    ]
    out = pd.DataFrame([{"step": s, "amount_eur": a, "cumulative_eur": c} for s, a, c in steps])
    out["share_of_regulatory_capital_pct"] = 100.0 * out["amount_eur"] / caps["headline"]
    return out


def analytic_headline(loans: pd.DataFrame) -> pd.DataFrame:
    """Headline Step 4 metrics (``metric``, ``value``, ``unit``)."""
    m = config.EUR_PER_MILLION
    q = config.POLICY.confidence_level
    lv = loan_analytic_var(loans, q)
    ead, var, el, ec = lv["ead_eur"].sum(), lv["analytic_var_eur"].sum(), lv["el_eur"].sum(), lv["analytic_ec_eur"].sum()
    reg = bs.total_capital(loans, bs.HEADLINE)
    budget = config.POLICY.capital_budget_eur
    return metric_table([
        ("Confidence level", 100.0 * q, "%"),
        ("Worst-case economy y* = N^-1(1 - q)", vs.worst_economy(q), "-"),
        ("Total EAD", ead / m, "EUR M"),
        ("EAD-weighted estimated PD", 100.0 * weighted_average(lv["pd"], lv["ead_eur"]), "%"),
        ("EAD-weighted asset correlation rho", 100.0 * weighted_average(lv["rho"], lv["ead_eur"]), "%"),
        ("EAD-weighted conditional PD at y*", 100.0 * weighted_average(lv["stressed_pd"], lv["ead_eur"]), "%"),
        ("Analytic VaR (ASRF, 99.9%)", var / m, "EUR M"),
        ("  as % of EAD", 100.0 * var / ead, "%"),
        ("Expected loss (Step 2)", el / m, "EUR M"),
        ("  as % of EAD", 100.0 * el / ead, "%"),
        ("Analytic economic capital (VaR - EL)", ec / m, "EUR M"),
        ("  as % of EAD", 100.0 * ec / ead, "%"),
        ("Analytic VaR / expected loss", var / el, "x"),
        ("Regulatory capital (Step 3 headline)", reg / m, "EUR M"),
        ("Analytic EC as % of regulatory capital", 100.0 * ec / reg, "%"),
        ("Board capital budget", budget / m, "EUR M"),
        ("Analytic EC as % of Board budget", 100.0 * ec / budget, "%"),
    ])


def compute_tables(data: PortfolioData, rates: np.ndarray) -> dict[str, pd.DataFrame]:
    """Compute every Step 4 table (analysis units); ``rates`` is the MC sample."""
    loans = data.loans
    return {
        "conditional_pd_example": conditional_pd_example(),
        "basel_bracket_check": basel_bracket_check(),
        "default_rate_quantiles": default_rate_quantiles_table(),
        "q999_vs_rho": q999_vs_rho_table(),
        "mc_check": mc_check_table(rates),
        "mc_settings": mc_settings_table(rates),
        "headline": analytic_headline(loans),
        "analytic_var": analytic_var_summary(loans),
        "analytic_var_by_sector": analytic_var_by_sector(loans),
        "loan_analytic_var": loan_analytic_var(loans),
        "reconciliation_waterfall": reconciliation_waterfall(loans),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _rho_label(rho: float) -> str:
    return f"ρ = {100 * rho:g}%"


def fig_default_rate_distributions() -> Figure:
    """Densities (left) and exceedance probabilities (right) of the default rate, PD 1%."""
    q = config.REGULATORY_CONFIDENCE_LEVEL
    x = np.linspace(1e-5, 0.30, 6000)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2))
    for rho in RHO_CASES:
        color, ls = RHO_STYLES[rho]
        q999 = float(vs.default_rate_quantile(q, HOMOGENEOUS_PD, rho))
        label = f"{_rho_label(rho)}: 99.9% quantile {100 * q999:.1f}%"
        ax1.plot(100 * x, vs.default_rate_pdf(x, HOMOGENEOUS_PD, rho) / 100.0, color=color, linestyle=ls, label=label)
        ax2.plot(100 * x, 1.0 - vs.default_rate_cdf(x, HOMOGENEOUS_PD, rho), color=color, linestyle=ls, label=label)
        ax2.plot([100 * q999], [1 - q], marker="o", color=color, markersize=7, zorder=5)
        ax2.annotate(f"{100 * q999:.1f}%", xy=(100 * q999, 1 - q), xytext=(0, -15), textcoords="offset points",
                     ha="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax1.axvline(100 * HOMOGENEOUS_PD, color=plotting.NEUTRAL_LIGHT, linewidth=1.0)
    ax1.annotate("mean = PD = 1%\nfor every ρ", xy=(100 * HOMOGENEOUS_PD, 0.97), xycoords=("data", "axes fraction"),
                 xytext=(6, 0), textcoords="offset points", va="top", fontsize=8, color=plotting.TEXT_SECONDARY)
    peak_x = x[:2000][np.argmax(vs.default_rate_pdf(x[:2000], HOMOGENEOUS_PD, max(RHO_CASES)))]
    peak = float(vs.default_rate_pdf(peak_x, HOMOGENEOUS_PD, max(RHO_CASES))) / 100.0
    ax1.annotate(f"{_rho_label(max(RHO_CASES))}: density peaks at {peak:.1f} just\nabove 0% (off scale): most years\nare calm, a few are very bad",
                 xy=(0.14, 1.36), xytext=(2.4, 0.9), ha="left", va="top", fontsize=8, color=plotting.TEXT_SECONDARY,
                 arrowprops={"arrowstyle": "->", "color": plotting.TEXT_SECONDARY, "linewidth": 0.8})
    ax1.set_xlim(0, 8)
    ax1.set_ylim(0, 1.4)
    ax1.xaxis.set_major_formatter(plotting.percent_formatter())
    ax1.set_xlabel("Annual default rate of the portfolio")
    ax1.set_ylabel("Probability density (per percentage point)")
    ax1.set_title("Density: same mean, different shape", fontsize=11)
    ax1.legend(loc="upper right")
    ax2.axhline(1 - q, color=plotting.NEUTRAL_LIGHT, linewidth=1.0)
    ax2.annotate("1 year in 1,000", xy=(29.5, 1 - q), xytext=(0, 4), textcoords="offset points", ha="right",
                 fontsize=8, color=plotting.TEXT_SECONDARY)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 1.0)
    ax2.set_xlim(0, 30)
    ax2.xaxis.set_major_formatter(plotting.percent_formatter())
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax2.set_xlabel("Annual default rate of the portfolio")
    ax2.set_ylabel("Probability the default rate exceeds x (log scale)")
    ax2.set_title("Tail: a higher ρ makes the bad years much worse", fontsize=11)
    fig.suptitle(f"Vasicek default-rate distribution, homogeneous portfolio with PD {100 * HOMOGENEOUS_PD:g}%",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.subplots_adjust(wspace=0.3)
    plotting.add_source_note(fig, "Vasicek (2002) limiting distribution, infinitely granular portfolio; own calculations.")
    return fig


def fig_q999_vs_rho() -> Figure:
    """99.9% default rate as a function of rho (PD 1%)."""
    q = config.REGULATORY_CONFIDENCE_LEVEL
    tbl = q999_vs_rho_table()
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.axvspan(100 * bs.RHO_MIN, 100 * bs.RHO_MAX, color=plotting.EAD_REFERENCE_COLOR, alpha=0.5, linewidth=0)
    ax.annotate("Basel corporate range\n(ρ from 12% to 24%)", xy=(18, 0.97), xycoords=("data", "axes fraction"),
                ha="center", va="top", fontsize=8, color=plotting.TEXT_SECONDARY)
    ax.plot(tbl["rho_pct"], tbl["q99_9_default_rate_pct"], color=plotting.NEUTRAL)
    ax.axhline(100 * HOMOGENEOUS_PD, color=plotting.NEUTRAL_LIGHT, linestyle="--", linewidth=1.2)
    ax.annotate("Average default rate (PD = 1%)", xy=(40, 100 * HOMOGENEOUS_PD), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=8, color=plotting.TEXT_SECONDARY)
    for rho in (*RHO_CASES, example_rho()):
        v = 100.0 * float(vs.default_rate_quantile(q, HOMOGENEOUS_PD, rho))
        ax.plot([100 * rho], [v], marker="o", color=plotting.TEXT_PRIMARY, markersize=7, zorder=5)
        ax.annotate(f"ρ {100 * rho:.1f}%: {v:.1f}%\n({v / (100 * HOMOGENEOUS_PD):.1f}× PD)", xy=(100 * rho, v),
                    xytext=(8, -4), textcoords="offset points", ha="left", va="top", fontsize=8,
                    color=plotting.TEXT_PRIMARY)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(plotting.percent_formatter())
    ax.yaxis.set_major_formatter(plotting.percent_formatter())
    ax.set_xlabel("Asset correlation ρ")
    ax.set_ylabel("Default rate in the 1-in-1,000 year")
    ax.set_title("The more borrowers move together, the worse the 1-in-1,000 year (PD 1%)")
    plotting.add_source_note(fig, "Vasicek 99.9% quantile N((N⁻¹(PD) + √ρ·N⁻¹(0.999)) / √(1 − ρ)); own calculations.")
    return fig


def fig_mc_check(rates: np.ndarray) -> Figure:
    """Simulated default rates vs the Vasicek density (left) and tail (right)."""
    q = config.REGULATORY_CONFIDENCE_LEVEL
    width, xmax = 0.001, 0.08
    edges = np.arange(0.0, xmax + width / 2, width)
    counts, _ = np.histogram(rates, bins=edges)
    dens = counts / (rates.size * width)
    x = np.linspace(1e-5, 0.20, 4000)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2))
    ax1.bar(100 * edges[:-1], dens / 100.0, width=100 * width * 0.9, align="edge", color=plotting.EAD_REFERENCE_COLOR,
            label=f"Simulated: {MC_LOANS:,} loans, {rates.size:,} years")
    ax1.plot(100 * x, vs.default_rate_pdf(x, HOMOGENEOUS_PD, MC_RHO) / 100.0, color=plotting.NEUTRAL,
             label="Vasicek density (infinitely many loans)")
    ax1.set_xlim(0, 100 * xmax)
    ax1.xaxis.set_major_formatter(plotting.percent_formatter())
    ax1.set_xlabel("Annual default rate")
    ax1.set_ylabel("Probability density (per percentage point)")
    ax1.set_title("Body of the distribution", fontsize=11)
    ax1.legend(loc="upper right")
    xs = np.sort(rates)
    surv = 1.0 - np.arange(1, xs.size + 1) / xs.size
    keep = surv > 0
    ax2.step(100 * xs[keep], surv[keep], where="post", color=plotting.NEUTRAL_LIGHT, linewidth=3.0, label="Simulated")
    ax2.plot(100 * x, 1.0 - vs.default_rate_cdf(x, HOMOGENEOUS_PD, MC_RHO), color=plotting.NEUTRAL, label="Vasicek")
    q_an = 100 * float(vs.default_rate_quantile(q, HOMOGENEOUS_PD, MC_RHO))
    q_mc = 100 * rm.weighted_var(rates, q)
    ax2.axhline(1 - q, color=plotting.NEUTRAL_LIGHT, linewidth=1.0, linestyle=":")
    ax2.annotate(f"99.9% quantile:\nanalytic {q_an:.2f}%\nsimulated {q_mc:.2f}%", xy=(19.8, 1 - q), xytext=(0, 5),
                 textcoords="offset points", ha="right", fontsize=8, color=plotting.TEXT_PRIMARY)
    ax2.set_yscale("log")
    ax2.set_ylim(1.0 / rates.size, 1.0)
    ax2.set_xlim(0, 20)
    ax2.xaxis.set_major_formatter(plotting.percent_formatter())
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax2.set_xlabel("Annual default rate")
    ax2.set_ylabel("Probability the default rate exceeds x (log scale)")
    ax2.set_title("Tail of the distribution", fontsize=11)
    ax2.legend(loc="upper right")
    fig.suptitle(f"Monte Carlo check: simulated loan by loan, the default rate follows Vasicek "
                 f"(PD {100 * HOMOGENEOUS_PD:g}%, ρ {100 * MC_RHO:g}%)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.subplots_adjust(wspace=0.3)
    plotting.add_source_note(fig, f"Latent-variable simulation, seed {config.SEED} stream {MC_STREAM}; own calculations.")
    return fig


def fig_analytic_ec_vs_ead_share(by_sector: pd.DataFrame) -> Figure:
    """Share of analytic EC vs share of EAD by sector."""
    tbl = by_sector.drop(index="Portfolio").sort_values("ec_to_ead_share_ratio")
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    plotting.paired_share_bars(ax, list(tbl.index), tbl["ead_share_pct"].to_numpy(), tbl["ec_share_pct"].to_numpy(),
                               [plotting.sector_color(s) for s in tbl.index], tbl["ec_to_ead_share_ratio"].to_numpy())
    ax.set_xlabel("Share of portfolio total (%)")
    ax.set_title("Who uses more analytic economic capital than its size? Share of EC vs share of EAD")
    ax.legend(handles=[Patch(color=plotting.EAD_REFERENCE_COLOR, label="Share of total EAD"),
                       Patch(color=plotting.NEUTRAL, label="Share of analytic EC (sector colour);\n(x ratio) = EC share / EAD share")],
              loc="lower right")
    plotting.add_source_note(fig, "ASRF model at 99.9%: estimated PDs, Basel ρ, one-year horizon; own calculations.")
    return fig


def make_figures(data: PortfolioData, tables: dict[str, pd.DataFrame], rates: np.ndarray) -> dict[str, Figure]:
    """Build every Step 4 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "default_rate_distributions": fig_default_rate_distributions(),
            "q999_vs_rho": fig_q999_vs_rho(),
            "mc_check": fig_mc_check(rates),
            "analytic_ec_vs_ead_share": fig_analytic_ec_vs_ead_share(tables["analytic_var_by_sector"]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False) -> Step04Results:
    """Run Step 4 end to end (see :func:`bc4.steps.step01_portfolio.run` for the arguments)."""
    data = data if data is not None else load_data()
    rates = simulate_mc_check()
    tables = compute_tables(data, rates)
    figures = make_figures(data, tables, rates)
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step04Results(data=data, tables=tables, figures=figures, mc_default_rates=rates)

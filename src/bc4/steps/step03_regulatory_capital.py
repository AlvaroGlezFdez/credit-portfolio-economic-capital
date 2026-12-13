"""Step 3 - The regulator's cushion (Basel IRB formula).

Regulatory capital per loan under the headline assumptions (PD floor 0.05%,
maturity bounded to [1, 5] years), aggregated by sector and grade, with a
reconciliation to the case statement's assumptions. Called by
``pipeline.py`` and ``notebooks/03_regulatory_capital.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from bc4 import basel as bs
from bc4 import config, plotting
from bc4.data import PortfolioData, load_data
from bc4.expected_loss import expected_loss
from bc4.reporting import metric_table, save_table
from bc4.utils import sort_groups

STEP: str = "step03"

#: Loan-level tables saved in EUR rather than EUR M.
EUR_PRECISION_TABLES: frozenset[str] = frozenset({"loan_capital", "k_anatomy"})

#: Illustrative loan used in the curves: unsecured LGD, statement's reference maturity.
CURVE_LGD: float = 0.45
CURVE_MATURITY: float = 2.5
#: PD used for the K-vs-maturity figure: grade 4, the largest grade by EAD.
MATURITY_FIGURE_PD: float = 0.006


@dataclass
class Step03Results:
    """All Step 3 outputs (tables in analysis units, figures)."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def grade_pds(loans: pd.DataFrame) -> pd.Series:
    """The (single) PD of each rating grade, indexed by grade."""
    return loans.groupby("rating_grade")["pd"].first().sort_index()


def anatomy_cases(loans: pd.DataFrame) -> pd.DataFrame:
    """Illustrative loans for the K anatomy.

    One representative loan per grade (grade PD, LGD 45%, M = 2.5, EUR 1 M),
    the statement's worked example, and three actual loans: P0001 (the
    hand-checked loan), and the largest loan P0093 (M = 7, so it shows the cap).
    """
    rows = [{"case": f"Grade {g} (representative)", "pd": p, "lgd": CURVE_LGD, "maturity": CURVE_MATURITY,
             "ead": 1_000_000.0} for g, p in grade_pds(loans).items()]
    rows.append({"case": "Statement worked example", "pd": 0.01, "lgd": 0.45, "maturity": 2.5, "ead": 1_000_000.0})
    for loan_id, label in (("P0001", "P0001 (actual, hand-checked)"), ("P0093", "P0093 (actual, largest loan, M = 7)")):
        r = loans.loc[loans["loan_id"] == loan_id].iloc[0]
        rows.append({"case": label, "pd": r["pd"], "lgd": r["lgd"], "maturity": r["maturity"], "ead": r["ead"]})
    return pd.DataFrame(rows)


def capital_headline(loans: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    """Headline Step 3 metrics as a long table (``metric``, ``value``, ``unit``)."""
    m = config.EUR_PER_MILLION
    irb = bs.irb_capital(loans, bs.HEADLINE)
    ead, rwa, cap = loans["ead"].sum(), irb["rwa_eur"].sum(), irb["capital_eur"].sum()
    el = expected_loss(loans).sum()
    budget = config.POLICY.capital_budget_eur
    sc = scenarios.set_index(scenarios["scenario"].str[:3])
    rows: list[tuple[str, float | str, str]] = [
        ("Total EAD", ead / m, "EUR M"),
        ("Total RWA", rwa / m, "EUR M"),
        ("RWA density (RWA / EAD)", 100.0 * rwa / ead, "%"),
        ("Regulatory capital (8% x RWA)", cap / m, "EUR M"),
        ("Regulatory capital as % of EAD (average K)", 100.0 * cap / ead, "%"),
        ("Expected loss (Step 2, estimated PDs)", el / m, "EUR M"),
        ("Regulatory capital / expected loss", cap / el, "x"),
        ("Board capital budget", budget / m, "EUR M"),
        ("Regulatory capital as % of Board budget", 100.0 * cap / budget, "%"),
        ("Regulatory capital minus Board budget", (cap - budget) / m, "EUR M"),
        ("Regulatory capital, case-statement assumptions", sc.loc["(a)", "capital_eur"] / m, "EUR M"),
        ("Headline minus case-statement capital", sc.loc["(d)", "change_vs_statement_eur"] / m, "EUR M"),
        ("Loans below the 0.05% PD floor", int(sc.loc["(b)", "loans_affected"]), "count"),
        ("  their EAD", sc.loc["(b)", "ead_affected_eur"] / m, "EUR M"),
        ("Loans with maturity outside [1, 5] years", int(sc.loc["(c)", "loans_affected"]), "count"),
        ("  their EAD", sc.loc["(c)", "ead_affected_eur"] / m, "EUR M"),
    ]
    return metric_table(rows)


def sector_reconciliation(loans: pd.DataFrame) -> pd.DataFrame:
    """Capital by sector under statement vs headline assumptions."""
    a = bs.capital_by_group(loans, "sector", bs.STATEMENT)["capital_eur"]
    d = bs.capital_by_group(loans, "sector", bs.HEADLINE)["capital_eur"]
    out = pd.DataFrame({"capital_statement_eur": a, "capital_headline_eur": d})
    out["change_eur"] = out["capital_headline_eur"] - out["capital_statement_eur"]
    out["change_pct"] = 100.0 * out["change_eur"] / out["capital_statement_eur"]
    return out


def grade_table(loans: pd.DataFrame) -> pd.DataFrame:
    """By rating grade: PD, PD_reg, rho, average K, RWA density, capital, shares."""
    tbl = bs.capital_by_group(loans, "rating_grade", bs.HEADLINE)
    cols = ["n_loans", "ead_eur", "ead_share_pct", "pd_ead_weighted_pct", "pd_reg_ead_weighted_pct", "rho_ead_weighted_pct",
            "k_avg_pct", "rwa_density_pct", "rwa_eur", "capital_eur", "capital_share_pct", "capital_to_ead_share_ratio",
            "capital_to_el_x"]
    return tbl[cols].rename(columns={"pd_ead_weighted_pct": "pd_pct", "pd_reg_ead_weighted_pct": "pd_reg_pct",
                                     "rho_ead_weighted_pct": "rho_pct"})


def compute_tables(data: PortfolioData) -> dict[str, pd.DataFrame]:
    """Compute every Step 3 table (analysis units)."""
    loans = data.loans
    scenarios, waterfall = bs.reconciliation(loans)
    return {
        "headline": capital_headline(loans, scenarios),
        "loan_capital": bs.loan_capital_table(loans, bs.HEADLINE),
        "capital_by_sector": sort_groups(bs.capital_by_group(loans, "sector", bs.HEADLINE), "rwa_density_pct"),
        "capital_by_grade": grade_table(loans),
        "reconciliation_scenarios": scenarios,
        "reconciliation_waterfall": waterfall,
        "reconciliation_by_sector": sector_reconciliation(loans),
        "k_anatomy": bs.k_anatomy(anatomy_cases(loans), bs.HEADLINE),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _mark_grades(ax: plt.Axes, pds: pd.Series, values: np.ndarray, fmt: str, floor: float) -> None:
    """Dots and labels at each grade's regulatory PD."""
    for (g, p), v in zip(pds.items(), values):
        p_reg = max(p, floor)
        ax.plot([100.0 * p_reg], [v], marker="o", color=plotting.TEXT_PRIMARY, markersize=7, zorder=5)
        ax.annotate(f"G{g}\n{fmt.format(v)}", xy=(100.0 * p_reg, v), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=plotting.TEXT_PRIMARY)


def _pd_axis(ax: plt.Axes, floor: float) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.025, 22)
    ticks = [0.03, 0.05, 0.1, 0.25, 0.6, 1.5, 4, 10, 20]
    ax.set_xticks(ticks, [f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    ax.axvspan(0.025, 100.0 * floor, color=plotting.EAD_REFERENCE_COLOR, alpha=0.5, linewidth=0)
    ax.annotate(f"PD floored\nat {100 * floor:g}%", xy=(0.0365, 0.5), xycoords=("data", "axes fraction"),
                ha="center", va="center", fontsize=8, color=plotting.TEXT_SECONDARY)
    ax.set_xlabel("Probability of default (log scale)")


def fig_rho_vs_pd(loans: pd.DataFrame) -> Figure:
    """Regulatory asset correlation as a function of PD."""
    floor = bs.HEADLINE.pd_floor
    grid = np.logspace(np.log10(0.00025), np.log10(0.20), 400)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.plot(100.0 * grid, 100.0 * bs.asset_correlation(np.maximum(grid, floor)), color=plotting.NEUTRAL)
    for level, text in ((100 * bs.RHO_MAX, "24% upper bound (safest names)"), (100 * bs.RHO_MIN, "12% lower bound (riskiest names)")):
        ax.axhline(level, color=plotting.NEUTRAL_LIGHT, linestyle=":", linewidth=1.2)
        ax.annotate(text, xy=(20, level), xytext=(0, 4 if level > 18 else -12), textcoords="offset points",
                    ha="right", fontsize=8, color=plotting.TEXT_SECONDARY)
    pds = grade_pds(loans)
    _mark_grades(ax, pds, 100.0 * bs.asset_correlation(np.maximum(pds.to_numpy(), floor)), "{:.1f}%", floor)
    _pd_axis(ax, floor)
    ax.set_ylim(10, 27)
    ax.yaxis.set_major_formatter(plotting.percent_formatter())
    ax.set_ylabel("Asset correlation ρ (%)")
    ax.set_title("The regulator assumes riskier borrowers depend less on the economy")
    plotting.add_source_note(fig, "Basel IRB corporate correlation function (CRE31); dots = Banco Meridian rating grades.")
    return fig


def fig_k_vs_pd(loans: pd.DataFrame) -> Figure:
    """K and expected loss per euro as functions of PD (LGD 45%, M = 2.5)."""
    floor = bs.HEADLINE.pd_floor
    grid = np.logspace(np.log10(0.00025), np.log10(0.20), 400)
    p = np.maximum(grid, floor)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.plot(100.0 * grid, 100.0 * bs.capital_k(p, CURVE_LGD, CURVE_MATURITY), color=plotting.NEUTRAL,
            label="Capital requirement K (unexpected loss at 99.9%, with maturity factor)")
    ax.plot(100.0 * grid, 100.0 * CURVE_LGD * p, color=plotting.NEUTRAL_LIGHT, linestyle="--",
            label="Expected loss PD x LGD (covered by pricing, not capital)")
    pds = grade_pds(loans)
    _mark_grades(ax, pds, 100.0 * bs.capital_k(np.maximum(pds.to_numpy(), floor), CURVE_LGD, CURVE_MATURITY), "{:.1f}%", floor)
    _pd_axis(ax, floor)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(plotting.percent_formatter())
    ax.set_ylabel("Per euro of EAD (%)")
    ax.set_title(f"Capital per euro lent rises with PD (LGD {CURVE_LGD:.0%}, M = {CURVE_MATURITY:g} years)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.08, 1.0))
    plotting.add_source_note(fig, "Basel IRB risk-weight function, headline assumptions; dots = Banco Meridian rating grades.")
    return fig


def fig_capital_vs_ead_share(cap_sector: pd.DataFrame) -> Figure:
    """Share of regulatory capital vs share of EAD by sector."""
    tbl = cap_sector.drop(index="Portfolio").sort_values("capital_to_ead_share_ratio")
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    plotting.paired_share_bars(ax, list(tbl.index), tbl["ead_share_pct"].to_numpy(), tbl["capital_share_pct"].to_numpy(),
                               [plotting.sector_color(s) for s in tbl.index], tbl["capital_to_ead_share_ratio"].to_numpy())
    ax.set_xlabel("Share of portfolio total (%)")
    ax.set_title("Who uses more regulatory capital than its size? Share of capital vs share of EAD")
    ax.legend(handles=[Patch(color=plotting.EAD_REFERENCE_COLOR, label="Share of total EAD"),
                       Patch(color=plotting.NEUTRAL, label="Share of regulatory capital (sector colour);\n(x ratio) = capital share / EAD share")],
              loc="lower right")
    plotting.add_source_note(fig)
    return fig


def fig_k_vs_maturity(loans: pd.DataFrame) -> Figure:
    """K as a function of maturity for a grade-4 loan, uncapped vs bounded to [1, 5]."""
    pd_ = MATURITY_FIGURE_PD
    m_grid = np.linspace(0.25, 7.5, 300)
    lo, hi = bs.HEADLINE.maturity_floor, bs.HEADLINE.maturity_cap
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.axvspan(0.25, lo, color=plotting.EAD_REFERENCE_COLOR, alpha=0.5, linewidth=0)
    ax.axvspan(hi, 7.5, color=plotting.EAD_REFERENCE_COLOR, alpha=0.5, linewidth=0)
    ax.plot(m_grid, 100.0 * bs.capital_k(pd_, CURVE_LGD, m_grid), color=plotting.NEUTRAL_LIGHT, linestyle="--",
            label="Formula with M as given (case statement)")
    ax.plot(m_grid, 100.0 * bs.capital_k(pd_, CURVE_LGD, bs.bounded_maturity(m_grid, lo, hi)), color=plotting.NEUTRAL,
            label=f"M bounded to [{lo:g}, {hi:g}] years (headline)")
    k7_raw, k7_cap = (100.0 * bs.capital_k(pd_, CURVE_LGD, m) for m in (7.0, hi))
    ax.plot([7, 7], [k7_cap, k7_raw], color=plotting.TEXT_PRIMARY, linewidth=1, marker="o", markersize=5)
    ax.annotate(f"M = 7: K {k7_raw:.1f}% \u2192 {k7_cap:.1f}%", xy=(7, (k7_raw + k7_cap) / 2), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="center", fontsize=9, color=plotting.TEXT_PRIMARY,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=6)
    mat = loans.groupby("maturity")["ead"].sum()
    for mm, e in mat.items():
        k = 100.0 * bs.capital_k(pd_, CURVE_LGD, bs.bounded_maturity(mm, lo, hi))
        ax.plot([mm], [k], marker="o", color=plotting.TEXT_PRIMARY, markersize=6, zorder=5)
        ax.annotate(f"{100 * e / loans['ead'].sum():.0f}% of EAD", xy=(mm, k), xytext=(0, -16), textcoords="offset points",
                    ha="center", fontsize=8, color=plotting.TEXT_SECONDARY)
    ax.set_xlim(0.25, 7.5)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(plotting.percent_formatter())
    ax.set_xlabel("Effective maturity M (years); shaded = outside the regulatory bounds")
    ax.set_ylabel("Capital requirement K (% of EAD)")
    ax.set_title(f"Longer loans need more capital, up to the 5-year cap (PD {100 * pd_:g}%, LGD {CURVE_LGD:.0%})")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", color=plotting.TEXT_PRIMARY, linestyle="none", label="Maturities in the book"))
    ax.legend(handles=handles, loc="upper left")
    plotting.add_source_note(fig, "Basel IRB risk-weight function; labels = share of the bank's EAD at each maturity.")
    return fig


def make_figures(data: PortfolioData, tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Build every Step 3 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "rho_vs_pd": fig_rho_vs_pd(data.loans),
            "k_vs_pd": fig_k_vs_pd(data.loans),
            "capital_vs_ead_share": fig_capital_vs_ead_share(tables["capital_by_sector"]),
            "k_vs_maturity": fig_k_vs_maturity(data.loans),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False) -> Step03Results:
    """Run Step 3 end to end (see :func:`bc4.steps.step01_portfolio.run` for the arguments)."""
    data = data if data is not None else load_data()
    tables = compute_tables(data)
    figures = make_figures(data, tables)
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step03Results(data=data, tables=tables, figures=figures)

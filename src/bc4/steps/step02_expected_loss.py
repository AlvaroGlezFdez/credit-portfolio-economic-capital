"""Step 2 - Expected loss.

``EL_i = PD_i * LGD_i * EAD_i`` per loan, aggregated by sector, by rating
grade and in total, plus the economics of each sector before capital
(bridge to Step 9). Called by ``pipeline.py`` and
``notebooks/02_expected_loss.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from bc4 import config, plotting
from bc4 import economics as eco
from bc4 import expected_loss as elm
from bc4.data import PortfolioData, load_data
from bc4.portfolio import concentration_curve, portfolio_headline
from bc4.reporting import save_table
from bc4.utils import sort_groups

STEP: str = "step02"

#: Tables saved with amounts in EUR (not EUR M) because they are loan level.
EUR_PRECISION_TABLES: frozenset[str] = frozenset({"loan_el"})

#: Fill for the EAD-share reference bars in paired-bar charts.
EAD_REFERENCE_COLOR: str = "#d4d4d4"


@dataclass
class Step02Results:
    """All Step 2 outputs (tables in analysis units, figures)."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def el_headline(loans: pd.DataFrame) -> pd.DataFrame:
    """Headline Step 2 metrics as a long table (``metric``, ``value``, ``unit``).

    Includes the reconciliation of total EL with the Step 1 headline figure.
    """
    m = config.EUR_PER_MILLION
    el = elm.expected_loss(loans)
    by_sector = elm.el_by_group(loans, "sector").drop(index="Portfolio")
    large = elm.large_exposure_el(loans).set_index("group")
    top10 = elm.top_el_contributors(loans, n=10)
    step1_el_m = float(portfolio_headline(loans).set_index("metric").loc["Total expected loss (sum PD x LGD x EAD)", "value"])
    high_risk = loans["rating_grade"].isin(config.HIGH_RISK_GRADES)
    ni = eco.net_income(loans)
    rows: list[tuple[str, float | str, str]] = [
        ("Total expected loss", el.sum() / m, "EUR M"),
        ("Total expected loss as % of total EAD", 100.0 * elm.expected_loss_rate(loans), "%"),
        ("Total expected loss as reported in Step 1", step1_el_m, "EUR M"),
        ("Reconciliation difference (Step 2 - Step 1)", el.sum() / m - step1_el_m, "EUR M"),
        ("Sector with the highest EL per euro lent", by_sector["el_rate_pct"].idxmax(), "sector"),
        ("  its EL rate", by_sector["el_rate_pct"].max(), "% of EAD"),
        ("Sector with the highest EL in euros", by_sector["el_eur"].idxmax(), "sector"),
        ("  its EL", by_sector["el_eur"].max() / m, "EUR M"),
        ("Share of total EL in grades 5-7", 100.0 * el[high_risk].sum() / el.sum(), "%"),
        ("Share of total EAD in grades 5-7", 100.0 * loans.loc[high_risk, "ead"].sum() / loans["ead"].sum(), "%"),
        ("Large tickets (EAD >= EUR 20 M): share of EAD", large.iloc[0]["ead_share_pct"], "%"),
        ("Large tickets (EAD >= EUR 20 M): share of EL", large.iloc[0]["el_share_pct"], "%"),
        ("Top 10 EL contributors: share of total EL", top10["cum_el_share_pct"].iloc[-1], "%"),
        ("Annual net income before capital (spread - EL - operating cost)", ni.sum() / m, "EUR M"),
    ]
    return pd.DataFrame(rows, columns=["metric", "value", "unit"])


def el_concentration_curves(loans: pd.DataFrame) -> pd.DataFrame:
    """Cumulative share of EL (loans sorted by EL) next to the EAD curve (sorted by EAD)."""
    el = np.sort(elm.expected_loss(loans).to_numpy())[::-1]
    ead_curve = concentration_curve(loans)
    ead_curve["cum_el_share_pct"] = 100.0 * np.concatenate([[0.0], np.cumsum(el)]) / el.sum()
    return ead_curve


def compute_tables(data: PortfolioData) -> dict[str, pd.DataFrame]:
    """Compute every Step 2 table (analysis units)."""
    loans = data.loans
    return {
        "headline": el_headline(loans),
        "loan_el": pd.concat(
            [elm.loan_el_table(loans), eco.loan_economics(loans).drop(columns="el_eur").reset_index(drop=True)], axis=1
        ),
        "el_by_sector": sort_groups(elm.el_by_group(loans, "sector"), "el_rate_pct"),
        "el_by_grade": elm.el_by_group(loans, "rating_grade"),
        "top10_el": elm.top_el_contributors(loans, n=10),
        "large_exposures": elm.large_exposure_el(loans),
        "sector_economics": sort_groups(eco.economics_by_group(loans, "sector"), "el_of_spread_income_pct"),
        "grade_economics": eco.economics_by_group(loans, "rating_grade"),
        "el_decomposition": elm.el_decomposition(loans, "sector"),
        "el_concentration_curve": el_concentration_curves(loans),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_el_by_sector(el_sector: pd.DataFrame) -> Figure:
    """(a) EL in EUR M and (b) EL per euro lent, by sector, in the same row order."""
    tbl = el_sector.drop(index="Portfolio").sort_values("el_rate_pct")  # highest EL rate on top
    colors = [plotting.sector_color(s) for s in tbl.index]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)

    ax1.barh(tbl.index, tbl["el_eur"], color=colors, height=0.65)
    plotting.label_bars(ax1, [f"{v / 1e6:.2f}  ({s:.0f}%)" for v, s in zip(tbl["el_eur"], tbl["el_share_pct"])])
    ax1.xaxis.set_major_formatter(plotting.eur_m_formatter())
    ax1.set_xlabel("Expected loss (EUR M per year)")
    ax1.set_title("(a) Expected loss in euros (share of total)", pad=18)

    rate_bps = 100.0 * tbl["el_rate_pct"]
    ax2.barh(tbl.index, rate_bps, color=colors, height=0.65)
    plotting.label_bars(ax2, [f"{v:.1f} bps" for v in rate_bps])
    portfolio_bps = 100.0 * el_sector.loc["Portfolio", "el_rate_pct"]
    ax2.axvline(portfolio_bps, color=plotting.TEXT_PRIMARY, linestyle="--", linewidth=1.3)
    ax2.annotate(f"Portfolio {portfolio_bps:.1f} bps", xy=(portfolio_bps, 1.0), xycoords=("data", "axes fraction"),
                 xytext=(4, 2), textcoords="offset points", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax2.set_xlabel("Expected loss per euro lent (bps of EAD per year)")
    ax2.set_title("(b) Expected loss per euro lent", pad=18)
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    plotting.add_source_note(fig)
    return fig


def _paired_share_bars(ax: plt.Axes, labels: list[str], ead_share: np.ndarray, el_share: np.ndarray,
                       el_colors: list[str], ratio: np.ndarray) -> None:
    """Grouped horizontal bars: share of EAD (grey) vs share of EL (coloured), with ratio labels."""
    y = np.arange(len(labels))
    h = 0.38
    ax.barh(y + h / 2, ead_share, height=h, color=EAD_REFERENCE_COLOR, label="Share of total EAD")
    bars = ax.barh(y - h / 2, el_share, height=h, color=el_colors)
    for rect_ead, rect_el, s_ead, s_el, r in zip(ax.containers[0], bars, ead_share, el_share, ratio):
        ax.annotate(f"{s_ead:.1f}%", xy=(rect_ead.get_width(), rect_ead.get_y() + h / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=8, color=plotting.TEXT_SECONDARY)
        ax.annotate(f"{s_el:.1f}%  (x{r:.2f})", xy=(rect_el.get_width(), rect_el.get_y() + h / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=9, color=plotting.TEXT_PRIMARY,
                    fontweight="bold" if r > 1 else "normal")
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plotting.percent_formatter())
    ax.margins(x=0.22)


def fig_el_vs_ead_share(el_sector: pd.DataFrame) -> Figure:
    """Share of EAD vs share of EL by sector; ratio > 1 = loses more than its size suggests."""
    tbl = el_sector.drop(index="Portfolio").sort_values("el_to_ead_share_ratio")
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    _paired_share_bars(ax, list(tbl.index), tbl["ead_share_pct"].to_numpy(), tbl["el_share_pct"].to_numpy(),
                       [plotting.sector_color(s) for s in tbl.index], tbl["el_to_ead_share_ratio"].to_numpy())
    ax.set_xlabel("Share of portfolio total (%)")
    ax.set_title("Who loses more than its size suggests? Share of EL vs share of EAD")
    ax.legend(handles=[Patch(color=EAD_REFERENCE_COLOR, label="Share of total EAD"),
                       Patch(color=plotting.NEUTRAL, label="Share of total EL (sector colour);\n(x ratio) = EL share / EAD share")],
              loc="lower right")
    plotting.add_source_note(fig)
    return fig


def fig_el_by_grade(el_grade: pd.DataFrame) -> Figure:
    """Share of EAD vs share of EL by rating grade."""
    tbl = el_grade.drop(index="Portfolio").iloc[::-1]  # grade 1 on top
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    _paired_share_bars(ax, [f"Grade {g}  (PD {p:g}%)" for g, p in zip(tbl.index, tbl["pd_ead_weighted_pct"])],
                       tbl["ead_share_pct"].to_numpy(), tbl["el_share_pct"].to_numpy(),
                       [plotting.NEUTRAL] * len(tbl), tbl["el_to_ead_share_ratio"].to_numpy())
    ax.set_xlabel("Share of portfolio total (%)")
    ax.set_title("Expected loss is driven by the weaker grades: share of EL vs share of EAD")
    ax.legend(handles=[Patch(color=EAD_REFERENCE_COLOR, label="Share of total EAD"),
                       Patch(color=plotting.NEUTRAL, label="Share of total EL;  (x ratio) = EL share / EAD share")],
              loc="upper right")
    plotting.add_source_note(fig)
    return fig


def fig_sector_economics(econ: pd.DataFrame) -> Figure:
    """Where each euro of spread income goes: EL, operating cost, net income (100% bars)."""
    tbl = econ.sort_values("el_of_spread_income_pct", ascending=True)
    tbl = pd.concat([tbl.drop(index="Portfolio"), tbl.loc[["Portfolio"]]]).iloc[::-1]
    parts = [("el_eur", "Expected loss", plotting.NEUTRAL),
             ("operating_cost_eur", f"Operating cost ({config.POLICY.operating_cost_rate:.2%} of EAD)", "#9a9a9a"),
             ("net_income_eur", "Net income before capital", "#e0e0e0")]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    left = np.zeros(len(tbl))
    for col, label, color in parts:
        share = 100.0 * tbl[col].to_numpy() / tbl["spread_income_eur"].to_numpy()
        ax.barh(tbl.index, share, left=left, color=color, height=0.65, label=label, edgecolor="white", linewidth=1.5)
        for y, (l0, s) in enumerate(zip(left, share)):
            if s >= 6:
                ax.text(l0 + s / 2, y, f"{s:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if color == plotting.NEUTRAL else plotting.TEXT_PRIMARY)
        left += share
    for y, (si, ni) in enumerate(zip(tbl["spread_income_eur"], tbl["net_income_eur"])):
        ax.text(101.5, y, f"EUR {si / 1e6:.2f} M \u2192 {ni / 1e6:.2f} M", va="center", fontsize=9, color=plotting.TEXT_PRIMARY)
    labels = ax.get_yticklabels()
    for lab in labels:
        if lab.get_text() == "Portfolio":
            lab.set_fontweight("bold")
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(plotting.percent_formatter())
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of annual spread income (%)")
    ax.set_title("Where each euro of spread income goes, by sector (before capital)", pad=34)
    ax.text(101.5, len(tbl) - 0.35, "Spread income \u2192 net income", fontsize=9, color=plotting.TEXT_SECONDARY)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.3)
    plotting.add_source_note(fig, "Source: Banco Meridian loan book; own calculations. Capital and RAROC follow in Step 9.")
    return fig


def fig_el_concentration(curves: pd.DataFrame, large: pd.DataFrame) -> Figure:
    """Concentration of EL vs concentration of EAD (loans sorted largest first on each measure)."""
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    ax.plot([0, 100], [0, 100], color=plotting.NEUTRAL_LIGHT, linestyle="--", linewidth=1.2, label="All loans equal")
    ax.plot(curves["loan_share_pct"], curves["cum_ead_share_pct"], color=plotting.NEUTRAL_LIGHT, linewidth=2.0,
            label="EAD (loans sorted by EAD)")
    ax.plot(curves["loan_share_pct"], curves["cum_el_share_pct"], color=plotting.NEUTRAL, label="Expected loss (loans sorted by EL)")
    row = large.iloc[0]
    ax.text(97, 4, f"The {int(row['n_loans'])} loans \u2265 EUR 20 M hold {row['ead_share_pct']:.1f}% of EAD\n"
                   f"but only {row['el_share_pct']:.1f}% of expected loss", ha="right", va="bottom", fontsize=9,
            color=plotting.TEXT_PRIMARY)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.xaxis.set_major_formatter(plotting.percent_formatter())
    ax.yaxis.set_major_formatter(plotting.percent_formatter())
    ax.set_xlabel("Share of loans, largest first (%)")
    ax.set_ylabel("Cumulative share of total (%)")
    ax.set_title("Is expected loss as concentrated as exposure?")
    ax.legend(loc="center right")
    plotting.add_source_note(fig)
    return fig


def make_figures(data: PortfolioData, tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Build every Step 2 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "el_by_sector": fig_el_by_sector(tables["el_by_sector"]),
            "el_vs_ead_share": fig_el_vs_ead_share(tables["el_by_sector"]),
            "el_by_grade": fig_el_by_grade(tables["el_by_grade"]),
            "sector_economics": fig_sector_economics(tables["sector_economics"]),
            "el_concentration": fig_el_concentration(tables["el_concentration_curve"], tables["large_exposures"]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False) -> Step02Results:
    """Run Step 2 end to end (see :func:`bc4.steps.step01_portfolio.run` for the arguments)."""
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
    return Step02Results(data=data, tables=tables, figures=figures)

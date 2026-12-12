"""Step 1 - First look at the data.

Builds every Step 1 table and figure from validated data. Both
``pipeline.py`` and ``notebooks/01_portfolio.ipynb`` call :func:`run`, so the
logic lives in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from bc4 import config, plotting
from bc4 import portfolio as pf
from bc4.data import PortfolioData, check_business_rules, load_data
from bc4.reporting import save_table

STEP: str = "step01"


@dataclass
class Step01Results:
    """All Step 1 outputs.

    Attributes
    ----------
    data : PortfolioData
        Validated inputs.
    tables : dict[str, pandas.DataFrame]
        Analysis tables in analysis units (EUR, %, bps), keyed by short name;
        saved as ``outputs/tables/step01_<key>.csv`` in report units.
    figures : dict[str, matplotlib.figure.Figure]
        Figures keyed by short name; saved as ``outputs/figures/step01_<key>.png``.
    """

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def compute_tables(data: PortfolioData) -> dict[str, pd.DataFrame]:
    """Compute every Step 1 table (analysis units)."""
    loans = data.loans
    return {
        "headline": pf.portfolio_headline(loans),
        "consistency_checks": check_business_rules(loans),
        "sector_summary": pf.sector_summary(loans),
        "top10_loans": pf.top_loans(loans, n=10),
        "grade_summary": pf.grade_summary(loans),
        "collateral_summary": pf.collateral_summary(loans),
        "collateral_by_sector": pf.collateral_by_sector(loans),
        "maturity_summary": pf.maturity_summary(loans),
        "ead_quantiles": pf.ead_quantiles(loans),
        "ead_sector_grade": pf.ead_by_sector_grade(loans),
        "spread_by_sector": pf.spread_by_sector(loans),
        "spread_sector_grade": pf.spread_by_sector_grade(loans),
        "concentration": pf.concentration_summary(loans),
        "top_shares": pf.top_share_table(loans),
        "concentration_curve": pf.concentration_curve(loans),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_ead_by_sector(sector_tbl: pd.DataFrame) -> Figure:
    """Horizontal bars: EAD by sector, largest on top, with share labels."""
    tbl = sector_tbl.drop(index="Portfolio").sort_values("ead_eur")
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.barh(tbl.index, tbl["ead_eur"], color=[plotting.sector_color(s) for s in tbl.index], height=0.65)
    plotting.label_bars(
        ax, [f"EUR {v / config.EUR_PER_MILLION:,.1f} M  ({s:.1f}%)" for v, s in zip(tbl["ead_eur"], tbl["ead_share_pct"])]
    )
    ax.xaxis.set_major_formatter(plotting.eur_m_formatter())
    ax.set_xlabel("Exposure at default (EUR M)")
    ax.grid(axis="y", visible=False)
    total = sector_tbl.loc["Portfolio", "ead_eur"] / config.EUR_PER_MILLION
    ax.set_title(f"Exposure by sector (total EUR {total:,.0f} M)")
    plotting.add_source_note(fig)
    return fig


def fig_ead_distribution(loans: pd.DataFrame, top10: pd.DataFrame) -> Figure:
    """Histogram of loan sizes on a log scale, with median, mean and top-10 range."""
    ead = loans["ead"].to_numpy(dtype=float)
    bins = np.logspace(np.floor(np.log10(ead.min())), np.ceil(np.log10(ead.max())), 41)
    fig, ax = plt.subplots()
    ax.hist(ead, bins=bins, color=plotting.NEUTRAL, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / config.EUR_PER_MILLION:g}"))
    # Median label to the left of its line, mean label to the right (they are close on a log axis).
    for value, label, style, dx, ha in ((np.median(ead), "Median", "--", -5, "right"), (ead.mean(), "Mean", ":", 5, "left")):
        ax.axvline(value, color=plotting.TEXT_PRIMARY, linestyle=style, linewidth=1.4)
        ax.annotate(
            f"{label}\nEUR {value / config.EUR_PER_MILLION:.2f} M", xy=(value, 1.0), xycoords=("data", "axes fraction"),
            xytext=(dx, -4), textcoords="offset points", va="top", ha=ha, fontsize=9, color=plotting.TEXT_PRIMARY,
        )
    lo, hi = top10["ead_eur"].min(), top10["ead_eur"].max()
    ax.axvspan(lo * 0.97, hi * 1.03, color=plotting.NEUTRAL_LIGHT, alpha=0.35, linewidth=0)
    ax.annotate(
        f"10 largest loans\nEUR {lo / 1e6:.1f}-{hi / 1e6:.0f} M", xy=(np.sqrt(lo * hi), 0.62), xycoords=("data", "axes fraction"),
        ha="center", fontsize=9, color=plotting.TEXT_PRIMARY,
    )
    ax.set_xlabel("EAD per loan (EUR M, log scale)")
    ax.set_ylabel("Number of loans")
    ax.set_title(f"Loan size distribution ({len(ead):,} loans)")
    plotting.add_source_note(fig)
    return fig


def fig_maturity(maturity_tbl: pd.DataFrame) -> Figure:
    """Bars: EAD by maturity, labelled with the number of loans."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = maturity_tbl.index.to_numpy(dtype=float)
    ax.bar(x, maturity_tbl["ead_eur"], color=plotting.NEUTRAL, width=0.65)
    plotting.label_bars(
        ax, [f"{n} loans\n{s:.0f}%" for n, s in zip(maturity_tbl["n_loans"], maturity_tbl["ead_share_pct"])], horizontal=False
    )
    ax.set_xticks(np.arange(1, x.max() + 1))
    ax.yaxis.set_major_formatter(plotting.eur_m_formatter())
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Exposure at default (EUR M)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Exposure by maturity")
    plotting.add_source_note(fig)
    return fig


def fig_sector_grade_heatmap(ead_sg: pd.DataFrame) -> Figure:
    """Annotated heatmap of EAD (EUR M) by sector x rating grade."""
    grid = ead_sg.drop(index="Total").drop(columns="total_eur") / config.EUR_PER_MILLION
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    im = ax.imshow(grid.to_numpy(), cmap=plotting.SEQUENTIAL_CMAP, aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [c.split("_")[1] for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    vmax = float(np.nanmax(grid.to_numpy()))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            ax.text(j, i, f"{v:,.1f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.55 * vmax else plotting.TEXT_PRIMARY)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("EAD (EUR M)")
    cbar.outline.set_visible(False)
    ax.set_xlabel("Rating grade (1 = safest, 7 = riskiest)")
    ax.set_title("Exposure by sector and rating grade (EUR M)")
    plotting.add_source_note(fig)
    return fig


def fig_pricing(grade_tbl: pd.DataFrame, sector_spread: pd.DataFrame) -> Figure:
    """(a) Spread vs expected-loss rate by grade; (b) grade-adjusted sector spread premium."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})

    g = grade_tbl.index.to_numpy()
    spread = grade_tbl["spread_ead_weighted_bps"].to_numpy()
    yerr = np.vstack([spread - grade_tbl["spread_min_bps"], grade_tbl["spread_max_bps"] - spread])
    op_cost_bps = 1e4 * config.POLICY.operating_cost_rate
    ax1.errorbar(g, spread, yerr=yerr, color=plotting.NEUTRAL, marker="o", capsize=3, label="Spread (EAD-weighted; bar = min-max)")
    ax1.plot(g, grade_tbl["el_rate_bps"], color=plotting.NEUTRAL_LIGHT, linestyle="--", marker="s",
             label="Expected loss rate (PD x LGD)")
    ax1.plot(g, grade_tbl["el_rate_bps"] + op_cost_bps, color=plotting.TEXT_SECONDARY, linestyle=":",
             label=f"Expected loss + operating cost ({op_cost_bps:.0f} bps)")
    ax1.set_xticks(g)
    ax1.set_xlabel("Rating grade (1 = safest, 7 = riskiest)")
    ax1.set_ylabel("Basis points per year")
    ax1.set_title("(a) Price vs expected loss by grade")
    ax1.legend(loc="upper left")

    tbl = sector_spread.drop(index="Portfolio").sort_values("spread_premium_vs_grade_bps")
    ax2.barh(tbl.index, tbl["spread_premium_vs_grade_bps"], color=[plotting.sector_color(s) for s in tbl.index], height=0.65)
    plotting.label_bars(ax2, [f"{v:+.1f}" for v in tbl["spread_premium_vs_grade_bps"]])
    ax2.axvline(0, color=plotting.TEXT_SECONDARY, linewidth=1)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Spread premium vs same-grade average (bps)")
    ax2.set_title("(b) Sector pricing, controlling for grade")
    lim = max(abs(tbl["spread_premium_vs_grade_bps"]).max() * 1.6, 2.0)
    ax2.set_xlim(-lim, lim)
    fig.tight_layout()
    plotting.add_source_note(fig)
    return fig


def fig_concentration_curve(curve: pd.DataFrame, top_shares: pd.DataFrame, conc: pd.DataFrame) -> Figure:
    """Concentration curve: cumulative % of EAD vs % of loans, largest first."""
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    ax.plot([0, 100], [0, 100], color=plotting.NEUTRAL_LIGHT, linestyle="--", linewidth=1.2, label="All loans equal size")
    ax.plot(curve["loan_share_pct"], curve["cum_ead_share_pct"], color=plotting.NEUTRAL, label="Banco Meridian")
    for frac in (1, 10, 20):
        row = top_shares.loc[top_shares["group"] == f"Top {frac}% of loans"].iloc[0]
        x = float(frac)
        y = float(np.interp(x, curve["loan_share_pct"], curve["cum_ead_share_pct"]))
        ax.plot([x], [y], marker="o", color=plotting.TEXT_PRIMARY, markersize=7)
        ax.annotate(f"Top {frac}% of loans\n= {row['ead_share_pct']:.0f}% of EAD", xy=(x, y), xytext=(10, -22),
                    textcoords="offset points", fontsize=9, color=plotting.TEXT_PRIMARY)
    b = conc.set_index("level").loc["borrower"]
    ax.text(97, 4, f"HHI (borrowers) = {b['hhi']:.4f}\nEffective number of loans = {b['effective_number']:.0f} of {int(b['n_units'])}\n"
                   f"Gini = {b['gini']:.2f}", ha="right", va="bottom", fontsize=9, color=plotting.TEXT_PRIMARY)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.xaxis.set_major_formatter(plotting.percent_formatter())
    ax.yaxis.set_major_formatter(plotting.percent_formatter())
    ax.set_xlabel("Share of loans, largest first (%)")
    ax.set_ylabel("Cumulative share of total EAD (%)")
    ax.set_title("Concentration curve")
    ax.legend(loc="center right")
    plotting.add_source_note(fig)
    return fig


def fig_single_name(top10: pd.DataFrame, total_el_eur: float) -> Figure:
    """Loss if each of the ten largest loans defaults, vs total portfolio EL."""
    tbl = top10.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    labels = [f"{r.loan_id} · G{r.rating_grade}" for r in tbl.itertuples()]
    ax.barh(labels, tbl["loss_if_default_eur"], color=[plotting.sector_color(s) for s in tbl["sector"]], height=0.65)
    plotting.label_bars(ax, [f"{v / 1e6:.1f}  ({x:.1f}x EL)" for v, x in zip(tbl["loss_if_default_eur"], tbl["loss_vs_portfolio_el_x"])])
    ax.axvline(total_el_eur, color=plotting.TEXT_PRIMARY, linestyle="--", linewidth=1.4)
    ax.xaxis.set_major_formatter(plotting.eur_m_formatter())
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Loss if this single loan defaults, EAD x LGD (EUR M)")
    ax.set_title("Would one default hurt? Ten largest loans vs total expected loss")
    sectors = [s for s in config.SECTOR_ORDER if s in set(tbl["sector"])]
    handles = [Patch(color=plotting.sector_color(s), label=s) for s in sectors]
    handles.append(Line2D([], [], color=plotting.TEXT_PRIMARY, linestyle="--",
                          label=f"Total portfolio EL (EUR {total_el_eur / 1e6:.1f} M)"))
    ax.legend(handles=handles, loc="lower right")
    plotting.add_source_note(fig)
    return fig


def make_figures(data: PortfolioData, tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Build every Step 1 figure (with the project style applied)."""
    total_el = float(pf.expected_loss(data.loans).sum())
    with plotting.project_style():
        return {
            "ead_by_sector": fig_ead_by_sector(tables["sector_summary"]),
            "ead_distribution": fig_ead_distribution(data.loans, tables["top10_loans"]),
            "maturity_distribution": fig_maturity(tables["maturity_summary"]),
            "ead_sector_grade_heatmap": fig_sector_grade_heatmap(tables["ead_sector_grade"]),
            "pricing": fig_pricing(tables["grade_summary"], tables["spread_by_sector"]),
            "concentration_curve": fig_concentration_curve(
                tables["concentration_curve"], tables["top_shares"], tables["concentration"]
            ),
            "single_name_loss": fig_single_name(tables["top10_loans"], total_el),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False) -> Step01Results:
    """Run Step 1 end to end.

    Parameters
    ----------
    data : PortfolioData, optional
        Pre-loaded validated data; loaded from ``data/raw`` if omitted.
    save : bool
        Write tables and figures to ``outputs/``.
    close_figures : bool
        Close figures after saving (pipeline mode, saves memory).

    Returns
    -------
    Step01Results
    """
    data = data if data is not None else load_data()
    tables = compute_tables(data)
    figures = make_figures(data, tables)
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}")
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step01Results(data=data, tables=tables, figures=figures)

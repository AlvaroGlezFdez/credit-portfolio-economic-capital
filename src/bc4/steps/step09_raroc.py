"""Step 9 - Are we paid enough? (RAROC)

Per loan, net income = spread x EAD - EL - 0.35% x EAD (Step 2's
``economics.net_income``, unchanged). Aggregated by sector,
``RAROC_s = net income_s / capital_s`` on

(i) the economic capital of Step 8 (headline allocation, VaR 99.9% - EL,
    which sums to the EUR 35.4 M of Step 6; the statement's ES - EL
    allocation is shown as a secondary column), and
(ii) the regulatory capital of Step 3 (headline IRB: PD floor 0.05%,
     maturity bounded to [1, 5] years),

compared with the 15% hurdle. Each sector gets one action (grow, hold,
reprice, reprice and reduce limits) from the rule in :func:`bc4.raroc.action`,
and the spread that would bring it to 15%. The same view is given by rating
grade and for the six large loans, with a pricing-gap summary.

Reads the Step 6 and Step 8 tables in ``outputs/tables`` (run those steps
first). Called by ``pipeline.py`` and ``notebooks/09_raroc.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from bc4 import basel as bs
from bc4 import config, plotting
from bc4 import economics as eco
from bc4 import raroc as rr
from bc4.data import PortfolioData, load_data
from bc4.reporting import metric_table, read_table, save_table
from bc4.steps import step08_allocation as s8

STEP: str = "step09"
EUR_PRECISION_TABLES: frozenset[str] = frozenset()

HURDLE: float = config.POLICY.hurdle_rate
TOTAL: str = "Portfolio"

#: Step 6 table and row with the portfolio economic capital and its 95% CI.
EC_TABLE: str = "step06_risk_measures"
EC_ROW: str = "Economic capital EC = VaR 99.9% - EL"
#: Step 8 tables read here.
GRADE_TABLE: str = "step08_grade_allocation"
LOAN_TABLE: str = "step08_loan_contributions"
TOTALS_TABLE: str = "step08_totals"

#: The saved Step 6 / 8 tables are in EUR M with 3 decimals (EUR 1,000), so
#: sums of saved numbers may differ from the total by a few rounding units.
SUM_TOLERANCE_EUR: float = 5_000.0
LOAN_SUM_TOLERANCE_EUR: float = 100_000.0

REG_COLOR: str = "#8e7cc3"  # regulatory capital (Step 3)
ECON_COLOR: str = plotting.NEUTRAL  # economic capital (Step 8)
_M = config.EUR_PER_MILLION


@dataclass
class EconomicCapital:
    """The economic capital inputs read from Steps 6 and 8 (EUR)."""

    sector: pd.DataFrame  # index sector: ec, ec_ci95_low, ec_ci95_high, ec_es
    grade: pd.Series  # index rating_grade: headline EC
    loan: pd.Series  # index loan_id: headline EC
    total: float  # VaR 99.9% - EL (Step 6)
    total_ci95: tuple[float, float]
    total_es: float  # ES 99.9% - EL (Step 8)


@dataclass
class Step09Results:
    """All Step 9 outputs."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_economic_capital(data: PortfolioData) -> EconomicCapital:
    """Read the economic capital of Steps 6 and 8 and check that it adds up (fails loudly)."""
    ec6 = read_table(EC_TABLE).set_index("measure").loc[EC_ROW]
    total, lo, hi = float(ec6["estimate_eur"]), float(ec6["ci95_low_eur"]), float(ec6["ci95_high_eur"])
    totals8 = read_table(TOTALS_TABLE)
    base = totals8[(totals8["model"] == "six_sectors") & (totals8["tail"] == "worst 0.1%")]
    if len(base) != 1:
        raise ValueError(f"{TOTALS_TABLE}: expected one six_sectors / worst 0.1% row")
    total_es = float(base["es_minus_el_eur"].iloc[0])

    cap = s8.load_sector_capital().set_index("sector")
    if sorted(cap.index) != sorted(config.SECTOR_ORDER):
        raise ValueError(f"sector capital covers {sorted(cap.index)}, expected {sorted(config.SECTOR_ORDER)}")
    sector = pd.DataFrame({"ec": cap["headline_ec_eur"], "ec_ci95_low": cap["headline_ec_ci95_low_eur"],
                           "ec_ci95_high": cap["headline_ec_ci95_high_eur"], "ec_es": cap["statement_ec_eur"]})
    grade = read_table(GRADE_TABLE).set_index("rating_grade")["headline_ec_eur"]
    loan = read_table(LOAN_TABLE).set_index("loan_id")["headline_ec_eur"]

    checks = {"sector EC vs Step 6 EC": (sector["ec"].sum(), total, SUM_TOLERANCE_EUR),
              "sector ES - EL vs Step 8 total": (sector["ec_es"].sum(), total_es, SUM_TOLERANCE_EUR),
              "grade EC vs Step 6 EC": (grade.sum(), total, SUM_TOLERANCE_EUR),
              "loan EC vs Step 6 EC": (loan.sum(), total, LOAN_SUM_TOLERANCE_EUR)}
    for name, (got, want, tol) in checks.items():
        if abs(got - want) > tol:
            raise ValueError(f"{name}: {got:,.0f} vs {want:,.0f} EUR (tolerance {tol:,.0f}); re-run Steps 6 and 8")
    missing = set(data.loans["loan_id"].astype(str)) - set(loan.index.astype(str))
    if missing or sorted(grade.index) != list(config.RATING_GRADES):
        raise ValueError("Step 8 loan or grade tables do not match the loan book; re-run Step 8")
    return EconomicCapital(sector=sector, grade=grade, loan=loan, total=total, total_ci95=(lo, hi), total_es=total_es)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def raroc_table(loans: pd.DataFrame, by: str, ec: pd.Series, ec_low: pd.Series | None = None,
                ec_high: pd.Series | None = None, ec_es: pd.Series | None = None) -> pd.DataFrame:
    """Net income, both capitals, both RAROCs, hurdle spreads and the action, by ``by`` (with a total row).

    ``ec``, ``ec_low``, ``ec_high`` and ``ec_es`` are indexed by the groups
    and must include the total row ``"Portfolio"``.
    """
    econ = eco.economics_by_group(loans, by, total_label=TOTAL)
    reg = bs.capital_by_group(loans, by, total_label=TOTAL)
    idx = econ.index
    out = pd.DataFrame({
        "n_loans": reg["n_loans"].reindex(idx),
        "ead_eur": econ["ead_eur"], "ead_share_pct": 100.0 * econ["ead_eur"] / econ.loc[TOTAL, "ead_eur"],
        "spread_bps": econ["spread_bps"], "spread_income_eur": econ["spread_income_eur"], "el_eur": econ["el_eur"],
        "operating_cost_eur": econ["operating_cost_eur"], "net_income_eur": econ["net_income_eur"],
        "net_margin_bps": econ["net_margin_bps"],
        "ec_eur": ec.reindex(idx).to_numpy(),
    }, index=idx)
    if out["ec_eur"].isna().any():
        raise ValueError(f"economic capital missing for {list(out.index[out['ec_eur'].isna()])}")
    if ec_low is not None and ec_high is not None:
        out["ec_ci95_low_eur"], out["ec_ci95_high_eur"] = ec_low.reindex(idx).to_numpy(), ec_high.reindex(idx).to_numpy()
    if ec_es is not None:
        out["ec_es_eur"] = ec_es.reindex(idx).to_numpy()
    out["regulatory_capital_eur"] = reg["capital_eur"].reindex(idx)
    out["ec_to_regulatory_x"] = out["ec_eur"] / out["regulatory_capital_eur"]

    ead, ni, el = out["ead_eur"], out["net_income_eur"], out["el_eur"]
    out = out.join(rr.raroc_frame(ead, ni, el, out["ec_eur"], "econ"))
    if "ec_ci95_low_eur" in out:
        # a lower capital gives a higher RAROC, so the bounds swap
        out["raroc_econ_ci95_low_pct"] = 100.0 * rr.raroc(ni, out["ec_ci95_high_eur"].fillna(out["ec_eur"]))
        out["raroc_econ_ci95_high_pct"] = 100.0 * rr.raroc(ni, out["ec_ci95_low_eur"].fillna(out["ec_eur"]))
    if "ec_es_eur" in out:
        out["raroc_econ_es_pct"] = 100.0 * rr.raroc(ni, out["ec_es_eur"])
    out = out.join(rr.raroc_frame(ead, ni, el, out["regulatory_capital_eur"], "reg"))

    out["action"] = rr.actions(out["raroc_reg_pct"] / 100, out["raroc_econ_pct"] / 100, out["repricing_reg_bps"])
    out["target_spread_bps"] = [rr.target_spread_bps(a, s, r, e) for a, s, r, e in
                                zip(out["action"], out["spread_bps"], out["required_spread_reg_bps"],
                                    out["required_spread_econ_bps"], strict=True)]
    out["target_repricing_bps"] = out["target_spread_bps"] - out["spread_bps"]
    if "raroc_econ_ci95_low_pct" in out:
        for end in ("low", "high"):
            out[f"action_if_ec_at_ci95_{end}"] = rr.actions(
                out["raroc_reg_pct"] / 100, out[f"raroc_econ_ci95_{'high' if end == 'low' else 'low'}_pct"] / 100,
                out["repricing_reg_bps"])
        out["action_robust_to_ec_ci"] = (out["action"] == out["action_if_ec_at_ci95_low"]) & (
            out["action"] == out["action_if_ec_at_ci95_high"])
    if "raroc_econ_es_pct" in out:
        out["action_with_es_minus_el_ec"] = rr.actions(out["raroc_reg_pct"] / 100, out["raroc_econ_es_pct"] / 100,
                                                       out["repricing_reg_bps"])
    return out


def _order(t: pd.DataFrame, key: str = "raroc_reg_pct") -> pd.DataFrame:
    body = t.drop(index=TOTAL).sort_values(key, ascending=False)
    return pd.concat([body, t.loc[[TOTAL]]])


def sector_raroc(data: PortfolioData, ecap: EconomicCapital) -> pd.DataFrame:
    """The Step 9 sector table, sorted by RAROC on regulatory capital (portfolio last)."""
    s = ecap.sector
    ec = pd.concat([s["ec"], pd.Series({TOTAL: ecap.total})])
    lo = pd.concat([s["ec_ci95_low"], pd.Series({TOTAL: ecap.total_ci95[0]})])
    hi = pd.concat([s["ec_ci95_high"], pd.Series({TOTAL: ecap.total_ci95[1]})])
    es = pd.concat([s["ec_es"], pd.Series({TOTAL: ecap.total_es})])
    t = raroc_table(data.loans, "sector", ec, lo, hi, es)
    return _order(t).rename_axis("sector").reset_index()


def grade_raroc(data: PortfolioData, ecap: EconomicCapital) -> pd.DataFrame:
    """RAROC on both capitals and the hurdle spreads by rating grade (grade order, portfolio last)."""
    ec = pd.concat([ecap.grade, pd.Series({TOTAL: ecap.total})])
    t = raroc_table(data.loans, "rating_grade", ec)
    pd_by_grade = data.loans.groupby("rating_grade")["pd"].mean()
    t.insert(1, "pd_pct", [100.0 * pd_by_grade.get(g, np.nan) if g != TOTAL else np.nan for g in t.index])
    return t.rename_axis("rating_grade").reset_index()


def large_loans_raroc(data: PortfolioData, ecap: EconomicCapital) -> pd.DataFrame:
    """Loan-level RAROC of the six large loans, then the six together, the rest of the book and the portfolio."""
    loans = data.loans.reset_index(drop=True)
    econ = eco.loan_economics(loans)
    reg = bs.irb_capital(loans)["capital_eur"]
    ec = ecap.loan.reindex(loans["loan_id"].astype(str)).to_numpy()
    work = pd.DataFrame({"loan_id": loans["loan_id"].astype(str), "sector": loans["sector"].astype(str),
                         "rating_grade": loans["rating_grade"], "ead_eur": loans["ead"], "pd_pct": 100.0 * loans["pd"],
                         "lgd_pct": 100.0 * loans["lgd"], "maturity_years": loans["maturity"],
                         "spread_bps": loans["spread_bps"].astype(float), "el_eur": econ["el_eur"],
                         "net_income_eur": econ["net_income_eur"], "ec_eur": ec, "regulatory_capital_eur": reg})
    large = work["ead_eur"] >= config.LARGE_EXPOSURE_THRESHOLD_EUR
    rows = work[large].sort_values("ead_eur", ascending=False).assign(group="Large loan")

    def _agg(m: pd.Series, label: str) -> dict[str, object]:
        g = work[m]
        ead = g["ead_eur"].sum()
        return {"loan_id": label, "group": label, "sector": "", "ead_eur": ead,
                "spread_bps": float(np.average(g["spread_bps"], weights=g["ead_eur"])), "el_eur": g["el_eur"].sum(),
                "net_income_eur": g["net_income_eur"].sum(), "ec_eur": g["ec_eur"].sum(),
                "regulatory_capital_eur": g["regulatory_capital_eur"].sum(), "n_loans": int(m.sum())}

    # the rest of the book and the portfolio use the Step 6 total, not the sum of rounded loan values
    agg = pd.DataFrame([_agg(large, "Six large loans"), _agg(~large, "Rest of the book"), _agg(large | ~large, TOTAL)])
    agg.loc[agg["loan_id"] == TOTAL, "ec_eur"] = ecap.total
    agg.loc[agg["loan_id"] == "Rest of the book", "ec_eur"] = ecap.total - agg.loc[agg["loan_id"] == "Six large loans", "ec_eur"].iloc[0]
    out = pd.concat([rows.assign(n_loans=1), agg], ignore_index=True)
    out["ead_share_pct"] = 100.0 * out["ead_eur"] / work["ead_eur"].sum()
    out["ec_to_regulatory_x"] = out["ec_eur"] / out["regulatory_capital_eur"]
    for cap, name in (("ec_eur", "econ"), ("regulatory_capital_eur", "reg")):
        out = out.join(rr.raroc_frame(out["ead_eur"], out["net_income_eur"], out["el_eur"], out[cap], name))
    out["action"] = rr.actions(out["raroc_reg_pct"] / 100, out["raroc_econ_pct"] / 100, out["repricing_reg_bps"])
    cols = ["loan_id", "group", "sector", "rating_grade", "n_loans", "ead_eur", "ead_share_pct", "pd_pct", "lgd_pct",
            "maturity_years", "spread_bps", "el_eur", "net_income_eur", "ec_eur", "regulatory_capital_eur",
            "ec_to_regulatory_x", "raroc_econ_pct", "raroc_reg_pct", "required_spread_econ_bps", "repricing_econ_bps",
            "required_spread_reg_bps", "repricing_reg_bps", "action"]
    return out[cols]


def pricing_gap(data: PortfolioData, sectors: pd.DataFrame) -> pd.DataFrame:
    """Extra net income to bring each sector to 15% on regulatory capital, against exiting loans instead.

    Economic profit = net income - 15% x regulatory capital (value added over
    the hurdle); it is zero exactly at the hurdle.

    The exit alternative removes loans with the lowest RAROC (regulatory) first
    until the sector's remaining book reaches the hurdle. Regulatory capital is
    additive across loans, so the totals after the exit are exact. A
    proportional cut of a sector would not help: net income and capital fall
    in the same proportion and RAROC does not move.
    """
    loans = data.loans.reset_index(drop=True)
    ni = eco.net_income(loans).to_numpy()
    cap = bs.irb_capital(loans)["capital_eur"].to_numpy()
    ead = loans["ead"].to_numpy(float)
    rows = []
    groups = [(s, (loans["sector"] == s).to_numpy()) for s in sectors["sector"] if s != TOTAL]
    groups.append((TOTAL, np.ones(len(loans), dtype=bool)))
    for name, m in groups:
        s_ni, s_cap, s_ead = ni[m].sum(), cap[m].sum(), ead[m].sum()
        gap = float(rr.income_gap(s_ni, s_cap, HURDLE))
        row = {"sector": name, "ead_eur": s_ead, "net_income_eur": s_ni, "regulatory_capital_eur": s_cap,
               "raroc_reg_pct": 100.0 * s_ni / s_cap, "economic_profit_reg_eur": s_ni - HURDLE * s_cap,
               "income_gap_reg_eur": gap, "repricing_reg_bps": 1e4 * gap / s_ead}
        ex = rr.exit_to_hurdle(ni[m], cap[m], ead[m], HURDLE)
        row |= {"exit_n_loans": ex["n_loans_exited"], "exit_ead_eur": ex["ead_exited_eur"],
                "exit_ead_share_of_group_pct": 100.0 * ex["ead_exited_eur"] / s_ead,
                "exit_net_income_forgone_eur": ex["net_income_forgone_eur"],
                "exit_regulatory_capital_freed_eur": ex["capital_freed_eur"],
                "raroc_reg_after_exit_pct": 100.0 * ex["raroc_after"],
                "economic_profit_reg_after_exit_eur": (s_ni - ex["net_income_forgone_eur"])
                - HURDLE * (s_cap - ex["capital_freed_eur"])}
        rows.append(row)
    out = pd.DataFrame(rows)
    body = out[out["sector"] != TOTAL]
    short = body[body["income_gap_reg_eur"] > 0]
    total_short = {"sector": "Sectors below the hurdle (sum)", "ead_eur": short["ead_eur"].sum(),
                   "net_income_eur": short["net_income_eur"].sum(),
                   "regulatory_capital_eur": short["regulatory_capital_eur"].sum(),
                   "raroc_reg_pct": 100.0 * short["net_income_eur"].sum() / short["regulatory_capital_eur"].sum(),
                   "income_gap_reg_eur": short["income_gap_reg_eur"].sum(),
                   "repricing_reg_bps": 1e4 * short["income_gap_reg_eur"].sum() / short["ead_eur"].sum(),
                   "exit_n_loans": int(short["exit_n_loans"].sum()), "exit_ead_eur": short["exit_ead_eur"].sum(),
                   "exit_ead_share_of_group_pct": 100.0 * short["exit_ead_eur"].sum() / short["ead_eur"].sum(),
                   "exit_net_income_forgone_eur": short["exit_net_income_forgone_eur"].sum(),
                   "exit_regulatory_capital_freed_eur": short["exit_regulatory_capital_freed_eur"].sum()}
    kept_ni = total_short["net_income_eur"] - total_short["exit_net_income_forgone_eur"]
    kept_cap = total_short["regulatory_capital_eur"] - total_short["exit_regulatory_capital_freed_eur"]
    total_short |= {"economic_profit_reg_eur": short["economic_profit_reg_eur"].sum(),
                    "raroc_reg_after_exit_pct": 100.0 * kept_ni / kept_cap,
                    "economic_profit_reg_after_exit_eur": short["economic_profit_reg_after_exit_eur"].sum()}
    return pd.concat([body, pd.DataFrame([total_short]), out[out["sector"] == TOTAL]], ignore_index=True)


def portfolio_totals(sectors: pd.DataFrame) -> pd.DataFrame:
    """Portfolio net income and RAROC on both capitals."""
    p = sectors.set_index("sector").loc[TOTAL]
    return metric_table([
        ("EAD", p["ead_eur"] / _M, "EUR M"),
        ("Spread income", p["spread_income_eur"] / _M, "EUR M"),
        ("Expected loss (EL)", p["el_eur"] / _M, "EUR M"),
        ("Operating cost (0.35% of EAD)", p["operating_cost_eur"] / _M, "EUR M"),
        ("Net income (before capital)", p["net_income_eur"] / _M, "EUR M"),
        ("Economic capital (Step 6 / 8, VaR 99.9% - EL)", p["ec_eur"] / _M, "EUR M"),
        ("Economic capital, 95% CI low", p["ec_ci95_low_eur"] / _M, "EUR M"),
        ("Economic capital, 95% CI high", p["ec_ci95_high_eur"] / _M, "EUR M"),
        ("Economic capital, statement version (ES 99.9% - EL)", p["ec_es_eur"] / _M, "EUR M"),
        ("Regulatory capital (Step 3 headline)", p["regulatory_capital_eur"] / _M, "EUR M"),
        ("RAROC on economic capital", p["raroc_econ_pct"], "%"),
        ("RAROC on economic capital, 95% CI low", p["raroc_econ_ci95_low_pct"], "%"),
        ("RAROC on economic capital, 95% CI high", p["raroc_econ_ci95_high_pct"], "%"),
        ("RAROC on economic capital, statement version (ES - EL)", p["raroc_econ_es_pct"], "%"),
        ("RAROC on regulatory capital", p["raroc_reg_pct"], "%"),
        ("Hurdle rate", 100.0 * HURDLE, "%"),
        ("Average spread", p["spread_bps"], "bps"),
        ("Spread for 15% on regulatory capital", p["required_spread_reg_bps"], "bps"),
        ("Spread for 15% on economic capital", p["required_spread_econ_bps"], "bps"),
        ("Net income needed for 15% on regulatory capital", HURDLE * p["regulatory_capital_eur"] / _M, "EUR M"),
        ("Net income needed for 15% on economic capital", HURDLE * p["ec_eur"] / _M, "EUR M"),
    ])


def decision_rule_table() -> pd.DataFrame:
    """The action rule, in the order it is applied."""
    h, b = f"{100 * HURDLE:.0f}%", f"{rr.HOLD_MAX_REPRICING_BPS:.0f} bps"
    return pd.DataFrame([
        (1, f"RAROC on economic capital < {h}", rr.REPRICE_AND_REDUCE,
         "destroys value even on the bank's own risk measure; spread to the higher of the two hurdle spreads"),
        (2, f"RAROC on regulatory capital >= {h}", rr.GROW, "pays for the capital it must hold"),
        (3, f"RAROC on regulatory capital < {h}, repricing to the regulatory hurdle <= {b}", rr.HOLD,
         "small gap, economically profitable; monitor"),
        (4, f"RAROC on regulatory capital < {h}, repricing > {b}", rr.REPRICE, "reprice to the regulatory-hurdle spread"),
    ], columns=["order", "condition", "action", "meaning"])


def settings_table() -> pd.DataFrame:
    """Settings and sources."""
    return metric_table([
        ("Net income", "spread x EAD - PD x LGD x EAD - 0.35% x EAD (Step 2, economics.net_income)", "-"),
        ("Hurdle rate", 100.0 * HURDLE, "%"),
        ("Operating cost rate", 100.0 * config.POLICY.operating_cost_rate, "% of EAD"),
        ("Economic capital (main)", "Step 8 headline allocation, share x (VaR 99.9% - EL), six-sector model", "-"),
        ("Economic capital (secondary)", "Step 8 statement allocation, share x (ES 99.9% - EL)", "-"),
        ("Economic capital interval", "Step 8 paired bootstrap (sectors); Step 6 (portfolio)", "-"),
        ("Regulatory capital", bs.HEADLINE.label + " (Step 3)", "-"),
        ("Hold threshold (repricing to the regulatory hurdle)", rr.HOLD_MAX_REPRICING_BPS, "bps"),
        ("Large loan: EAD at least", config.LARGE_EXPOSURE_THRESHOLD_EUR / _M, "EUR M"),
    ])


def compute_tables(data: PortfolioData, ecap: EconomicCapital | None = None) -> dict[str, pd.DataFrame]:
    """Compute every Step 9 table (analysis units)."""
    ecap = ecap if ecap is not None else load_economic_capital(data)
    sectors = sector_raroc(data, ecap)
    return {
        "sector_raroc": sectors,
        "portfolio_totals": portfolio_totals(sectors),
        "decision_rule": decision_rule_table(),
        "grade_raroc": grade_raroc(data, ecap),
        "large_loans_raroc": large_loans_raroc(data, ecap),
        "pricing_gap": pricing_gap(data, sectors),
        "settings": settings_table(),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


_LABEL_BOX: dict[str, object] = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}


def _hurdle_line(ax: plt.Axes, vertical: bool = True) -> None:
    kw = {"color": plotting.TEXT_PRIMARY, "linestyle": "--", "linewidth": 1.2, "zorder": 4}
    (ax.axvline if vertical else ax.axhline)(100.0 * HURDLE, **kw)


def fig_raroc_by_sector(sectors: pd.DataFrame) -> Figure:
    """RAROC by sector on regulatory and economic capital, with the 15% hurdle."""
    d = sectors.iloc[::-1].reset_index(drop=True)  # barh draws bottom-up: portfolio at the bottom
    fig, ax = plt.subplots(figsize=(10, 6.2))
    y = np.arange(len(d))
    h = 0.38
    reg = ax.barh(y + h / 2, d["raroc_reg_pct"], height=h, color=REG_COLOR, label="On regulatory capital (Step 3)")
    err = [d["raroc_econ_pct"] - d["raroc_econ_ci95_low_pct"], d["raroc_econ_ci95_high_pct"] - d["raroc_econ_pct"]]
    econ = ax.barh(y - h / 2, d["raroc_econ_pct"], height=h, color=ECON_COLOR, xerr=err,
                   error_kw={"ecolor": plotting.TEXT_PRIMARY, "elinewidth": 1, "capsize": 2},
                   label="On economic capital (Step 8, 95% CI)")
    ax.scatter(d["raroc_econ_es_pct"], y - h / 2, marker="D", s=26, facecolor="white", edgecolor=plotting.TEXT_PRIMARY,
               zorder=5, label="On economic capital, statement version (ES - EL)")
    for rect, v in zip(reg, d["raroc_reg_pct"], strict=True):
        ax.annotate(f"{v:.1f}%", xy=(rect.get_width(), rect.get_y() + h / 2), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=plotting.TEXT_PRIMARY, fontweight="bold" if v < 100 * HURDLE else "normal",
                    bbox=_LABEL_BOX, zorder=6)
    for rect, v, top in zip(econ, d["raroc_econ_pct"], d["raroc_econ_ci95_high_pct"], strict=True):
        ax.annotate(f"{v:.1f}%", xy=(top, rect.get_y() + h / 2), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=plotting.TEXT_PRIMARY, bbox=_LABEL_BOX, zorder=6)
    _hurdle_line(ax)
    ax.annotate("Hurdle 15%", xy=(100.0 * HURDLE, len(d) - 0.45), xytext=(4, 0), textcoords="offset points",
                fontsize=9, color=plotting.TEXT_PRIMARY, va="bottom")
    labels = [f"{s}\n{a}" if s != TOTAL else f"{s}\n(rule: {a})" for s, a in zip(d["sector"], d["action"], strict=True)]
    ax.set_yticks(y, labels)
    for tick, s in zip(ax.get_yticklabels(), d["sector"], strict=True):
        tick.set_fontweight("bold" if s == TOTAL else "normal")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plotting.percent_formatter(0))
    ax.set_xlim(0, max(d["raroc_econ_ci95_high_pct"].max(), d["raroc_econ_es_pct"].max()) * 1.12)
    ax.set_ylim(-0.7, len(d) - 0.1)
    ax.set_xlabel("RAROC = net income / capital")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=8.5, borderaxespad=0.2)
    ax.set_title("Every sector clears 15% on economic capital; only Technology does on regulatory capital", loc="left",
                 pad=30)
    plotting.add_source_note(fig, "Net income: spread - EL - 0.35% of EAD (Step 2). Economic capital: Euler allocation of "
                                  "VaR 99.9% - EL (Step 8); regulatory capital: IRB (Step 3).\nAction (decision rule 9.4) under each "
                                  "label. Bold: below the 15% hurdle.")
    return fig


def _spread_dots(ax: plt.Axes, labels: list[str], d: pd.DataFrame, horizontal: bool) -> None:
    pos = np.arange(len(d))
    cur, sreg, secon = d["spread_bps"], d["required_spread_reg_bps"], d["required_spread_econ_bps"]
    xy = (lambda v: (v, pos)) if horizontal else (lambda v: (pos, v))
    for p, a, b in zip(pos, cur, sreg, strict=True):
        seg = ([a, b], [p, p]) if horizontal else ([p, p], [a, b])
        ax.plot(*seg, color=REG_COLOR, linewidth=2, zorder=2)
    ax.scatter(*xy(secon), marker="s", s=46, facecolor="white", edgecolor=ECON_COLOR, linewidth=1.5, zorder=3,
               label="Spread for 15% on economic capital")
    ax.scatter(*xy(sreg), marker="D", s=50, color=REG_COLOR, zorder=4, label="Spread for 15% on regulatory capital")
    ax.scatter(*xy(cur), marker="o", s=50, color=plotting.TEXT_PRIMARY, zorder=5, label="Current average spread")
    for p, a, b in zip(pos, cur, sreg, strict=True):
        gap = b - a
        txt = f"{gap:+.0f} bps"
        if horizontal:
            ax.annotate(txt, xy=(max(a, b), p), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
                        color=plotting.TEXT_PRIMARY, fontweight="bold" if gap > 0 else "normal")
        else:
            ax.annotate(txt, xy=(p, max(a, b, d["required_spread_econ_bps"].iloc[p])), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8.5, color=plotting.TEXT_PRIMARY,
                        fontweight="bold" if gap > 0 else "normal")
    if horizontal:
        ax.set_yticks(pos, labels)
        ax.grid(axis="y", visible=False)
    else:
        ax.set_xticks(pos, labels)
        ax.grid(axis="x", visible=False)


def fig_sector_spreads(sectors: pd.DataFrame) -> Figure:
    """Current average spread against the spreads needed for 15% on each capital, by sector."""
    d = sectors.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    _spread_dots(ax, list(d["sector"]), d, horizontal=True)
    ax.set_xlabel("Average spread over funding cost (bps)")
    ax.margins(x=0.12)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=8.5, borderaxespad=0.2)
    ax.set_title("Five sectors are 2-14 bps short of the regulatory hurdle; none is short on economic capital",
                 loc="left", pad=30)
    plotting.add_source_note(fig, "Labels: change in average spread for 15% RAROC on regulatory capital. "
                                  "Spread* = (EL + 0.35% EAD + 15% capital) / EAD.")
    return fig


def fig_grade_spreads(grades: pd.DataFrame) -> Figure:
    """Current spread against the spreads needed for 15% on each capital, by rating grade."""
    d = grades[grades["rating_grade"] != TOTAL].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    labels = [f"Grade {g}\nPD {p:.2g}%" for g, p in zip(d["rating_grade"], d["pd_pct"], strict=True)]
    _spread_dots(ax, labels, d, horizontal=False)
    ax.set_ylabel("Average spread over funding cost (bps)")
    ax.margins(y=0.12)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=8.5, borderaxespad=0.2)
    ax.set_title("Grades 5-7 are underpriced; grades 6 and 7 even on economic capital", loc="left", pad=30)
    plotting.add_source_note(fig, "Labels: change in average spread for 15% RAROC on regulatory capital. Economic "
                                  "capital by grade: Euler allocation of Step 8.")
    return fig


def fig_large_loans(large: pd.DataFrame) -> Figure:
    """RAROC of the six large loans on both capitals, against the rest of the book."""
    d = large[large["group"] != TOTAL].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    y = np.arange(len(d))
    h = 0.38
    labels = [f"{r.loan_id} ({r.sector}, grade {int(r.rating_grade)}, EUR {r.ead_eur / _M:.0f} M)" if r.group == "Large loan"
              else f"{r.loan_id} (EUR {r.ead_eur / _M:,.0f} M)" for r in d.itertuples()]
    reg = ax.barh(y + h / 2, d["raroc_reg_pct"], height=h, color=REG_COLOR, label="On regulatory capital (Step 3)")
    econ = ax.barh(y - h / 2, d["raroc_econ_pct"], height=h, color=ECON_COLOR, label="On economic capital (Step 8)")
    for bars, col in ((reg, "raroc_reg_pct"), (econ, "raroc_econ_pct")):
        for rect, v in zip(bars, d[col], strict=True):
            ax.annotate(f"{v:.1f}%", xy=(rect.get_width(), rect.get_y() + h / 2), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=plotting.TEXT_PRIMARY,
                        fontweight="bold" if v < 100 * HURDLE else "normal", bbox=_LABEL_BOX, zorder=6)
    _hurdle_line(ax)
    ax.annotate("Hurdle 15%", xy=(100.0 * HURDLE, len(d) - 0.45), xytext=(4, 0), textcoords="offset points",
                fontsize=9, color=plotting.TEXT_PRIMARY, va="bottom")
    ax.set_yticks(y, labels)
    for tick, g in zip(ax.get_yticklabels(), d["group"], strict=True):
        tick.set_fontweight("normal" if g == "Large loan" else "bold")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plotting.percent_formatter(0))
    ax.set_xlim(0, max(d["raroc_econ_pct"].max(), d["raroc_reg_pct"].max()) * 1.15)
    ax.set_ylim(-0.7, len(d) - 0.1)
    ax.set_xlabel("RAROC = net income / capital")
    ax.legend(handles=[Line2D([], [], color=REG_COLOR, linewidth=8, label="On regulatory capital (Step 3)"),
                       Line2D([], [], color=ECON_COLOR, linewidth=8, label="On economic capital (Step 8)")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8.5, borderaxespad=0.2)
    ax.set_title("Four of the six large loans earn less than 15% on economic capital", loc="left", pad=30)
    plotting.add_source_note(fig, "Loan-level economic capital: Euler contribution to VaR 99.9% - EL (Step 8). "
                                  "Bold: below the 15% hurdle.")
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Build every Step 9 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "raroc_by_sector": fig_raroc_by_sector(tables["sector_raroc"]),
            "sector_spreads": fig_sector_spreads(tables["sector_raroc"]),
            "grade_spreads": fig_grade_spreads(tables["grade_raroc"]),
            "large_loans": fig_large_loans(tables["large_loans_raroc"]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False) -> Step09Results:
    """Run Step 9 end to end (see :func:`bc4.steps.step01_portfolio.run` for the arguments).

    Reads the Step 6 and Step 8 tables from ``outputs/tables``.
    """
    data = data if data is not None else load_data()
    tables = compute_tables(data)
    figures = make_figures(tables)
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step09Results(data=data, tables=tables, figures=figures)

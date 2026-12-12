"""Descriptive analytics of the loan book (Step 1) and loan-level primitives.

Conventions
-----------
* Inputs are validated portfolios from :func:`bc4.data.load_portfolio`.
* Monetary columns are in EUR and end in ``_eur``; percentages end in
  ``_pct`` (already multiplied by 100); basis points end in ``_bps``.
  Conversion to display units (EUR M) is done only in :mod:`bc4.reporting`.
* "Borrower" = loan: the data have no borrower identifier, so each loan is
  treated as a distinct obligor (see ``docs/decisions.md``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from bc4 import config

# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def weighted_average(values: pd.Series | np.ndarray, weights: pd.Series | np.ndarray) -> float:
    """Weighted arithmetic mean ``sum(w * x) / sum(w)``.

    Raises
    ------
    ValueError
        If weights are negative or sum to zero.
    """
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.shape != w.shape:
        raise ValueError(f"shape mismatch: values {x.shape} vs weights {w.shape}")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    return float(np.dot(x, w) / w.sum())


def expected_loss(loans: pd.DataFrame) -> pd.Series:
    """Loan-level one-year expected loss ``EL_i = PD_i * LGD_i * EAD_i`` in EUR."""
    return (loans["pd"] * loans["lgd"] * loans["ead"]).rename("el_eur")


def annual_spread_income_eur(loans: pd.DataFrame) -> float:
    """Annual interest margin over funding cost, ``sum_i spread_i * EAD_i`` in EUR."""
    return float((loans["spread_bps"] / 1e4 * loans["ead"]).sum())


def loss_given_default_eur(loans: pd.DataFrame) -> pd.Series:
    """Loss in EUR if the loan defaults: ``EAD_i * LGD_i``."""
    return (loans["ead"] * loans["lgd"]).rename("loss_if_default_eur")


def herfindahl_index(exposures: pd.Series | np.ndarray) -> float:
    """Herfindahl-Hirschman index ``H = sum_i (x_i / sum x)^2``.

    Equals 1 when everything is in one name and ``1/n`` for ``n`` equal names.
    """
    x = np.asarray(exposures, dtype=float)
    if x.size == 0 or (x < 0).any() or x.sum() <= 0:
        raise ValueError("exposures must be non-empty, non-negative, with a positive sum")
    shares = x / x.sum()
    return float(np.sum(shares**2))


def gini_coefficient(exposures: pd.Series | np.ndarray) -> float:
    """Gini coefficient of the exposure distribution (0 = all equal)."""
    x = np.sort(np.asarray(exposures, dtype=float))
    n = x.size
    if n == 0 or (x < 0).any() or x.sum() <= 0:
        raise ValueError("exposures must be non-empty, non-negative, with a positive sum")
    ranks = np.arange(1, n + 1)
    return float((2.0 * np.sum(ranks * x)) / (n * x.sum()) - (n + 1.0) / n)


def _sectors_present(loans: pd.DataFrame) -> list[str]:
    """Sector labels in canonical order."""
    if isinstance(loans["sector"].dtype, pd.CategoricalDtype):
        return list(loans["sector"].cat.categories)
    return [s for s in config.SECTOR_ORDER if s in set(loans["sector"])]


# ---------------------------------------------------------------------------
# Step 1 tables
# ---------------------------------------------------------------------------


def high_risk_ead_share(loans: pd.DataFrame, grades: Sequence[int] = config.HIGH_RISK_GRADES) -> float:
    """Fraction (0-1) of total EAD in the given rating grades."""
    return float(loans.loc[loans["rating_grade"].isin(grades), "ead"].sum() / loans["ead"].sum())


def sector_summary(loans: pd.DataFrame) -> pd.DataFrame:
    """EAD, size and average risk parameters by sector, plus a portfolio row.

    Both the simple average PD and the EAD-weighted average PD are reported;
    the EAD-weighted one is the headline (it is the PD of the average euro).
    """
    total_ead = loans["ead"].sum()

    def _row(g: pd.DataFrame) -> dict[str, float]:
        return {
            "n_loans": len(g),
            "ead_eur": g["ead"].sum(),
            "ead_share_pct": 100.0 * g["ead"].sum() / total_ead,
            "avg_ead_eur": g["ead"].mean(),
            "largest_loan_eur": g["ead"].max(),
            "pd_simple_avg_pct": 100.0 * g["pd"].mean(),
            "pd_ead_weighted_pct": 100.0 * weighted_average(g["pd"], g["ead"]),
            "lgd_ead_weighted_pct": 100.0 * weighted_average(g["lgd"], g["ead"]),
            "maturity_ead_weighted_years": weighted_average(g["maturity"], g["ead"]),
        }

    rows = {s: _row(g) for s, g in loans.groupby("sector", observed=True)}
    rows = {s: rows[s] for s in _sectors_present(loans) if s in rows}
    rows["Portfolio"] = _row(loans)
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["n_loans"] = out["n_loans"].astype("int64")
    out.index.name = "sector"
    return out


def top_loans(
    loans: pd.DataFrame,
    n: int = 10,
    capital_budget_eur: float = config.POLICY.capital_budget_eur,
) -> pd.DataFrame:
    """The ``n`` largest loans by EAD with single-name loss diagnostics.

    Ties in EAD are broken by ``loan_id`` so the ranking is deterministic.

    Columns include the loss if that loan alone defaults (EAD x LGD), its
    multiple of the total portfolio expected loss, and its percentage of the
    Board's capital budget.
    """
    total_ead = loans["ead"].sum()
    total_el = expected_loss(loans).sum()
    top = loans.sort_values(["ead", "loan_id"], ascending=[False, True], kind="mergesort").head(n)
    lgd_loss = loss_given_default_eur(top)
    out = pd.DataFrame({
        "rank": np.arange(1, len(top) + 1),
        "loan_id": top["loan_id"].astype(str).to_numpy(),
        "sector": top["sector"].astype(str).to_numpy(),
        "rating_grade": top["rating_grade"].to_numpy(),
        "collateral": top["collateral"].astype(str).to_numpy(),
        "ead_eur": top["ead"].to_numpy(),
        "ead_share_pct": 100.0 * top["ead"].to_numpy() / total_ead,
        "pd_pct": 100.0 * top["pd"].to_numpy(),
        "lgd_pct": 100.0 * top["lgd"].to_numpy(),
        "maturity_years": top["maturity"].to_numpy(),
        "loss_if_default_eur": lgd_loss.to_numpy(),
        "loss_vs_portfolio_el_x": lgd_loss.to_numpy() / total_el,
        "loss_vs_capital_budget_pct": 100.0 * lgd_loss.to_numpy() / capital_budget_eur,
        "el_eur": expected_loss(top).to_numpy(),
    })
    out.insert(out.columns.get_loc("ead_share_pct") + 1, "cum_ead_share_pct", out["ead_share_pct"].cumsum())
    return out


def portfolio_headline(
    loans: pd.DataFrame,
    n_top: int = 10,
    high_risk_grades: Sequence[int] = config.HIGH_RISK_GRADES,
    capital_budget_eur: float = config.POLICY.capital_budget_eur,
) -> pd.DataFrame:
    """Headline Step 1 metrics as a long table (``metric``, ``value``, ``unit``).

    Values are already in display units (EUR M, %), as stated in ``unit``.
    """
    m = config.EUR_PER_MILLION
    ead = loans["ead"]
    el = expected_loss(loans)
    lgd_loss = loss_given_default_eur(loans)
    sectors = sector_summary(loans).drop(index="Portfolio")
    largest_sector = sectors["ead_eur"].idxmax()
    top = top_loans(loans, n=n_top, capital_budget_eur=capital_budget_eur)
    grades = "-".join(str(g) for g in (min(high_risk_grades), max(high_risk_grades)))

    rows: list[tuple[str, float | str, str]] = [
        ("Number of loans", len(loans), "count"),
        ("Total EAD", ead.sum() / m, "EUR M"),
        ("Average loan size", ead.mean() / m, "EUR M"),
        ("Median loan size", ead.median() / m, "EUR M"),
        ("Largest sector by EAD", largest_sector, "sector"),
        ("Largest sector share of EAD", sectors.loc[largest_sector, "ead_share_pct"], "%"),
        ("Average PD, EAD-weighted (headline)", 100.0 * weighted_average(loans["pd"], ead), "%"),
        ("Average PD, simple", 100.0 * loans["pd"].mean(), "%"),
        ("Average LGD, EAD-weighted", 100.0 * weighted_average(loans["lgd"], ead), "%"),
        (f"Share of EAD in grades {grades}", 100.0 * high_risk_ead_share(loans, high_risk_grades), "%"),
        ("Largest loan as % of total EAD", top["ead_share_pct"].iloc[0], "%"),
        (f"Top {n_top} loans as % of total EAD", top["cum_ead_share_pct"].iloc[-1], "%"),
        ("Total expected loss (sum PD x LGD x EAD)", el.sum() / m, "EUR M"),
        ("Total expected loss as % of EAD", 100.0 * el.sum() / ead.sum(), "%"),
        ("Annual spread income (sum spread x EAD), before costs", annual_spread_income_eur(loans) / m, "EUR M"),
        ("Largest single-name loss if default (EAD x LGD)", lgd_loss.max() / m, "EUR M"),
        ("Loans whose loss-if-default exceeds total portfolio EL", int((lgd_loss > el.sum()).sum()), "count"),
    ]
    return pd.DataFrame(rows, columns=["metric", "value", "unit"])


def grade_summary(loans: pd.DataFrame) -> pd.DataFrame:
    """PD, size and pricing by rating grade.

    ``el_rate_bps`` is the EAD-weighted expected loss per euro (PD x LGD) in
    bps, directly comparable with the EAD-weighted spread.
    """
    total_ead = loans["ead"].sum()

    def _row(g: pd.DataFrame) -> dict[str, float]:
        return {
            "pd_pct": 100.0 * g["pd"].mean(),
            "n_loans": len(g),
            "ead_eur": g["ead"].sum(),
            "ead_share_pct": 100.0 * g["ead"].sum() / total_ead,
            "lgd_ead_weighted_pct": 100.0 * weighted_average(g["lgd"], g["ead"]),
            "spread_ead_weighted_bps": weighted_average(g["spread_bps"], g["ead"]),
            "spread_min_bps": g["spread_bps"].min(),
            "spread_max_bps": g["spread_bps"].max(),
            "el_rate_bps": 1e4 * weighted_average(g["pd"] * g["lgd"], g["ead"]),
        }

    out = pd.DataFrame.from_dict({int(k): _row(g) for k, g in loans.groupby("rating_grade")}, orient="index")
    out["n_loans"] = out["n_loans"].astype("int64")
    out.index.name = "rating_grade"
    return out


def collateral_summary(loans: pd.DataFrame) -> pd.DataFrame:
    """LGD, number of loans and EAD by collateral type."""
    total_ead = loans["ead"].sum()
    g = loans.groupby("collateral", observed=True)
    out = pd.DataFrame({
        "lgd_pct": 100.0 * g["lgd"].mean(),
        "lgd_min_pct": 100.0 * g["lgd"].min(),
        "lgd_max_pct": 100.0 * g["lgd"].max(),
        "n_loans": g.size(),
        "ead_eur": g["ead"].sum(),
        "ead_share_pct": 100.0 * g["ead"].sum() / total_ead,
    })
    out.index = out.index.astype(str)
    out.index.name = "collateral"
    return out


def collateral_by_sector(loans: pd.DataFrame) -> pd.DataFrame:
    """Share of each sector's EAD (%) by collateral type; rows sum to 100."""
    tbl = pd.crosstab(loans["sector"], loans["collateral"], values=loans["ead"], aggfunc="sum", normalize="index")
    tbl = 100.0 * tbl.reindex(index=_sectors_present(loans), columns=list(config.COLLATERAL_TYPES)).fillna(0.0)
    tbl.columns = [f"{str(c).lower().replace(' ', '_')}_share_pct" for c in tbl.columns]
    tbl.index = tbl.index.astype(str)
    tbl.index.name = "sector"
    return tbl


def maturity_summary(loans: pd.DataFrame) -> pd.DataFrame:
    """Number of loans and EAD by maturity (years)."""
    total_ead = loans["ead"].sum()
    g = loans.groupby("maturity")
    out = pd.DataFrame({
        "n_loans": g.size(),
        "ead_eur": g["ead"].sum(),
        "ead_share_pct": 100.0 * g["ead"].sum() / total_ead,
    })
    out.index.name = "maturity_years"
    return out


def ead_quantiles(loans: pd.DataFrame, qs: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)) -> pd.DataFrame:
    """Quantiles and mean of the loan size distribution (EUR)."""
    labels = [("min" if q == 0 else "max" if q == 1 else f"p{q * 100:g}") for q in qs]
    out = pd.DataFrame({"statistic": labels, "ead_eur": loans["ead"].quantile(list(qs)).to_numpy()})
    mean_row = pd.DataFrame({"statistic": ["mean"], "ead_eur": [loans["ead"].mean()]})
    return pd.concat([out, mean_row], ignore_index=True)


def ead_by_sector_grade(loans: pd.DataFrame) -> pd.DataFrame:
    """EAD (EUR) by sector (rows, canonical order) x rating grade (columns), with totals."""
    pivot = loans.pivot_table(
        index="sector", columns="rating_grade", values="ead", aggfunc="sum", fill_value=0.0, observed=False
    ).reindex(index=_sectors_present(loans), columns=list(config.RATING_GRADES), fill_value=0.0)
    pivot.columns = [f"grade_{g}_eur" for g in pivot.columns]
    pivot["total_eur"] = pivot.sum(axis=1)
    pivot.loc["Total"] = pivot.sum(axis=0)
    pivot.index.name = "sector"
    return pivot.astype(float)


def spread_by_sector_grade(loans: pd.DataFrame) -> pd.DataFrame:
    """EAD-weighted spread (bps) by sector x grade; NaN where a cell is empty."""
    def _wavg(g: pd.DataFrame) -> float:
        return weighted_average(g["spread_bps"], g["ead"])

    cells = loans.groupby(["sector", "rating_grade"], observed=True)[["spread_bps", "ead"]].apply(_wavg)
    pivot = cells.unstack("rating_grade").reindex(index=_sectors_present(loans), columns=list(config.RATING_GRADES))
    pivot.columns = [f"grade_{g}_bps" for g in pivot.columns]
    pivot.index.name = "sector"
    return pivot


def spread_by_sector(loans: pd.DataFrame) -> pd.DataFrame:
    """EAD-weighted pricing by sector, with a grade-adjusted spread premium.

    ``spread_premium_vs_grade_bps`` is the EAD-weighted average of
    ``spread_i - mean spread of loan i's grade (EAD-weighted, whole book)``.
    A positive value means the sector is priced above other sectors for the
    same rating, i.e. it isolates sector pricing from rating mix.
    """
    grade_avg = loans.groupby("rating_grade")[["spread_bps", "ead"]].apply(
        lambda g: weighted_average(g["spread_bps"], g["ead"])
    )
    premium = loans["spread_bps"] - loans["rating_grade"].map(grade_avg)
    work = loans.assign(_premium=premium, _el_rate=loans["pd"] * loans["lgd"])

    def _row(g: pd.DataFrame) -> dict[str, float]:
        return {
            "spread_ead_weighted_bps": weighted_average(g["spread_bps"], g["ead"]),
            "el_rate_bps": 1e4 * weighted_average(g["_el_rate"], g["ead"]),
            "pd_ead_weighted_pct": 100.0 * weighted_average(g["pd"], g["ead"]),
            "avg_grade_ead_weighted": weighted_average(g["rating_grade"], g["ead"]),
            "spread_premium_vs_grade_bps": weighted_average(g["_premium"], g["ead"]),
        }

    rows = {s: _row(g) for s, g in work.groupby("sector", observed=True)}
    rows = {s: rows[s] for s in _sectors_present(loans) if s in rows}
    rows["Portfolio"] = _row(work)
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "sector"
    return out


def concentration_summary(loans: pd.DataFrame) -> pd.DataFrame:
    """HHI, effective number and Gini by borrower (loan) and by sector."""
    sector_ead = loans.groupby("sector", observed=True)["ead"].sum()
    rows = []
    for level, x in (("borrower", loans["ead"]), ("sector", sector_ead)):
        h = herfindahl_index(x)
        rows.append({
            "level": level,
            "n_units": int(len(x)),
            "hhi": h,
            "hhi_if_equal": 1.0 / len(x),
            "effective_number": 1.0 / h,
            "gini": gini_coefficient(x),
        })
    return pd.DataFrame(rows)


def concentration_curve(loans: pd.DataFrame) -> pd.DataFrame:
    """Cumulative share of EAD vs share of loans, loans sorted largest first.

    Starts at (0, 0) and ends at (100, 100). A perfectly even book lies on
    the diagonal; the further the curve bows above it, the more concentrated.
    """
    ead = np.sort(loans["ead"].to_numpy(dtype=float))[::-1]
    n = ead.size
    return pd.DataFrame({
        "loan_share_pct": 100.0 * np.arange(0, n + 1) / n,
        "cum_ead_share_pct": 100.0 * np.concatenate([[0.0], np.cumsum(ead)]) / ead.sum(),
    })


def top_share_table(
    loans: pd.DataFrame,
    loan_counts: Sequence[int] = (1, 5, 10, 20, 50),
    loan_fractions: Sequence[float] = (0.01, 0.05, 0.10, 0.20),
) -> pd.DataFrame:
    """Share of total EAD held by the largest loans (by count and by fraction)."""
    ead = np.sort(loans["ead"].to_numpy(dtype=float))[::-1]
    total, n = ead.sum(), ead.size
    rows = [{"group": f"Top {k} loans", "n_loans": k, "ead_share_pct": 100.0 * ead[:k].sum() / total}
            for k in loan_counts if k <= n]
    for f in loan_fractions:
        k = int(np.ceil(f * n))
        rows.append({"group": f"Top {f * 100:g}% of loans", "n_loans": k, "ead_share_pct": 100.0 * ead[:k].sum() / total})
    return pd.DataFrame(rows)

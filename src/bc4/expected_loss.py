"""Expected loss (Idea 1, Step 2): ``EL_i = PD_i * LGD_i * EAD_i``.

Every function works on any loan-level DataFrame with columns ``pd``,
``lgd`` and ``ead`` (plus ``sector`` / ``rating_grade`` / ``loan_id`` for
the tables). Nothing is cached or tied to the base portfolio, so a stressed
copy (e.g. PDs multiplied for the Step 10 stress test) goes through the same
code.

PDs are used as given: the bank's estimated PDs, **unfloored**. The 0.05%
regulatory floor applies only in regulatory calculations (Step 3); see
``docs/decisions.md``, decision 1.6.

Units: EUR; ``_pct`` = percent; ``_bps`` = basis points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bc4 import config
from bc4.utils import aggregate_with_total, weighted_average

# ---------------------------------------------------------------------------
# Loan level
# ---------------------------------------------------------------------------


def expected_loss(loans: pd.DataFrame) -> pd.Series:
    """Loan-level one-year expected loss ``EL_i = PD_i * LGD_i * EAD_i`` in EUR."""
    return (loans["pd"] * loans["lgd"] * loans["ead"]).rename("el_eur")


def expected_loss_rate(loans: pd.DataFrame) -> float:
    """Portfolio EL per euro lent, ``sum EL_i / sum EAD_i`` (decimal)."""
    return float(expected_loss(loans).sum() / loans["ead"].sum())


def loan_el_table(loans: pd.DataFrame) -> pd.DataFrame:
    """Loan-level table with EL added (one row per loan, input order).

    Columns: identifiers, ``ead_eur``, ``pd_pct``, ``lgd_pct``,
    ``el_rate_bps`` (PD x LGD), ``el_eur`` and ``el_share_pct`` (share of
    total portfolio EL).
    """
    el = expected_loss(loans)
    return pd.DataFrame({
        "loan_id": loans["loan_id"].astype(str),
        "sector": loans["sector"].astype(str),
        "rating_grade": loans["rating_grade"],
        "collateral": loans["collateral"].astype(str),
        "maturity_years": loans["maturity"],
        "ead_eur": loans["ead"],
        "pd_pct": 100.0 * loans["pd"],
        "lgd_pct": 100.0 * loans["lgd"],
        "el_rate_bps": 1e4 * loans["pd"] * loans["lgd"],
        "el_eur": el,
        "el_share_pct": 100.0 * el / el.sum(),
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def el_by_group(loans: pd.DataFrame, by: str = "sector", total_label: str = "Portfolio") -> pd.DataFrame:
    """Expected loss aggregated by ``by`` (e.g. sector or rating grade), with a total row.

    Columns
    -------
    n_loans, ead_eur, ead_share_pct
        Size of the group.
    el_eur, el_share_pct
        EL of the group and its share of total EL.
    el_rate_pct
        EL per euro lent *in the group*, ``EL_g / EAD_g``.
    el_of_total_ead_pct
        Contribution to the portfolio EL rate, ``EL_g / EAD_total``; sums to
        the portfolio EL rate.
    el_to_ead_share_ratio
        ``el_share / ead_share`` (> 1: the group loses more than its size suggests).
    pd_ead_weighted_pct, lgd_ead_weighted_pct
        EAD-weighted average PD and LGD of the group.
    """
    total_ead = loans["ead"].sum()
    work = loans.assign(_el=expected_loss(loans))
    total_el = work["_el"].sum()

    def _row(g: pd.DataFrame) -> dict[str, float]:
        ead, el = g["ead"].sum(), g["_el"].sum()
        return {
            "n_loans": len(g),
            "ead_eur": ead,
            "ead_share_pct": 100.0 * ead / total_ead,
            "el_eur": el,
            "el_share_pct": 100.0 * el / total_el,
            "el_rate_pct": 100.0 * el / ead,
            "el_of_total_ead_pct": 100.0 * el / total_ead,
            "el_to_ead_share_ratio": (el / total_el) / (ead / total_ead),
            "pd_ead_weighted_pct": 100.0 * weighted_average(g["pd"], g["ead"]),
            "lgd_ead_weighted_pct": 100.0 * weighted_average(g["lgd"], g["ead"]),
        }

    out = aggregate_with_total(work, by, _row, total_label)
    out["n_loans"] = out["n_loans"].astype("int64")
    return out


def top_el_contributors(loans: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The ``n`` loans with the largest EL (ties broken by ``loan_id``).

    Includes each loan's EAD rank in the book, to show whether the largest
    exposures are also the largest expected losses.
    """
    tbl = loan_el_table(loans)
    tbl["ead_rank"] = tbl["ead_eur"].rank(ascending=False, method="min").astype("int64")
    tbl["ead_share_pct"] = 100.0 * tbl["ead_eur"] / tbl["ead_eur"].sum()
    top = tbl.sort_values(["el_eur", "loan_id"], ascending=[False, True], kind="mergesort").head(n).reset_index(drop=True)
    top.insert(0, "el_rank", np.arange(1, len(top) + 1))
    top["cum_el_share_pct"] = top["el_share_pct"].cumsum()
    cols = ["el_rank", "loan_id", "sector", "rating_grade", "collateral", "ead_eur", "ead_rank", "ead_share_pct",
            "pd_pct", "lgd_pct", "el_eur", "el_share_pct", "cum_el_share_pct"]
    return top[cols]


def large_exposure_el(
    loans: pd.DataFrame,
    threshold_eur: float = config.LARGE_EXPOSURE_THRESHOLD_EUR,
) -> pd.DataFrame:
    """Share of EAD vs share of EL for loans with ``EAD >= threshold_eur`` and the rest.

    Answers: do the large tickets dominate expected loss, or only concentration?
    """
    el = expected_loss(loans)
    is_large = loans["ead"] >= threshold_eur
    total_ead, total_el = loans["ead"].sum(), el.sum()
    rows = []
    for label, mask in ((f"EAD >= EUR {threshold_eur / config.EUR_PER_MILLION:g} M", is_large),
                        (f"EAD < EUR {threshold_eur / config.EUR_PER_MILLION:g} M", ~is_large),
                        ("Portfolio", pd.Series(True, index=loans.index))):
        ead, e = loans.loc[mask, "ead"].sum(), el[mask].sum()
        rows.append({
            "group": label,
            "n_loans": int(mask.sum()),
            "ead_eur": ead,
            "ead_share_pct": 100.0 * ead / total_ead,
            "el_eur": e,
            "el_share_pct": 100.0 * e / total_el,
            "el_rate_bps": 1e4 * e / ead if ead > 0 else np.nan,
            "loss_if_default_eur": (loans.loc[mask, "ead"] * loans.loc[mask, "lgd"]).sum(),
        })
    return pd.DataFrame(rows)


def el_decomposition(loans: pd.DataFrame, by: str = "sector", total_label: str = "Portfolio") -> pd.DataFrame:
    """Decompose each group's EL rate into averages and a PD-LGD covariance term.

    With EAD weights ``w_i = EAD_i / EAD_g``, the identity

    ``EL_g / EAD_g = sum_i w_i PD_i LGD_i = PD_bar * LGD_bar + Cov_w(PD, LGD)``

    holds exactly, where ``PD_bar`` and ``LGD_bar`` are EAD-weighted means.
    So ``PD_bar * LGD_bar * EAD`` differs from the true EL by
    ``Cov_w(PD, LGD) * EAD``. The "simple" naive figure uses unweighted means.

    Columns (rates in bps): ``el_rate_bps`` (EL/EAD), ``wavg_pd_lgd_bps``
    (EAD-weighted mean of PD x LGD, computed directly), ``pd_bar_x_lgd_bar_bps``,
    ``cov_pd_lgd_bps``, and EUR columns ``el_eur``, ``naive_el_eur``
    (``PD_bar * LGD_bar * EAD``), ``naive_minus_el_eur`` and
    ``naive_simple_el_eur`` (unweighted means x EAD).
    """
    def _row(g: pd.DataFrame) -> dict[str, float]:
        w, p, l = g["ead"], g["pd"], g["lgd"]
        ead = w.sum()
        el = float((p * l * w).sum())
        pd_bar, lgd_bar = weighted_average(p, w), weighted_average(l, w)
        cov = weighted_average((p - pd_bar) * (l - lgd_bar), w)
        return {
            "pd_ead_weighted_pct": 100.0 * pd_bar,
            "lgd_ead_weighted_pct": 100.0 * lgd_bar,
            "el_rate_bps": 1e4 * el / ead,
            "wavg_pd_lgd_bps": 1e4 * weighted_average(p * l, w),
            "pd_bar_x_lgd_bar_bps": 1e4 * pd_bar * lgd_bar,
            "cov_pd_lgd_bps": 1e4 * cov,
            "el_eur": el,
            "naive_el_eur": pd_bar * lgd_bar * ead,
            "naive_minus_el_eur": pd_bar * lgd_bar * ead - el,
            "naive_simple_el_eur": p.mean() * l.mean() * ead,
        }

    return aggregate_with_total(loans, by, _row, total_label)

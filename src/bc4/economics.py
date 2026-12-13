"""Loan economics before capital: spread income, expected loss, operating cost, net income.

``net_income_i = spread_i * EAD_i - EL_i - operating_cost_rate * EAD_i``

with ``spread_i = spread_bps_i / 10,000`` (decimal) and the operating cost
rate from :data:`bc4.config.POLICY`. This is the numerator of RAROC; Step 9
reuses :func:`net_income` as is. No capital is involved here.

All functions accept any loan-level DataFrame with ``spread_bps``, ``ead``,
``pd`` and ``lgd`` (stressed copies included). Units: EUR per year.
"""

from __future__ import annotations

import pandas as pd

from bc4 import config
from bc4.expected_loss import expected_loss
from bc4.utils import aggregate_with_total, weighted_average

BPS_PER_UNIT: float = 10_000.0


def spread_decimal(loans: pd.DataFrame) -> pd.Series:
    """Spread as a decimal fraction per year (155 bps -> 0.0155)."""
    return (loans["spread_bps"] / BPS_PER_UNIT).rename("spread")


def spread_income(loans: pd.DataFrame) -> pd.Series:
    """Annual interest margin over funding cost, ``spread_i * EAD_i`` (EUR)."""
    return (spread_decimal(loans) * loans["ead"]).rename("spread_income_eur")


def operating_cost(loans: pd.DataFrame, rate: float = config.POLICY.operating_cost_rate) -> pd.Series:
    """Annual operating cost, ``rate * EAD_i`` (EUR)."""
    return (rate * loans["ead"]).rename("operating_cost_eur")


def net_income(loans: pd.DataFrame, operating_cost_rate: float = config.POLICY.operating_cost_rate) -> pd.Series:
    """Annual net income per loan before capital charges (EUR).

    ``spread_i * EAD_i - PD_i * LGD_i * EAD_i - operating_cost_rate * EAD_i``.
    """
    ni = spread_income(loans) - expected_loss(loans) - operating_cost(loans, operating_cost_rate)
    return ni.rename("net_income_eur")


def loan_economics(loans: pd.DataFrame, operating_cost_rate: float = config.POLICY.operating_cost_rate) -> pd.DataFrame:
    """Loan-level P&L components (EUR): spread income, EL, operating cost, net income."""
    return pd.DataFrame({
        "spread_income_eur": spread_income(loans),
        "el_eur": expected_loss(loans),
        "operating_cost_eur": operating_cost(loans, operating_cost_rate),
        "net_income_eur": net_income(loans, operating_cost_rate),
    })


def economics_by_group(
    loans: pd.DataFrame,
    by: str = "sector",
    operating_cost_rate: float = config.POLICY.operating_cost_rate,
    total_label: str = "Portfolio",
) -> pd.DataFrame:
    """P&L before capital aggregated by ``by``, with a total row.

    Columns: ``ead_eur``, the four P&L components in EUR, the same per euro
    lent in bps (``spread_bps``, ``el_rate_bps``, ``operating_cost_bps``,
    ``net_margin_bps``), ``el_of_spread_income_pct`` and
    ``el_and_cost_of_spread_income_pct``.
    """
    work = pd.concat([loans, loan_economics(loans, operating_cost_rate)], axis=1)

    def _row(g: pd.DataFrame) -> dict[str, float]:
        ead = g["ead"].sum()
        si, el, oc, ni = (g[c].sum() for c in ("spread_income_eur", "el_eur", "operating_cost_eur", "net_income_eur"))
        return {
            "ead_eur": ead,
            "spread_income_eur": si,
            "el_eur": el,
            "operating_cost_eur": oc,
            "net_income_eur": ni,
            "spread_bps": weighted_average(g["spread_bps"], g["ead"]),
            "el_rate_bps": BPS_PER_UNIT * el / ead,
            "operating_cost_bps": BPS_PER_UNIT * oc / ead,
            "net_margin_bps": BPS_PER_UNIT * ni / ead,
            "el_of_spread_income_pct": 100.0 * el / si,
            "el_and_cost_of_spread_income_pct": 100.0 * (el + oc) / si,
        }

    return aggregate_with_total(work, by, _row, total_label)

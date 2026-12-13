"""Tests for expected loss (bc4.expected_loss) and loan economics (bc4.economics)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bc4 import config
from bc4 import economics as eco
from bc4 import expected_loss as elm


@pytest.fixture
def hand() -> pd.DataFrame:
    """Three loans whose EL and net income are computed by hand below."""
    return pd.DataFrame({
        "loan_id": ["A", "B", "C"],
        "sector": ["Energy", "Energy", "Retail"],
        "rating_grade": [5, 6, 4],
        "collateral": ["Unsecured", "Real estate", "Receivables"],
        "maturity": [2.5, 3.0, 1.0],
        "ead": [1_000_000.0, 2_000_000.0, 500_000.0],
        "pd": [0.01, 0.04, 0.006],
        "lgd": [0.45, 0.35, 0.40],
        "spread_bps": [155.0, 290.0, 160.0],
    })


# ---------------------------------------------------------------------------
# Expected loss
# ---------------------------------------------------------------------------


def test_el_hand_computed(hand: pd.DataFrame) -> None:
    # A: 1% x 45% x 1,000,000 = 4,500 (statement, Idea 1)
    # B: 4% x 35% x 2,000,000 = 28,000
    # C: 0.6% x 40% x 500,000 = 1,200
    el = elm.expected_loss(hand)
    assert el.tolist() == pytest.approx([4_500.0, 28_000.0, 1_200.0])
    assert elm.expected_loss_rate(hand) == pytest.approx(33_700.0 / 3_500_000.0)


def test_el_by_group_hand(hand: pd.DataFrame) -> None:
    tbl = elm.el_by_group(hand, "sector")
    assert tbl.loc["Energy", "el_eur"] == pytest.approx(32_500.0)
    assert tbl.loc["Retail", "el_eur"] == pytest.approx(1_200.0)
    assert tbl.loc["Energy", "el_rate_pct"] == pytest.approx(100 * 32_500.0 / 3_000_000.0)
    assert tbl.loc["Portfolio", "el_eur"] == pytest.approx(33_700.0)


def test_sector_el_sums_to_total(loans: pd.DataFrame) -> None:
    tbl = elm.el_by_group(loans, "sector")
    body = tbl.drop(index="Portfolio")
    total = elm.expected_loss(loans).sum()
    assert body["el_eur"].sum() == pytest.approx(total)
    assert tbl.loc["Portfolio", "el_eur"] == pytest.approx(total)
    assert body["el_share_pct"].sum() == pytest.approx(100.0)
    assert body["ead_share_pct"].sum() == pytest.approx(100.0)
    # contributions to the portfolio EL rate add up to it
    assert body["el_of_total_ead_pct"].sum() == pytest.approx(tbl.loc["Portfolio", "el_rate_pct"])


def test_grade_el_sums_to_total(loans: pd.DataFrame) -> None:
    tbl = elm.el_by_group(loans, "rating_grade")
    assert list(tbl.index[:-1]) == list(config.RATING_GRADES)
    assert tbl.drop(index="Portfolio")["el_eur"].sum() == pytest.approx(elm.expected_loss(loans).sum())


def test_el_rate_is_ead_weighted_pd_lgd(loans: pd.DataFrame) -> None:
    tbl = elm.el_by_group(loans, "sector")
    for sector, g in loans.groupby("sector", observed=True):
        expected = 100.0 * np.average(g["pd"] * g["lgd"], weights=g["ead"])
        assert tbl.loc[sector, "el_rate_pct"] == pytest.approx(expected)


def test_decomposition_identity(loans: pd.DataFrame) -> None:
    dec = elm.el_decomposition(loans, "sector")
    assert np.allclose(dec["el_rate_bps"], dec["wavg_pd_lgd_bps"])
    assert np.allclose(dec["el_rate_bps"], dec["pd_bar_x_lgd_bar_bps"] + dec["cov_pd_lgd_bps"])
    ead = loans.groupby("sector", observed=True)["ead"].sum().reindex(dec.index[:-1])
    assert np.allclose(dec["naive_minus_el_eur"].iloc[:-1], -dec["cov_pd_lgd_bps"].iloc[:-1] / 1e4 * ead)


def test_decomposition_covariance_hand(hand: pd.DataFrame) -> None:
    # A single-PD or single-LGD group has zero covariance: naive == true EL.
    one = hand.assign(lgd=0.45)
    dec = elm.el_decomposition(one, "sector")
    assert dec["cov_pd_lgd_bps"].abs().max() == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(dec["naive_el_eur"], dec["el_eur"])


def test_top_el_contributors(loans: pd.DataFrame) -> None:
    top = elm.top_el_contributors(loans, n=5)
    assert top["el_eur"].is_monotonic_decreasing
    assert top["el_rank"].tolist() == [1, 2, 3, 4, 5]
    assert np.allclose(top["cum_el_share_pct"], top["el_share_pct"].cumsum())


def test_large_exposure_partition(loans: pd.DataFrame) -> None:
    tbl = elm.large_exposure_el(loans, threshold_eur=400_000.0).set_index("group")
    large, rest, total = tbl.iloc[0], tbl.iloc[1], tbl.iloc[2]
    assert large["n_loans"] + rest["n_loans"] == total["n_loans"] == len(loans)
    assert large["el_eur"] + rest["el_eur"] == pytest.approx(total["el_eur"])
    assert large["ead_share_pct"] + rest["ead_share_pct"] == pytest.approx(100.0)


def test_el_reusable_on_stressed_copy(loans: pd.DataFrame) -> None:
    stressed = loans.assign(pd=loans["pd"] * 2.0)
    assert elm.expected_loss(stressed).sum() == pytest.approx(2.0 * elm.expected_loss(loans).sum())
    assert loans["pd"].max() < 0.2  # the original frame is untouched


# ---------------------------------------------------------------------------
# Net income
# ---------------------------------------------------------------------------


def test_spread_bps_to_decimal() -> None:
    assert eco.spread_decimal(pd.DataFrame({"spread_bps": [155.0, 100.0]})).tolist() == pytest.approx([0.0155, 0.01])


def test_net_income_hand_computed(hand: pd.DataFrame) -> None:
    # A: spread 155 bps x 1,000,000 = 15,500; EL 4,500; op cost 0.35% x 1,000,000 = 3,500 -> 7,500
    # B: 290 bps x 2,000,000 = 58,000; EL 28,000; op cost 7,000 -> 23,000
    # C: 160 bps x 500,000 = 8,000; EL 1,200; op cost 1,750 -> 5,050
    assert config.POLICY.operating_cost_rate == 0.0035
    ni = eco.net_income(hand)
    assert ni.tolist() == pytest.approx([7_500.0, 23_000.0, 5_050.0])
    parts = eco.loan_economics(hand)
    assert np.allclose(parts["spread_income_eur"] - parts["el_eur"] - parts["operating_cost_eur"], parts["net_income_eur"])


def test_net_income_custom_cost_rate(hand: pd.DataFrame) -> None:
    ni = eco.net_income(hand.iloc[[0]], operating_cost_rate=0.0)
    assert ni.iloc[0] == pytest.approx(15_500.0 - 4_500.0)


def test_economics_by_group_sums(loans: pd.DataFrame) -> None:
    tbl = eco.economics_by_group(loans, "sector")
    body = tbl.drop(index="Portfolio")
    for col in ("spread_income_eur", "el_eur", "operating_cost_eur", "net_income_eur"):
        assert body[col].sum() == pytest.approx(tbl.loc["Portfolio", col])
    assert tbl.loc["Portfolio", "net_income_eur"] == pytest.approx(eco.net_income(loans).sum())
    assert np.allclose(tbl["operating_cost_bps"], 1e4 * config.POLICY.operating_cost_rate)

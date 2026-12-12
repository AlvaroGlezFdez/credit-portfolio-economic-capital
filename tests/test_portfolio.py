"""Tests for the descriptive analytics (bc4.portfolio) and reporting helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bc4 import config
from bc4 import portfolio as pf
from bc4.data import _finalise_portfolio_dtypes
from bc4.reporting import save_table, to_report_units


@pytest.fixture
def loans(raw_portfolio: pd.DataFrame) -> pd.DataFrame:
    return _finalise_portfolio_dtypes(raw_portfolio, config.SECTOR_ORDER)


def test_weighted_average() -> None:
    assert pf.weighted_average([1.0, 3.0], [1.0, 1.0]) == pytest.approx(2.0)
    assert pf.weighted_average([1.0, 3.0], [3.0, 1.0]) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        pf.weighted_average([1.0], [0.0])
    with pytest.raises(ValueError):
        pf.weighted_average([1.0, 2.0], [1.0])


def test_expected_loss_matches_statement_example() -> None:
    # Statement, Idea 1: 1% x 45% x EUR 1,000,000 = EUR 4,500
    df = pd.DataFrame({"pd": [0.01], "lgd": [0.45], "ead": [1_000_000.0]})
    assert pf.expected_loss(df).iloc[0] == pytest.approx(4_500.0)


@pytest.mark.parametrize("n", [1, 7, 100])
def test_hhi_equal_exposures(n: int) -> None:
    x = np.full(n, 3.0)
    assert pf.herfindahl_index(x) == pytest.approx(1.0 / n)
    assert pf.gini_coefficient(x) == pytest.approx(0.0, abs=1e-12)


def test_hhi_single_name_and_known_value() -> None:
    assert pf.herfindahl_index([0.0, 5.0, 0.0]) == pytest.approx(1.0)
    assert pf.herfindahl_index([1.0, 3.0]) == pytest.approx(0.25**2 + 0.75**2)
    with pytest.raises(ValueError):
        pf.herfindahl_index([])


def test_gini_extreme_concentration() -> None:
    n = 1000
    x = np.zeros(n)
    x[0] = 1.0
    assert pf.gini_coefficient(x) == pytest.approx(1.0 - 1.0 / n)


def test_sector_summary_totals(loans: pd.DataFrame) -> None:
    tbl = pf.sector_summary(loans)
    sectors = tbl.drop(index="Portfolio")
    assert list(sectors.index) == list(config.SECTOR_ORDER)
    assert sectors["ead_eur"].sum() == pytest.approx(loans["ead"].sum())
    assert sectors["ead_share_pct"].sum() == pytest.approx(100.0)
    assert sectors["n_loans"].sum() == len(loans)
    expected = 100.0 * np.average(loans["pd"], weights=loans["ead"])
    assert tbl.loc["Portfolio", "pd_ead_weighted_pct"] == pytest.approx(expected)
    assert tbl.loc["Portfolio", "pd_simple_avg_pct"] == pytest.approx(100.0 * loans["pd"].mean())


def test_top_loans_ranking_and_shares(loans: pd.DataFrame) -> None:
    top = pf.top_loans(loans, n=5)
    assert len(top) == 5
    assert top["ead_eur"].is_monotonic_decreasing
    assert np.allclose(top["cum_ead_share_pct"], top["ead_share_pct"].cumsum())
    assert np.allclose(top["loss_if_default_eur"], top["ead_eur"] * top["lgd_pct"] / 100)
    total_el = pf.expected_loss(loans).sum()
    assert np.allclose(top["loss_vs_portfolio_el_x"], top["loss_if_default_eur"] / total_el)
    # deterministic tie-break on loan_id
    assert top["loan_id"].tolist() == pf.top_loans(loans, n=5)["loan_id"].tolist()


def test_high_risk_share(loans: pd.DataFrame) -> None:
    share = pf.high_risk_ead_share(loans, (5, 6, 7))
    expected = loans.loc[loans["rating_grade"] >= 5, "ead"].sum() / loans["ead"].sum()
    assert share == pytest.approx(expected)
    assert pf.high_risk_ead_share(loans, tuple(config.RATING_GRADES)) == pytest.approx(1.0)


def test_concentration_curve_endpoints(loans: pd.DataFrame) -> None:
    curve = pf.concentration_curve(loans)
    assert curve.iloc[0].tolist() == [0.0, 0.0]
    assert curve.iloc[-1].tolist() == pytest.approx([100.0, 100.0])
    assert curve["cum_ead_share_pct"].is_monotonic_increasing
    # largest-first curve lies on or above the diagonal
    assert (curve["cum_ead_share_pct"] >= curve["loan_share_pct"] - 1e-9).all()


def test_concentration_summary(loans: pd.DataFrame) -> None:
    tbl = pf.concentration_summary(loans).set_index("level")
    assert tbl.loc["borrower", "effective_number"] == pytest.approx(1.0 / tbl.loc["borrower", "hhi"])
    assert tbl.loc["borrower", "hhi"] >= tbl.loc["borrower", "hhi_if_equal"]
    assert tbl.loc["sector", "n_units"] == len(config.SECTOR_ORDER)


def test_ead_by_sector_grade_totals(loans: pd.DataFrame) -> None:
    pivot = pf.ead_by_sector_grade(loans)
    assert pivot.loc["Total", "total_eur"] == pytest.approx(loans["ead"].sum())
    grade_cols = [c for c in pivot.columns if c.startswith("grade_")]
    assert np.allclose(pivot[grade_cols].sum(axis=1), pivot["total_eur"])


def test_spread_premium_is_zero_on_average(loans: pd.DataFrame) -> None:
    tbl = pf.spread_by_sector(loans)
    assert tbl.loc["Portfolio", "spread_premium_vs_grade_bps"] == pytest.approx(0.0, abs=1e-9)


def test_grade_summary(loans: pd.DataFrame) -> None:
    tbl = pf.grade_summary(loans)
    assert list(tbl.index) == list(config.RATING_GRADES)
    assert tbl["ead_share_pct"].sum() == pytest.approx(100.0)
    assert tbl["pd_pct"].is_monotonic_increasing


def test_to_report_units_and_save(tmp_path, loans: pd.DataFrame) -> None:
    df = pd.DataFrame({"ead_eur": [1_234_567.0], "share_pct": [12.345678], "n": [3]})
    out = to_report_units(df)
    assert list(out.columns) == ["ead_eur_m", "share_pct", "n"]
    assert out.loc[0, "ead_eur_m"] == pytest.approx(1.235)
    assert out.loc[0, "share_pct"] == pytest.approx(12.346)
    path = save_table(pf.sector_summary(loans), "test_table", tables_dir=tmp_path)
    back = pd.read_csv(path)
    assert back.columns[0] == "sector" and "ead_eur_m" in back.columns


def test_collateral_by_sector_rows_sum_to_100(loans: pd.DataFrame) -> None:
    tbl = pf.collateral_by_sector(loans)
    assert list(tbl.index) == list(config.SECTOR_ORDER)
    assert np.allclose(tbl.sum(axis=1), 100.0)


def test_annual_spread_income() -> None:
    df = pd.DataFrame({"spread_bps": [155.0, 100.0], "ead": [1_000_000.0, 2_000_000.0]})
    assert pf.annual_spread_income_eur(df) == pytest.approx(15_500.0 + 20_000.0)

"""Tests for the Basel IRB capital formula (bc4.basel)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from bc4 import basel as bs
from bc4 import config


def _loan(pd_: float, lgd: float, m: float, ead: float, **extra: object) -> pd.DataFrame:
    return pd.DataFrame([{"loan_id": "X", "pd": pd_, "lgd": lgd, "maturity": m, "ead": ead, **extra}])


# ---------------------------------------------------------------------------
# Statement worked example and hand-checked loan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("assumptions", [bs.STATEMENT, bs.HEADLINE])
def test_statement_worked_example(assumptions: bs.IRBAssumptions) -> None:
    # EAD 1,000,000, PD 1%, LGD 45%, M = 2.5: neither the floor nor the maturity bounds bind.
    row = bs.irb_capital(_loan(0.01, 0.45, 2.5, 1_000_000.0), assumptions).iloc[0]
    assert row["w"] == pytest.approx(0.393, abs=5e-4)
    assert row["rho"] == pytest.approx(0.193, abs=5e-4)
    assert row["b"] == pytest.approx(0.137, abs=5e-4)
    assert row["stressed_pd"] == pytest.approx(0.14, abs=1e-3)  # "1% becomes 14%"
    assert row["k"] == pytest.approx(0.0739, abs=5e-5)
    assert row["rwa_eur"] == pytest.approx(923_168.0, abs=1.0)
    assert row["capital_eur"] == pytest.approx(73_853.0, abs=1.0)


def test_hand_checked_loan_p0001() -> None:
    # P0001: Manufacturing, grade 4, EAD 436,000, LGD 45%, M = 4, PD 0.6%
    row = bs.irb_capital(_loan(0.006, 0.45, 4.0, 436_000.0)).iloc[0]
    assert row["rho"] == pytest.approx(0.209, abs=5e-4)
    assert row["stressed_pd"] == pytest.approx(0.108, abs=5e-4)
    assert row["maturity_factor"] == pytest.approx(1.63, abs=5e-3)
    assert row["k"] == pytest.approx(0.0748, abs=5e-5)
    assert row["capital_eur"] == pytest.approx(32_600.0, abs=50.0)


def test_capital_k_matches_irb_capital() -> None:
    loans = pd.DataFrame({"loan_id": list("abc"), "pd": [0.001, 0.02, 0.1], "lgd": [0.35, 0.4, 0.45],
                          "maturity": [1.0, 3.0, 5.0], "ead": [1.0, 2.0, 3.0]})
    irb = bs.irb_capital(loans)
    assert np.allclose(irb["k"], bs.capital_k(loans["pd"], loans["lgd"], loans["maturity"]))


def test_stressed_pd_is_conditional_pd_at_worst_economy() -> None:
    rho = bs.asset_correlation(0.01)
    y_star = norm.ppf(0.001)  # -3.09
    assert y_star == pytest.approx(-3.09, abs=5e-3)
    assert bs.stressed_pd(0.01, rho, 0.999) == pytest.approx(bs.conditional_pd(0.01, rho, y_star))
    assert bs.conditional_pd(0.01, rho, 0.0) < 0.01  # normal economy: below the unconditional PD


# ---------------------------------------------------------------------------
# PD floor and maturity bounds
# ---------------------------------------------------------------------------


def test_pd_floor_applied_everywhere() -> None:
    row = bs.irb_capital(_loan(0.0002, 0.45, 2.5, 1.0), bs.HEADLINE).iloc[0]
    assert row["pd_reg"] == pytest.approx(0.0005)
    # every component equals the calculation at PD = 0.05% (w, rho, b, N^-1(PD) and PD x LGD)
    ref = bs.irb_capital(_loan(0.0005, 0.45, 2.5, 1.0), bs.HEADLINE).iloc[0]
    for col in ("w", "rho", "b", "maturity_factor", "stressed_pd", "ul_per_eur", "k"):
        assert row[col] == pytest.approx(ref[col])
    stmt = bs.irb_capital(_loan(0.0002, 0.45, 2.5, 1.0), bs.STATEMENT).iloc[0]
    assert stmt["pd_reg"] == pytest.approx(config.STATEMENT_PD_FLOOR)


def test_pd_above_floor_untouched() -> None:
    assert bs.floored_pd([0.0005, 0.006, 0.1]).tolist() == pytest.approx([0.0005, 0.006, 0.1])
    assert bs.floored_pd(0.0003, 0.0005) == pytest.approx(0.0005)


@pytest.mark.parametrize(("m", "expected"), [(7.0, 5.0), (5.0, 5.0), (3.0, 3.0), (1.0, 1.0), (0.5, 1.0), (0.1, 1.0)])
def test_maturity_bounds(m: float, expected: float) -> None:
    assert bs.bounded_maturity(m) == pytest.approx(expected)
    assert bs.irb_capital(_loan(0.006, 0.45, m, 1.0), bs.HEADLINE)["maturity_reg"].iloc[0] == pytest.approx(expected)
    # statement assumptions: maturity used as given
    assert bs.irb_capital(_loan(0.006, 0.45, m, 1.0), bs.STATEMENT)["maturity_reg"].iloc[0] == pytest.approx(m)


def test_m7_capped_at_m5() -> None:
    k7 = bs.irb_capital(_loan(0.006, 0.45, 7.0, 1.0), bs.HEADLINE)["k"].iloc[0]
    k5 = bs.irb_capital(_loan(0.006, 0.45, 5.0, 1.0), bs.HEADLINE)["k"].iloc[0]
    k7_raw = bs.irb_capital(_loan(0.006, 0.45, 7.0, 1.0), bs.STATEMENT)["k"].iloc[0]
    assert k7 == pytest.approx(k5)
    assert k7_raw > k5


def test_invalid_pd_raises() -> None:
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            bs.asset_correlation(bad)


# ---------------------------------------------------------------------------
# Shape of the function
# ---------------------------------------------------------------------------


def test_rho_decreasing_in_pd_and_bounded() -> None:
    grid = np.logspace(-4, np.log10(0.5), 500)
    rho = bs.asset_correlation(grid)
    assert np.all(np.diff(rho) < 0)
    assert rho.max() <= bs.RHO_MAX and rho.min() >= bs.RHO_MIN


def test_k_increasing_in_maturity() -> None:
    m = np.linspace(0.5, 10.0, 200)
    for p in (0.0005, 0.006, 0.04, 0.1):
        assert np.all(np.diff(bs.capital_k(p, 0.45, m)) > 0)


def test_k_increasing_in_pd_over_relevant_range() -> None:
    p = np.logspace(np.log10(0.0005), np.log10(0.2), 300)
    assert np.all(np.diff(bs.capital_k(p, 0.45, 2.5)) > 0)


def test_capital_identity(loans: pd.DataFrame) -> None:
    irb = bs.irb_capital(loans)
    assert np.allclose(irb["capital_eur"], config.MIN_CAPITAL_RATIO * irb["rwa_eur"])
    assert np.allclose(irb["capital_eur"], irb["k"] * loans["ead"])
    assert np.allclose(irb["rwa_eur"], config.RWA_MULTIPLIER * irb["k"] * loans["ead"])


# ---------------------------------------------------------------------------
# Aggregation and reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("by", ["sector", "rating_grade"])
def test_group_capital_sums_to_total(loans: pd.DataFrame, by: str) -> None:
    tbl = bs.capital_by_group(loans, by)
    body = tbl.drop(index="Portfolio")
    total = bs.total_capital(loans)
    assert body["capital_eur"].sum() == pytest.approx(total)
    assert tbl.loc["Portfolio", "capital_eur"] == pytest.approx(total)
    assert body["capital_share_pct"].sum() == pytest.approx(100.0)
    assert np.allclose(tbl["rwa_density_pct"], 100.0 * tbl["rwa_eur"] / tbl["ead_eur"])
    assert np.allclose(tbl["k_avg_pct"], tbl["rwa_density_pct"] * config.MIN_CAPITAL_RATIO)


def test_loan_table_matches_totals(loans: pd.DataFrame) -> None:
    tbl = bs.loan_capital_table(loans)
    assert len(tbl) == len(loans)
    assert tbl["capital_eur"].sum() == pytest.approx(bs.total_capital(loans))


def test_reconciliation_closes(loans: pd.DataFrame) -> None:
    loans = loans.assign(maturity=np.where(np.arange(len(loans)) % 4 == 0, 7.0, loans["maturity"]))
    scenarios, waterfall = bs.reconciliation(loans)
    caps = scenarios["capital_eur"].to_numpy()
    assert caps[0] == pytest.approx(bs.total_capital(loans, bs.STATEMENT))
    assert caps[3] == pytest.approx(bs.total_capital(loans, bs.HEADLINE))
    steps = waterfall["amount_eur"].to_numpy()
    assert steps[0] + steps[1] + steps[2] + steps[3] == pytest.approx(steps[4])
    assert steps[1] > 0  # raising the floor raises capital (grade-1 loans at 0.03% in the fixture)
    assert steps[2] < 0  # capping 7-year loans at 5 lowers capital

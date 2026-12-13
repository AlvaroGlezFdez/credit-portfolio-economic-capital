"""Tests for the Vasicek one-factor model (bc4.vasicek) and Step 4's synthetic-data logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from bc4 import basel as bs
from bc4 import config
from bc4 import vasicek as vs
from bc4.steps import step04_vasicek as s4
from bc4.utils import rng_stream

RHO_EXAMPLE = float(bs.asset_correlation(0.01))

# ---------------------------------------------------------------------------
# (a) Conditional PD: the statement's example
# ---------------------------------------------------------------------------


def test_example_rho_is_statement_value() -> None:
    assert RHO_EXAMPLE == pytest.approx(0.193, abs=5e-4)


def test_conditional_pd_reproduces_statement() -> None:
    # 1-in-1,000 economy: "1% becomes about 14%"
    assert vs.conditional_pd(0.01, RHO_EXAMPLE, -3.09) == pytest.approx(0.14, abs=1e-3)
    y_star = vs.worst_economy(0.999)
    assert y_star == pytest.approx(-3.0902, abs=1e-4)
    bracket = norm.cdf((norm.ppf(0.01) + np.sqrt(RHO_EXAMPLE) * norm.ppf(0.999)) / np.sqrt(1.0 - RHO_EXAMPLE))
    assert vs.conditional_pd(0.01, RHO_EXAMPLE, y_star) == pytest.approx(bracket, rel=1e-12)
    # and it is exactly the stressed PD inside Step 3's K
    row = bs.irb_capital(pd.DataFrame([{"loan_id": "X", "pd": 0.01, "lgd": 0.45, "maturity": 2.5, "ead": 1e6}])).iloc[0]
    assert row["stressed_pd"] == pytest.approx(bracket, rel=1e-12)


def test_conditional_pd_ordering_across_economies() -> None:
    values = [float(vs.conditional_pd(0.01, RHO_EXAMPLE, y)) for y in (0.0, -2.0, -3.09)]
    assert values[0] < 0.01 < values[1] < values[2]


def test_basel_reuses_single_conditional_pd() -> None:
    # One module is the single source of the formula.
    assert bs.conditional_pd is vs.conditional_pd
    assert bs.stressed_pd is vs.stressed_pd


def test_conditional_pd_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        vs.conditional_pd(0.0, 0.1, 0.0)
    with pytest.raises(ValueError):
        vs.conditional_pd(0.01, 1.0, 0.0)


def test_example_tables_flag_matches() -> None:
    check = s4.basel_bracket_check()
    assert check["matches"].all()
    ex = s4.conditional_pd_example()
    assert ex["multiplier_vs_pd_x"].iloc[2] == pytest.approx(14.0, abs=0.05)


# ---------------------------------------------------------------------------
# (b) Default-rate distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rho", [0.05, 0.12, 0.24])
def test_cdf_is_valid(rho: float) -> None:
    x = np.linspace(0.0, 1.0, 2001)
    f = vs.default_rate_cdf(x, 0.01, rho)
    assert np.all(np.diff(f) >= 0.0)
    assert f[0] == 0.0 and f[-1] == 1.0
    assert vs.default_rate_cdf(1e-12, 0.01, rho) < 1e-3
    assert vs.default_rate_cdf(1.0 - 1e-12, 0.01, rho) > 1.0 - 1e-6


@pytest.mark.parametrize("rho", [0.05, 0.12, 0.24])
@pytest.mark.parametrize("pd_", [0.001, 0.01, 0.05])
def test_mean_equals_pd(pd_: float, rho: float) -> None:
    assert vs.default_rate_mean(pd_, rho) == pytest.approx(pd_, rel=1e-6)


@pytest.mark.parametrize("rho", [0.05, 0.12, 0.24])
def test_pdf_integrates_to_one_and_is_derivative_of_cdf(rho: float) -> None:
    from scipy.integrate import quad

    total = quad(lambda x: float(vs.default_rate_pdf(np.array([x]), 0.01, rho)[0]), 0.0, 1.0, limit=400,
                 points=[0.001, 0.01, 0.1])[0]
    assert total == pytest.approx(1.0, abs=1e-6)
    x, h = np.array([0.005, 0.02, 0.08]), 1e-7
    numeric = (vs.default_rate_cdf(x + h, 0.01, rho) - vs.default_rate_cdf(x - h, 0.01, rho)) / (2 * h)
    np.testing.assert_allclose(vs.default_rate_pdf(x, 0.01, rho), numeric, rtol=1e-5)


@pytest.mark.parametrize("rho", [0.05, 0.12, 0.24])
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.99, 0.999])
def test_closed_form_quantile_matches_numerical_inversion(alpha: float, rho: float) -> None:
    numeric = brentq(lambda x: float(vs.default_rate_cdf(x, 0.01, rho)) - alpha, 1e-12, 1.0 - 1e-12, xtol=1e-15)
    assert float(vs.default_rate_quantile(alpha, 0.01, rho)) == pytest.approx(numeric, rel=1e-8)


def test_q999_increases_with_rho() -> None:
    q = vs.default_rate_quantile(0.999, 0.01, s4.RHO_GRID)
    assert np.all(np.diff(q) > 0.0)
    table = s4.default_rate_quantiles_table()
    assert table["q99_9_pct"].is_monotonic_increasing
    assert table["q99_9_pct"].round(1).tolist() == [4.7, 9.0, 17.6]


def test_median_below_mean_and_std_increases_with_rho() -> None:
    table = s4.default_rate_quantiles_table()
    assert (table["median_pct"] < table["mean_pct"]).all()  # right-skewed
    assert table["std_pct"].is_monotonic_increasing


def test_std_matches_numerical_integration() -> None:
    from scipy.integrate import quad

    pd_, rho = 0.01, 0.12
    second = quad(lambda x: 2.0 * x * (1.0 - float(vs.default_rate_cdf(x, pd_, rho))), 0.0, 1.0, limit=400,
                  points=[0.001, 0.01, 0.1])[0]
    assert vs.default_rate_std(pd_, rho) == pytest.approx(np.sqrt(second - pd_**2), rel=1e-5)


def test_small_simulation_agrees_with_vasicek() -> None:
    rates = vs.simulate_default_rates(0.01, 0.12, n_loans=2_000, n_years=4_000, rng=np.random.default_rng(1))
    assert rates.shape == (4_000,)
    assert rates.mean() == pytest.approx(0.01, abs=0.001)
    assert np.quantile(rates, 0.99) == pytest.approx(float(vs.default_rate_quantile(0.99, 0.01, 0.12)), rel=0.12)


def test_simulation_is_reproducible() -> None:
    a = vs.simulate_default_rates(0.02, 0.2, 500, 300, rng_stream(99, 1))
    b = vs.simulate_default_rates(0.02, 0.2, 500, 300, rng_stream(99, 1))
    c = vs.simulate_default_rates(0.02, 0.2, 500, 300, rng_stream(99, 2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_rng_stream_rejects_bad_keys() -> None:
    with pytest.raises(ValueError):
        rng_stream()
    with pytest.raises(ValueError):
        rng_stream(-1)


# ---------------------------------------------------------------------------
# (c) Analytic VaR
# ---------------------------------------------------------------------------


def test_asrf_var_by_sector_sums_to_total(loans: pd.DataFrame) -> None:
    by_sector = s4.analytic_var_by_sector(loans)
    body = by_sector.drop(index="Portfolio")
    total = vs.asrf_var(loans["ead"], loans["lgd"], loans["pd"], bs.asset_correlation(loans["pd"]),
                        config.POLICY.confidence_level)
    assert body["analytic_var_eur"].sum() == pytest.approx(total)
    assert by_sector.loc["Portfolio", "analytic_var_eur"] == pytest.approx(total)
    assert body["var_share_pct"].sum() == pytest.approx(100.0)
    assert body["analytic_ec_eur"].sum() == pytest.approx(by_sector.loc["Portfolio", "analytic_ec_eur"])


def test_analytic_ec_uses_estimated_pd_without_floor(loans: pd.DataFrame) -> None:
    lv = s4.loan_analytic_var(loans)
    np.testing.assert_array_equal(lv["pd"].to_numpy(), loans["pd"].to_numpy())  # 0.03% grade stays 0.03%
    assert lv["pd"].min() < config.REGULATORY_PD_FLOOR
    np.testing.assert_allclose(lv["rho"], bs.asset_correlation(loans["pd"].to_numpy()))


def test_analytic_ec_equals_basel_k_at_one_year_without_floor(loans: pd.DataFrame) -> None:
    # Maturity factor at M = 1 is exactly 1, so EC = sum EAD * K(PD, LGD, M = 1) with the estimated PD.
    ec = s4.loan_analytic_var(loans, config.REGULATORY_CONFIDENCE_LEVEL)["analytic_ec_eur"].sum()
    k1 = bs.capital_k(loans["pd"].to_numpy(), loans["lgd"].to_numpy(), 1.0)
    assert ec == pytest.approx(float((k1 * loans["ead"]).sum()), rel=1e-12)


def test_summary_table_is_consistent(loans: pd.DataFrame) -> None:
    s = s4.analytic_var_summary(loans).set_index("key")["amount_eur"]
    assert s["analytic_ec"] == pytest.approx(s["analytic_var"] - s["expected_loss"])
    assert s["expected_loss"] == pytest.approx(float((loans["pd"] * loans["lgd"] * loans["ead"]).sum()))
    assert s["total_ead"] == pytest.approx(loans["ead"].sum())


def test_reconciliation_waterfall_closes(loans: pd.DataFrame) -> None:
    wf = s4.reconciliation_waterfall(loans)
    amt = wf["amount_eur"].to_numpy()
    # rows: EC, +maturity, +0.03% floor, = statement, +0.05% floor, +cap, = headline
    assert amt[0] + amt[1] + amt[2] == pytest.approx(amt[3])
    assert amt[3] + amt[4] + amt[5] == pytest.approx(amt[6])
    assert amt[3] == pytest.approx(bs.total_capital(loans, bs.STATEMENT))
    assert amt[6] == pytest.approx(bs.total_capital(loans, bs.HEADLINE))
    assert amt[1] > 0.0  # synthetic maturities are 1-5 years: the maturity factor adds capital

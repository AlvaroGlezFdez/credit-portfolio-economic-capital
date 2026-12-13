"""Integration tests on the real case data (skipped if data/raw is absent).

The raw CSVs are not version-controlled; these tests run wherever the data
have been placed in ``data/raw`` (see README).
"""

from __future__ import annotations

import pytest

from bc4 import config
from bc4.data import load_data

pytestmark = pytest.mark.skipif(
    not (config.PORTFOLIO_CSV.is_file() and config.CORRELATIONS_CSV.is_file()),
    reason="raw case data not present in data/raw",
)


def test_real_data_loads_and_matches_statement() -> None:
    data = load_data()  # includes checksum verification
    assert data.n_loans == 1206  # statement: 1,206 loans
    assert data.loans["ead"].sum() == pytest.approx(1_031_533_000.0)  # "about EUR 1.03 billion"
    assert list(data.correlations.index) == list(config.SECTOR_ORDER)


def test_step01_runs_without_saving() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from bc4.steps import step01_portfolio

    res = step01_portfolio.run(save=False, close_figures=True)
    assert res.tables["consistency_checks"]["passed"].all()
    headline = res.tables["headline"].set_index("metric")["value"]
    assert headline["Number of loans"] == 1206
    assert headline["Largest sector by EAD"] == "Real Estate"


def test_total_el_reconciles_with_step01() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from bc4.expected_loss import expected_loss
    from bc4.portfolio import portfolio_headline
    from bc4.steps import step02_expected_loss

    data = load_data()
    res = step02_expected_loss.run(data=data, save=False, close_figures=True)
    step2_total_eur = res.tables["el_by_sector"].loc["Portfolio", "el_eur"]
    step1_total_m = portfolio_headline(data.loans).set_index("metric").loc["Total expected loss (sum PD x LGD x EAD)", "value"]
    assert step2_total_eur / config.EUR_PER_MILLION == pytest.approx(step1_total_m, rel=1e-12)
    # independent computation straight from the raw CSV
    raw = pd.read_csv(config.PORTFOLIO_CSV)
    assert step2_total_eur == pytest.approx((raw["pd"] * raw["lgd"] * raw["ead"]).sum(), rel=1e-12)
    assert expected_loss(data.loans).sum() == pytest.approx(step2_total_eur, rel=1e-12)
    headline = res.tables["headline"].set_index("metric")["value"]
    assert headline["Reconciliation difference (Step 2 - Step 1)"] == pytest.approx(0.0, abs=1e-12)


def test_step03_regulatory_capital() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from bc4 import basel as bs
    from bc4.steps import step03_regulatory_capital

    data = load_data()
    res = step03_regulatory_capital.run(data=data, save=False, close_figures=True)
    by_sector = res.tables["capital_by_sector"]
    total = bs.total_capital(data.loans)
    assert by_sector.drop(index="Portfolio")["capital_eur"].sum() == pytest.approx(total)
    assert res.tables["loan_capital"]["capital_eur"].sum() == pytest.approx(total)
    wf = res.tables["reconciliation_waterfall"]["amount_eur"].to_numpy()
    assert wf[:4].sum() == pytest.approx(wf[4])
    # 70 grade-1 loans below the 0.05% floor, 114 loans at 7 years; 3 loans are both (70 + 114 - 3 = 181)
    sc = res.tables["reconciliation_scenarios"]
    assert sc["loans_affected"].tolist() == [0, 70, 114, 181]

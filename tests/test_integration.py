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

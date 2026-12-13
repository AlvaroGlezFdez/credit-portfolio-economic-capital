"""Shared fixtures: small synthetic inputs that satisfy every validation rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bc4 import config

PD_BY_GRADE = {1: 0.0003, 2: 0.001, 3: 0.0025, 4: 0.006, 5: 0.015, 6: 0.04, 7: 0.10}
LGD_BY_COLLATERAL = {"Real estate": 0.35, "Receivables": 0.40, "Unsecured": 0.45}


@pytest.fixture
def raw_portfolio() -> pd.DataFrame:
    """A valid raw portfolio (as read from CSV): 2 loans per sector x 7 grades."""
    rows = []
    collaterals = list(LGD_BY_COLLATERAL)
    k = 0
    for sector in config.SECTOR_ORDER:
        for grade in config.RATING_GRADES:
            for _ in range(2):
                k += 1
                coll = collaterals[k % 3]
                rows.append({
                    "loan_id": f"T{k:04d}",
                    "sector": sector,
                    "rating_grade": float(grade),
                    "ead": float(100_000 * (1 + k % 5)),
                    "collateral": coll,
                    "lgd": LGD_BY_COLLATERAL[coll],
                    "maturity": float(1 + k % 5),
                    "pd": PD_BY_GRADE[grade],
                    "spread_bps": float(80 + 20 * grade),
                })
    df = pd.DataFrame(rows)
    return df.astype(config.PORTFOLIO_COLUMNS)


@pytest.fixture
def raw_correlations() -> pd.DataFrame:
    """A valid 6x6 equicorrelation matrix with sector labels."""
    n = len(config.SECTOR_ORDER)
    values = np.full((n, n), 0.5)
    np.fill_diagonal(values, 1.0)
    return pd.DataFrame(values, index=list(config.SECTOR_ORDER), columns=list(config.SECTOR_ORDER))


@pytest.fixture
def csv_files(tmp_path: Path, raw_portfolio: pd.DataFrame, raw_correlations: pd.DataFrame) -> tuple[Path, Path]:
    """Write the synthetic inputs to CSV in the raw-file layout."""
    p_port = tmp_path / "portfolio_data.csv"
    p_corr = tmp_path / "sector_correlations.csv"
    out = raw_portfolio.copy()
    for col in ("rating_grade", "ead", "maturity", "spread_bps"):
        out[col] = out[col].astype(int)
    out.to_csv(p_port, index=False)
    raw_correlations.to_csv(p_corr)
    return p_port, p_corr


@pytest.fixture
def loans(raw_portfolio: pd.DataFrame) -> pd.DataFrame:
    """The synthetic portfolio with analysis dtypes (as returned by ``load_portfolio``)."""
    from bc4.data import _finalise_portfolio_dtypes

    return _finalise_portfolio_dtypes(raw_portfolio, config.SECTOR_ORDER)

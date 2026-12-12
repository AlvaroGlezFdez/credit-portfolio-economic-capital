"""Tests for loading and validation (bc4.data)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bc4 import config
from bc4.data import (
    DataConsistencyWarning,
    DataValidationError,
    check_business_rules,
    file_sha256,
    is_positive_definite,
    load_correlations,
    load_data,
    load_portfolio,
    read_portfolio_csv,
    validate_correlation_matrix,
    validate_portfolio,
    verify_raw_checksums,
)

# ---------------------------------------------------------------------------
# Portfolio: valid data
# ---------------------------------------------------------------------------


def test_valid_portfolio_passes(raw_portfolio: pd.DataFrame) -> None:
    validate_portfolio(raw_portfolio)


def test_load_from_csv_types(csv_files: tuple[Path, Path]) -> None:
    data = load_data(*csv_files)
    loans = data.loans
    assert isinstance(loans["sector"].dtype, pd.CategoricalDtype)
    assert list(loans["sector"].cat.categories) == list(config.SECTOR_ORDER)
    assert loans["rating_grade"].dtype == np.int64
    assert loans["ead"].dtype == np.float64
    assert data.sector_index.min() == 0 and data.sector_index.max() == len(config.SECTOR_ORDER) - 1
    # sector_index must point back to the right sector name
    names = np.array(config.SECTOR_ORDER)[data.sector_index]
    assert (names == loans["sector"].astype(str).to_numpy()).all()


# ---------------------------------------------------------------------------
# Portfolio: deliberately broken data must fail loudly
# ---------------------------------------------------------------------------


def _set(col: str, value: object, row: int = 0) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def _mutate(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.loc[row, col] = value
        return df

    return _mutate


BROKEN_CASES: dict[str, tuple[Callable[[pd.DataFrame], pd.DataFrame], str]] = {
    "missing pd": (_set("pd", np.nan), "missing value"),
    "missing sector": (_set("sector", pd.NA), "missing value"),
    "zero ead": (_set("ead", 0.0), "ead must be > 0"),
    "negative ead": (_set("ead", -5.0), "ead must be > 0"),
    "pd zero": (_set("pd", 0.0), "pd must satisfy"),
    "pd one": (_set("pd", 1.0), "pd must satisfy"),
    "lgd zero": (_set("lgd", 0.0), "lgd must satisfy"),
    "lgd above one": (_set("lgd", 1.2), "lgd must satisfy"),
    "maturity zero": (_set("maturity", 0.0), "maturity must be > 0"),
    "negative spread": (_set("spread_bps", -1.0), "spread_bps must be >= 0"),
    "grade 8": (_set("rating_grade", 8.0), "rating_grade must be an integer"),
    "grade 0": (_set("rating_grade", 0.0), "rating_grade must be an integer"),
    "non-integer grade": (_set("rating_grade", 2.5), "rating_grade must be an integer"),
    "unknown sector": (_set("sector", "Energy "), "unknown sector"),
    "unknown collateral": (_set("collateral", "Gold"), "unknown collateral"),
    "duplicate loan_id": (_set("loan_id", "T0002"), "loan_id not unique"),
}


@pytest.mark.parametrize("case", sorted(BROKEN_CASES))
def test_broken_portfolio_fails(raw_portfolio: pd.DataFrame, case: str) -> None:
    mutate, message = BROKEN_CASES[case]
    with pytest.raises(DataValidationError, match=message):
        validate_portfolio(mutate(raw_portfolio))


def test_duplicated_row_fails(raw_portfolio: pd.DataFrame) -> None:
    broken = pd.concat([raw_portfolio, raw_portfolio.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="fully duplicated row"):
        validate_portfolio(broken)


def test_sector_without_loans_fails(raw_portfolio: pd.DataFrame) -> None:
    broken = raw_portfolio[raw_portfolio["sector"] != "Technology"].reset_index(drop=True)
    with pytest.raises(DataValidationError, match="no loans"):
        validate_portfolio(broken)


def test_all_problems_reported_at_once(raw_portfolio: pd.DataFrame) -> None:
    broken = _set("pd", 1.5, row=0)(_set("ead", -1.0, row=1)(raw_portfolio))
    with pytest.raises(DataValidationError) as info:
        validate_portfolio(broken)
    assert len(info.value.problems) == 2


def test_broken_csv_fails_on_load(tmp_path: Path, csv_files: tuple[Path, Path]) -> None:
    p_port, _ = csv_files
    df = pd.read_csv(p_port)
    df.loc[3, "lgd"] = 0.0
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(DataValidationError, match="lgd"):
        load_portfolio(bad)


def test_missing_column_fails(tmp_path: Path, csv_files: tuple[Path, Path]) -> None:
    p_port, _ = csv_files
    bad = tmp_path / "bad.csv"
    pd.read_csv(p_port).drop(columns="spread_bps").to_csv(bad, index=False)
    with pytest.raises(DataValidationError, match="missing column 'spread_bps'"):
        read_portfolio_csv(bad)


def test_unexpected_column_fails(tmp_path: Path, csv_files: tuple[Path, Path]) -> None:
    p_port, _ = csv_files
    bad = tmp_path / "bad.csv"
    pd.read_csv(p_port).assign(extra=1).to_csv(bad, index=False)
    with pytest.raises(DataValidationError, match="unexpected column 'extra'"):
        read_portfolio_csv(bad)


# ---------------------------------------------------------------------------
# Correlation matrix
# ---------------------------------------------------------------------------


def test_valid_correlation_passes(raw_correlations: pd.DataFrame) -> None:
    validate_correlation_matrix(raw_correlations)


def test_correlations_reordered_to_canonical(tmp_path: Path, raw_correlations: pd.DataFrame) -> None:
    order = list(reversed(config.SECTOR_ORDER))
    path = tmp_path / "corr.csv"
    raw_correlations.loc[order, order].to_csv(path)
    corr = load_correlations(path)
    assert list(corr.index) == list(config.SECTOR_ORDER) == list(corr.columns)


def test_asymmetric_correlation_fails(raw_correlations: pd.DataFrame) -> None:
    bad = raw_correlations.copy()
    bad.iloc[0, 1] = 0.3
    with pytest.raises(DataValidationError, match="not symmetric"):
        validate_correlation_matrix(bad)


def test_non_unit_diagonal_fails(raw_correlations: pd.DataFrame) -> None:
    bad = raw_correlations.copy()
    bad.iloc[2, 2] = 0.99
    with pytest.raises(DataValidationError, match="diagonal"):
        validate_correlation_matrix(bad)


def test_out_of_range_correlation_fails(raw_correlations: pd.DataFrame) -> None:
    bad = raw_correlations.copy()
    bad.iloc[0, 1] = bad.iloc[1, 0] = 1.2
    with pytest.raises(DataValidationError, match=r"outside \[-1, 1\]"):
        validate_correlation_matrix(bad)


def test_wrong_shape_fails(raw_correlations: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="shape"):
        validate_correlation_matrix(raw_correlations.iloc[:5, :5])


def test_wrong_labels_fail(raw_correlations: pd.DataFrame) -> None:
    bad = raw_correlations.rename(index={"Energy": "Oil"}, columns={"Energy": "Oil"})
    with pytest.raises(DataValidationError, match="do not match"):
        validate_correlation_matrix(bad)


def test_missing_correlation_value_fails(raw_correlations: pd.DataFrame) -> None:
    bad = raw_correlations.copy()
    bad.iloc[0, 1] = np.nan
    with pytest.raises(DataValidationError, match="missing"):
        validate_correlation_matrix(bad)


def test_positive_definite_helper(raw_correlations: pd.DataFrame) -> None:
    assert is_positive_definite(raw_correlations)
    # Valid-looking but not PD: three variables pairwise at -0.9 is impossible.
    bad = np.array([[1.0, -0.9, -0.9], [-0.9, 1.0, -0.9], [-0.9, -0.9, 1.0]])
    assert not is_positive_definite(bad)


# ---------------------------------------------------------------------------
# Business-rule checks (report, do not fail)
# ---------------------------------------------------------------------------


def test_business_rules_all_pass(raw_portfolio: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = check_business_rules(raw_portfolio)
    assert result["passed"].all()


def test_business_rules_detect_problems(raw_portfolio: pd.DataFrame) -> None:
    bad = raw_portfolio.copy()
    grade2 = bad.index[bad["rating_grade"] == 2]
    bad.loc[grade2[0], "pd"] = 0.0002  # second PD in grade 2, below the floor
    bad.loc[bad["rating_grade"] == 3, "pd"] = 0.0009  # grade 3 now below grade 2: not monotonic
    unsecured = bad.index[bad["collateral"] == "Unsecured"]
    bad.loc[unsecured[0], "lgd"] = 0.30  # second LGD for Unsecured
    with pytest.warns(DataConsistencyWarning):
        result = check_business_rules(bad).set_index("check")["passed"]
    assert not result["Each rating grade maps to a single PD"]
    assert not result["Each collateral type maps to a single LGD"]
    assert not result[f"No PD below the case-statement floor ({config.STATEMENT_PD_FLOOR * 100:g}%)"]
    assert not result["PD strictly increasing in rating grade"]


# ---------------------------------------------------------------------------
# Raw file integrity
# ---------------------------------------------------------------------------


def test_checksum_mismatch_fails(tmp_path: Path) -> None:
    f = tmp_path / "a.csv"
    f.write_text("x\n1\n", encoding="utf-8")
    verify_raw_checksums(tmp_path, {"a.csv": file_sha256(f)})
    with pytest.raises(DataValidationError, match="has changed"):
        verify_raw_checksums(tmp_path, {"a.csv": "0" * 64})
    with pytest.raises(DataValidationError, match="missing raw file"):
        verify_raw_checksums(tmp_path, {"b.csv": "0" * 64})


def test_regulatory_floor_reported_not_failed(raw_portfolio: pd.DataFrame) -> None:
    # Grade-1 PDs (0.03%) sit below the 0.05% regulatory floor: reported, check still passes.
    n_grade1 = int((raw_portfolio["rating_grade"] == 1).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = check_business_rules(raw_portfolio).set_index("check")
    row = result.loc[f"No PD below the case-statement floor ({config.STATEMENT_PD_FLOOR * 100:g}%)"]
    assert row["passed"]
    assert f"{n_grade1} loan(s) (EUR" in row["detail"]
    assert f"{config.REGULATORY_PD_FLOOR * 100:g}% regulatory floor" in row["detail"]

"""Loading and validation of the raw input data.

Two levels of checking are applied:

* **Hard validation** (:func:`validate_portfolio`,
  :func:`validate_correlation_matrix`): structural assumptions every later step
  relies on. Any violation raises :class:`DataValidationError` listing *all*
  problems found, not just the first.
* **Business-rule consistency checks** (:func:`check_business_rules`):
  properties we expect but that do not break the models if violated (e.g. one
  PD per rating grade). They are reported as a table and raise a
  :class:`DataConsistencyWarning` when they fail, but never stop the pipeline.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bc4 import config


class DataValidationError(ValueError):
    """Raised when input data violate a structural assumption."""

    def __init__(self, source: str, problems: Sequence[str]) -> None:
        self.source = source
        self.problems = list(problems)
        bullet_list = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"{source}: {len(self.problems)} validation problem(s):\n{bullet_list}")


class DataConsistencyWarning(UserWarning):
    """Issued when a business-rule consistency check fails."""


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PortfolioData:
    """Validated inputs of the case.

    Attributes
    ----------
    loans : pandas.DataFrame
        One row per loan. ``sector`` is an ordered categorical following
        :data:`bc4.config.SECTOR_ORDER`; ``rating_grade`` is ``int64``;
        monetary amounts in EUR; ``pd`` and ``lgd`` are decimal fractions.
    correlations : pandas.DataFrame
        Sector correlation matrix, rows and columns in ``SECTOR_ORDER``.
    """

    loans: pd.DataFrame
    correlations: pd.DataFrame

    @property
    def n_loans(self) -> int:
        """Number of loans in the portfolio."""
        return len(self.loans)

    @property
    def sector_index(self) -> np.ndarray:
        """Integer position of each loan's sector in ``SECTOR_ORDER``.

        This is the loan-to-factor mapping that a multi-factor simulation
        engine needs (loan *i* loads on factor ``sector_index[i]``).
        """
        return self.loans["sector"].cat.codes.to_numpy(dtype=np.int64)


# ---------------------------------------------------------------------------
# Raw file integrity
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_checksums(
    raw_dir: Path = config.DATA_RAW_DIR,
    expected: Mapping[str, str] = config.RAW_CHECKSUMS,
) -> None:
    """Check that the raw files are present and unmodified.

    Parameters
    ----------
    raw_dir : pathlib.Path
        Directory containing the raw CSV files.
    expected : Mapping[str, str]
        File name -> expected SHA-256 hex digest.

    Raises
    ------
    DataValidationError
        If a file is missing or its digest differs from the expected one.
    """
    problems: list[str] = []
    for name, digest in expected.items():
        path = raw_dir / name
        if not path.is_file():
            problems.append(f"missing raw file {path}")
        elif (actual := file_sha256(path)) != digest:
            problems.append(f"{name} has changed (sha256 {actual[:12]}..., expected {digest[:12]}...)")
    if problems:
        raise DataValidationError(str(raw_dir), problems)


# ---------------------------------------------------------------------------
# Readers (no validation)
# ---------------------------------------------------------------------------


def read_portfolio_csv(path: Path = config.PORTFOLIO_CSV) -> pd.DataFrame:
    """Read ``portfolio_data.csv`` with explicit dtypes, without validating.

    Numeric columns are read as ``float64`` so that missing or non-integer
    values reach the validator instead of breaking the parser.
    """
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [c for c in config.PORTFOLIO_COLUMNS if c not in header]
    extra = [c for c in header if c not in config.PORTFOLIO_COLUMNS]
    if missing or extra:
        problems = [f"missing column '{c}'" for c in missing] + [f"unexpected column '{c}'" for c in extra]
        raise DataValidationError(path.name, problems)
    return pd.read_csv(path, dtype=config.PORTFOLIO_COLUMNS)


def read_correlations_csv(path: Path = config.CORRELATIONS_CSV) -> pd.DataFrame:
    """Read ``sector_correlations.csv`` (first column = row labels)."""
    corr = pd.read_csv(path, index_col=0)
    corr.index = corr.index.astype(str)
    corr.columns = corr.columns.astype(str)
    corr.index.name = None
    return corr


# ---------------------------------------------------------------------------
# Hard validation
# ---------------------------------------------------------------------------


def _ids(df: pd.DataFrame, mask: pd.Series, limit: int = 5) -> str:
    """Format the first few ``loan_id`` values selected by ``mask``."""
    ids = df.loc[mask, "loan_id"].astype(str).tolist()
    shown = ", ".join(ids[:limit])
    return f"{len(ids)} row(s), e.g. {shown}" if ids else ""


def validate_portfolio(df: pd.DataFrame, sectors: Sequence[str] = config.SECTOR_ORDER) -> None:
    """Validate the loan-level portfolio table.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw portfolio as returned by :func:`read_portfolio_csv`.
    sectors : Sequence[str]
        Exact set of sector names expected (those of the correlation matrix).

    Raises
    ------
    DataValidationError
        Listing every violated rule.
    """
    problems: list[str] = []

    cols = list(config.PORTFOLIO_COLUMNS)
    if missing_cols := [c for c in cols if c not in df.columns]:
        raise DataValidationError("portfolio", [f"missing column '{c}'" for c in missing_cols])

    if df.empty:
        raise DataValidationError("portfolio", ["table has no rows"])

    # Completeness and uniqueness ------------------------------------------
    n_missing = df[cols].isna().sum()
    for col, n in n_missing[n_missing > 0].items():
        problems.append(f"column '{col}' has {n} missing value(s)")
    if (n_dup := int(df.duplicated().sum())) > 0:
        problems.append(f"{n_dup} fully duplicated row(s)")
    if (n_dup_id := int(df["loan_id"].duplicated().sum())) > 0:
        problems.append(f"loan_id not unique: {n_dup_id} duplicate id(s)")

    # Ranges (NaNs are already reported above, so compare with fillna-safe masks)
    # Each rule: (column, description, mask of violating rows).
    range_rules: list[tuple[str, str, pd.Series]] = [
        ("ead", "ead must be > 0", ~(df["ead"] > 0)),
        ("pd", "pd must satisfy 0 < pd < 1", ~((df["pd"] > 0) & (df["pd"] < 1))),
        ("lgd", "lgd must satisfy 0 < lgd <= 1", ~((df["lgd"] > 0) & (df["lgd"] <= 1))),
        ("maturity", "maturity must be > 0", ~(df["maturity"] > 0)),
        ("spread_bps", "spread_bps must be >= 0", ~(df["spread_bps"] >= 0)),
        (
            "rating_grade",
            f"rating_grade must be an integer in {config.RATING_GRADES[0]}-{config.RATING_GRADES[-1]}",
            ~df["rating_grade"].isin(config.RATING_GRADES),
        ),
    ]
    for col, rule, bad in range_rules:
        bad = bad & df[col].notna()  # missing values are reported separately
        if bad.any():
            problems.append(f"{rule}: {_ids(df, bad)}")

    # Categorical domains ----------------------------------------------------
    present = set(df["sector"].dropna().unique())
    expected = set(sectors)
    if unknown := sorted(present - expected):
        problems.append(f"unknown sector name(s) not in correlation matrix: {unknown}")
    if absent := sorted(expected - present):
        problems.append(f"sector(s) in correlation matrix with no loans: {absent}")

    unknown_coll = sorted(set(df["collateral"].dropna().unique()) - set(config.COLLATERAL_TYPES))
    if unknown_coll:
        problems.append(f"unknown collateral type(s): {unknown_coll}")

    if problems:
        raise DataValidationError("portfolio", problems)


def validate_correlation_matrix(
    corr: pd.DataFrame,
    sectors: Sequence[str] = config.SECTOR_ORDER,
    atol: float = 1e-10,
) -> None:
    """Validate the sector correlation matrix.

    Checks: square with the expected size, identical row and column labels
    equal to ``sectors``, numeric with no missing values, symmetric, unit
    diagonal, entries in [-1, 1]. Positive definiteness is *not* checked here
    (see :func:`is_positive_definite`; reported in Step 6).

    Raises
    ------
    DataValidationError
        Listing every violated rule.
    """
    problems: list[str] = []
    n = len(sectors)
    if corr.shape != (n, n):
        raise DataValidationError("correlations", [f"shape {corr.shape}, expected ({n}, {n})"])
    if list(corr.index) != list(corr.columns):
        problems.append(f"row labels {list(corr.index)} differ from column labels {list(corr.columns)}")
    if set(corr.index) != set(sectors) or set(corr.columns) != set(sectors):
        problems.append(f"labels {sorted(set(corr.columns))} do not match expected sectors {sorted(sectors)}")
    if problems:
        raise DataValidationError("correlations", problems)

    try:
        values = corr.loc[list(sectors), list(sectors)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("correlations", [f"non-numeric entries ({exc})"]) from exc

    if np.isnan(values).any():
        problems.append(f"{int(np.isnan(values).sum())} missing value(s)")
    else:
        if not np.allclose(values, values.T, atol=atol, rtol=0.0):
            problems.append(f"not symmetric (max |C - C^T| = {np.abs(values - values.T).max():.3g})")
        if not np.allclose(np.diag(values), 1.0, atol=atol, rtol=0.0):
            problems.append(f"diagonal is not 1: {np.diag(values).round(6).tolist()}")
        if (np.abs(values) > 1.0 + atol).any():
            problems.append("entries outside [-1, 1]")

    if problems:
        raise DataValidationError("correlations", problems)


def is_positive_definite(corr: pd.DataFrame | np.ndarray, tol: float = 0.0) -> bool:
    """Return True if all eigenvalues of the symmetric matrix exceed ``tol``.

    Helper for Step 6 (Cholesky factorisation requires positive definiteness).
    """
    values = np.asarray(corr, dtype=float)
    return bool(np.linalg.eigvalsh(values).min() > tol)


# ---------------------------------------------------------------------------
# Business-rule consistency checks (report, do not fail)
# ---------------------------------------------------------------------------


def check_business_rules(
    loans: pd.DataFrame,
    pd_floor: float = config.STATEMENT_PD_FLOOR,
    regulatory_pd_floor: float = config.REGULATORY_PD_FLOOR,
    warn: bool = True,
) -> pd.DataFrame:
    """Run non-blocking consistency checks on a validated portfolio.

    Parameters
    ----------
    loans : pandas.DataFrame
        Validated portfolio.
    pd_floor : float
        Data-quality reference floor (decimal): no estimated PD should be
        below it. Defaults to the case-statement floor (0.03%).
    regulatory_pd_floor : float
        Regulatory floor (decimal). Loans below it are only counted and
        reported: the floor is applied in regulatory calculations, not to the
        data.
    warn : bool
        Issue a :class:`DataConsistencyWarning` for every failed check.

    Returns
    -------
    pandas.DataFrame
        Columns ``check`` (str), ``passed`` (bool), ``detail`` (str).
    """
    rows: list[tuple[str, bool, str]] = []

    pd_per_grade = loans.groupby("rating_grade")["pd"].nunique()
    multi = pd_per_grade[pd_per_grade > 1]
    rows.append((
        "Each rating grade maps to a single PD",
        multi.empty,
        "all grades have one PD" if multi.empty else f"grades with several PDs: {multi.to_dict()}",
    ))

    lgd_per_coll = loans.groupby("collateral")["lgd"].nunique()
    multi = lgd_per_coll[lgd_per_coll > 1]
    rows.append((
        "Each collateral type maps to a single LGD",
        multi.empty,
        "all collateral types have one LGD" if multi.empty else f"types with several LGDs: {multi.to_dict()}",
    ))

    mean_pd = loans.groupby("rating_grade")["pd"].mean().sort_index()
    monotonic = bool(mean_pd.is_monotonic_increasing and mean_pd.is_unique)
    rows.append((
        "PD strictly increasing in rating grade",
        monotonic,
        "PD by grade (%): " + ", ".join(f"{g}: {p * 100:g}" for g, p in mean_pd.items()),
    ))

    below = loans["pd"] < pd_floor
    at_floor = np.isclose(loans["pd"], pd_floor, rtol=0.0, atol=1e-12)
    below_reg = loans["pd"] < regulatory_pd_floor
    rows.append((
        f"No PD below the case-statement floor ({pd_floor * 100:g}%)",
        not below.any(),
        f"{int(below.sum())} loan(s) below the floor; {int(at_floor.sum())} loan(s) exactly at the floor. "
        f"{int(below_reg.sum())} loan(s) (EUR {loans.loc[below_reg, 'ead'].sum() / config.EUR_PER_MILLION:,.1f} M) "
        f"below the {regulatory_pd_floor * 100:g}% regulatory floor: floored only in regulatory calculations (Step 3)",
    ))

    missing_grades = sorted(set(config.RATING_GRADES) - set(loans["rating_grade"].unique()))
    rows.append((
        "All rating grades 1-7 are populated",
        not missing_grades,
        "all grades present" if not missing_grades else f"empty grades: {missing_grades}",
    ))

    mean_lgd = loans.groupby("collateral", observed=True)["lgd"].mean().reindex(config.COLLATERAL_TYPES).dropna()
    ordered = bool(mean_lgd.is_monotonic_increasing)
    rows.append((
        "LGD increases as collateral weakens (Real estate <= Receivables <= Unsecured)",
        ordered,
        "LGD (%): " + ", ".join(f"{c}: {v * 100:g}" for c, v in mean_lgd.items()),
    ))

    result = pd.DataFrame(rows, columns=["check", "passed", "detail"])
    if warn:
        for _, r in result.loc[~result["passed"]].iterrows():
            warnings.warn(f"{r['check']} -- FAILED: {r['detail']}", DataConsistencyWarning, stacklevel=2)
    return result


# ---------------------------------------------------------------------------
# High-level loaders
# ---------------------------------------------------------------------------


def _finalise_portfolio_dtypes(df: pd.DataFrame, sectors: Sequence[str]) -> pd.DataFrame:
    """Cast a validated raw portfolio to its analysis dtypes."""
    out = df.copy()
    out["sector"] = pd.Categorical(out["sector"], categories=list(sectors), ordered=True)
    out["collateral"] = pd.Categorical(out["collateral"], categories=list(config.COLLATERAL_TYPES), ordered=True)
    out["rating_grade"] = out["rating_grade"].astype("int64")
    return out.reset_index(drop=True)


def load_portfolio(
    path: Path = config.PORTFOLIO_CSV,
    sectors: Sequence[str] = config.SECTOR_ORDER,
) -> pd.DataFrame:
    """Read, validate and type the portfolio table.

    Raises
    ------
    DataValidationError
        If any hard validation rule fails.
    """
    raw = read_portfolio_csv(path)
    validate_portfolio(raw, sectors)
    return _finalise_portfolio_dtypes(raw, sectors)


def load_correlations(
    path: Path = config.CORRELATIONS_CSV,
    sectors: Sequence[str] = config.SECTOR_ORDER,
) -> pd.DataFrame:
    """Read and validate the correlation matrix, reordered to ``sectors``."""
    corr = read_correlations_csv(path)
    validate_correlation_matrix(corr, sectors)
    return corr.loc[list(sectors), list(sectors)].astype(float)


def load_data(
    portfolio_path: Path = config.PORTFOLIO_CSV,
    correlations_path: Path = config.CORRELATIONS_CSV,
    verify_checksums: bool = True,
) -> PortfolioData:
    """Load and validate both inputs.

    Parameters
    ----------
    portfolio_path, correlations_path : pathlib.Path
        Locations of the raw CSV files.
    verify_checksums : bool
        If True (default) and the default raw paths are used, check that the
        raw files match :data:`bc4.config.RAW_CHECKSUMS`.

    Returns
    -------
    PortfolioData
    """
    if verify_checksums and portfolio_path == config.PORTFOLIO_CSV and correlations_path == config.CORRELATIONS_CSV:
        verify_raw_checksums()
    corr = load_correlations(correlations_path)
    loans = load_portfolio(portfolio_path, sectors=tuple(corr.index))
    return PortfolioData(loans=loans, correlations=corr)

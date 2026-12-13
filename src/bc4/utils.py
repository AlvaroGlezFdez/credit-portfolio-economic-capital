"""Small generic helpers shared by the analytics modules (no domain logic)."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd

from bc4 import config


def weighted_average(values: pd.Series | np.ndarray, weights: pd.Series | np.ndarray) -> float:
    """Weighted arithmetic mean ``sum(w * x) / sum(w)``.

    Raises
    ------
    ValueError
        If shapes differ, or weights are negative or sum to zero.
    """
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.shape != w.shape:
        raise ValueError(f"shape mismatch: values {x.shape} vs weights {w.shape}")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    return float(np.dot(x, w) / w.sum())


def group_order(loans: pd.DataFrame, by: str) -> list[Hashable]:
    """Canonical order of the groups of column ``by`` present in ``loans``.

    Sectors follow :data:`bc4.config.SECTOR_ORDER` (or the categorical order),
    rating grades are ascending, anything else is sorted.
    """
    col = loans[by]
    present = set(col.dropna().unique())
    if isinstance(col.dtype, pd.CategoricalDtype):
        return [c for c in col.cat.categories if c in present]
    if by == "sector":
        return [s for s in config.SECTOR_ORDER if s in present]
    return sorted(present)


def aggregate_with_total(
    loans: pd.DataFrame,
    by: str,
    row: Callable[[pd.DataFrame], Mapping[str, float]],
    total_label: str = "Portfolio",
) -> pd.DataFrame:
    """Apply ``row`` to each group of ``by`` and to the whole frame.

    Parameters
    ----------
    loans : pandas.DataFrame
        Loan-level data.
    by : str
        Grouping column.
    row : Callable
        Maps a sub-frame to a dict ``column -> value``.
    total_label : str
        Index label of the whole-portfolio row (appended last).

    Returns
    -------
    pandas.DataFrame
        One row per group in canonical order (:func:`group_order`), plus the
        total row; index named ``by``.
    """
    groups = {k: g for k, g in loans.groupby(by, observed=True)}
    rows: dict[Hashable, Mapping[str, float]] = {k: row(groups[k]) for k in group_order(loans, by) if k in groups}
    rows[total_label] = row(loans)
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.Index([str(k) if not isinstance(k, (int, np.integer)) else k for k in out.index], dtype=object)
    out.index.name = by
    return out


def sort_groups(table: pd.DataFrame, column: str, ascending: bool = False, total_label: str = "Portfolio") -> pd.DataFrame:
    """Sort group rows by ``column``, keeping the total row last."""
    body = table.drop(index=total_label).sort_values(column, ascending=ascending, kind="mergesort")
    return pd.concat([body, table.loc[[total_label]]])


def rng_stream(*key: int) -> np.random.Generator:
    """Independent, reproducible random generator for one use of randomness.

    Every stream derives from the single project seed :data:`bc4.config.SEED`
    through ``numpy.random.SeedSequence(SEED, spawn_key=key)``; e.g. Step 4's
    Monte Carlo check uses ``rng_stream(4, 0)``. Different keys give
    statistically independent streams, so adding a simulation to one step
    never changes the random numbers of another.
    """
    if not key or any(k < 0 for k in key):
        raise ValueError("key must be one or more non-negative integers")
    return np.random.default_rng(np.random.SeedSequence(config.SEED, spawn_key=tuple(int(k) for k in key)))


__all__: Sequence[str] = ("weighted_average", "group_order", "aggregate_with_total", "sort_groups", "rng_stream")

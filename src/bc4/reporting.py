"""Conversion of analysis tables to display units and saving to disk.

Analysis tables carry units in their column names (``_eur``, ``_pct``,
``_bps``). For reporting, ``_eur`` columns are converted to EUR millions and
renamed ``_eur_m``; every float column is rounded to a sensible precision.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bc4 import config

#: Decimal places by unit suffix for saved / displayed tables.
DECIMALS: dict[str, int] = {"_eur_m": 3, "_eur": 2, "_pct": 3, "_bps": 1, "_x": 2, "_years": 2, "_ratio": 3}
DEFAULT_DECIMALS: int = 4
MIXED_DECIMALS: int = 3


def metric_table(rows: list[tuple[str, float | int | str, str]]) -> pd.DataFrame:
    """Long headline table with columns ``metric``, ``value``, ``unit``.

    ``value`` is kept as ``object`` so integers stay integers and floats are
    rounded to :data:`MIXED_DECIMALS` on output, even when no value is text.
    """
    return pd.DataFrame(rows, columns=["metric", "value", "unit"], dtype=object)


def to_report_units(df: pd.DataFrame, round_values: bool = True, eur_in_millions: bool = True) -> pd.DataFrame:
    """Return a copy with EUR columns in EUR M and floats rounded.

    Parameters
    ----------
    df : pandas.DataFrame
        Table whose monetary columns end in ``_eur``.
    round_values : bool
        Round float columns according to :data:`DECIMALS`.
    eur_in_millions : bool
        If False, keep amounts in EUR (rounded to cents). Used for loan-level
        tables, where EUR M would round small expected losses to zero.

    Returns
    -------
    pandas.DataFrame
        Columns ``*_eur`` divided by 1e6 and renamed ``*_eur_m`` (if
        ``eur_in_millions``).
    """
    out = df.copy()
    renames = (
        {c: f"{c}_m" for c in out.columns if isinstance(c, str) and c.endswith("_eur")} if eur_in_millions else {}
    )
    for c in renames:
        out[c] = out[c] / config.EUR_PER_MILLION
    out = out.rename(columns=renames)
    if round_values:
        for c in out.columns:
            if pd.api.types.is_float_dtype(out[c]):
                suffix = next((s for s in DECIMALS if str(c).endswith(s)), None)
                out[c] = out[c].round(DECIMALS[suffix] if suffix else DEFAULT_DECIMALS)
            elif out[c].dtype == object:
                # Mixed columns (e.g. a long "metric / value / unit" table)
                # (built explicitly as object: Series.map would re-infer float64 and turn ints into floats)
                out[c] = pd.Series([round(v, MIXED_DECIMALS) if isinstance(v, float) else v for v in out[c]],
                                   index=out.index, dtype=object)
    return out


def save_table(
    df: pd.DataFrame,
    name: str,
    tables_dir: Path = config.TABLES_DIR,
    eur_in_millions: bool = True,
) -> Path:
    """Save a table in report units as ``<tables_dir>/<name>.csv``.

    A named index is written as the first column; an unnamed RangeIndex is
    dropped. See :func:`to_report_units` for ``eur_in_millions``.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / f"{name}.csv"
    out = to_report_units(df, eur_in_millions=eur_in_millions)
    keep_index = out.index.name is not None
    out.to_csv(path, index=keep_index, encoding="utf-8")
    return path


def read_table(name: str, tables_dir: Path = config.TABLES_DIR) -> pd.DataFrame:
    """Read a table written by :func:`save_table`, with amounts back in EUR.

    Columns ``*_eur_m`` are multiplied by 1e6 and renamed ``*_eur``. The
    values keep the precision they were saved with (EUR 1,000 for EUR M).
    Raises ``FileNotFoundError`` naming the table if it has not been written
    (run the pipeline step that produces it first).
    """
    path = tables_dir / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"table {name!r} not found at {path}; run the step that writes it first")
    t = pd.read_csv(path)
    return t.rename(columns={c: c.removesuffix("_m") for c in t.columns if c.endswith("_eur_m")}).assign(
        **{c.removesuffix("_m"): t[c] * config.EUR_PER_MILLION for c in t.columns if c.endswith("_eur_m")})

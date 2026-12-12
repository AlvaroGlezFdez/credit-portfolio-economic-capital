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
DECIMALS: dict[str, int] = {"_eur_m": 3, "_pct": 3, "_bps": 1, "_x": 2, "_years": 2}
DEFAULT_DECIMALS: int = 4
MIXED_DECIMALS: int = 3


def to_report_units(df: pd.DataFrame, round_values: bool = True) -> pd.DataFrame:
    """Return a copy with EUR columns in EUR M and floats rounded.

    Parameters
    ----------
    df : pandas.DataFrame
        Table whose monetary columns end in ``_eur``.
    round_values : bool
        Round float columns according to :data:`DECIMALS`.

    Returns
    -------
    pandas.DataFrame
        Columns ``*_eur`` divided by 1e6 and renamed ``*_eur_m``.
    """
    out = df.copy()
    renames = {c: f"{c}_m" for c in out.columns if isinstance(c, str) and c.endswith("_eur")}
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
                out[c] = out[c].map(lambda v: round(v, MIXED_DECIMALS) if isinstance(v, float) else v)
    return out


def save_table(df: pd.DataFrame, name: str, tables_dir: Path = config.TABLES_DIR) -> Path:
    """Save a table in report units as ``<tables_dir>/<name>.csv``.

    A named index is written as the first column; an unnamed RangeIndex is
    dropped.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / f"{name}.csv"
    out = to_report_units(df)
    keep_index = out.index.name is not None
    out.to_csv(path, index=keep_index, encoding="utf-8")
    return path

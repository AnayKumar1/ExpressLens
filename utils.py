"""
utils.py
--------
Shared utility functions used across multiple modules.
Keep this module small; add here only what is genuinely reused.
"""

from __future__ import annotations

import pandas as pd


def coerce_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Return *column* from *df* as a numeric Series, coercing errors to NaN.
    Raises KeyError if the column does not exist.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in DataFrame.")
    return pd.to_numeric(df[column], errors="coerce")


def rename_to_canonical(
    df: pd.DataFrame, canonical_map: dict[str, str]
) -> pd.DataFrame:
    """
    Return a copy of *df* with columns renamed from raw names to canonical names.

    Parameters
    ----------
    df:
        Original DataFrame (not mutated).
    canonical_map:
        Mapping {canonical_name: raw_column_name} as returned by
        DetectionResult.canonical_map().

    Returns
    -------
    pd.DataFrame
        Copy with renamed columns; unmapped columns are kept as-is.
    """
    reverse = {raw: canon for canon, raw in canonical_map.items()}
    return df.rename(columns=reverse)


def top_n_rows_by(
    df: pd.DataFrame,
    sort_column: str,
    n: int = 50,
    ascending: bool = True,
) -> pd.DataFrame:
    """Return the top *n* rows sorted by *sort_column*."""
    if sort_column not in df.columns:
        return df.head(n)
    return (
        df.sort_values(sort_column, ascending=ascending)
        .head(n)
        .reset_index(drop=True)
    )


def readable_number(value: float) -> str:
    """Format a float for display: scientific if < 0.001, else 4 sig figs."""
    if abs(value) < 0.001 and value != 0:
        return f"{value:.2e}"
    return f"{value:.4g}"

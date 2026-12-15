"""Loading and basic cleaning of raw demand data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_demand(
    path: str | Path,
    timestamp_col: str = "timestamp",
    target_col: str = "demand",
    freq: str | None = "h",
) -> pd.DataFrame:
    """Read a demand CSV and return a DataFrame indexed by a sorted DatetimeIndex.

    If ``freq`` is given, the series is reindexed to a regular grid and small
    gaps are filled by time interpolation.
    """
    df = pd.read_csv(path, parse_dates=[timestamp_col])
    df = df.set_index(timestamp_col).sort_index()
    df = df[~df.index.duplicated(keep="first")]

    if freq is not None:
        df = df.asfreq(freq)
        df[target_col] = df[target_col].interpolate(method="time", limit=6)

    return df

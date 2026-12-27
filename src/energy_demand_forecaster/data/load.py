"""Loading and basic cleaning of demand and weather data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_demand(
    path: str | Path,
    timestamp_col: str = "timestamp",
    target_col: str = "demand",
    freq: str | None = "h",
) -> pd.DataFrame:
    """Read a demand CSV and return a DataFrame indexed by a sorted UTC DatetimeIndex.

    If ``freq`` is given, the series is reindexed to a regular grid and small
    gaps (up to 6 periods) are filled by time interpolation.
    """
    df = pd.read_csv(path)
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
    df = df.set_index(timestamp_col).sort_index()
    df = df[~df.index.duplicated(keep="first")]

    if freq is not None:
        df = df.asfreq(freq)
        df[target_col] = df[target_col].interpolate(method="time", limit=6)

    return df


def load_weather(path: str | Path, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Read a weather CSV written by the download script, indexed by UTC timestamp."""
    df = pd.read_csv(path)
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
    return df.set_index(timestamp_col).sort_index()


def merge_weather(demand: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Left-join weather onto demand by timestamp; fill small weather gaps."""
    out = demand.join(weather, how="left")
    cols = list(weather.columns)
    out[cols] = out[cols].interpolate(method="time", limit=6)
    return out

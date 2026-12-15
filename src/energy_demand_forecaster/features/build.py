"""Feature engineering for time-series demand forecasting."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour/day/month features derived from the DatetimeIndex."""
    out = df.copy()
    idx = out.index
    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["dayofyear"] = idx.dayofyear
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    return out


def add_lag_features(df: pd.DataFrame, target_col: str, lags: Iterable[int]) -> pd.DataFrame:
    """Add lagged copies of the target."""
    out = df.copy()
    for lag in lags:
        out[f"{target_col}_lag_{lag}"] = out[target_col].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, target_col: str, windows: Iterable[int]) -> pd.DataFrame:
    """Add rolling mean/std of the target, shifted by one step to avoid leakage."""
    out = df.copy()
    shifted = out[target_col].shift(1)
    for w in windows:
        out[f"{target_col}_roll_mean_{w}"] = shifted.rolling(w).mean()
        out[f"{target_col}_roll_std_{w}"] = shifted.rolling(w).std()
    return out


def build_features(
    df: pd.DataFrame,
    target_col: str,
    lags: Iterable[int] = (1, 24, 168),
    rolling_windows: Iterable[int] = (24,),
    calendar: bool = True,
    dropna: bool = True,
) -> pd.DataFrame:
    """Run the full feature pipeline."""
    out = df
    if calendar:
        out = add_calendar_features(out)
    out = add_lag_features(out, target_col, lags)
    out = add_rolling_features(out, target_col, rolling_windows)
    return out.dropna() if dropna else out

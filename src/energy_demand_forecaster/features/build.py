"""Feature engineering for time-series demand forecasting."""

from __future__ import annotations

from collections.abc import Iterable

import holidays
import pandas as pd

TEMPERATURE_COL = "temperature_2m"


def add_calendar_features(
    df: pd.DataFrame, timezone: str | None = None, country: str | None = None
) -> pd.DataFrame:
    """Add hour/day/month features, computed in ``timezone`` local time if given.

    If ``country`` is given, also add ``is_holiday`` for that country's national
    public holidays.
    """
    out = df.copy()
    idx = out.index
    if timezone is not None:
        if idx.tz is None:
            raise ValueError("timezone given but the index is not timezone-aware")
        idx = idx.tz_convert(timezone)
    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["dayofyear"] = idx.dayofyear
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    if country is not None:
        years = range(idx.year.min(), idx.year.max() + 1)
        holiday_dates = list(holidays.country_holidays(country, years=years))
        out["is_holiday"] = pd.Series(idx.date).isin(holiday_dates).astype(int).to_numpy()
    return out


def add_lag_features(df: pd.DataFrame, target_col: str, lags: Iterable[int]) -> pd.DataFrame:
    """Add lagged copies of the target."""
    out = df.copy()
    for lag in lags:
        out[f"{target_col}_lag_{lag}"] = out[target_col].shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame, target_col: str, windows: Iterable[int], shift: int = 1
) -> pd.DataFrame:
    """Add rolling mean/std of the target over values at least ``shift`` periods old."""
    out = df.copy()
    shifted = out[target_col].shift(shift)
    for w in windows:
        out[f"{target_col}_roll_mean_{w}"] = shifted.rolling(w).mean()
        out[f"{target_col}_roll_std_{w}"] = shifted.rolling(w).std()
    return out


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived weather features. Demand rises with both heat and cold, hence temp²."""
    out = df.copy()
    if TEMPERATURE_COL in out:
        out["temp_sq"] = out[TEMPERATURE_COL] ** 2
    return out


def build_features(
    df: pd.DataFrame,
    target_col: str,
    lags: Iterable[int] = (24, 168),
    rolling_windows: Iterable[int] = (24,),
    calendar: bool = True,
    horizon: int = 1,
    timezone: str | None = None,
    country: str | None = None,
    dropna: bool = True,
) -> pd.DataFrame:
    """Run the full feature pipeline.

    ``horizon`` is how many periods ahead the model forecasts. Every lag and rolling
    window only uses values at least ``horizon`` periods old, so nothing that would
    be unknown at forecast time leaks into the features.
    """
    lags = list(lags)
    too_short = [lag for lag in lags if lag < horizon]
    if too_short:
        raise ValueError(f"Lags {too_short} are shorter than the horizon ({horizon})")

    out = df
    if calendar:
        out = add_calendar_features(out, timezone=timezone, country=country)
    out = add_weather_features(out)
    out = add_lag_features(out, target_col, lags)
    out = add_rolling_features(out, target_col, rolling_windows, shift=horizon)
    return out.dropna() if dropna else out

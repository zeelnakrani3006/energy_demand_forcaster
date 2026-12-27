import numpy as np
import pandas as pd
import pytest

from energy_demand_forecaster.features.build import build_features


def _series(n: int = 400, tz: str | None = None) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz=tz)
    return pd.DataFrame({"demand": np.arange(n, dtype=float)}, index=idx)


def test_lag_values_are_shifted():
    out = build_features(_series(), "demand", lags=[1, 24], rolling_windows=[24])
    assert (out["demand"] - out["demand_lag_1"] == 1).all()
    assert (out["demand"] - out["demand_lag_24"] == 24).all()


def test_rolling_does_not_leak_current_value():
    out = build_features(_series(), "demand", lags=[1], rolling_windows=[3])
    # mean of the 3 previous values of an increasing series = current - 2
    assert (out["demand"] - out["demand_roll_mean_3"] == 2).all()


def test_calendar_and_no_nans():
    out = build_features(_series(), "demand", lags=[168], rolling_windows=[24])
    assert {"hour", "dayofweek", "month", "is_weekend"} <= set(out.columns)
    assert not out.isna().any().any()


def test_lag_shorter_than_horizon_is_rejected():
    with pytest.raises(ValueError, match="shorter than the horizon"):
        build_features(_series(), "demand", lags=[1, 24], horizon=24)


def test_rolling_respects_horizon():
    out = build_features(_series(), "demand", lags=[24], rolling_windows=[3], horizon=24)
    # window covers values 24, 25 and 26 periods back -> mean is current - 25
    assert (out["demand"] - out["demand_roll_mean_3"] == 25).all()


def test_calendar_uses_local_time():
    df = _series(n=48, tz="UTC")
    out = build_features(
        df, "demand", lags=[1], rolling_windows=[1], timezone="Europe/Berlin", dropna=False
    )
    # 2024-01-01 00:00 UTC is 01:00 in Berlin (CET, UTC+1)
    assert out["hour"].iloc[0] == 1


def test_holiday_flag():
    idx = pd.date_range(
        "2019-12-24", "2019-12-27", freq="h", tz="Europe/Berlin", inclusive="left"
    ).tz_convert("UTC")
    df = pd.DataFrame({"demand": 1.0}, index=idx)
    out = build_features(
        df,
        "demand",
        lags=[1],
        rolling_windows=[1],
        timezone="Europe/Berlin",
        country="DE",
        dropna=False,
    )
    by_day = out.groupby(out.index.tz_convert("Europe/Berlin").date)["is_holiday"].max()
    assert by_day.tolist() == [0, 1, 1]  # 24 Dec no, 25 and 26 Dec yes


def test_temperature_squared_feature():
    df = _series(n=50).assign(temperature_2m=-3.0)
    out = build_features(df, "demand", lags=[1], rolling_windows=[1])
    assert (out["temp_sq"] == 9.0).all()

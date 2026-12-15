import numpy as np
import pandas as pd

from energy_demand_forecaster.features.build import build_features


def _series(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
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

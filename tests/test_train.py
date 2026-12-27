import numpy as np
import pandas as pd
import pytest

from energy_demand_forecaster.features.build import build_features
from energy_demand_forecaster.models.train import seasonal_naive, time_split, train


def test_time_split_is_chronological():
    df = pd.DataFrame({"x": range(10)}, index=pd.date_range("2024", periods=10, freq="h"))
    tr, te = time_split(df, 0.3)
    assert len(tr) == 7 and len(te) == 3
    assert tr.index.max() < te.index.min()


def test_time_split_rejects_bad_size():
    with pytest.raises(ValueError):
        time_split(pd.DataFrame({"x": [1]}), 1.5)


def test_seasonal_naive_returns_lagged_values():
    df = pd.DataFrame({"demand": np.arange(50.0)})
    baseline = seasonal_naive(df, "demand", 24)
    assert (df["demand"] - baseline).dropna().eq(24).all()


def test_train_day_ahead_end_to_end():
    idx = pd.date_range("2024-01-01", periods=24 * 60, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    demand = 100 + 20 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 1, len(idx))
    feats = build_features(
        pd.DataFrame({"demand": demand}, index=idx),
        "demand",
        lags=[24, 168],
        horizon=24,
        timezone="Europe/Berlin",
        country="DE",
    )
    result = train(feats, "demand", params={"max_iter": 50})
    assert set(result.metrics) == {"model", "seasonal_naive_24", "seasonal_naive_168"}
    assert result.metrics["model"]["mape"] < 5
    assert result.predicted.index.equals(result.actual.index)

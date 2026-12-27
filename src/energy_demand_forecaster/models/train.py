"""Model training with a chronological train/test split and seasonal-naive baselines."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from energy_demand_forecaster.evaluation.metrics import evaluate

MODELS = {
    "hist_gradient_boosting": HistGradientBoostingRegressor,
}


@dataclass
class TrainResult:
    model: Any
    metrics: dict[str, dict[str, float]]  # {"model": {...}, "seasonal_naive_24": {...}, ...}
    actual: pd.Series  # test-set target
    predicted: pd.Series  # model forecast on the test set


def time_split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically: the last ``test_size`` fraction becomes the test set."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut], df.iloc[cut:]


def seasonal_naive(df: pd.DataFrame, target_col: str, lag: int) -> pd.Series:
    """Forecast each value as the value ``lag`` periods earlier.

    Uses the ``<target>_lag_<lag>`` feature column if present, otherwise shifts the
    target (which assumes a regular index).
    """
    col = f"{target_col}_lag_{lag}"
    if col in df:
        return df[col]
    return df[target_col].shift(lag)


def train(
    df: pd.DataFrame,
    target_col: str,
    model_name: str = "hist_gradient_boosting",
    params: dict[str, Any] | None = None,
    test_size: float = 0.2,
    baseline_lags: Iterable[int] = (24, 168),
) -> TrainResult:
    """Fit a model on the training split; evaluate it and the baselines on the test split."""
    train_df, test_df = time_split(df, test_size)
    features = [c for c in df.columns if c != target_col]

    model = MODELS[model_name](**(params or {}))
    model.fit(train_df[features], train_df[target_col])
    actual = test_df[target_col]
    predicted = pd.Series(model.predict(test_df[features]), index=test_df.index, name="forecast")

    metrics = {"model": evaluate(actual, predicted)}
    for lag in baseline_lags:
        baseline = seasonal_naive(df, target_col, lag).loc[test_df.index]
        mask = baseline.notna()
        metrics[f"seasonal_naive_{lag}"] = evaluate(actual[mask], baseline[mask])

    return TrainResult(model=model, metrics=metrics, actual=actual, predicted=predicted)


def save_model(model: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path

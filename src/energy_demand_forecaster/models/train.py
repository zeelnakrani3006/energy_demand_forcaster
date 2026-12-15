"""Model training with a chronological train/test split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from energy_demand_forecaster.evaluation.metrics import evaluate

MODELS = {
    "hist_gradient_boosting": HistGradientBoostingRegressor,
}


def time_split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically: the last ``test_size`` fraction becomes the test set."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut], df.iloc[cut:]


def train(
    df: pd.DataFrame,
    target_col: str,
    model_name: str = "hist_gradient_boosting",
    params: dict[str, Any] | None = None,
    test_size: float = 0.2,
) -> tuple[Any, dict[str, float]]:
    """Fit a model on the training split and return it with test-set metrics."""
    train_df, test_df = time_split(df, test_size)
    features = [c for c in df.columns if c != target_col]

    model = MODELS[model_name](**(params or {}))
    model.fit(train_df[features], train_df[target_col])
    preds = model.predict(test_df[features])
    return model, evaluate(test_df[target_col], preds)


def save_model(model: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path

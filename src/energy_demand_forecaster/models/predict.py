"""Inference helpers."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_model(path: str | Path):
    return joblib.load(path)


def predict(model, features: pd.DataFrame) -> np.ndarray:
    return model.predict(features)

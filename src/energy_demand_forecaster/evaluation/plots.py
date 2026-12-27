"""Forecast plots."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


def plot_forecast(
    actual: pd.Series,
    predicted: pd.Series,
    path: str | Path,
    periods_per_week: int = 168,
) -> Path:
    """Plot actual vs forecast for the first and last week of the test period."""
    windows = {
        "First test week": slice(0, periods_per_week),
        "Last test week": slice(-periods_per_week, None),
    }
    fig = Figure(figsize=(12, 7), layout="constrained")
    axes = fig.subplots(len(windows), 1)
    for ax, (title, window) in zip(axes, windows.items(), strict=True):
        a, p = actual.iloc[window], predicted.iloc[window]
        ax.plot(a.index, a.to_numpy(), label="Actual", color="#1f4e79", linewidth=1.5)
        ax.plot(p.index, p.to_numpy(), label="Forecast", color="#e07b39", linewidth=1.2)
        ax.set_title(title)
        ax.set_ylabel("Demand (MW)")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    return path

"""Train a day-ahead demand forecasting model end to end.

Usage:
    python scripts/train.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json

from energy_demand_forecaster.config import PROJECT_ROOT, load_config
from energy_demand_forecaster.data.load import load_demand, load_weather, merge_weather
from energy_demand_forecaster.evaluation.plots import plot_forecast
from energy_demand_forecaster.features.build import build_features
from energy_demand_forecaster.models.train import save_model, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths, d, f, m = cfg["paths"], cfg["data"], cfg["features"], cfg["model"]

    df = load_demand(
        PROJECT_ROOT / paths["raw_data"],
        timestamp_col=d["timestamp_col"],
        target_col=d["target_col"],
        freq=d["freq"],
    )
    weather_path = PROJECT_ROOT / paths["weather_data"]
    if weather_path.exists():
        df = merge_weather(df, load_weather(weather_path))
    else:
        print(f"No weather file at {weather_path}; training without weather features.")

    feats = build_features(
        df,
        target_col=d["target_col"],
        lags=f["lags"],
        rolling_windows=f["rolling_windows"],
        calendar=f["calendar"],
        horizon=d["horizon"],
        timezone=d["timezone"],
        country=d["country"],
    )
    result = train(
        feats,
        target_col=d["target_col"],
        model_name=m["name"],
        params=m["params"],
        test_size=cfg["split"]["test_size"],
        baseline_lags=cfg["evaluation"]["baseline_lags"],
    )

    model_path = save_model(result.model, PROJECT_ROOT / paths["model_dir"] / f"{m['name']}.joblib")
    metrics_path = PROJECT_ROOT / paths["metrics"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    plot_path = plot_forecast(
        result.actual, result.predicted, PROJECT_ROOT / paths["forecast_plot"]
    )

    print(f"\nTest period: {result.actual.index.min()} to {result.actual.index.max()}")
    print(f"{'':<22}{'MAE':>10}{'RMSE':>10}{'MAPE %':>9}{'sMAPE %':>9}")
    for name, s in result.metrics.items():
        print(f"{name:<22}{s['mae']:>10.0f}{s['rmse']:>10.0f}{s['mape']:>9.2f}{s['smape']:>9.2f}")
    print(f"\nModel:   {model_path}\nMetrics: {metrics_path}\nPlot:    {plot_path}")


if __name__ == "__main__":
    main()

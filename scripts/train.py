"""Train a demand forecasting model end to end.

Usage:
    python scripts/train.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json

from energy_demand_forecaster.config import PROJECT_ROOT, load_config
from energy_demand_forecaster.data.load import load_demand
from energy_demand_forecaster.features.build import build_features
from energy_demand_forecaster.models.train import save_model, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    d, f, m = cfg["data"], cfg["features"], cfg["model"]

    df = load_demand(
        PROJECT_ROOT / cfg["paths"]["raw_data"],
        timestamp_col=d["timestamp_col"],
        target_col=d["target_col"],
        freq=d["freq"],
    )
    feats = build_features(
        df,
        target_col=d["target_col"],
        lags=f["lags"],
        rolling_windows=f["rolling_windows"],
        calendar=f["calendar"],
    )
    model, metrics = train(
        feats,
        target_col=d["target_col"],
        model_name=m["name"],
        params=m["params"],
        test_size=cfg["split"]["test_size"],
    )
    path = save_model(model, PROJECT_ROOT / cfg["paths"]["model_dir"] / f"{m['name']}.joblib")

    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {path}")


if __name__ == "__main__":
    main()

"""Download German load data (OPSD) and matching hourly weather (Open-Meteo).

Usage:
    python scripts/download_data.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse

from energy_demand_forecaster.config import PROJECT_ROOT, load_config
from energy_demand_forecaster.data.download import (
    OPSD_URL,
    download_file,
    fetch_weather,
    parse_opsd,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths, w = cfg["paths"], cfg["weather"]

    opsd_file = PROJECT_ROOT / paths["opsd_file"]
    print(f"Downloading OPSD time series (~125 MB) to {opsd_file} ...")
    download_file(OPSD_URL, opsd_file)

    demand = parse_opsd(opsd_file, country=cfg["data"]["country"])
    demand_path = PROJECT_ROOT / paths["raw_data"]
    demand.to_csv(demand_path, index=False)
    start, end = demand["timestamp"].min(), demand["timestamp"].max()
    print(f"Wrote {len(demand):,} rows ({start} to {end}) to {demand_path}")

    print(f"Fetching weather for {len(w['cities'])} cities from Open-Meteo ...")
    weather = fetch_weather(w["cities"], start, end, w["variables"])
    weather = weather.loc[start:end]
    weather_path = PROJECT_ROOT / paths["weather_data"]
    weather_path.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(weather_path, index_label="timestamp")
    print(f"Wrote {len(weather):,} rows to {weather_path}")


if __name__ == "__main__":
    main()

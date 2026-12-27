# Energy Demand Forecaster

Forecast electricity demand (load) from historical consumption, calendar and weather data.

## Project structure

```
energy_demand_forcaster/
├── configs/                  # YAML configs (paths, features, model params)
├── data/
│   ├── raw/                  # Original, immutable data dumps
│   ├── external/             # Third-party data (weather, holidays, ...)
│   ├── interim/              # Intermediate, partially cleaned data
│   └── processed/            # Final feature tables used for modelling
├── models/                   # Trained model artifacts (git-ignored)
├── notebooks/                # Exploration; name as NN_initials_topic.ipynb
├── reports/figures/          # Generated plots for reports
├── scripts/                  # Thin CLI entry points
├── src/energy_demand_forecaster/
│   ├── config.py             # Config loading
│   ├── data/download.py      # OPSD + Open-Meteo download and parsing
│   ├── data/load.py          # Reading, cleaning and merging demand + weather
│   ├── features/build.py     # Calendar, holiday, weather, lag and rolling features
│   ├── models/train.py       # Training, time-based split, seasonal-naive baselines
│   ├── models/predict.py     # Inference
│   ├── evaluation/metrics.py # MAE, RMSE, MAPE, sMAPE
│   └── evaluation/plots.py   # Forecast vs actual plot
└── tests/                    # pytest unit tests
```

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -e ".[dev]"
pre-commit install
```

Download the data, then train:

```bash
python scripts/download_data.py   # OPSD load (~125 MB) + Open-Meteo weather
python scripts/train.py           # trains, prints metrics vs baselines, saves plot
```

Outputs: `models/*.joblib`, `reports/metrics.json`, `reports/figures/forecast_vs_actual.png`.

## Forecasting setup

- **Target:** hourly electricity demand (MW) for Germany, 2015 – Sep 2020.
- **Day-ahead:** `horizon: 24` in the config. Every lag and rolling feature uses only data at
  least 24 hours old, so the model could forecast all 24 hours of tomorrow from data known
  by the end of today.
- **Features:** calendar features in local time (Europe/Berlin), German public holidays,
  demand lags (24 h, 48 h, 1 week, 2 weeks), rolling means/stds, and weather.
- **Baselines:** the model is compared with seasonal-naive forecasts ("same hour yesterday"
  and "same hour last week").
- **Limitation:** weather features are *measured* weather, used as a stand-in for a weather
  forecast. A real day-ahead system would only have the forecast, so the reported accuracy
  is somewhat optimistic.

## Data sources

- **Load:** [Open Power System Data](https://data.open-power-system-data.org/time_series/2020-10-06/),
  time series package (version 2020-10-06), column `DE_load_actual_entsoe_transparency`,
  originally from the ENTSO-E Transparency Platform. Please cite OPSD when publishing results.
- **Weather:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
  (CC BY 4.0), hourly values averaged over Berlin, Hamburg, Munich, Cologne and Frankfurt.
- **Holidays:** the [`holidays`](https://pypi.org/project/holidays/) Python package
  (national German holidays only).

## Development

```bash
pytest          # run tests
ruff check .    # lint
ruff format .   # format
```

## License

MIT — see [LICENSE](LICENSE).

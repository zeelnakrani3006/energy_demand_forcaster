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
│   ├── data/load.py          # Reading and cleaning raw demand data
│   ├── features/build.py     # Calendar, lag and rolling features
│   ├── models/train.py       # Training + time-based split
│   ├── models/predict.py     # Inference
│   └── evaluation/metrics.py # MAE, RMSE, MAPE, sMAPE
└── tests/                    # pytest unit tests
```

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -e ".[dev]"
pre-commit install
```

Put a CSV with a timestamp column and a demand column in `data/raw/` and set its
name in [configs/config.yaml](configs/config.yaml). Then:

```bash
python scripts/train.py --config configs/config.yaml
```

## Development

```bash
pytest          # run tests
ruff check .    # lint
ruff format .   # format
```

## License

MIT — see [LICENSE](LICENSE).

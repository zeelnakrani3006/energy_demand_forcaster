import pytest

from energy_demand_forecaster.evaluation.metrics import evaluate, mae, mape, rmse


def test_perfect_forecast_is_zero():
    assert evaluate([1, 2, 3], [1, 2, 3]) == {"mae": 0, "rmse": 0, "mape": 0, "smape": 0}


def test_known_values():
    assert mae([1, 2], [2, 4]) == pytest.approx(1.5)
    assert rmse([0, 0], [3, 4]) == pytest.approx((12.5) ** 0.5)
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)

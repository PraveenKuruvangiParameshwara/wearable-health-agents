import numpy as np
import pandas as pd

from models.forecasting.forecaster import ensemble_forecast, gbm_lag_forecast, holt_winters_forecast, naive_seasonal_forecast


def _toy_series(n=60):
    dates = pd.date_range("2025-01-01", periods=n)
    values = 50 + 5 * np.sin(np.arange(n) / 7) + np.random.default_rng(0).normal(scale=1, size=n)
    return pd.Series(values, index=dates)


def test_holt_winters_forecast_shape():
    result = holt_winters_forecast(_toy_series(), horizon=5)
    assert len(result.forecast) == 5


def test_gbm_lag_forecast_shape():
    result = gbm_lag_forecast(_toy_series(), horizon=5, n_lags=7)
    assert len(result.forecast) == 5


def test_naive_seasonal_forecast_shape():
    result = naive_seasonal_forecast(_toy_series(), horizon=5)
    assert len(result.forecast) == 5


def test_ensemble_forecast_picks_best_method():
    result = ensemble_forecast(_toy_series(), horizon=5)
    assert result["best_method"] in result["forecasts"]

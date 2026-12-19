from __future__ import annotations

import pandas as pd

from models.forecasting.forecaster import ensemble_forecast


class ForecastingAgent:
    """Wraps the unified forecaster: picks the metric series for a user,
    runs the classical/ML ensemble, and explains which method won and why.
    """

    def respond(self, user_id: str, metric_series: pd.Series, horizon: int = 7) -> dict:
        if len(metric_series) < 14:
            return {"agent": "forecasting_agent", "error": "need at least 14 historical points to forecast reliably"}

        result = ensemble_forecast(metric_series, horizon=horizon)
        best = result["best_method"]
        explanation = {
            "holt_winters": "won because the series shows a stable trend/seasonality Holt-Winters captures well.",
            "gbm_autoregressive": "won because recent non-linear patterns in the lag features predict better than a smooth trend model.",
            "naive_seasonal": "won (or was the only viable method) because there wasn't enough signal for the other models to beat a repeat-last-week baseline.",
        }.get(best, "")

        return {
            "agent": "forecasting_agent",
            "user_id": user_id,
            "horizon": horizon,
            "best_method": best,
            "explanation": explanation,
            "forecast": result["forecasts"][best],
            "all_forecasts": result["forecasts"],
            "metrics": result["metrics"],
        }

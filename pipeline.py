import pandas as pd

from electricity_demand.data import load_weekly_data
from electricity_demand.features import create_features

from electricity_demand.models.benchmarks import run_benchmark_models
from electricity_demand.models.sarimax import run_sarima
from electricity_demand.models.feature_models import run_feature_model
from electricity_demand.models.bayesian import run_bayesian_model

from electricity_demand.evaluation import compare_models
from electricity_demand.evaluation import save_metrics

from electricity_demand.plotting import plot_forecasts
from electricity_demand.plotting import plot_residuals
from electricity_demand.plotting import plot_residual_acf
from electricity_demand.plotting import plot_prediction_interval

from electricity_demand.config import FORECAST_DIR
from electricity_demand.config import FIGURE_DIR


def run_pipeline():
    # Load weekly dataset

    weekly_data = load_weekly_data()

    # Create modelling features

    feature_data = create_features(weekly_data)

    # Run benchmark models

    benchmark_forecasts, train, test = run_benchmark_models(weekly_data)

    # Run SARIMA model

    sarima_forecasts, best_order, best_aic = run_sarima(weekly_data)

    # Run Random Forest model

    feature_forecasts = run_feature_model(feature_data)

    # Run Bayesian model

    bayesian_forecasts = run_bayesian_model(feature_data)

    # Combine all forecasts

    all_forecasts = benchmark_forecasts.copy()

    all_forecasts = all_forecasts.merge(
        sarima_forecasts[["timestamp", "sarima"]],
        on="timestamp",
        how="left"
    )

    all_forecasts = all_forecasts.merge(
        feature_forecasts[["timestamp", "feature_model"]],
        on="timestamp",
        how="left"
    )

    all_forecasts = all_forecasts.merge(
        bayesian_forecasts[["timestamp", "bayesian"]],
        on="timestamp",
        how="left"
    )

    # Save forecasts

    forecast_file = FORECAST_DIR / "all_forecasts.csv"

    all_forecasts.to_csv(
        forecast_file,
        index=False
    )

    # Evaluate models

    metrics = compare_models(
        train["load_gw"].values,
        all_forecasts
    )

    save_metrics(metrics)

    # Forecast comparison plot

    plot_forecasts(
        all_forecasts,
        FIGURE_DIR / "forecast_comparison.png"
    )

    # Residual plot using SARIMA

    plot_residuals(
        all_forecasts["actual"],
        all_forecasts["sarima"],
        FIGURE_DIR / "error_diagnostics.png"
    )

    # Residual ACF

    plot_residual_acf(
        all_forecasts["actual"],
        all_forecasts["sarima"],
        FIGURE_DIR / "residual_acf.png"
    )

    # Prediction interval

    plot_prediction_interval(
        sarima_forecasts["timestamp"],
        sarima_forecasts["actual"],
        sarima_forecasts["sarima"],
        sarima_forecasts["lower_ci"],
        sarima_forecasts["upper_ci"],
        FIGURE_DIR / "prediction_intervals.png"
    )

    print("Pipeline completed successfully.")
    print(f"Best SARIMA Order: {best_order}")
    print(f"Best AIC: {best_aic:.2f}")

    return all_forecasts, metrics
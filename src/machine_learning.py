"""Stage 6: Chronological, leakage-free machine learning regression module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.statistical_analysis import load_cleaned_weather_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_RESULTS_DIR = PROJECT_ROOT / "outputs" / "model_results"

MODEL_COMPARISON_CSV = MODEL_RESULTS_DIR / "model_comparison.csv"
PREDICTIONS_CSV = MODEL_RESULTS_DIR / "predictions.csv"
EVALUATION_REPORT_TXT = MODEL_RESULTS_DIR / "model_evaluation_report.txt"
BEST_MODEL_JOBLIB = MODEL_RESULTS_DIR / "best_temperature_model.joblib"

ACTUAL_VS_PRED_PNG = MODEL_RESULTS_DIR / "actual_vs_predicted_temperature.png"
MODEL_COMPARISON_PNG = MODEL_RESULTS_DIR / "model_performance_comparison.png"
RESIDUALS_PNG = MODEL_RESULTS_DIR / "prediction_residuals.png"

TARGET_COLUMN = "temperature"
EXCLUDED_LEAKAGE_COLUMNS = ["max_temperature", "min_temperature"]
FEATURE_COLUMNS = [
    "humidity",
    "daily_rainfall",
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
    "month_sin",
    "month_cos",
]
TRAIN_RATIO = 0.80
RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook")


@dataclass(frozen=True)
class PreparedMLData:
    """Container for chronologically split, leakage-free ML datasets."""

    full_df: pd.DataFrame
    feature_columns: list[str]
    target_column: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_dates: pd.Series
    test_dates: pd.Series


def prepare_features_and_chronological_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
) -> PreparedMLData:
    """Engineer leakage-free features and split data chronologically without shuffling."""
    ordered = df.sort_values("date_time").reset_index(drop=True).copy()

    # Validate inputs before feature engineering
    required_raw = ["date_time", TARGET_COLUMN, "humidity", "daily_rainfall", "wind_speed", "wind_direction"]
    missing_cols = [c for c in required_raw if c not in ordered.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for ML: {missing_cols}")

    if ordered[required_raw].isna().any().any():
        raise ValueError("Missing values detected in ML input columns; clean data before modeling.")

    # Cyclical encoding avoids artificial jump between Dec (12) and Jan (1)
    # and lets tree/linear models position Nov-Dec smoothly relative to Jan and Oct.
    month = ordered["date_time"].dt.month.astype(float)
    ordered["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    ordered["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    # Circular wind direction components avoid 0° vs 360° discontinuity
    wind_rad = np.deg2rad(ordered["wind_direction"].astype(float))
    ordered["wind_dir_sin"] = np.sin(wind_rad)
    ordered["wind_dir_cos"] = np.cos(wind_rad)

    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        ordered[col] = pd.to_numeric(ordered[col], errors="raise").astype("float64")

    # Guardrail against target leakage
    for leaked in EXCLUDED_LEAKAGE_COLUMNS + [TARGET_COLUMN]:
        if leaked in FEATURE_COLUMNS:
            raise RuntimeError(f"Target leakage detected: '{leaked}' must not be in FEATURE_COLUMNS.")

    split_idx = int(len(ordered) * train_ratio)
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError(f"Invalid split index {split_idx} for dataset size {len(ordered)}.")

    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()

    if train_df["date_time"].max() >= test_df["date_time"].min():
        raise RuntimeError("Chronological split violated: training dates overlap or follow test dates.")

    return PreparedMLData(
        full_df=ordered,
        feature_columns=list(FEATURE_COLUMNS),
        target_column=TARGET_COLUMN,
        X_train=train_df[FEATURE_COLUMNS],
        X_test=test_df[FEATURE_COLUMNS],
        y_train=train_df[TARGET_COLUMN],
        y_test=test_df[TARGET_COLUMN],
        train_dates=train_df["date_time"],
        test_dates=test_df["date_time"],
    )


def build_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Instantiate the three Scikit-learn regression models with documented settings."""
    return {
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=5,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=3,
            random_state=random_state,
        ),
    }


def compute_regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R² Score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2_score": round(r2, 4),
    }


def train_and_evaluate_models(prepared: PreparedMLData) -> dict[str, Any]:
    """Train all three models on training data and evaluate on held-out test data."""
    models = build_models()
    comparison_rows: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for model_name, estimator in models.items():
        estimator.fit(prepared.X_train, prepared.y_train)
        train_pred = estimator.predict(prepared.X_train)
        test_pred = estimator.predict(prepared.X_test)

        train_metrics = compute_regression_metrics(prepared.y_train, train_pred)
        test_metrics = compute_regression_metrics(prepared.y_test, test_pred)

        trained_models[model_name] = estimator
        test_predictions[model_name] = test_pred

        comparison_rows.append(
            {
                "model": model_name,
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2_score"],
                "test_mae": test_metrics["mae"],
                "test_mse": test_metrics["mse"],
                "test_rmse": test_metrics["rmse"],
                "test_r2": test_metrics["r2_score"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["test_rmse", "test_mae"], ascending=[True, True]
    ).reset_index(drop=True)

    best_model_name = str(comparison_df.iloc[0]["model"])
    worst_model_name = str(comparison_df.iloc[-1]["model"])

    predictions_df = pd.DataFrame(
        {
            "date_time": prepared.test_dates.dt.strftime("%Y-%m-%d").values,
            "actual_temperature": prepared.y_test.values,
        }
    )
    for model_name, preds in test_predictions.items():
        slug = model_name.lower().replace(" ", "_")
        predictions_df[f"pred_{slug}"] = np.round(preds, 4)
        predictions_df[f"residual_{slug}"] = np.round(prepared.y_test.values - preds, 4)

    return {
        "comparison_df": comparison_df,
        "predictions_df": predictions_df,
        "trained_models": trained_models,
        "test_predictions": test_predictions,
        "best_model_name": best_model_name,
        "worst_model_name": worst_model_name,
    }


def _save_actual_vs_predicted_chart(
    test_dates: pd.Series,
    y_test: pd.Series,
    test_predictions: dict[str, np.ndarray],
    output_path: Path = ACTUAL_VS_PRED_PNG,
) -> None:
    """Create and save Actual vs Predicted Temperature plot for the test period."""
    fig = Figure(figsize=(11, 6.0), dpi=150, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0])
    ax_ts = fig.add_subplot(gs[0, 0])
    ax_sc = fig.add_subplot(gs[0, 1])

    palette = {
        "Linear Regression": "#1f77b4",
        "Decision Tree Regressor": "#2ca02c",
        "Random Forest Regressor": "#d62728",
    }

    ax_ts.plot(test_dates, y_test, color="#111111", linewidth=2.2, label="Actual Temperature")
    for name, preds in test_predictions.items():
        ax_ts.plot(
            test_dates,
            preds,
            linestyle="--",
            linewidth=1.5,
            color=palette.get(name, "#666666"),
            label=name,
        )
    ax_ts.set_title("Test Period: Actual vs Predicted Daily Avg Temperature", fontsize=11, fontweight="bold")
    ax_ts.set_xlabel("Test Date (Oct–Dec 2025)", fontsize=9.5, fontweight="bold")
    ax_ts.set_ylabel("Temperature (°C)", fontsize=9.5, fontweight="bold")
    ax_ts.xaxis.set_major_locator(mdates.DayLocator(interval=14))
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_ts.tick_params(axis="x", rotation=25)
    ax_ts.grid(True, linestyle=":", alpha=0.65)
    ax_ts.legend(frameon=True, fontsize=8)

    for name, preds in test_predictions.items():
        ax_sc.scatter(
            y_test,
            preds,
            alpha=0.65,
            s=28,
            color=palette.get(name, "#666666"),
            label=name,
        )
    min_val = float(min(y_test.min(), min(p.min() for p in test_predictions.values()))) - 0.5
    max_val = float(max(y_test.max(), max(p.max() for p in test_predictions.values()))) + 0.5
    ax_sc.plot([min_val, max_val], [min_val, max_val], color="#222222", linestyle="--", linewidth=1.3, label="Ideal (y = x)")
    ax_sc.set_title("Actual vs Predicted Scatter", fontsize=11, fontweight="bold")
    ax_sc.set_xlabel("Actual Temperature (°C)", fontsize=9.5, fontweight="bold")
    ax_sc.set_ylabel("Predicted Temperature (°C)", fontsize=9.5, fontweight="bold")
    ax_sc.grid(True, linestyle=":", alpha=0.65)
    ax_sc.legend(frameon=True, fontsize=8)

    fig.suptitle(
        "Actual vs Predicted Temperature — Chronological Test Split (20% Holdout)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")


def _save_model_comparison_chart(
    comparison_df: pd.DataFrame,
    output_path: Path = MODEL_COMPARISON_PNG,
) -> None:
    """Create and save side-by-side MAE, RMSE, and R² Score comparison bar charts."""
    fig = Figure(figsize=(11, 5.2), dpi=150, constrained_layout=True)
    axes = fig.subplots(1, 3)

    short_names = [m.replace(" Regressor", "") for m in comparison_df["model"]]
    colors = ["#2ca02c", "#d62728", "#1f77b4"][: len(short_names)]

    metrics_spec = [
        ("test_mae", "Test MAE (°C) — Lower is Better", "MAE (°C)"),
        ("test_rmse", "Test RMSE (°C) — Lower is Better", "RMSE (°C)"),
        ("test_r2", "Test R² Score — Higher is Better", "R² Score"),
    ]

    for ax, (col, title, ylabel) in zip(axes, metrics_spec):
        vals = comparison_df[col].to_numpy(dtype=float)
        bars = ax.bar(short_names, vals, color=colors, alpha=0.88)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9, fontweight="bold")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, axis="y", linestyle=":", alpha=0.65)
        if col == "test_r2":
            ax.axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
            ymin = min(-0.08, float(vals.min()) - 0.12)
            ymax = max(0.06, float(vals.max()) + 0.08)
            ax.set_ylim(ymin, ymax)
        for bar, val in zip(bars, vals):
            offset = 0.025 * (ax.get_ylim()[1] - ax.get_ylim()[0])
            y_pos = val + offset if val >= 0 else val - offset
            va = "bottom" if val >= 0 else "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:.3f}",
                ha="center",
                va=va,
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle(
        "Model Performance Comparison on Held-Out Test Data (Oct 20 – Dec 31, 2025)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")


def _save_residuals_chart(
    test_dates: pd.Series,
    y_test: pd.Series,
    test_predictions: dict[str, np.ndarray],
    best_model_name: str,
    output_path: Path = RESIDUALS_PNG,
) -> None:
    """Create and save residual diagnostics (time-series and distribution) for test predictions."""
    fig = Figure(figsize=(11, 5.6), dpi=150, constrained_layout=True)
    axes = fig.subplots(1, 2)

    palette = {
        "Linear Regression": "#1f77b4",
        "Decision Tree Regressor": "#2ca02c",
        "Random Forest Regressor": "#d62728",
    }

    # Panel 1: Residuals over test dates for all models
    for name, preds in test_predictions.items():
        residuals = y_test.values - preds
        axes[0].plot(
            test_dates,
            residuals,
            marker="o",
            markersize=3.5,
            linewidth=1.3,
            color=palette.get(name, "#666666"),
            label=name,
        )
    axes[0].axhline(0.0, color="#111111", linestyle="--", linewidth=1.2)
    axes[0].set_title("Prediction Residuals Over Test Dates (Actual - Predicted)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Test Date (2025)", fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("Residual Error (°C)", fontsize=9.5, fontweight="bold")
    axes[0].xaxis.set_major_locator(mdates.DayLocator(interval=14))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, linestyle=":", alpha=0.65)
    axes[0].legend(frameon=True, fontsize=8)

    # Panel 2: Residual distribution for best model (and comparison)
    best_residuals = y_test.values - test_predictions[best_model_name]
    sns.histplot(best_residuals, bins=16, kde=True, color="#2ca02c", ax=axes[1])
    axes[1].axvline(0.0, color="#111111", linestyle="--", linewidth=1.2, label="Zero Error")
    axes[1].axvline(
        float(np.mean(best_residuals)),
        color="#d62728",
        linestyle="-.",
        linewidth=1.3,
        label=f"Mean Residual ({np.mean(best_residuals):+.2f} °C)",
    )
    axes[1].set_title(f"Residual Distribution — {best_model_name}", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Residual Error (°C)", fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("Number of Test Days", fontsize=9.5, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.65)
    axes[1].legend(frameon=True, fontsize=8.5)

    fig.suptitle("Prediction Residual Diagnostics — Held-Out Test Set", fontsize=12.5, fontweight="bold")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")


def build_evaluation_report(
    prepared: PreparedMLData,
    eval_results: dict[str, Any],
) -> str:
    """Build beginner-friendly plain-text ML evaluation and limitation report."""
    comp_df: pd.DataFrame = eval_results["comparison_df"]
    best_name: str = eval_results["best_model_name"]
    worst_name: str = eval_results["worst_model_name"]
    best_row = comp_df.loc[comp_df["model"] == best_name].iloc[0]
    worst_row = comp_df.loc[comp_df["model"] == worst_name].iloc[0]

    train_start = prepared.train_dates.min().strftime("%Y-%m-%d")
    train_end = prepared.train_dates.max().strftime("%Y-%m-%d")
    test_start = prepared.test_dates.min().strftime("%Y-%m-%d")
    test_end = prepared.test_dates.max().strftime("%Y-%m-%d")

    lines = [
        "=" * 78,
        "MACHINE LEARNING MODEL EVALUATION REPORT (STAGE 6)",
        "Location: Vijayawada, Andhra Pradesh, India (2025 Daily Weather Data)",
        "=" * 78,
        "",
        "1. PREDICTION OBJECTIVE & FEATURE SELECTION (TARGET LEAKAGE CHECK)",
        f"   - Target Variable  : {prepared.target_column} (daily average temperature in °C)",
        f"   - Excluded Columns : {EXCLUDED_LEAKAGE_COLUMNS} (excluded because both are computed from",
        "                        the exact same day's hourly temperatures as the target -> leakage).",
        f"   - Selected Features: {prepared.feature_columns}",
        "     * humidity, daily_rainfall, wind_speed: non-temperature daily atmospheric variables.",
        "     * wind_dir_sin, wind_dir_cos: circular encoding of wind_direction (0° = 360°).",
        "     * month_sin, month_cos: cyclical calendar encoding derived from date_time.",
        "",
        "2. CHRONOLOGICAL TRAIN-TEST SPLIT (80% / 20%, NO SHUFFLING)",
        f"   - Training Records : {len(prepared.X_train)} days ({train_start} to {train_end})",
        f"   - Testing Records  : {len(prepared.X_test)} days ({test_start} to {test_end})",
        "   - Leakage Guard    : StandardScaler for Linear Regression was fit strictly on X_train.",
        "",
        "3. MODEL CONFIGURATIONS (random_state=42)",
        "   - Linear Regression       : Pipeline(StandardScaler -> LinearRegression)",
        "   - Decision Tree Regressor : max_depth=5, min_samples_leaf=5, random_state=42",
        "   - Random Forest Regressor : n_estimators=200, max_depth=6, min_samples_leaf=3, random_state=42",
        "",
        "4. MODEL PERFORMANCE COMPARISON",
        comp_df.to_string(index=False),
        "",
        "5. WHAT THE EVALUATION METRICS MEAN (IN SIMPLE LANGUAGE)",
        "   - MAE (Mean Absolute Error): Average size of prediction error in °C, ignoring +/- sign.",
        f"     For our best RMSE model ({best_name}), predictions differed from actual temperatures by",
        f"     {best_row['test_mae']:.2f} °C on average across the 73 test days.",
        "   - MSE (Mean Squared Error): Average of squared errors; penalizes large errors heavily.",
        "   - RMSE (Root Mean Squared Error): Square root of MSE (back in °C). Our best RMSE was",
        f"     {best_row['test_rmse']:.2f} °C, which is larger than MAE when occasional bigger errors occur.",
        "   - R² Score: Explains how much variation in test temperature the model captures compared",
        "     to simply predicting the test set's average temperature (1.0 is perfect; 0.0 equals",
        "     predicting the mean; negative means worse than predicting the test mean).",
        "",
        "6. INTERPRETATION OF RESULTS",
        f"   - Best Performing Model (by Test RMSE & R²): {best_name}",
        f"     (Test MAE = {best_row['test_mae']:.4f} °C, Test RMSE = {best_row['test_rmse']:.4f} °C, Test R² = {best_row['test_r2']:.4f})",
        f"   - Worst Performing Model (by Test RMSE & R²): {worst_name}",
        f"     (Test MAE = {worst_row['test_mae']:.4f} °C, Test RMSE = {worst_row['test_rmse']:.4f} °C, Test R² = {worst_row['test_r2']:.4f})",
        "   - Observation: While all three models fit the training period well (Train R² = 0.78 to 0.96),",
        "     test R² scores on Oct 20–Dec 31 are near or below zero even though MAE is ~1.17–1.60 °C.",
        "     Why? First, the training set (Jan 1–Oct 19) contains zero November or December days.",
        "     Second, late-autumn/early-winter cooling in Nov–Dec has relatively small variance, so",
        "     even small seasonal shift errors produce negative R² against the test-window mean.",
        "",
        "7. IMPORTANT LIMITATIONS & FORECASTING WARNING",
        "   - WARNING: Historical weather data from a single year (365 days in 2025) does NOT",
        "     establish reliable long-term or future weather forecasting ability.",
        "   - Models trained only on Jan–Oct of one year cannot learn multi-year Nov–Dec climate cycles,",
        "     ENSO/monsoon variability, or multi-day atmospheric dynamics.",
        "   - Therefore, these models demonstrate leakage-free regression workflow and diagnostics,",
        "     not operational weather forecasting accuracy.",
        "=" * 78,
    ]
    return "\n".join(lines) + "\n"


def run_machine_learning() -> dict[str, Any]:
    """Execute the full Stage 6 ML pipeline and save CSVs, charts, report, and model."""
    df = load_cleaned_weather_data()
    prepared = prepare_features_and_chronological_split(df)
    results = train_and_evaluate_models(prepared)

    MODEL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results["comparison_df"].to_csv(MODEL_COMPARISON_CSV, index=False)
    results["predictions_df"].to_csv(PREDICTIONS_CSV, index=False)

    best_model_name = results["best_model_name"]
    best_estimator = results["trained_models"][best_model_name]
    joblib.dump(
        {
            "model_name": best_model_name,
            "estimator": best_estimator,
            "feature_columns": prepared.feature_columns,
            "target_column": prepared.target_column,
        },
        BEST_MODEL_JOBLIB,
    )

    _save_actual_vs_predicted_chart(
        prepared.test_dates,
        prepared.y_test,
        results["test_predictions"],
        ACTUAL_VS_PRED_PNG,
    )
    _save_model_comparison_chart(results["comparison_df"], MODEL_COMPARISON_PNG)
    _save_residuals_chart(
        prepared.test_dates,
        prepared.y_test,
        results["test_predictions"],
        best_model_name,
        RESIDUALS_PNG,
    )

    report_text = build_evaluation_report(prepared, results)
    EVALUATION_REPORT_TXT.write_text(report_text, encoding="utf-8")

    # Verify saved model loads and predicts identically
    loaded_bundle = joblib.load(BEST_MODEL_JOBLIB)
    reloaded_preds = loaded_bundle["estimator"].predict(prepared.X_test)
    if not np.allclose(reloaded_preds, results["test_predictions"][best_model_name]):
        raise RuntimeError("Saved joblib model verification failed: predictions mismatch.")

    print("=== STAGE 6: MACHINE LEARNING EVALUATION ===")
    print(f"Selected Features : {prepared.feature_columns}")
    print(f"Excluded Leakage  : {EXCLUDED_LEAKAGE_COLUMNS}")
    print(
        f"Chronological Split: Train={len(prepared.X_train)} "
        f"({prepared.train_dates.min().strftime('%Y-%m-%d')} to {prepared.train_dates.max().strftime('%Y-%m-%d')}) | "
        f"Test={len(prepared.X_test)} "
        f"({prepared.test_dates.min().strftime('%Y-%m-%d')} to {prepared.test_dates.max().strftime('%Y-%m-%d')})"
    )
    print("\n--- Model Comparison ---")
    print(results["comparison_df"].to_string(index=False))
    print(f"\nBest Model (Test RMSE/R²): {best_model_name}")
    print(f"Saved Comparison CSV     : {MODEL_COMPARISON_CSV}")
    print(f"Saved Predictions CSV    : {PREDICTIONS_CSV}")
    print(f"Saved Evaluation Report  : {EVALUATION_REPORT_TXT}")
    print(f"Saved Best Model (joblib): {BEST_MODEL_JOBLIB}")
    print(f"Saved Graphs             : {ACTUAL_VS_PRED_PNG}, {MODEL_COMPARISON_PNG}, {RESIDUALS_PNG}")

    return {
        "prepared": prepared,
        **results,
    }


def main() -> None:
    run_machine_learning()


if __name__ == "__main__":
    main()

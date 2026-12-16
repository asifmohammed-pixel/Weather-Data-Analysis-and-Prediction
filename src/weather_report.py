"""Stage 7: Weather report generation and data storytelling module."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
MODEL_RESULTS_DIR = PROJECT_ROOT / "outputs" / "model_results"

REPORT_MD = REPORTS_DIR / "weather_analysis_report.md"
REPORT_HTML = REPORTS_DIR / "weather_analysis_report.html"
EXECUTIVE_SUMMARY_TXT = REPORTS_DIR / "project_executive_summary.txt"
REPORT_PDF = REPORTS_DIR / "weather_analysis_report.pdf"


@dataclass(frozen=True)
class ProjectArtifacts:
    """Loaded Stage 1–6 source datasets, summaries, and chart paths."""

    cleaned_df: pd.DataFrame
    source_meta: dict[str, Any]
    descriptive_df: pd.DataFrame
    pearson_df: pd.DataFrame
    spearman_df: pd.DataFrame
    monthly_df: pd.DataFrame
    seasonal_df: pd.DataFrame
    outlier_df: pd.DataFrame
    model_comp_df: pd.DataFrame
    predictions_df: pd.DataFrame
    cleaning_report_text: str
    eda_insights_text: str
    ml_report_text: str
    graph_paths: dict[str, Path]
    ml_chart_paths: dict[str, Path]


def load_project_artifacts() -> ProjectArtifacts:
    """Read all required Stage 1–6 artifacts without modifying any existing file."""
    required_files = {
        "cleaned_csv": DATA_DIR / "weather_cleaned.csv",
        "source_json": DATA_DIR / "dataset_source.json",
        "descriptive_csv": REPORTS_DIR / "descriptive_statistics.csv",
        "pearson_csv": REPORTS_DIR / "pearson_correlation.csv",
        "spearman_csv": REPORTS_DIR / "spearman_correlation.csv",
        "monthly_csv": REPORTS_DIR / "monthly_weather_summary.csv",
        "seasonal_csv": REPORTS_DIR / "seasonal_weather_summary.csv",
        "outlier_csv": REPORTS_DIR / "outlier_summary.csv",
        "cleaning_txt": REPORTS_DIR / "data_cleaning_report.txt",
        "eda_txt": REPORTS_DIR / "eda_insights.txt",
        "model_comp_csv": MODEL_RESULTS_DIR / "model_comparison.csv",
        "predictions_csv": MODEL_RESULTS_DIR / "predictions.csv",
        "ml_report_txt": MODEL_RESULTS_DIR / "model_evaluation_report.txt",
    }
    graph_paths = {
        "temperature": GRAPHS_DIR / "temperature_analysis.png",
        "humidity": GRAPHS_DIR / "humidity_analysis.png",
        "rainfall": GRAPHS_DIR / "rainfall_analysis.png",
        "wind_speed": GRAPHS_DIR / "wind_speed_analysis.png",
    }
    ml_chart_paths = {
        "actual_vs_pred": MODEL_RESULTS_DIR / "actual_vs_predicted_temperature.png",
        "comparison": MODEL_RESULTS_DIR / "model_performance_comparison.png",
        "residuals": MODEL_RESULTS_DIR / "prediction_residuals.png",
    }

    missing = [
        str(path)
        for path in [*required_files.values(), *graph_paths.values(), *ml_chart_paths.values()]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Cannot generate weather report because expected project artifacts are missing:\n"
            + "\n".join(f"  - {item}" for item in missing)
        )

    cleaned_df = pd.read_csv(required_files["cleaned_csv"])
    cleaned_df["date_time"] = pd.to_datetime(cleaned_df["date_time"])

    return ProjectArtifacts(
        cleaned_df=cleaned_df,
        source_meta=json.loads(required_files["source_json"].read_text(encoding="utf-8")),
        descriptive_df=pd.read_csv(required_files["descriptive_csv"]),
        pearson_df=pd.read_csv(required_files["pearson_csv"], index_col=0),
        spearman_df=pd.read_csv(required_files["spearman_csv"], index_col=0),
        monthly_df=pd.read_csv(required_files["monthly_csv"]),
        seasonal_df=pd.read_csv(required_files["seasonal_csv"]),
        outlier_df=pd.read_csv(required_files["outlier_csv"]),
        model_comp_df=pd.read_csv(required_files["model_comp_csv"]),
        predictions_df=pd.read_csv(required_files["predictions_csv"]),
        cleaning_report_text=required_files["cleaning_txt"].read_text(encoding="utf-8"),
        eda_insights_text=required_files["eda_txt"].read_text(encoding="utf-8"),
        ml_report_text=required_files["ml_report_txt"].read_text(encoding="utf-8"),
        graph_paths=graph_paths,
        ml_chart_paths=ml_chart_paths,
    )


def _compute_verified_facts(art: ProjectArtifacts) -> dict[str, Any]:
    """Derive verified headline metrics strictly from loaded project tables."""
    df = art.cleaned_df
    monthly = art.monthly_df
    desc = art.descriptive_df.set_index("variable")
    comp = art.model_comp_df

    hottest_day = df.loc[df["max_temperature"].idxmax()]
    coolest_day = df.loc[df["min_temperature"].idxmin()]
    wettest_day = df.loc[df["daily_rainfall"].idxmax()]
    windiest_day = df.loc[df["wind_speed"].idxmax()]
    calmest_day = df.loc[df["wind_speed"].idxmin()]
    driest_hum_day = df.loc[df["humidity"].idxmin()]
    most_hum_day = df.loc[df["humidity"].idxmax()]

    hottest_m = monthly.loc[monthly["average_temperature"].idxmax()]
    coolest_m = monthly.loc[monthly["average_temperature"].idxmin()]
    most_hum_m = monthly.loc[monthly["average_humidity"].idxmax()]
    least_hum_m = monthly.loc[monthly["average_humidity"].idxmin()]
    wettest_m = monthly.loc[monthly["total_rainfall"].idxmax()]
    driest_m = monthly.loc[monthly["total_rainfall"].idxmin()]
    windiest_m = monthly.loc[monthly["average_wind_speed"].idxmax()]
    calmest_m = monthly.loc[monthly["average_wind_speed"].idxmin()]

    rainy_days = int((df["daily_rainfall"] > 0).sum())
    dry_days = int((df["daily_rainfall"] == 0).sum())
    total_rain = float(df["daily_rainfall"].sum())

    # Circular wind mean from actual daily wind directions
    rad = np.deg2rad(df["wind_direction"].to_numpy(dtype=float))
    circ_mean_wind = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)

    best_rmse_row = comp.sort_values(["test_rmse", "test_mae"]).iloc[0]
    best_mae_row = comp.sort_values(["test_mae", "test_rmse"]).iloc[0]
    worst_row = comp.sort_values(["test_rmse", "test_mae"], ascending=[False, False]).iloc[0]

    return {
        "row_count": int(len(df)),
        "col_count": int(df.shape[1]),
        "start_date": df["date_time"].min().strftime("%Y-%m-%d"),
        "end_date": df["date_time"].max().strftime("%Y-%m-%d"),
        "avg_temp": float(desc.loc["temperature", "mean"]),
        "temp_std": float(desc.loc["temperature", "std_dev"]),
        "avg_diurnal_swing": float((df["max_temperature"] - df["min_temperature"]).mean()),
        "max_temp": float(hottest_day["max_temperature"]),
        "max_temp_date": hottest_day["date_time"].strftime("%Y-%m-%d"),
        "min_temp": float(coolest_day["min_temperature"]),
        "min_temp_date": coolest_day["date_time"].strftime("%Y-%m-%d"),
        "avg_hum": float(desc.loc["humidity", "mean"]),
        "hum_std": float(desc.loc["humidity", "std_dev"]),
        "min_hum": float(driest_hum_day["humidity"]),
        "min_hum_date": driest_hum_day["date_time"].strftime("%Y-%m-%d"),
        "max_hum": float(most_hum_day["humidity"]),
        "max_hum_date": most_hum_day["date_time"].strftime("%Y-%m-%d"),
        "total_rain": total_rain,
        "avg_daily_rain": float(desc.loc["daily_rainfall", "mean"]),
        "rainy_days": rainy_days,
        "dry_days": dry_days,
        "max_rain": float(wettest_day["daily_rainfall"]),
        "max_rain_date": wettest_day["date_time"].strftime("%Y-%m-%d"),
        "avg_wind": float(desc.loc["wind_speed", "mean"]),
        "wind_std": float(desc.loc["wind_speed", "std_dev"]),
        "max_wind": float(windiest_day["wind_speed"]),
        "max_wind_date": windiest_day["date_time"].strftime("%Y-%m-%d"),
        "min_wind": float(calmest_day["wind_speed"]),
        "min_wind_date": calmest_day["date_time"].strftime("%Y-%m-%d"),
        "circ_mean_wind": circ_mean_wind,
        "hottest_month": str(hottest_m["month_name"]),
        "hottest_month_temp": float(hottest_m["average_temperature"]),
        "coolest_month": str(coolest_m["month_name"]),
        "coolest_month_temp": float(coolest_m["average_temperature"]),
        "most_hum_month": str(most_hum_m["month_name"]),
        "most_hum_month_val": float(most_hum_m["average_humidity"]),
        "least_hum_month": str(least_hum_m["month_name"]),
        "least_hum_month_val": float(least_hum_m["average_humidity"]),
        "wettest_month": str(wettest_m["month_name"]),
        "wettest_month_rain": float(wettest_m["total_rainfall"]),
        "driest_month": str(driest_m["month_name"]),
        "driest_month_rain": float(driest_m["total_rainfall"]),
        "windiest_month": str(windiest_m["month_name"]),
        "windiest_month_val": float(windiest_m["average_wind_speed"]),
        "calmest_month": str(calmest_m["month_name"]),
        "calmest_month_val": float(calmest_m["average_wind_speed"]),
        "r_temp_hum": float(art.pearson_df.loc["temperature", "humidity"]),
        "r_max_temp_hum": float(art.pearson_df.loc["max_temperature", "humidity"]),
        "r_hum_rain": float(art.pearson_df.loc["humidity", "daily_rainfall"]),
        "rho_hum_rain": float(art.spearman_df.loc["humidity", "daily_rainfall"]),
        "r_min_temp_wind": float(art.pearson_df.loc["min_temperature", "wind_speed"]),
        "r_temp_rain": float(art.pearson_df.loc["temperature", "daily_rainfall"]),
        "r_temp_wind": float(art.pearson_df.loc["temperature", "wind_speed"]),
        "best_rmse_model": str(best_rmse_row["model"]),
        "best_rmse": float(best_rmse_row["test_rmse"]),
        "best_r2": float(best_rmse_row["test_r2"]),
        "best_rmse_mae": float(best_rmse_row["test_mae"]),
        "best_mae_model": str(best_mae_row["model"]),
        "best_mae": float(best_mae_row["test_mae"]),
        "worst_model": str(worst_row["model"]),
        "worst_rmse": float(worst_row["test_rmse"]),
        "worst_r2": float(worst_row["test_r2"]),
        "test_days": int(len(art.predictions_df)),
        "train_days": int(len(df) - len(art.predictions_df)),
    }


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Convert a DataFrame into a GitHub-flavored Markdown table without extra deps."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append(f"{val:.4f}".rstrip("0").rstrip(".") if not np.isnan(val) else "NaN")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _df_to_html_table(df: pd.DataFrame) -> str:
    """Convert a DataFrame into a styled HTML table."""
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        tds = []
        for val in row:
            if isinstance(val, float):
                text = f"{val:.4f}".rstrip("0").rstrip(".") if not np.isnan(val) else "NaN"
            else:
                text = str(val)
            tds.append(f"<td>{html.escape(text)}</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + ths
        + "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )


def build_markdown_report(art: ProjectArtifacts, f: dict[str, Any]) -> str:
    """Build the complete 9-section Markdown weather analysis report."""
    meta = art.source_meta
    desc_display = art.descriptive_df[
        ["variable", "mean", "median", "mode", "min", "max", "std_dev", "iqr", "skewness"]
    ].copy()

    return f"""# Vijayawada Weather Data Analysis and Prediction (2025)

---

## 1. Title Page

- **Project Title:** Vijayawada Weather Data Analysis and Prediction
- **Location:** {meta.get('location', 'Vijayawada, Andhra Pradesh, India')} (Lat `{meta.get('requested_latitude')}`, Lon `{meta.get('requested_longitude')}`, Grid Elevation `{meta.get('elevation_m')} m`)
- **Study Period:** 1 January 2025 to 31 December 2025 (`{f['row_count']}` daily records)
- **Data Source:** {meta.get('source', 'Open-Meteo Historical Weather Archive API')}
- **Project Overview:** An end-to-end Python data analysis, statistical exploration, interactive visualization, and machine learning evaluation project examining daily temperature, humidity, rainfall, and wind patterns across Vijayawada during 2025.

---

## 2. Introduction

### Purpose of the Project
Weather affects daily life, agriculture, water management, energy demand, and public safety. This project transforms raw hourly weather archive measurements for Vijayawada into clean daily records, visual summaries, statistical insights, and leakage-free regression experiments.

### Importance of Weather Data Analysis
Turning thousands of raw hourly measurements into structured monthly, seasonal, and statistical views helps non-technical readers understand when heat peaks, how monsoon moisture behaves, how unevenly rainfall arrives, and why single-year machine learning models have strict forecasting limits.

### Project Objectives
1. Collect real historical hourly weather observations for 2025 and aggregate them cleanly into daily records.
2. Clean, validate, and verify all daily records without fabricating missing values or deleting valid weather extremes.
3. Perform Exploratory Data Analysis (EDA) across temperature, humidity, rainfall, wind speed, months, and seasons.
4. Compute descriptive statistics and Pearson/Spearman correlations while respecting circular wind direction.
5. Build four analytical visualizations and a one-graph-at-a-time Tkinter navigation dashboard.
6. Train and honestly evaluate three Scikit-learn regression models without target leakage.
7. Communicate findings clearly through reproducible reports for academic review.

---

## 3. Dataset Description

- **Data Source:** {meta.get('source')} (`timezone={meta.get('timezone')}`)
- **Original API Query URL:** `{meta.get('api_request_url')}`
- **Raw Hourly Archive:** `{meta.get('hourly_record_count', 8760)}` hourly rows (`24` hours × `365` days) saved untouched in `data/weather_hourly_raw.csv`.
- **Daily Dataset (`data/weather_cleaned.csv`):** `{f['row_count']}` rows × `{f['col_count']}` columns (`{f['start_date']}` to `{f['end_date']}`).
- **Variables:**
  - `date_time`: Calendar date (`datetime64`, 2025-01-01 to 2025-12-31)
  - `temperature`: Daily mean air temperature at 2 m (°C)
  - `max_temperature`: Daily maximum air temperature at 2 m (°C)
  - `min_temperature`: Daily minimum air temperature at 2 m (°C)
  - `humidity`: Daily mean relative humidity at 2 m (%)
  - `daily_rainfall`: Total daily rain (mm)
  - `wind_speed`: Daily mean wind speed at 10 m (km/h)
  - `wind_direction`: Daily circular mean wind direction at 10 m (°)

### Data Preparation & Cleaning Summary
- **Missing values:** `0` across all columns (`0.0%`); no imputation or fabricated values were needed.
- **Duplicates:** `0` duplicate rows, `0` duplicate daily dates, and `0` duplicate raw hourly timestamps.
- **Type & constraint validation:** `0` conversion errors and `0` physical domain violations (`humidity` within 0–100%, non-negative rain and wind speed, `min_temperature <= temperature <= max_temperature`).
- **Outlier handling (IQR method):** `2` low-humidity days, `45` heavy-rainfall days (`> 8.25 mm`, up to `{f['max_rain']:.1f} mm`), and `2` high-wind days (`> 18.59 km/h`, up to `{f['max_wind']:.2f} km/h`) were **flagged and preserved** as genuine tropical weather extremes rather than deleted.

---

## 4. Exploratory Data Analysis (EDA)

### Overview of 2025 Patterns
- **Temperature:** Averaged `{f['avg_temp']:.2f} °C` (std dev `{f['temp_std']:.2f} °C`), with an average daily high-low swing of `{f['avg_diurnal_swing']:.2f} °C`. Daily highs peaked at `{f['max_temp']:.1f} °C` on `{f['max_temp_date']}`, while the coolest morning low reached `{f['min_temp']:.1f} °C` on `{f['min_temp_date']}`.
- **Humidity:** Averaged `{f['avg_hum']:.2f}%` (std dev `{f['hum_std']:.2f}%`), spanning from `{f['min_hum']:.2f}%` (`{f['min_hum_date']}`) to `{f['max_hum']:.2f}%` (`{f['max_hum_date']}`).
- **Rainfall:** Totaled `{f['total_rain']:.1f} mm` across `{f['rainy_days']}` rainy days (`daily_rainfall > 0 mm`) and `{f['dry_days']}` dry days, averaging `{f['avg_daily_rain']:.2f} mm/day` overall and peaking at `{f['max_rain']:.1f} mm` on `{f['max_rain_date']}`.
- **Wind Speed & Direction:** Wind speed averaged `{f['avg_wind']:.2f} km/h` (range `{f['min_wind']:.2f}` to `{f['max_wind']:.2f} km/h` on `{f['max_wind_date']}`). Using circular statistics, the annual circular mean wind direction was `{f['circ_mean_wind']:.2f}°`.

### Monthly Weather Summary (2025)
{_df_to_markdown_table(art.monthly_df)}

### Seasonal Weather Summary (Broad 2025 Indian Groupings — Single-Year Snapshot)
{_df_to_markdown_table(art.seasonal_df)}

*Note: These four seasons are broad meteorological groupings applied to a single calendar year (2025).*

### Visual Storytelling: Core Weather Charts

#### Chart 1: Temperature Analysis — Daily Trends, Extremes, and Annual Reference
![Temperature Analysis](../graphs/temperature_analysis.png)

- **What it shows:** Full-year daily average, maximum, and minimum temperature curves with the shaded daily min–max band and the `{f['avg_temp']:.2f} °C` annual mean reference line.
- **Main observation:** Temperatures climb rapidly from winter into the pre-monsoon peak (`{f['max_temp']:.1f} °C` in May; hottest monthly average `{f['hottest_month_temp']:.2f} °C` in {f['hottest_month']}), moderate once monsoon clouds arrive, and fall to their lowest point in {f['coolest_month']} (`{f['coolest_month_temp']:.2f} °C` average, `{f['min_temp']:.1f} °C` min on `{f['min_temp_date']}`).
- **Why it matters:** Shows both the intense pre-monsoon heat load and the sharp narrowing of the day–night temperature swing during humid monsoon months.

#### Chart 2: Humidity Analysis — Trends, Distribution, and Temperature Relationship
![Humidity Analysis](../graphs/humidity_analysis.png)

- **What it shows:** Daily relative humidity across 2025, the overall distribution histogram/KDE, and the scatter relationship with daily average temperature.
- **Main observation:** Humidity is lowest in dry pre-monsoon/early-June days ({f['least_hum_month']} avg `{f['least_hum_month_val']:.2f}%`, single-day low `{f['min_hum']:.2f}%`), rises steadily through the monsoon, and peaks in {f['most_hum_month']} (`{f['most_hum_month_val']:.2f}%`). Temperature and humidity correlate negatively (`r = {f['r_temp_hum']:+.4f}`).
- **Why it matters:** Explains why pre-monsoon heat is dry while monsoon and post-monsoon days feel cooler yet noticeably muggier.

#### Chart 3: Rainfall Analysis — Daily Spikes, Monthly Totals, and Skewed Distribution
![Rainfall Analysis](../graphs/rainfall_analysis.png)

- **What it shows:** Daily rainfall bars (highlighting heavy events above the `8.25 mm` IQR bound in red), monthly rainfall totals, and the 365-day rainfall histogram.
- **Main observation:** Rainfall is heavily concentrated between May and October. {f['wettest_month']} recorded the highest monthly rainfall (`{f['wettest_month_rain']:.1f} mm`), {f['driest_month']} recorded `{f['driest_month_rain']:.1f} mm`, and a few intense bursts (led by `{f['max_rain']:.1f} mm` on `{f['max_rain_date']}`) drive a large portion of the `{f['total_rain']:.1f} mm` annual total.
- **Why it matters:** Demonstrates why daily average rainfall (`{f['avg_daily_rain']:.2f} mm`) hides the real flood/runoff risk from episodic heavy monsoon and post-monsoon rain days.

#### Chart 4: Wind Speed Analysis — Trends, Distribution, and Temperature Relationship
![Wind Speed Analysis](../graphs/wind_speed_analysis.png)

- **What it shows:** Daily wind speed trend, wind speed distribution, and wind speed plotted against daily average temperature colored by humidity.
- **Main observation:** Winds strengthen markedly during the Southwest monsoon, peaking in {f['windiest_month']} (`{f['windiest_month_val']:.2f} km/h` monthly average) compared with calm winter conditions in {f['calmest_month']} (`{f['calmest_month_val']:.2f} km/h`), while a sharp post-monsoon spike reached `{f['max_wind']:.2f} km/h` on `{f['max_wind_date']}`.
- **Why it matters:** Highlights seasonal monsoon circulation and short-lived post-monsoon storm gusts even when annual linear correlation with temperature (`r = {f['r_temp_wind']:+.4f}`) is weak.

---

## 5. Statistical Analysis

### Descriptive Statistics (All 7 Daily Variables)
{_df_to_markdown_table(desc_display)}

*Circular Note:* `wind_direction` wraps around `0° = 360°`, so ordinary linear mean/median/skewness are not physically meaningful; its circular mean is `{f['circ_mean_wind']:.2f}°` (`R_bar = 0.1954`).

### Pearson Correlation Matrix (Linear Relationships)
{_df_to_markdown_table(art.pearson_df.reset_index().rename(columns={'index': 'variable'}))}

### Spearman Correlation Matrix (Monotonic Rank Relationships)
{_df_to_markdown_table(art.spearman_df.reset_index().rename(columns={'index': 'variable'}))}

### Key Statistical Takeaways
- **Humidity vs. Daily Rainfall (`Pearson r = {f['r_hum_rain']:+.4f}`, `Spearman rho = {f['rho_hum_rain']:+.4f}`):** Moderate positive link—rainy days are consistently accompanied by higher atmospheric humidity.
- **Temperature vs. Humidity (`Pearson r = {f['r_temp_hum']:+.4f}`; `max_temperature` vs. `humidity r = {f['r_max_temp_hum']:+.4f}`):** Moderate negative link—peak daytime heat occurs under drier skies, whereas cloudy/humid days curb daytime warming.
- **Min Temperature vs. Wind Speed (`Pearson r = {f['r_min_temp_wind']:+.4f}`):** Moderate positive link driven by warm, breezy Southwest monsoon nights versus calm, cool winter nights.
- **Important Caution:** **Correlation does not establish causation.** Shared seasonal cycles (monsoon cloud cover, rain, and wind patterns) drive several of these co-movements simultaneously.

---

## 6. Machine Learning Evaluation

### Objective, Features, and Leakage Prevention
- **Target Variable:** `temperature` (daily average temperature in °C).
- **Target Leakage Prevention:** Same-day `max_temperature` and `min_temperature` were **excluded** because they are derived from the same 24 hourly temperature measurements as the target.
- **Selected Features (`7`):** `humidity`, `daily_rainfall`, `wind_speed`, circular wind components (`wind_dir_sin`, `wind_dir_cos`), and cyclical calendar month (`month_sin`, `month_cos`).
- **Chronological Split (`shuffle=False`):**
  - **Training set (`80%`):** `{f['train_days']}` days (`2025-01-01` to `2025-10-19`)
  - **Testing set (`20%`):** `{f['test_days']}` days (`2025-10-20` to `2025-12-31`)
  - `StandardScaler` inside the Linear Regression pipeline was fit strictly on `X_train`.

*Important clarification:* Because these models use same-day non-temperature atmospheric variables rather than lagged prior-day forecasts, they evaluate cross-variable temperature estimation on held-out dates—they are **not** advance multi-day weather forecasts.

### Model Comparison Table
{_df_to_markdown_table(art.model_comp_df)}

### Model Results & Visual Diagnostics

#### ML Chart 1: Actual vs. Predicted Daily Temperature (Test Holdout)
![Actual vs Predicted Temperature](../model_results/actual_vs_predicted_temperature.png)

- **What it shows:** Daily temperature predictions from all three models against actual values across `{f['test_days']}` held-out days (`2025-10-20` to `2025-12-31`).
- **Main observation:** Decision Tree and Random Forest track the general cooling level closer (`MAE ~1.17–1.22 °C`) than Linear Regression (`MAE {art.model_comp_df.loc[art.model_comp_df['model']=='Linear Regression', 'test_mae'].iloc[0]:.2f} °C`), though all models miss sharp November/December cooling dips.
- **Why it matters:** Shows visually how unseen late-year seasonal transitions challenge models trained only on Jan–Oct.

#### ML Chart 2: Model Performance Comparison (MAE, RMSE, R²)
![Model Performance Comparison](../model_results/model_performance_comparison.png)

- **What it shows:** Side-by-side comparison of Test MAE, Test RMSE, and Test R² Score across the three algorithms.
- **Main observation:** **{f['best_rmse_model']}** achieved the best Test RMSE (`{f['best_rmse']:.4f} °C`) and highest Test R² (`{f['best_r2']:.4f}`), **{f['best_mae_model']}** achieved the lowest Test MAE (`{f['best_mae']:.4f} °C`), and **{f['worst_model']}** performed worst (`Test RMSE = {f['worst_rmse']:.4f} °C`, `Test R² = {f['worst_r2']:.4f}`).
- **Why it matters:** Demonstrates why evaluating multiple metrics (MAE, RMSE, and R²) together prevents cherry-picking a single flattering score.

#### ML Chart 3: Prediction Residual Diagnostics
![Prediction Residuals](../model_results/prediction_residuals.png)

- **What it shows:** Daily prediction errors (`Actual - Predicted`) across the test window and the error distribution for the selected best-RMSE model.
- **Main observation:** Residuals swing between roughly `-2.6 °C` and `+3.0 °C` around a near-zero mean (`+0.10 °C` for Decision Tree), revealing systematic seasonal structure during November–December cooling.
- **Why it matters:** Confirms that remaining errors are not pure white noise—they stem from missing November–December training examples in a 1-year split.

### Honest Assessment & Forecasting Warning
- **Why Test R² is near or below zero despite ~1.2 °C MAE:** The training period (`2025-01-01` to `2025-10-19`) contains **zero November or December observations**, and the late-year test window has a relatively narrow temperature spread.
- **Mandatory Limitation Warning:** **Historical data from a single year (2025) does not establish reliable long-term or operational weather forecasting ability.**

---

## 7. Important Findings

### Measured Results (Directly Observed in 2025 Data)
1. Vijayawada recorded an annual mean temperature of `{f['avg_temp']:.2f} °C`, spanning `{f['min_temp']:.1f} °C` (`{f['min_temp_date']}`) to `{f['max_temp']:.1f} °C` (`{f['max_temp_date']}`).
2. Total 2025 rainfall reached `{f['total_rain']:.1f} mm` across `{f['rainy_days']}` rainy days, with `{f['wettest_month']}` (`{f['wettest_month_rain']:.1f} mm`) as the wettest month and `{f['driest_month']}` (`{f['driest_month_rain']:.1f} mm`) as the driest.
3. Southwest monsoon (`Jun–Sep`) delivered `690.9 mm` across `98` rainy days and the highest seasonal winds (`10.78 km/h`), while Post-monsoon (`Oct–Dec`) added `330.3 mm` led by {f['wettest_month']}'s heavy rain and the year's peak wind (`{f['max_wind']:.2f} km/h` on `{f['max_wind_date']}`).
4. Humidity correlated positively with rainfall (`r = {f['r_hum_rain']:+.4f}`) and negatively with temperature (`r = {f['r_temp_hum']:+.4f}`).
5. Under a strict chronological 80/20 split without leakage, `{f['best_rmse_model']}` (`Test RMSE = {f['best_rmse']:.4f} °C`, `Test R² = {f['best_r2']:.4f}`) outperformed `{f['worst_model']}` (`Test RMSE = {f['worst_rmse']:.4f} °C`, `Test R² = {f['worst_r2']:.4f}`).

### Interpretations (Plain-Language Meaning)
- Vijayawada experiences two distinct rain regimes: sustained Southwest monsoon rains (`Jun–Sep`) and intense Post-monsoon rainfall peaks in `October` before dry, cool winter weather arrives in `December–January`.
- Preserving statistical rainfall and wind outliers was essential—removing them would erase the exact storm and heavy-rain events that define monsoon risk.
- Machine learning performance must always be judged on chronological out-of-sample tests without target leakage; high training R² (`0.78–0.96`) does not guarantee generalization to unseen calendar months.

---

## 8. Conclusion

This project successfully delivered an end-to-end, reproducible weather analysis pipeline for Vijayawada (2025): collecting 8,760 verified hourly records, producing a validated 365-day dataset, generating descriptive and correlation analyses, building a single-graph-at-a-time interactive Tkinter dashboard, training three leakage-free regression models, and documenting every outcome transparently. Key takeaways include the strong seasonal rhythm across heat, humidity, monsoon rain, and wind, as well as the critical methodological lesson that **1-year datasets cannot support reliable long-term forecasting claims**.

---

## 9. Future Scope

1. **Multi-year historical data:** Expand collection to 5–10+ years from Open-Meteo so every month and season appears repeatedly across training and validation years.
2. **True future-day forecasting with lagged features:** Evaluate `t-1`, `t-3`, and `t-7` lagged temperature, humidity, and rainfall features to forecast next-day (`t+1`) or multi-day weather genuinely in advance.
3. **Additional models only when justified:** Test regularized linear models or gradient boosting only on multi-year rolling time-series cross-validation where benchmark baselines confirm real predictive skill.
4. **Additional atmospheric variables:** Incorporate surface pressure, solar radiation, cloud cover, and dew point temperature if available to better capture radiative cooling and storm transitions.
"""


def build_html_report(art: ProjectArtifacts, f: dict[str, Any]) -> str:
    """Build a clean, self-contained HTML version reusing existing PNG chart paths."""
    meta = art.source_meta
    desc_display = art.descriptive_df[
        ["variable", "mean", "median", "mode", "min", "max", "std_dev", "iqr", "skewness"]
    ].copy()
    pearson_tbl = art.pearson_df.reset_index().rename(columns={"index": "variable"})
    spearman_tbl = art.spearman_df.reset_index().rename(columns={"index": "variable"})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vijayawada Weather Data Analysis and Prediction (2025)</title>
  <style>
    body {{
      font-family: "Segoe UI", Arial, sans-serif;
      line-height: 1.6;
      color: #1f2937;
      max-width: 1080px;
      margin: 0 auto;
      padding: 32px 24px 60px;
      background: #f8fafc;
    }}
    .cover {{
      background: linear-gradient(135deg, #16324f, #1f4e78);
      color: #ffffff;
      padding: 36px 32px;
      border-radius: 10px;
      margin-bottom: 28px;
    }}
    .cover h1 {{ margin: 0 0 10px; font-size: 2rem; }}
    .cover p {{ margin: 4px 0; color: #dbeafe; }}
    section {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 24px 28px;
      margin-bottom: 22px;
    }}
    h2 {{
      color: #16324f;
      border-bottom: 2px solid #cbd5e1;
      padding-bottom: 6px;
      margin-top: 0;
    }}
    h3, h4 {{ color: #1e3a5f; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin: 16px 0;
    }}
    .kpi {{
      background: #f1f5f9;
      border-left: 4px solid #1f4e78;
      padding: 12px 14px;
      border-radius: 6px;
    }}
    .kpi strong {{ display: block; font-size: 1.25rem; color: #0f172a; }}
    .table-wrap {{ overflow-x: auto; margin: 14px 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 7px 10px; text-align: left; }}
    th {{ background: #e2e8f0; color: #0f172a; }}
    tr:nth-child(even) {{ background: #f8fafc; }}
    figure {{
      margin: 20px 0;
      padding: 14px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #fcfcfd;
    }}
    figure img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
    figcaption {{ margin-top: 10px; font-size: 0.94rem; color: #334155; }}
    .warning {{
      background: #fff7ed;
      border-left: 4px solid #ea580c;
      padding: 12px 16px;
      border-radius: 6px;
      margin: 14px 0;
    }}
  </style>
</head>
<body>
  <header class="cover">
    <h1>1. Vijayawada Weather Data Analysis and Prediction</h1>
    <p><strong>Study Period:</strong> 1 January 2025 – 31 December 2025 ({f['row_count']} daily records)</p>
    <p><strong>Location:</strong> {html.escape(str(meta.get('location', 'Vijayawada, Andhra Pradesh, India')))} (Lat {meta.get('requested_latitude')}, Lon {meta.get('requested_longitude')}, Elevation {meta.get('elevation_m')} m)</p>
    <p><strong>Project Overview:</strong> End-to-end weather data collection, cleaning, exploratory &amp; statistical analysis, interactive graph navigation, and leakage-free machine learning evaluation.</p>
  </header>

  <section>
    <h2>2. Introduction</h2>
    <p>Weather patterns govern agriculture, water supply planning, thermal comfort, and extreme-weather preparedness. This project transforms verified 2025 hourly weather observations for Vijayawada into cleaned daily records, visual storytelling, statistical insights, and honest machine learning diagnostics suitable for academic review.</p>
    <ul>
      <li>Collect and preserve real historical weather data from the Open-Meteo Archive API.</li>
      <li>Clean and validate daily observations without inventing values or discarding genuine weather extremes.</li>
      <li>Explore monthly and seasonal behavior across temperature, humidity, rainfall, and wind speed.</li>
      <li>Evaluate leakage-free regression models chronologically and communicate limitations transparently.</li>
    </ul>
  </section>

  <section>
    <h2>3. Dataset Description &amp; Data Preparation</h2>
    <p><strong>Source:</strong> {html.escape(str(meta.get('source')))} (<code>timezone={html.escape(str(meta.get('timezone')))}</code>), aggregated from 8,760 hourly records into {f['row_count']} daily records across {f['col_count']} columns.</p>
    <p><strong>Cleaning Summary:</strong> 0 missing values, 0 duplicate rows or dates, 0 type conversion errors, and 0 physical domain violations. IQR-flagged extremes (2 low-humidity days, 45 heavy-rainfall days up to {f['max_rain']:.1f} mm, and 2 windy days up to {f['max_wind']:.2f} km/h) were preserved.</p>
    <div class="kpi-grid">
      <div class="kpi"><span>Annual Avg Temperature</span><strong>{f['avg_temp']:.2f} °C</strong><span>Range: {f['min_temp']:.1f} to {f['max_temp']:.1f} °C</span></div>
      <div class="kpi"><span>Annual Avg Humidity</span><strong>{f['avg_hum']:.2f}%</strong><span>Range: {f['min_hum']:.1f}% to {f['max_hum']:.1f}%</span></div>
      <div class="kpi"><span>Total 2025 Rainfall</span><strong>{f['total_rain']:.1f} mm</strong><span>{f['rainy_days']} rainy / {f['dry_days']} dry days</span></div>
      <div class="kpi"><span>Annual Avg Wind Speed</span><strong>{f['avg_wind']:.2f} km/h</strong><span>Peak: {f['max_wind']:.2f} km/h ({f['max_wind_date']})</span></div>
    </div>
  </section>

  <section>
    <h2>4. Exploratory Data Analysis &amp; Storytelling</h2>
    <h3>Monthly Weather Summary (2025)</h3>
    {_df_to_html_table(art.monthly_df)}
    <h3>Seasonal Weather Summary (Broad 2025 Indian Groupings — Single-Year Snapshot)</h3>
    {_df_to_html_table(art.seasonal_df)}

    <figure>
      <img src="../graphs/temperature_analysis.png" alt="Temperature Analysis" />
      <figcaption><strong>Chart 1 — Temperature Analysis:</strong> Displays daily average, max, and min temperatures with the {f['avg_temp']:.2f} °C annual mean line. Heat peaks in May ({f['max_temp']:.1f} °C max) and {f['hottest_month']} ({f['hottest_month_temp']:.2f} °C avg) before cooling to {f['coolest_month']} ({f['coolest_month_temp']:.2f} °C avg; {f['min_temp']:.1f} °C min on {f['min_temp_date']}), illustrating how monsoon clouds narrow daily swings.</figcaption>
    </figure>

    <figure>
      <img src="../graphs/humidity_analysis.png" alt="Humidity Analysis" />
      <figcaption><strong>Chart 2 — Humidity Analysis:</strong> Shows daily relative humidity, its distribution, and its negative linear relationship with temperature (Pearson r = {f['r_temp_hum']:+.4f}). Humidity dips lowest in {f['least_hum_month']} ({f['least_hum_month_val']:.2f}%) and peaks in {f['most_hum_month']} ({f['most_hum_month_val']:.2f}%), explaining dry pre-monsoon heat versus muggy monsoon/post-monsoon conditions.</figcaption>
    </figure>

    <figure>
      <img src="../graphs/rainfall_analysis.png" alt="Rainfall Analysis" />
      <figcaption><strong>Chart 3 — Rainfall Analysis:</strong> Highlights daily rainfall bars (heavy days &gt; 8.25 mm in red), monthly totals, and the right-skewed distribution. {f['wettest_month']} led with {f['wettest_month_rain']:.1f} mm while {f['driest_month']} recorded {f['driest_month_rain']:.1f} mm, showing why episodic heavy rain events (up to {f['max_rain']:.1f} mm on {f['max_rain_date']}) dominate annual totals.</figcaption>
    </figure>

    <figure>
      <img src="../graphs/wind_speed_analysis.png" alt="Wind Speed Analysis" />
      <figcaption><strong>Chart 4 — Wind Speed Analysis:</strong> Tracks daily wind speed, distribution, and relationship with temperature/humidity. Winds peak in {f['windiest_month']} ({f['windiest_month_val']:.2f} km/h avg) and calm in {f['calmest_month']} ({f['calmest_month_val']:.2f} km/h avg), with a single-day peak of {f['max_wind']:.2f} km/h on {f['max_wind_date']}.</figcaption>
    </figure>
  </section>

  <section>
    <h2>5. Statistical Analysis</h2>
    <h3>Descriptive Statistics</h3>
    {_df_to_html_table(desc_display)}
    <p><em>Circular note:</em> <code>wind_direction</code> has a circular mean of {f['circ_mean_wind']:.2f}° (<code>R_bar = 0.1954</code>) and is excluded from ordinary linear correlation matrices.</p>
    <h3>Pearson Correlation Matrix</h3>
    {_df_to_html_table(pearson_tbl)}
    <h3>Spearman Rank Correlation Matrix</h3>
    {_df_to_html_table(spearman_tbl)}
    <p><strong>Key Caution:</strong> Correlation does not establish causation. Shared monsoon/seasonal cycles drive co-movement between humidity and rainfall (r = {f['r_hum_rain']:+.4f}) and inverse co-movement between temperature and humidity (r = {f['r_temp_hum']:+.4f}).</p>
  </section>

  <section>
    <h2>6. Machine Learning Evaluation</h2>
    <p>Models predicted daily average <code>temperature</code> using 7 leakage-free features (<code>humidity</code>, <code>daily_rainfall</code>, <code>wind_speed</code>, <code>wind_dir_sin</code>, <code>wind_dir_cos</code>, <code>month_sin</code>, <code>month_cos</code>), excluding same-day <code>max_temperature</code> and <code>min_temperature</code>. Chronological split: {f['train_days']} training days (2025-01-01 to 2025-10-19) and {f['test_days']} testing days (2025-10-20 to 2025-12-31). These same-day atmospheric models are diagnostic cross-variable estimators, not advance forecasts.</p>
    {_df_to_html_table(art.model_comp_df)}
    <div class="warning">
      <strong>Forecasting Limitation Warning:</strong> {html.escape(f['best_rmse_model'])} achieved the lowest Test RMSE ({f['best_rmse']:.4f} °C, Test R² = {f['best_r2']:.4f}), while {html.escape(f['best_mae_model'])} had the lowest Test MAE ({f['best_mae']:.4f} °C). Because a 1-year split contains zero November/December training examples, Test R² stays near/below zero. One year of daily data does not establish reliable long-term forecasting ability.
    </div>
    <figure>
      <img src="../model_results/actual_vs_predicted_temperature.png" alt="Actual vs Predicted Temperature" />
      <figcaption><strong>ML Chart 1 — Actual vs. Predicted Temperature:</strong> Compares model estimates against actual test temperatures from Oct 20 to Dec 31, 2025.</figcaption>
    </figure>
    <figure>
      <img src="../model_results/model_performance_comparison.png" alt="Model Performance Comparison" />
      <figcaption><strong>ML Chart 2 — Model Performance Comparison:</strong> Compares Test MAE, RMSE, and R² across Decision Tree, Random Forest, and Linear Regression.</figcaption>
    </figure>
    <figure>
      <img src="../model_results/prediction_residuals.png" alt="Prediction Residuals" />
      <figcaption><strong>ML Chart 3 — Prediction Residuals:</strong> Shows error trends over late 2025 and the Decision Tree residual distribution.</figcaption>
    </figure>
  </section>

  <section>
    <h2>7. Important Findings</h2>
    <ul>
      <li><strong>Measured Result — Seasonal Heat Peak &amp; Cooling:</strong> Mean temperature was {f['avg_temp']:.2f} °C; May reached {f['max_temp']:.1f} °C max, {f['hottest_month']} averaged {f['hottest_month_temp']:.2f} °C, and {f['coolest_month']} cooled to {f['coolest_month_temp']:.2f} °C avg ({f['min_temp']:.1f} °C min).</li>
      <li><strong>Measured Result — Bimodal Monsoon &amp; October Rainfall Peak:</strong> Total rainfall was {f['total_rain']:.1f} mm across {f['rainy_days']} rainy days, peaking in {f['wettest_month']} ({f['wettest_month_rain']:.1f} mm) and reaching {f['max_rain']:.1f} mm on {f['max_rain_date']}.</li>
      <li><strong>Interpretation:</strong> Preserving statistical outliers retained critical storm days, while chronological ML evaluation confirmed that multi-year records are essential before attempting future forecasting.</li>
    </ul>
  </section>

  <section>
    <h2>8. Conclusion &amp; 9. Future Scope</h2>
    <p><strong>Conclusion:</strong> The project successfully built a clean, reproducible weather analytics and reporting workflow for Vijayawada (2025), uniting EDA, circular wind statistics, interactive single-graph visualization, and honest ML diagnostics.</p>
    <p><strong>Future Scope:</strong> Collect multi-year historical data (5–10+ years), engineer lagged prior-day features for genuine advance forecasting, evaluate additional models only on rolling multi-year cross-validation, and incorporate atmospheric pressure, solar radiation, and cloud cover.</p>
  </section>
</body>
</html>
"""


def build_executive_summary(f: dict[str, Any]) -> str:
    """Build concise plain-text executive summary grounded in verified results."""
    lines = [
        "=" * 78,
        "EXECUTIVE SUMMARY: VIJAYAWADA WEATHER ANALYSIS & PREDICTION (2025)",
        "=" * 78,
        "Location : Vijayawada, Andhra Pradesh, India (16.5062 N, 80.6480 E)",
        f"Period   : {f['start_date']} to {f['end_date']} ({f['row_count']} verified daily records)",
        "Source   : Open-Meteo Historical Weather Archive API (8,760 hourly records)",
        "",
        "KEY MEASURED WEATHER RESULTS",
        f"- Temperature : Mean {f['avg_temp']:.2f} °C | Peak max {f['max_temp']:.1f} °C ({f['max_temp_date']}) | Lowest min {f['min_temp']:.1f} °C ({f['min_temp_date']})",
        f"- Monthly Temp: Hottest avg {f['hottest_month']} ({f['hottest_month_temp']:.2f} °C) | Coolest avg {f['coolest_month']} ({f['coolest_month_temp']:.2f} °C)",
        f"- Humidity    : Mean {f['avg_hum']:.2f}% | Most humid {f['most_hum_month']} ({f['most_hum_month_val']:.2f}%) | Least humid {f['least_hum_month']} ({f['least_hum_month_val']:.2f}%)",
        f"- Rainfall    : Annual total {f['total_rain']:.1f} mm across {f['rainy_days']} rainy days (>0 mm) and {f['dry_days']} dry days",
        f"- Rain Extremes: Wettest month {f['wettest_month']} ({f['wettest_month_rain']:.1f} mm) | Wettest day {f['max_rain']:.1f} mm ({f['max_rain_date']}) | Driest {f['driest_month']} ({f['driest_month_rain']:.1f} mm)",
        f"- Wind        : Mean {f['avg_wind']:.2f} km/h | Windiest month {f['windiest_month']} ({f['windiest_month_val']:.2f} km/h) | Peak day {f['max_wind']:.2f} km/h ({f['max_wind_date']}) | Circular mean dir {f['circ_mean_wind']:.2f}°",
        "",
        "STATISTICAL & CORRELATION HIGHLIGHTS (CORRELATION != CAUSATION)",
        f"- Humidity vs Daily Rainfall : Pearson r = {f['r_hum_rain']:+.4f} | Spearman rho = {f['rho_hum_rain']:+.4f}",
        f"- Temperature vs Humidity    : Pearson r = {f['r_temp_hum']:+.4f} (Max Temp vs Humidity r = {f['r_max_temp_hum']:+.4f})",
        f"- Min Temp vs Wind Speed     : Pearson r = {f['r_min_temp_wind']:+.4f}",
        "",
        "MACHINE LEARNING SUMMARY (LEAKAGE-FREE CHRONOLOGICAL 80/20 SPLIT)",
        f"- Split       : {f['train_days']} train days (Jan 1-Oct 19) | {f['test_days']} test days (Oct 20-Dec 31)",
        f"- Best RMSE   : {f['best_rmse_model']} (Test RMSE = {f['best_rmse']:.4f} °C, Test MAE = {f['best_rmse_mae']:.4f} °C, Test R² = {f['best_r2']:.4f})",
        f"- Best MAE    : {f['best_mae_model']} (Test MAE = {f['best_mae']:.4f} °C)",
        f"- Worst Model : {f['worst_model']} (Test RMSE = {f['worst_rmse']:.4f} °C, Test R² = {f['worst_r2']:.4f})",
        "- Warning     : Single-year data lacks prior Nov-Dec training examples and does NOT",
        "                establish reliable long-term or operational weather forecasting ability.",
        "=" * 78,
    ]
    return "\n".join(lines) + "\n"


def _add_pdf_text_page(pdf: PdfPages, heading: str, body_lines: list[str]) -> None:
    """Render a clean text summary page into a PdfPages document."""
    fig = Figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    ax = fig.add_axes([0.07, 0.06, 0.86, 0.88])
    ax.axis("off")
    ax.text(0.0, 0.98, heading, fontsize=15, fontweight="bold", color="#16324f", va="top")
    ax.plot([0.0, 1.0], [0.945, 0.945], color="#cbd5e1", linewidth=1.2, transform=ax.transAxes)
    ax.text(0.0, 0.92, "\n".join(body_lines), fontsize=9.5, color="#1f2937", va="top", family="DejaVu Sans")
    pdf.savefig(fig)


def _add_pdf_chart_page(pdf: PdfPages, title: str, img_path: Path, caption: str) -> None:
    """Embed an existing PNG chart and its storytelling caption onto a PDF page."""
    fig = Figure(figsize=(8.27, 11.69), dpi=150)
    ax_title = fig.add_axes([0.07, 0.88, 0.86, 0.07])
    ax_title.axis("off")
    ax_title.text(0.0, 0.7, title, fontsize=13, fontweight="bold", color="#16324f", va="top")

    ax_img = fig.add_axes([0.06, 0.30, 0.88, 0.56])
    ax_img.imshow(mpimg.imread(img_path))
    ax_img.axis("off")

    ax_cap = fig.add_axes([0.07, 0.06, 0.86, 0.21])
    ax_cap.axis("off")
    ax_cap.text(0.0, 0.95, caption, fontsize=9.5, color="#1f2937", va="top", wrap=True)
    pdf.savefig(fig)


def generate_pdf_report(art: ProjectArtifacts, f: dict[str, Any], pdf_path: Path = REPORT_PDF) -> bool:
    """Optionally render a multi-page academic PDF using Matplotlib's PdfPages."""
    try:
        with PdfPages(pdf_path) as pdf:
            _add_pdf_text_page(
                pdf,
                "Vijayawada Weather Data Analysis & Prediction (2025)",
                [
                    "Location: Vijayawada, Andhra Pradesh, India (16.5062 N, 80.6480 E)",
                    f"Study Period: {f['start_date']} to {f['end_date']} ({f['row_count']} daily observations)",
                    "Source: Open-Meteo Historical Weather Archive API (8,760 hourly records)",
                    "",
                    "1. Data Quality & Cleaning Summary",
                    "   - Missing Values: 0 | Duplicates: 0 | Domain Violations: 0",
                    "   - Extreme weather outliers (45 heavy rain days, 2 low humidity, 2 high wind) preserved.",
                    "",
                    "2. Key Annual Metrics",
                    f"   - Average Temperature: {f['avg_temp']:.2f} C (Max {f['max_temp']:.1f} C on {f['max_temp_date']}, Min {f['min_temp']:.1f} C on {f['min_temp_date']})",
                    f"   - Average Humidity: {f['avg_hum']:.2f}% (Most humid: {f['most_hum_month']}, Least: {f['least_hum_month']})",
                    f"   - Total Rainfall: {f['total_rain']:.1f} mm ({f['rainy_days']} rainy days; wettest month {f['wettest_month']} = {f['wettest_month_rain']:.1f} mm)",
                    f"   - Average Wind Speed: {f['avg_wind']:.2f} km/h (Windiest: {f['windiest_month']}; Circular mean dir: {f['circ_mean_wind']:.2f} deg)",
                    "",
                    "3. Key Statistical Correlations (Correlation != Causation)",
                    f"   - Humidity vs Daily Rainfall: Pearson r = {f['r_hum_rain']:+.4f}, Spearman rho = {f['rho_hum_rain']:+.4f}",
                    f"   - Temperature vs Humidity: Pearson r = {f['r_temp_hum']:+.4f}",
                    "",
                    "4. Machine Learning Evaluation (Chronological 80/20 Split, No Target Leakage)",
                    f"   - Best RMSE Model: {f['best_rmse_model']} (Test RMSE = {f['best_rmse']:.4f} C, R2 = {f['best_r2']:.4f})",
                    f"   - Best MAE Model : {f['best_mae_model']} (Test MAE = {f['best_mae']:.4f} C)",
                    f"   - Worst Model    : {f['worst_model']} (Test RMSE = {f['worst_rmse']:.4f} C, R2 = {f['worst_r2']:.4f})",
                    "   - Warning: One year of daily data does not establish reliable long-term forecasting ability.",
                ],
            )
            chart_pages = [
                (
                    "EDA Chart 1: Temperature Analysis (2025)",
                    art.graph_paths["temperature"],
                    f"Shows daily avg, max, and min temperatures. Peak max reached {f['max_temp']:.1f} C on {f['max_temp_date']}; lowest min reached {f['min_temp']:.1f} C on {f['min_temp_date']}.",
                ),
                (
                    "EDA Chart 2: Humidity Analysis (2025)",
                    art.graph_paths["humidity"],
                    f"Shows daily humidity trend, distribution, and inverse relation with temperature (r = {f['r_temp_hum']:+.4f}).",
                ),
                (
                    "EDA Chart 3: Rainfall Analysis (2025)",
                    art.graph_paths["rainfall"],
                    f"Total 2025 rainfall was {f['total_rain']:.1f} mm across {f['rainy_days']} rainy days, peaking in {f['wettest_month']} ({f['wettest_month_rain']:.1f} mm) and {f['max_rain']:.1f} mm on {f['max_rain_date']}.",
                ),
                (
                    "EDA Chart 4: Wind Speed Analysis (2025)",
                    art.graph_paths["wind_speed"],
                    f"Wind speed averaged {f['avg_wind']:.2f} km/h, peaking in {f['windiest_month']} ({f['windiest_month_val']:.2f} km/h) and spiking to {f['max_wind']:.2f} km/h on {f['max_wind_date']}.",
                ),
                (
                    "ML Diagnostics: Actual vs Predicted Temperature",
                    art.ml_chart_paths["actual_vs_pred"],
                    f"Test-set comparison over {f['test_days']} days (2025-10-20 to 2025-12-31) without target leakage.",
                ),
                (
                    "ML Diagnostics: Model Comparison & Residuals",
                    art.ml_chart_paths["comparison"],
                    f"{f['best_rmse_model']} achieved lowest Test RMSE ({f['best_rmse']:.4f} C); single-year holdout limits R2.",
                ),
            ]
            for title, path, caption in chart_pages:
                _add_pdf_chart_page(pdf, title, path, caption)
        return True
    except Exception as exc:
        print(f"Optional PDF generation skipped due to error: {exc}")
        return False


def generate_weather_reports() -> dict[str, Any]:
    """Generate Markdown, HTML, plain-text summary, and optional PDF weather reports."""
    art = load_project_artifacts()
    facts = _compute_verified_facts(art)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    md_text = build_markdown_report(art, facts)
    html_text = build_html_report(art, facts)
    exec_text = build_executive_summary(facts)

    REPORT_MD.write_text(md_text, encoding="utf-8")
    REPORT_HTML.write_text(html_text, encoding="utf-8")
    EXECUTIVE_SUMMARY_TXT.write_text(exec_text, encoding="utf-8")
    pdf_created = generate_pdf_report(art, facts, REPORT_PDF)

    print("=== STAGE 7: WEATHER REPORT GENERATION ===")
    print(f"Saved Markdown Report  : {REPORT_MD}")
    print(f"Saved HTML Report      : {REPORT_HTML}")
    print(f"Saved Executive Summary: {EXECUTIVE_SUMMARY_TXT}")
    print(f"Saved PDF Report       : {REPORT_PDF if pdf_created else 'Skipped'}")

    return {
        "facts": facts,
        "markdown_path": REPORT_MD,
        "html_path": REPORT_HTML,
        "summary_path": EXECUTIVE_SUMMARY_TXT,
        "pdf_created": pdf_created,
        "pdf_path": REPORT_PDF if pdf_created else None,
    }


def main() -> None:
    generate_weather_reports()


if __name__ == "__main__":
    main()

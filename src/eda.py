"""Stage 4: Exploratory Data Analysis (EDA), monthly/seasonal analysis, and storytelling."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.statistical_analysis import (
    REPORTS_DIR,
    classify_correlation_strength,
    compute_circular_wind_stats,
    compute_correlation_matrices,
    load_cleaned_weather_data,
    summarize_pairwise_correlations,
)

MONTHLY_TEMP_CSV = REPORTS_DIR / "monthly_temperature_analysis.csv"
MONTHLY_HUMIDITY_CSV = REPORTS_DIR / "monthly_humidity_analysis.csv"
MONTHLY_RAIN_CSV = REPORTS_DIR / "monthly_rainfall_analysis.csv"
MONTHLY_WIND_CSV = REPORTS_DIR / "monthly_wind_analysis.csv"
MONTHLY_SUMMARY_CSV = REPORTS_DIR / "monthly_weather_summary.csv"
SEASONAL_SUMMARY_CSV = REPORTS_DIR / "seasonal_weather_summary.csv"
EDA_INSIGHTS_TXT = REPORTS_DIR / "eda_insights.txt"

SEASON_ORDER = [
    "Winter (Jan-Feb)",
    "Pre-monsoon (Mar-May)",
    "Southwest monsoon (Jun-Sep)",
    "Post-monsoon (Oct-Dec)",
]


def assign_indian_season(month: int) -> str:
    """Map calendar month (1-12) to broad Indian meteorological season."""
    if month in (1, 2):
        return "Winter (Jan-Feb)"
    if month in (3, 4, 5):
        return "Pre-monsoon (Mar-May)"
    if month in (6, 7, 8, 9):
        return "Southwest monsoon (Jun-Sep)"
    return "Post-monsoon (Oct-Dec)"


def add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add month number, month name, daily temperature range, and season columns."""
    enriched = df.copy()
    enriched["month"] = enriched["date_time"].dt.month
    enriched["month_name"] = enriched["date_time"].dt.strftime("%B")
    enriched["diurnal_temp_range"] = enriched["max_temperature"] - enriched["min_temperature"]
    enriched["season"] = enriched["month"].map(assign_indian_season)
    return enriched


def print_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Display and return complete dataset overview checks."""
    info_buf = io.StringIO()
    df.info(buf=info_buf)
    missing_counts = df.isna().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    duplicate_dates = int(df["date_time"].duplicated().sum())

    print("=== STAGE 4: EXPLORATORY DATA ANALYSIS (EDA) ===")
    print(f"Rows x Columns  : {df.shape[0]} x {df.shape[1]}")
    print(f"Column Names    : {list(df.columns)}")
    print("\n--- Data Types ---")
    print(df.dtypes)
    print("\n--- First 10 Records ---")
    print(df.head(10).to_string(index=False))
    print("\n--- Last 10 Records ---")
    print(df.tail(10).to_string(index=False))
    print("\n--- DataFrame Info ---")
    print(info_buf.getvalue())
    print(f"Missing Values    : {missing_counts}")
    print(f"Duplicate Rows    : {duplicate_rows}")
    print(f"Duplicate Dates   : {duplicate_dates}")
    print(f"365-Day Check     : {len(df) == 365} ({len(df)} records)")
    print("\n--- Descriptive Summary ---")
    print(df.drop(columns=["date_time"]).describe().round(4))

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": missing_counts,
        "duplicate_rows": duplicate_rows,
        "duplicate_dates": duplicate_dates,
        "verified_365_days": bool(len(df) == 365),
    }


def analyze_monthly_temperature(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze annual and monthly temperature behavior."""
    monthly = (
        df.groupby(["month", "month_name"], as_index=False)
        .agg(
            days=("date_time", "count"),
            avg_temperature=("temperature", "mean"),
            highest_daily_max_temp=("max_temperature", "max"),
            avg_max_temperature=("max_temperature", "mean"),
            lowest_daily_min_temp=("min_temperature", "min"),
            avg_min_temperature=("min_temperature", "mean"),
            temp_std_dev=("temperature", "std"),
            avg_diurnal_range=("diurnal_temp_range", "mean"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    num_cols = [c for c in monthly.columns if c not in ("month", "month_name", "days")]
    monthly[num_cols] = monthly[num_cols].round(4)

    hottest_day = df.loc[df["max_temperature"].idxmax()]
    coolest_day = df.loc[df["min_temperature"].idxmin()]
    summary = {
        "annual_avg_temp": round(float(df["temperature"].mean()), 4),
        "annual_temp_std": round(float(df["temperature"].std(ddof=1)), 4),
        "highest_max_temp": round(float(hottest_day["max_temperature"]), 4),
        "highest_max_temp_date": hottest_day["date_time"].strftime("%Y-%m-%d"),
        "lowest_min_temp": round(float(coolest_day["min_temperature"]), 4),
        "lowest_min_temp_date": coolest_day["date_time"].strftime("%Y-%m-%d"),
        "avg_diurnal_range": round(float(df["diurnal_temp_range"].mean()), 4),
    }
    return monthly, summary


def analyze_monthly_humidity(df: pd.DataFrame, pearson_temp_hum: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze annual and monthly relative humidity behavior."""
    monthly = (
        df.groupby(["month", "month_name"], as_index=False)
        .agg(
            days=("date_time", "count"),
            avg_humidity=("humidity", "mean"),
            max_humidity=("humidity", "max"),
            min_humidity=("humidity", "min"),
            humidity_std_dev=("humidity", "std"),
            humidity_iqr=("humidity", lambda s: float(s.quantile(0.75) - s.quantile(0.25))),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    num_cols = [c for c in monthly.columns if c not in ("month", "month_name", "days")]
    monthly[num_cols] = monthly[num_cols].round(4)

    max_hum_row = df.loc[df["humidity"].idxmax()]
    min_hum_row = df.loc[df["humidity"].idxmin()]
    summary = {
        "annual_avg_humidity": round(float(df["humidity"].mean()), 4),
        "annual_humidity_std": round(float(df["humidity"].std(ddof=1)), 4),
        "max_humidity": round(float(max_hum_row["humidity"]), 4),
        "max_humidity_date": max_hum_row["date_time"].strftime("%Y-%m-%d"),
        "min_humidity": round(float(min_hum_row["humidity"]), 4),
        "min_humidity_date": min_hum_row["date_time"].strftime("%Y-%m-%d"),
        "pearson_temp_humidity": round(pearson_temp_hum, 4),
    }
    return monthly, summary


def analyze_monthly_rainfall(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze 2025 rainfall totals, rainy vs dry days (rain > 0 mm), and monthly distribution."""
    monthly = (
        df.groupby(["month", "month_name"], as_index=False)
        .agg(
            days=("date_time", "count"),
            total_rainfall_mm=("daily_rainfall", "sum"),
            avg_daily_rainfall_mm=("daily_rainfall", "mean"),
            max_daily_rainfall_mm=("daily_rainfall", "max"),
            median_rainfall_mm=("daily_rainfall", "median"),
            rainfall_std_dev=("daily_rainfall", "std"),
            rainy_days=("daily_rainfall", lambda s: int((s > 0).sum())),
            dry_days=("daily_rainfall", lambda s: int((s == 0).sum())),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    num_cols = [
        "total_rainfall_mm",
        "avg_daily_rainfall_mm",
        "max_daily_rainfall_mm",
        "median_rainfall_mm",
        "rainfall_std_dev",
    ]
    monthly[num_cols] = monthly[num_cols].round(4)

    wettest_day = df.loc[df["daily_rainfall"].idxmax()]
    wettest_month_row = monthly.loc[monthly["total_rainfall_mm"].idxmax()]
    rainy_days_total = int((df["daily_rainfall"] > 0).sum())
    dry_days_total = int((df["daily_rainfall"] == 0).sum())
    rainy_only = df.loc[df["daily_rainfall"] > 0, "daily_rainfall"]

    summary = {
        "total_2025_rainfall_mm": round(float(df["daily_rainfall"].sum()), 4),
        "avg_daily_rainfall_mm": round(float(df["daily_rainfall"].mean()), 4),
        "avg_rainy_day_rainfall_mm": round(float(rainy_only.mean()), 4) if len(rainy_only) > 0 else 0.0,
        "max_daily_rainfall_mm": round(float(wettest_day["daily_rainfall"]), 4),
        "max_daily_rainfall_date": wettest_day["date_time"].strftime("%Y-%m-%d"),
        "rainy_days_count": rainy_days_total,
        "dry_days_count": dry_days_total,
        "rainy_day_definition": "daily_rainfall > 0.0 mm",
        "highest_rainfall_month": str(wettest_month_row["month_name"]),
        "highest_rainfall_month_total_mm": float(wettest_month_row["total_rainfall_mm"]),
    }
    return monthly, summary


def analyze_monthly_wind(df: pd.DataFrame, pearson_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze wind speed and circular wind direction patterns by month."""
    monthly = (
        df.groupby(["month", "month_name"], as_index=False)
        .agg(
            days=("date_time", "count"),
            avg_wind_speed=("wind_speed", "mean"),
            max_wind_speed=("wind_speed", "max"),
            min_wind_speed=("wind_speed", "min"),
            wind_speed_std_dev=("wind_speed", "std"),
            circular_mean_wind_dir_deg=(
                "wind_direction",
                lambda s: compute_circular_wind_stats(s)["circular_mean_deg"],
            ),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    num_cols = [c for c in monthly.columns if c not in ("month", "month_name", "days")]
    monthly[num_cols] = monthly[num_cols].round(4)

    windiest_day = df.loc[df["wind_speed"].idxmax()]
    calmest_day = df.loc[df["wind_speed"].idxmin()]
    wind_corrs = {
        var: round(float(pearson_df.loc["wind_speed", var]), 4)
        for var in ["temperature", "max_temperature", "min_temperature", "humidity", "daily_rainfall"]
    }
    summary = {
        "annual_avg_wind_speed": round(float(df["wind_speed"].mean()), 4),
        "annual_wind_speed_std": round(float(df["wind_speed"].std(ddof=1)), 4),
        "max_wind_speed": round(float(windiest_day["wind_speed"]), 4),
        "max_wind_speed_date": windiest_day["date_time"].strftime("%Y-%m-%d"),
        "min_wind_speed": round(float(calmest_day["wind_speed"]), 4),
        "min_wind_speed_date": calmest_day["date_time"].strftime("%Y-%m-%d"),
        "wind_correlations": wind_corrs,
    }
    return monthly, summary


def build_monthly_weather_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Build combined 12-month weather summary table."""
    monthly = (
        df.groupby(["month", "month_name"], as_index=False)
        .agg(
            days=("date_time", "count"),
            average_temperature=("temperature", "mean"),
            max_temperature=("max_temperature", "max"),
            min_temperature=("min_temperature", "min"),
            average_humidity=("humidity", "mean"),
            total_rainfall=("daily_rainfall", "sum"),
            rainy_days=("daily_rainfall", lambda s: int((s > 0).sum())),
            average_wind_speed=("wind_speed", "mean"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    num_cols = [
        "average_temperature",
        "max_temperature",
        "min_temperature",
        "average_humidity",
        "total_rainfall",
        "average_wind_speed",
    ]
    monthly[num_cols] = monthly[num_cols].round(4)
    return monthly


def build_seasonal_weather_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize weather by broad Indian seasonal groupings for 2025."""
    seasonal = (
        df.groupby("season", as_index=False)
        .agg(
            days=("date_time", "count"),
            average_temperature=("temperature", "mean"),
            max_temperature=("max_temperature", "max"),
            min_temperature=("min_temperature", "min"),
            average_humidity=("humidity", "mean"),
            total_rainfall=("daily_rainfall", "sum"),
            rainy_days=("daily_rainfall", lambda s: int((s > 0).sum())),
            average_wind_speed=("wind_speed", "mean"),
        )
    )
    seasonal["season"] = pd.Categorical(seasonal["season"], categories=SEASON_ORDER, ordered=True)
    seasonal = seasonal.sort_values("season").reset_index(drop=True)
    num_cols = [
        "average_temperature",
        "max_temperature",
        "min_temperature",
        "average_humidity",
        "total_rainfall",
        "average_wind_speed",
    ]
    seasonal[num_cols] = seasonal[num_cols].round(4)
    return seasonal


def extract_key_findings(monthly_summary: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Automatically identify monthly extremes using actual dataset metrics."""
    def _pick(col: str, mode: str) -> dict[str, Any]:
        idx = monthly_summary[col].idxmax() if mode == "max" else monthly_summary[col].idxmin()
        row = monthly_summary.loc[idx]
        return {"month": str(row["month_name"]), "value": float(row[col])}

    return {
        "hottest_month_avg_temp": _pick("average_temperature", "max"),
        "coolest_month_avg_temp": _pick("average_temperature", "min"),
        "most_humid_month": _pick("average_humidity", "max"),
        "least_humid_month": _pick("average_humidity", "min"),
        "highest_rainfall_month": _pick("total_rainfall", "max"),
        "lowest_rainfall_month": _pick("total_rainfall", "min"),
        "windiest_month": _pick("average_wind_speed", "max"),
        "least_windy_month": _pick("average_wind_speed", "min"),
    }


def build_eda_insights_text(
    df: pd.DataFrame,
    temp_summary: dict[str, Any],
    hum_summary: dict[str, Any],
    rain_summary: dict[str, Any],
    wind_summary: dict[str, Any],
    monthly_summary: pd.DataFrame,
    seasonal_summary: pd.DataFrame,
    findings: dict[str, dict[str, Any]],
    corr_summary: dict[str, Any],
) -> str:
    """Create beginner-friendly storytelling document grounded strictly in 2025 data."""
    circ_wind = compute_circular_wind_stats(df["wind_direction"])
    top_rain_days = df.nlargest(3, "daily_rainfall")
    top_wind_days = df.nlargest(3, "wind_speed")
    low_hum_days = df.nsmallest(3, "humidity")

    hottest = findings["hottest_month_avg_temp"]
    coolest = findings["coolest_month_avg_temp"]
    most_hum = findings["most_humid_month"]
    least_hum = findings["least_humid_month"]
    wet_m = findings["highest_rainfall_month"]
    dry_m = findings["lowest_rainfall_month"]
    windiest_m = findings["windiest_month"]
    calmest_m = findings["least_windy_month"]

    lines = [
        "=" * 78,
        "EXPLORATORY DATA ANALYSIS & STORYTELLING REPORT (2025)",
        "Location: Vijayawada, Andhra Pradesh, India | Source: Open-Meteo Archive",
        "=" * 78,
        "",
        "1. WHAT THE WEATHER DATASET TELLS US",
        (
            f"   This dataset contains all {len(df)} daily weather observations for Vijayawada in 2025 "
            "(January 1 to December 31), aggregated from 8,760 verified hourly measurements with zero "
            "missing dates or missing values. Overall, 2025 shows a warm tropical climate with an annual "
            f"mean temperature of {temp_summary['annual_avg_temp']:.2f}°C, an average relative humidity of "
            f"{hum_summary['annual_avg_humidity']:.2f}%, total annual rainfall of "
            f"{rain_summary['total_2025_rainfall_mm']:.2f} mm, and an average wind speed of "
            f"{wind_summary['annual_avg_wind_speed']:.2f} km/h."
        ),
        "",
        "2. TEMPERATURE BEHAVIOUR THROUGHOUT THE YEAR",
        (
            f"   - Annual average temperature: {temp_summary['annual_avg_temp']:.2f}°C "
            f"(std dev = {temp_summary['annual_temp_std']:.2f}°C)."
        ),
        (
            f"   - Highest recorded daily maximum temperature: {temp_summary['highest_max_temp']:.2f}°C "
            f"on {temp_summary['highest_max_temp_date']}."
        ),
        (
            f"   - Lowest recorded daily minimum temperature: {temp_summary['lowest_min_temp']:.2f}°C "
            f"on {temp_summary['lowest_min_temp_date']}."
        ),
        (
            f"   - Hottest month by average temperature: {hottest['month']} ({hottest['value']:.2f}°C); "
            f"coolest month: {coolest['month']} ({coolest['value']:.2f}°C)."
        ),
        (
            f"   - On average, daily temperatures swung by {temp_summary['avg_diurnal_range']:.2f}°C "
            "between daytime highs and nighttime lows. Temperatures rise steeply from February into the "
            "hot pre-monsoon peak around April-May, moderate once monsoon rains and cloudiness arrive, "
            "and cool gradually through November and December."
        ),
        "",
        "3. HUMIDITY BEHAVIOUR",
        (
            f"   - Annual average humidity: {hum_summary['annual_avg_humidity']:.2f}% "
            f"(std dev = {hum_summary['annual_humidity_std']:.2f}%)."
        ),
        (
            f"   - Range: from a dry low of {hum_summary['min_humidity']:.2f}% on "
            f"{hum_summary['min_humidity_date']} to a humid high of {hum_summary['max_humidity']:.2f}% on "
            f"{hum_summary['max_humidity_date']}."
        ),
        (
            f"   - Most humid month: {most_hum['month']} ({most_hum['value']:.2f}%); "
            f"least humid month: {least_hum['month']} ({least_hum['value']:.2f}%)."
        ),
        (
            f"   - Temperature and humidity show a Pearson correlation of "
            f"{hum_summary['pearson_temp_humidity']:+.4f} "
            f"({classify_correlation_strength(hum_summary['pearson_temp_humidity'])}): "
            "hot dry pre-monsoon days tend to be less humid, while rainy monsoon and post-monsoon days "
            "combine cooler air with higher moisture."
        ),
        "",
        "4. RAINFALL PATTERNS",
        (
            f"   - Using a transparent definition of rainy day = daily_rainfall > 0.0 mm, 2025 had "
            f"{rain_summary['rainy_days_count']} rainy days and {rain_summary['dry_days_count']} dry days."
        ),
        (
            f"   - Total 2025 rainfall: {rain_summary['total_2025_rainfall_mm']:.2f} mm, averaging "
            f"{rain_summary['avg_daily_rainfall_mm']:.2f} mm across all 365 days "
            f"(or {rain_summary['avg_rainy_day_rainfall_mm']:.2f} mm on rainy days only)."
        ),
        (
            f"   - Wettest month: {wet_m['month']} ({wet_m['value']:.2f} mm); "
            f"driest month: {dry_m['month']} ({dry_m['value']:.2f} mm)."
        ),
        (
            f"   - Wettest single day: {rain_summary['max_daily_rainfall_mm']:.2f} mm on "
            f"{rain_summary['max_daily_rainfall_date']}. Rainfall is strongly right-skewed: most days "
            "have little or no rain, while a smaller number of heavy monsoon/cyclone-period rain days "
            "account for a large share of the annual total."
        ),
        "",
        "5. WIND SPEED PATTERNS",
        (
            f"   - Annual average wind speed: {wind_summary['annual_avg_wind_speed']:.2f} km/h "
            f"(std dev = {wind_summary['annual_wind_speed_std']:.2f} km/h), ranging from "
            f"{wind_summary['min_wind_speed']:.2f} km/h ({wind_summary['min_wind_speed_date']}) to "
            f"{wind_summary['max_wind_speed']:.2f} km/h ({wind_summary['max_wind_speed_date']})."
        ),
        (
            f"   - Windiest month: {windiest_m['month']} ({windiest_m['value']:.2f} km/h); "
            f"least windy month: {calmest_m['month']} ({calmest_m['value']:.2f} km/h)."
        ),
        (
            f"   - Wind direction is circular (0° = 360° North). Using circular statistics, the annual "
            f"circular mean wind direction is {circ_wind['circular_mean_deg']:.2f}° with resultant vector "
            f"length R_bar = {circ_wind['resultant_length_r']:.4f} (indicating directional shifts across seasons)."
        ),
        "",
        "6. MONTHLY AND SEASONAL DIFFERENCES",
        "   Broad Indian seasonal groupings for 2025 (single-year snapshot only):",
    ]
    for _, row in seasonal_summary.iterrows():
        lines.append(
            f"   - {row['season']}: {int(row['days'])} days | Avg Temp = {row['average_temperature']:.2f}°C "
            f"(Min {row['min_temperature']:.2f}°C, Max {row['max_temperature']:.2f}°C) | "
            f"Avg Humidity = {row['average_humidity']:.2f}% | Total Rainfall = {row['total_rainfall']:.2f} mm "
            f"({int(row['rainy_days'])} rainy days) | Avg Wind = {row['average_wind_speed']:.2f} km/h"
        )

    lines.extend(["", "7. IMPORTANT CORRELATIONS (CORRELATION DOES NOT PROVE CAUSATION)"])
    for item in corr_summary["key_pairs"]:
        lines.append(
            f"   - {item['pair']}: Pearson r = {item['pearson_r']:+.4f}, "
            f"Spearman rho = {item['spearman_rho']:+.4f} ({item['strength_label']})."
        )
    lines.append(
        "   Note: wind_direction was excluded from linear Pearson/Spearman matrices because circular "
        "angles wrap around 0°/360°."
    )

    lines.extend(
        [
            "",
            "8. UNUSUAL WEATHER OBSERVATIONS (PRESERVED VALID EXTREMES)",
            "   - Top 3 wettest days: "
            + ", ".join(
                f"{r['date_time'].strftime('%Y-%m-%d')} ({r['daily_rainfall']:.2f} mm)"
                for _, r in top_rain_days.iterrows()
            ),
            "   - Top 3 windiest days: "
            + ", ".join(
                f"{r['date_time'].strftime('%Y-%m-%d')} ({r['wind_speed']:.2f} km/h)"
                for _, r in top_wind_days.iterrows()
            ),
            "   - Top 3 lowest-humidity days: "
            + ", ".join(
                f"{r['date_time'].strftime('%Y-%m-%d')} ({r['humidity']:.2f}%)"
                for _, r in low_hum_days.iterrows()
            ),
            "",
            "9. IMPORTANT FINDINGS AND LIMITATIONS",
            (
                "   - Findings: Vijayawada's 2025 weather follows a clear seasonal cycle—dry and cooler "
                "winter months (Jan-Feb), intense heat in pre-monsoon (Mar-May), sustained rain and higher "
                "winds in Southwest monsoon (Jun-Sep), and significant post-monsoon rainfall/wind events in "
                "Oct-Dec before cooling down."
            ),
            (
                "   - Limitations: (1) This analysis covers only one calendar year (2025), so multi-year "
                "climate norms or El Nino/La Nina cycles cannot be generalized from one year alone. "
                "(2) Seasonal groupings are broad meteorological buckets rather than rigid boundaries. "
                "(3) Correlations describe statistical co-movement in 2025, not direct cause-and-effect. "
                "(4) Open-Meteo Archive data comes from gridded reanalysis (~0.1°-0.25° grid cell) rather "
                "than a single physical rain gauge."
            ),
            "=" * 78,
        ]
    )
    return "\n".join(lines) + "\n"


def run_eda() -> dict[str, Any]:
    """Execute complete Stage 4 EDA and save all monthly, seasonal, and insight outputs."""
    df = load_cleaned_weather_data()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    overview = print_dataset_overview(df)
    enriched_df = add_calendar_columns(df)

    pearson_df, spearman_df = compute_correlation_matrices(df)
    corr_summary = summarize_pairwise_correlations(pearson_df, spearman_df)

    monthly_temp_df, temp_summary = analyze_monthly_temperature(enriched_df)
    monthly_hum_df, hum_summary = analyze_monthly_humidity(
        enriched_df, float(pearson_df.loc["temperature", "humidity"])
    )
    monthly_rain_df, rain_summary = analyze_monthly_rainfall(enriched_df)
    monthly_wind_df, wind_summary = analyze_monthly_wind(enriched_df, pearson_df)

    monthly_summary = build_monthly_weather_summary(enriched_df)
    seasonal_summary = build_seasonal_weather_summary(enriched_df)
    findings = extract_key_findings(monthly_summary)

    insights_text = build_eda_insights_text(
        df=enriched_df,
        temp_summary=temp_summary,
        hum_summary=hum_summary,
        rain_summary=rain_summary,
        wind_summary=wind_summary,
        monthly_summary=monthly_summary,
        seasonal_summary=seasonal_summary,
        findings=findings,
        corr_summary=corr_summary,
    )

    monthly_temp_df.to_csv(MONTHLY_TEMP_CSV, index=False)
    monthly_hum_df.to_csv(MONTHLY_HUMIDITY_CSV, index=False)
    monthly_rain_df.to_csv(MONTHLY_RAIN_CSV, index=False)
    monthly_wind_df.to_csv(MONTHLY_WIND_CSV, index=False)
    monthly_summary.to_csv(MONTHLY_SUMMARY_CSV, index=False)
    seasonal_summary.to_csv(SEASONAL_SUMMARY_CSV, index=False)
    EDA_INSIGHTS_TXT.write_text(insights_text, encoding="utf-8")

    print("\n--- Monthly Weather Summary (12 Months) ---")
    print(monthly_summary.to_string(index=False))
    print("\n--- Seasonal Weather Summary (Broad 2025 Indian Seasons) ---")
    print(seasonal_summary.to_string(index=False))
    print("\n--- Important Monthly Extremes ---")
    for label, info in findings.items():
        print(f"  {label:<26}: {info['month']} ({info['value']})")

    print(f"\nSaved: {MONTHLY_TEMP_CSV}")
    print(f"Saved: {MONTHLY_HUMIDITY_CSV}")
    print(f"Saved: {MONTHLY_RAIN_CSV}")
    print(f"Saved: {MONTHLY_WIND_CSV}")
    print(f"Saved: {MONTHLY_SUMMARY_CSV}")
    print(f"Saved: {SEASONAL_SUMMARY_CSV}")
    print(f"Saved: {EDA_INSIGHTS_TXT}")

    return {
        "overview": overview,
        "temp_summary": temp_summary,
        "hum_summary": hum_summary,
        "rain_summary": rain_summary,
        "wind_summary": wind_summary,
        "monthly_summary": monthly_summary,
        "seasonal_summary": seasonal_summary,
        "findings": findings,
    }


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()

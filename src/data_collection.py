"""Stage 2: Real historical weather data collection from Open-Meteo Archive API."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

API_URL = "https://archive-api.open-meteo.com/v1/archive"
LOCATION_NAME = "Vijayawada, Andhra Pradesh, India"
LATITUDE = 16.5062
LONGITUDE = 80.6480
START_DATE = "2025-01-01"
END_DATE = "2025-12-31"
TIMEZONE = "Asia/Kolkata"
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_HOURLY_CSV = DATA_DIR / "weather_hourly_raw.csv"
DAILY_CSV = DATA_DIR / "weather.csv"
SOURCE_METADATA_JSON = DATA_DIR / "dataset_source.json"


def fetch_open_meteo_hourly(
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    timezone_name: str = TIMEZONE,
    hourly_vars: list[str] | None = None,
    timeout: int = 60,
) -> tuple[dict[str, Any], str]:
    """Fetch real historical hourly weather observations from Open-Meteo Archive API."""
    variables = hourly_vars or HOURLY_VARIABLES
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(variables),
        "timezone": timezone_name,
    }
    response = requests.get(API_URL, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if "hourly" not in payload or "time" not in payload["hourly"]:
        raise ValueError("Unexpected Open-Meteo response format: missing 'hourly.time'.")
    return payload, response.url


def save_raw_hourly_data(
    payload: dict[str, Any],
    request_url: str,
    raw_csv_path: Path = RAW_HOURLY_CSV,
    metadata_path: Path = SOURCE_METADATA_JSON,
) -> pd.DataFrame:
    """Save raw downloaded hourly data and exact API source metadata without modification."""
    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    hourly_df = pd.DataFrame(payload["hourly"])
    hourly_df.to_csv(raw_csv_path, index=False)

    metadata = {
        "source": "Open-Meteo Historical Weather Archive API",
        "location": LOCATION_NAME,
        "requested_latitude": LATITUDE,
        "requested_longitude": LONGITUDE,
        "returned_latitude": payload.get("latitude"),
        "returned_longitude": payload.get("longitude"),
        "elevation_m": payload.get("elevation"),
        "timezone": payload.get("timezone"),
        "timezone_abbreviation": payload.get("timezone_abbreviation"),
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly_variables": HOURLY_VARIABLES,
        "hourly_units": payload.get("hourly_units", {}),
        "api_request_url": request_url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "hourly_record_count": int(len(hourly_df)),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return hourly_df


def circular_mean_degrees(values: pd.Series) -> float:
    """Compute circular mean of angles in degrees [0, 360), ignoring NaNs."""
    valid = values.dropna().to_numpy(dtype=float)
    if valid.size == 0:
        return float("nan")
    radians = np.deg2rad(valid)
    mean_sin = float(np.mean(np.sin(radians)))
    mean_cos = float(np.mean(np.cos(radians)))
    if np.isclose(mean_sin, 0.0, atol=1e-12) and np.isclose(mean_cos, 0.0, atol=1e-12):
        return float("nan")
    angle_deg = float(np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0)
    return angle_deg


def aggregate_hourly_to_daily(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly Open-Meteo records into daily records without fabricating values."""
    df = hourly_df.copy()
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["date_time"] = df["time"].dt.normalize()

    daily_df = (
        df.groupby("date_time", as_index=False)
        .agg(
            temperature=("temperature_2m", "mean"),
            max_temperature=("temperature_2m", "max"),
            min_temperature=("temperature_2m", "min"),
            humidity=("relative_humidity_2m", "mean"),
            daily_rainfall=("rain", lambda s: s.sum(min_count=1)),
            wind_speed=("wind_speed_10m", "mean"),
            wind_direction=("wind_direction_10m", circular_mean_degrees),
        )
        .sort_values("date_time")
        .reset_index(drop=True)
    )
    daily_df["date_time"] = daily_df["date_time"].dt.strftime("%Y-%m-%d")
    return daily_df


def verify_daily_dataset(
    daily_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> dict[str, Any]:
    """Inspect hourly and daily datasets for completeness, duplicates, types, and validity."""
    hourly_time = pd.to_datetime(hourly_df["time"], errors="coerce")
    hourly_dates = hourly_time.dt.normalize()
    hours_per_day = hourly_dates.value_counts().sort_index()
    incomplete_hour_days = {
        d.strftime("%Y-%m-%d"): int(cnt)
        for d, cnt in hours_per_day.items()
        if cnt != 24
    }

    precip_rain_diff_count = int(
        (hourly_df["precipitation"] != hourly_df["rain"]).fillna(False).sum()
    )

    daily_parsed = daily_df.copy()
    daily_parsed["date_time_dt"] = pd.to_datetime(daily_parsed["date_time"], errors="coerce")

    expected_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    present_dates = pd.DatetimeIndex(daily_parsed["date_time_dt"].dropna().unique())
    missing_dates = [d.strftime("%Y-%m-%d") for d in expected_dates.difference(present_dates)]

    invalid_checks = {
        "humidity_out_of_range_0_100": int(
            ((daily_parsed["humidity"] < 0) | (daily_parsed["humidity"] > 100)).sum()
        ),
        "negative_daily_rainfall": int((daily_parsed["daily_rainfall"] < 0).sum()),
        "negative_wind_speed": int((daily_parsed["wind_speed"] < 0).sum()),
        "wind_direction_out_of_range_0_360": int(
            ((daily_parsed["wind_direction"] < 0) | (daily_parsed["wind_direction"] >= 360)).sum()
        ),
        "max_temp_below_min_temp": int(
            (daily_parsed["max_temperature"] < daily_parsed["min_temperature"]).sum()
        ),
        "mean_temp_outside_min_max": int(
            (
                (daily_parsed["temperature"] < daily_parsed["min_temperature"])
                | (daily_parsed["temperature"] > daily_parsed["max_temperature"])
            ).sum()
        ),
    }

    return {
        "hourly_shape": hourly_df.shape,
        "hourly_missing_values": hourly_df.isna().sum().to_dict(),
        "hourly_duplicate_timestamps": int(hourly_df["time"].duplicated().sum()),
        "hourly_precip_vs_rain_diff_rows": precip_rain_diff_count,
        "incomplete_hour_days": incomplete_hour_days,
        "daily_shape": daily_df.shape,
        "daily_columns": list(daily_df.columns),
        "daily_dtypes": {col: str(dtype) for col, dtype in daily_df.dtypes.items()},
        "daily_missing_values": daily_df.isna().sum().to_dict(),
        "daily_duplicate_dates": int(daily_df["date_time"].duplicated().sum()),
        "expected_day_count": int(len(expected_dates)),
        "actual_day_count": int(len(daily_df)),
        "missing_dates": missing_dates,
        "invalid_value_counts": invalid_checks,
    }


def collect_and_save_weather_data() -> dict[str, Any]:
    """Run Stage 2 collection, daily aggregation, CSV export, and verification."""
    payload, request_url = fetch_open_meteo_hourly()
    hourly_df = save_raw_hourly_data(payload, request_url)
    daily_df = aggregate_hourly_to_daily(hourly_df)

    DAILY_CSV.parent.mkdir(parents=True, exist_ok=True)
    daily_df.to_csv(DAILY_CSV, index=False)

    # Re-read saved CSV to verify persisted types and values
    reloaded_daily = pd.read_csv(DAILY_CSV)
    report = verify_daily_dataset(reloaded_daily, hourly_df)
    report["api_request_url"] = request_url
    report["raw_hourly_path"] = str(RAW_HOURLY_CSV)
    report["daily_csv_path"] = str(DAILY_CSV)
    report["metadata_path"] = str(SOURCE_METADATA_JSON)
    return report


def main() -> None:
    report = collect_and_save_weather_data()
    print("=== STAGE 2: OPEN-METEO DATA COLLECTION & VERIFICATION ===")
    print(f"API Request URL : {report['api_request_url']}")
    print(f"Raw Hourly CSV  : {report['raw_hourly_path']} | shape={report['hourly_shape']}")
    print(f"Daily CSV       : {report['daily_csv_path']} | shape={report['daily_shape']}")
    print(f"Metadata JSON   : {report['metadata_path']}")
    print("\n--- Hourly Data Checks ---")
    print(f"Duplicate timestamps : {report['hourly_duplicate_timestamps']}")
    print(f"Missing values       : {report['hourly_missing_values']}")
    print(f"precip != rain rows  : {report['hourly_precip_vs_rain_diff_rows']}")
    print(f"Days with !=24 hours : {report['incomplete_hour_days'] or 'None'}")
    print("\n--- Daily Dataset Checks (data/weather.csv) ---")
    print(f"Columns & dtypes     : {report['daily_dtypes']}")
    print(f"Missing values       : {report['daily_missing_values']}")
    print(f"Duplicate dates      : {report['daily_duplicate_dates']}")
    print(
        f"2025 coverage        : {report['actual_day_count']} / "
        f"{report['expected_day_count']} days"
    )
    print(f"Missing 2025 dates   : {report['missing_dates'] or 'None'}")
    print(f"Invalid value checks : {report['invalid_value_counts']}")


if __name__ == "__main__":
    main()

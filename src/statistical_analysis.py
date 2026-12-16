"""Stage 4: Descriptive statistical analysis and correlation analysis module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_CSV = PROJECT_ROOT / "data" / "weather_cleaned.csv"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

DESCRIPTIVE_STATS_CSV = REPORTS_DIR / "descriptive_statistics.csv"
PEARSON_CORR_CSV = REPORTS_DIR / "pearson_correlation.csv"
SPEARMAN_CORR_CSV = REPORTS_DIR / "spearman_correlation.csv"

ALL_NUMERIC_VARIABLES = [
    "temperature",
    "max_temperature",
    "min_temperature",
    "humidity",
    "daily_rainfall",
    "wind_speed",
    "wind_direction",
]

LINEAR_CORR_VARIABLES = [
    "temperature",
    "max_temperature",
    "min_temperature",
    "humidity",
    "daily_rainfall",
    "wind_speed",
]


def load_cleaned_weather_data(csv_path: Path = CLEANED_CSV) -> pd.DataFrame:
    """Load the validated Stage 3 dataset with parsed datetime64 dates."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    df["date_time"] = pd.to_datetime(df["date_time"])
    return df.sort_values("date_time").reset_index(drop=True)


def compute_circular_wind_stats(angles_deg: pd.Series) -> dict[str, float]:
    """Compute circular mean, resultant length R_bar, and circular std for degrees."""
    valid = angles_deg.dropna().to_numpy(dtype=float)
    radians = np.deg2rad(valid)
    mean_sin = float(np.mean(np.sin(radians)))
    mean_cos = float(np.mean(np.cos(radians)))
    mean_angle = float(np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0)
    r_bar = float(np.hypot(mean_sin, mean_cos))
    # Circular standard deviation in radians converted to degrees
    circ_std_rad = float(np.sqrt(-2.0 * np.log(max(r_bar, 1e-12))))
    circ_std_deg = float(np.rad2deg(circ_std_rad))
    return {
        "circular_mean_deg": round(mean_angle, 4),
        "resultant_length_r": round(r_bar, 4),
        "circular_std_deg": round(circ_std_deg, 4),
    }


def _compute_mode_with_note(series: pd.Series) -> tuple[float, str]:
    """Return exact mode if repeated values exist, else modal 0.1-unit bin with note."""
    clean = series.dropna()
    counts = clean.value_counts()
    max_freq = int(counts.iloc[0])
    if max_freq > 1:
        modes = clean.mode()
        mode_val = float(modes.iloc[0])
        note = f"Exact mode (count={max_freq}, ties={len(modes)})"
        return round(mode_val, 4), note
    rounded = clean.round(1)
    r_counts = rounded.value_counts()
    r_modes = rounded.mode()
    return float(r_modes.iloc[0]), f"1-decimal modal bin (count={int(r_counts.iloc[0])}; raw values unique)"


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute full descriptive statistics for all seven weather variables."""
    rows: list[dict[str, Any]] = []
    for col in ALL_NUMERIC_VARIABLES:
        s = df[col].dropna()
        q1 = float(s.quantile(0.25))
        median = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        min_val = float(s.min())
        max_val = float(s.max())
        mode_val, mode_note = _compute_mode_with_note(s)

        note = mode_note
        if col == "wind_direction":
            circ = compute_circular_wind_stats(s)
            note = (
                f"Circular variable (0°=360°): circular_mean={circ['circular_mean_deg']}°, "
                f"R_bar={circ['resultant_length_r']}, circular_std={circ['circular_std_deg']}°. "
                f"Linear stats shown for reference only; {mode_note}."
            )

        rows.append(
            {
                "variable": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 4),
                "median": round(median, 4),
                "mode": mode_val,
                "min": round(min_val, 4),
                "max": round(max_val, 4),
                "range": round(max_val - min_val, 4),
                "variance": round(float(s.var(ddof=1)), 4),
                "std_dev": round(float(s.std(ddof=1)), 4),
                "q25": round(q1, 4),
                "q50": round(median, 4),
                "q75": round(q3, 4),
                "iqr": round(q3 - q1, 4),
                "skewness": round(float(s.skew()), 4),
                "kurtosis": round(float(s.kurt()), 4),
                "interpretation_note": note,
            }
        )
    return pd.DataFrame(rows)


def compute_correlation_matrices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson and Spearman correlation matrices excluding circular wind_direction."""
    subset = df[LINEAR_CORR_VARIABLES]
    pearson_df = subset.corr(method="pearson").round(4)
    spearman_df = subset.corr(method="spearman").round(4)
    return pearson_df, spearman_df


def summarize_pairwise_correlations(
    pearson_df: pd.DataFrame,
    spearman_df: pd.DataFrame,
) -> dict[str, Any]:
    """Extract key weather variable pairs and rank strongest/weakest linear correlations."""
    key_pairs = [
        ("temperature", "humidity"),
        ("temperature", "daily_rainfall"),
        ("temperature", "wind_speed"),
        ("humidity", "daily_rainfall"),
        ("humidity", "wind_speed"),
        ("daily_rainfall", "wind_speed"),
    ]
    key_pair_results = []
    for var1, var2 in key_pairs:
        r_p = float(pearson_df.loc[var1, var2])
        r_s = float(spearman_df.loc[var1, var2])
        key_pair_results.append(
            {
                "pair": f"{var1} vs {var2}",
                "pearson_r": r_p,
                "spearman_rho": r_s,
                "strength_label": classify_correlation_strength(r_p),
            }
        )

    all_pairs: list[dict[str, Any]] = []
    cols = list(pearson_df.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v1, v2 = cols[i], cols[j]
            r_p = float(pearson_df.loc[v1, v2])
            r_s = float(spearman_df.loc[v1, v2])
            all_pairs.append(
                {
                    "pair": f"{v1} vs {v2}",
                    "pearson_r": r_p,
                    "spearman_rho": r_s,
                    "abs_pearson": abs(r_p),
                }
            )

    positive_pairs = sorted(
        [p for p in all_pairs if p["pearson_r"] > 0],
        key=lambda x: x["pearson_r"],
        reverse=True,
    )
    negative_pairs = sorted(
        [p for p in all_pairs if p["pearson_r"] < 0],
        key=lambda x: x["pearson_r"],
    )
    weak_pairs = sorted(
        [p for p in all_pairs if abs(p["pearson_r"]) < 0.25],
        key=lambda x: x["abs_pearson"],
    )

    return {
        "key_pairs": key_pair_results,
        "strongest_positive": positive_pairs[:4],
        "strongest_negative": negative_pairs[:4],
        "weak_or_negligible": weak_pairs,
    }


def classify_correlation_strength(r: float) -> str:
    """Return a beginner-friendly correlation strength and direction label."""
    abs_r = abs(r)
    direction = "positive" if r > 0 else ("negative" if r < 0 else "none")
    if abs_r >= 0.70:
        return f"strong {direction}"
    if abs_r >= 0.40:
        return f"moderate {direction}"
    if abs_r >= 0.20:
        return f"weak {direction}"
    return "very weak / negligible"


def run_statistical_analysis() -> dict[str, Any]:
    """Execute descriptive statistics and correlation analysis and save CSV outputs."""
    df = load_cleaned_weather_data()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    desc_df = compute_descriptive_statistics(df)
    circ_wind = compute_circular_wind_stats(df["wind_direction"])
    pearson_df, spearman_df = compute_correlation_matrices(df)
    corr_summary = summarize_pairwise_correlations(pearson_df, spearman_df)

    desc_df.to_csv(DESCRIPTIVE_STATS_CSV, index=False)
    pearson_df.to_csv(PEARSON_CORR_CSV, index_label="variable")
    spearman_df.to_csv(SPEARMAN_CORR_CSV, index_label="variable")

    print("=== STAGE 4: STATISTICAL & CORRELATION ANALYSIS ===")
    print("\n--- Descriptive Statistics (Saved to descriptive_statistics.csv) ---")
    print(
        desc_df[
            ["variable", "mean", "median", "mode", "min", "max", "range", "variance", "std_dev", "iqr", "skewness", "kurtosis"]
        ].to_string(index=False)
    )
    print(f"\nCircular Wind Direction Summary: {circ_wind}")
    print("\n--- Pearson Correlation Matrix (Linear, excluding circular wind_direction) ---")
    print(pearson_df)
    print("\n--- Spearman Correlation Matrix (Monotonic, excluding circular wind_direction) ---")
    print(spearman_df)
    print("\n--- Key Weather Pairwise Correlations (Correlation != Causation) ---")
    for item in corr_summary["key_pairs"]:
        print(
            f"  {item['pair']:<32} | Pearson r = {item['pearson_r']:+.4f} "
            f"| Spearman rho = {item['spearman_rho']:+.4f} ({item['strength_label']})"
        )

    print(f"\nSaved: {DESCRIPTIVE_STATS_CSV}")
    print(f"Saved: {PEARSON_CORR_CSV}")
    print(f"Saved: {SPEARMAN_CORR_CSV}")

    return {
        "descriptive_statistics": desc_df,
        "circular_wind_stats": circ_wind,
        "pearson_correlation": pearson_df,
        "spearman_correlation": spearman_df,
        "correlation_summary": corr_summary,
    }


def main() -> None:
    run_statistical_analysis()


if __name__ == "__main__":
    main()

"""Stage 5: Weather data visualization module generating four analytical figures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from src.statistical_analysis import compute_circular_wind_stats, load_cleaned_weather_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"

REQUIRED_COLUMNS = [
    "date_time",
    "temperature",
    "max_temperature",
    "min_temperature",
    "humidity",
    "daily_rainfall",
    "wind_speed",
    "wind_direction",
]

GRAPH_FILENAMES = {
    "temperature": "temperature_analysis.png",
    "humidity": "humidity_analysis.png",
    "rainfall": "rainfall_analysis.png",
    "wind_speed": "wind_speed_analysis.png",
}

sns.set_theme(style="whitegrid", context="notebook")


@dataclass(frozen=True)
class WeatherChartBundle:
    """Container holding chart metadata, live Matplotlib figure, PNG path, and insight."""

    key: str
    title: str
    image_path: Path
    figure: Figure
    insight: str


def validate_visualization_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that required columns exist and date_time is parsed as datetime64."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for visualization: {missing_cols}")
    validated = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(validated["date_time"]):
        validated["date_time"] = pd.to_datetime(validated["date_time"])
    return validated.sort_values("date_time").reset_index(drop=True)


def _format_monthly_date_axis(ax: plt.Axes) -> None:
    """Apply clean monthly tick formatting for full-year 2025 time-series axes."""
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(axis="x", rotation=0)


def create_temperature_figure(df: pd.DataFrame) -> Figure:
    """Build Graph 1: Daily temperature, max, min, and annual mean reference."""
    fig = Figure(figsize=(11, 6.2), dpi=120, constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)

    annual_mean = float(df["temperature"].mean())
    max_row = df.loc[df["max_temperature"].idxmax()]
    min_row = df.loc[df["min_temperature"].idxmin()]
    avg_range = float((df["max_temperature"] - df["min_temperature"]).mean())

    ax.fill_between(
        df["date_time"],
        df["min_temperature"],
        df["max_temperature"],
        color="#fdae6b",
        alpha=0.20,
        label="Daily Min-Max Range",
    )
    ax.plot(
        df["date_time"],
        df["max_temperature"],
        color="#d62728",
        linewidth=1.5,
        alpha=0.85,
        label="Daily Max Temperature",
    )
    ax.plot(
        df["date_time"],
        df["temperature"],
        color="#1f77b4",
        linewidth=2.0,
        label="Daily Avg Temperature",
    )
    ax.plot(
        df["date_time"],
        df["min_temperature"],
        color="#2ca02c",
        linewidth=1.5,
        alpha=0.85,
        label="Daily Min Temperature",
    )
    ax.axhline(
        annual_mean,
        color="#333333",
        linestyle="--",
        linewidth=1.4,
        label=f"Annual Avg Reference ({annual_mean:.2f} °C)",
    )

    ax.scatter([max_row["date_time"]], [max_row["max_temperature"]], color="#99000d", zorder=5, s=45)
    ax.annotate(
        f"Peak Max: {max_row['max_temperature']:.1f} °C\n({max_row['date_time'].strftime('%d %b')})",
        xy=(max_row["date_time"], max_row["max_temperature"]),
        xytext=(12, -18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#99000d",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f0", ec="#d62728", alpha=0.9),
    )

    ax.scatter([min_row["date_time"]], [min_row["min_temperature"]], color="#005a32", zorder=5, s=45)
    ax.annotate(
        f"Lowest Min: {min_row['min_temperature']:.1f} °C\n({min_row['date_time'].strftime('%d %b')})",
        xy=(min_row["date_time"], min_row["min_temperature"]),
        xytext=(-95, 12),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#005a32",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f7fcf5", ec="#2ca02c", alpha=0.9),
    )

    stats_text = (
        f"2025 Summary | Mean: {annual_mean:.2f} °C | "
        f"Max: {max_row['max_temperature']:.1f} °C | "
        f"Min: {min_row['min_temperature']:.1f} °C | "
        f"Avg Daily Swing: {avg_range:.2f} °C"
    )
    ax.set_title(
        f"Temperature Analysis — Vijayawada (2025)\n{stats_text}",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Date (2025)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=10.5, fontweight="bold")
    _format_monthly_date_axis(ax)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    return fig


def create_humidity_figure(df: pd.DataFrame) -> Figure:
    """Build Graph 2: Daily humidity trend, distribution, and temperature vs humidity."""
    fig = Figure(figsize=(11, 6.4), dpi=120, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    ax_trend = fig.add_subplot(gs[0, :])
    ax_dist = fig.add_subplot(gs[1, 0])
    ax_rel = fig.add_subplot(gs[1, 1])

    mean_hum = float(df["humidity"].mean())
    max_row = df.loc[df["humidity"].idxmax()]
    min_row = df.loc[df["humidity"].idxmin()]
    corr_r = float(df["temperature"].corr(df["humidity"]))

    # Panel 1: Daily humidity trend
    ax_trend.plot(
        df["date_time"],
        df["humidity"],
        color="#0072b2",
        linewidth=1.6,
        label="Daily Relative Humidity",
    )
    ax_trend.axhline(
        mean_hum,
        color="#d55e00",
        linestyle="--",
        linewidth=1.4,
        label=f"Annual Avg Humidity ({mean_hum:.2f}%)",
    )
    ax_trend.scatter([max_row["date_time"]], [max_row["humidity"]], color="#08306b", s=40, zorder=5)
    ax_trend.scatter([min_row["date_time"]], [min_row["humidity"]], color="#cc79a7", s=40, zorder=5)
    ax_trend.set_title(
        f"Daily Relative Humidity Trend (Min: {min_row['humidity']:.1f}% | Max: {max_row['humidity']:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax_trend.set_xlabel("Date (2025)", fontsize=9.5, fontweight="bold")
    ax_trend.set_ylabel("Humidity (%)", fontsize=9.5, fontweight="bold")
    _format_monthly_date_axis(ax_trend)
    ax_trend.grid(True, linestyle=":", alpha=0.65)
    ax_trend.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel 2: Humidity distribution
    sns.histplot(df["humidity"], bins=20, kde=True, color="#2b8cbe", ax=ax_dist)
    ax_dist.axvline(mean_hum, color="#d55e00", linestyle="--", linewidth=1.3, label=f"Mean: {mean_hum:.1f}%")
    ax_dist.set_title("Humidity Distribution", fontsize=10.5, fontweight="bold")
    ax_dist.set_xlabel("Humidity (%)", fontsize=9.5, fontweight="bold")
    ax_dist.set_ylabel("Number of Days", fontsize=9.5, fontweight="bold")
    ax_dist.grid(True, linestyle=":", alpha=0.65)
    ax_dist.legend(frameon=True, fontsize=8.5)

    # Panel 3: Temperature vs Humidity relationship
    sns.regplot(
        x=df["temperature"],
        y=df["humidity"],
        scatter_kws={"alpha": 0.6, "s": 24, "color": "#009e73"},
        line_kws={"color": "#d55e00", "linewidth": 1.8},
        ax=ax_rel,
    )
    ax_rel.set_title(
        f"Temperature vs Humidity (Pearson r = {corr_r:+.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_rel.set_xlabel("Daily Average Temperature (°C)", fontsize=9.5, fontweight="bold")
    ax_rel.set_ylabel("Humidity (%)", fontsize=9.5, fontweight="bold")
    ax_rel.grid(True, linestyle=":", alpha=0.65)

    fig.suptitle("Humidity Analysis — Vijayawada (2025)", fontsize=13, fontweight="bold")
    return fig


def create_rainfall_figure(df: pd.DataFrame) -> Figure:
    """Build Graph 3: Daily rainfall bars, monthly comparison, and rainfall distribution."""
    fig = Figure(figsize=(11, 6.4), dpi=120, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    ax_daily = fig.add_subplot(gs[0, :])
    ax_monthly = fig.add_subplot(gs[1, 0])
    ax_dist = fig.add_subplot(gs[1, 1])

    total_rain = float(df["daily_rainfall"].sum())
    rainy_days = int((df["daily_rainfall"] > 0).sum())
    dry_days = int((df["daily_rainfall"] == 0).sum())
    wettest_day = df.loc[df["daily_rainfall"].idxmax()]

    # IQR upper bound (Q3 + 1.5*IQR = 8.25 mm) highlights heavy-rainfall days
    q1 = float(df["daily_rainfall"].quantile(0.25))
    q3 = float(df["daily_rainfall"].quantile(0.75))
    heavy_threshold = q3 + 1.5 * (q3 - q1)
    bar_colors = np.where(df["daily_rainfall"] > heavy_threshold, "#d73027", "#4575b4")

    # Panel 1: Daily rainfall bar chart
    ax_daily.bar(df["date_time"], df["daily_rainfall"], width=1.0, color=bar_colors, alpha=0.9)
    ax_daily.axhline(
        heavy_threshold,
        color="#d73027",
        linestyle="--",
        linewidth=1.1,
        label=f"Heavy Rain Threshold (> {heavy_threshold:.2f} mm IQR upper bound)",
    )
    ax_daily.annotate(
        f"Wettest Day: {wettest_day['daily_rainfall']:.1f} mm\n({wettest_day['date_time'].strftime('%d %b %Y')})",
        xy=(wettest_day["date_time"], wettest_day["daily_rainfall"]),
        xytext=(15, -22),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#a50026",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f0", ec="#d73027", alpha=0.9),
    )
    ax_daily.set_title(
        f"Daily Rainfall (2025 Total: {total_rain:.1f} mm | Rainy Days: {rainy_days} | Dry Days: {dry_days})",
        fontsize=11,
        fontweight="bold",
    )
    ax_daily.set_xlabel("Date (2025)", fontsize=9.5, fontweight="bold")
    ax_daily.set_ylabel("Rainfall (mm)", fontsize=9.5, fontweight="bold")
    _format_monthly_date_axis(ax_daily)
    ax_daily.grid(True, linestyle=":", alpha=0.65)
    ax_daily.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel 2: Monthly rainfall comparison
    monthly = (
        df.assign(month=df["date_time"].dt.month, month_abbr=df["date_time"].dt.strftime("%b"))
        .groupby(["month", "month_abbr"], as_index=False)["daily_rainfall"]
        .sum()
        .sort_values("month")
    )
    peak_month_val = float(monthly["daily_rainfall"].max())
    monthly_colors = [
        "#d73027" if val == peak_month_val else "#3182bd" for val in monthly["daily_rainfall"]
    ]
    ax_monthly.bar(monthly["month_abbr"], monthly["daily_rainfall"], color=monthly_colors)
    ax_monthly.set_title("Monthly Total Rainfall Comparison (mm)", fontsize=10.5, fontweight="bold")
    ax_monthly.set_xlabel("Month (2025)", fontsize=9.5, fontweight="bold")
    ax_monthly.set_ylabel("Rainfall (mm)", fontsize=9.5, fontweight="bold")
    ax_monthly.tick_params(axis="x", rotation=30)
    ax_monthly.grid(True, axis="y", linestyle=":", alpha=0.65)

    # Panel 3: Rainfall distribution (all days vs rainy days inset detail)
    sns.histplot(df["daily_rainfall"], bins=24, color="#2b8cbe", ax=ax_dist)
    ax_dist.set_title("Daily Rainfall Distribution (All 365 Days)", fontsize=10.5, fontweight="bold")
    ax_dist.set_xlabel("Daily Rainfall (mm)", fontsize=9.5, fontweight="bold")
    ax_dist.set_ylabel("Number of Days", fontsize=9.5, fontweight="bold")
    ax_dist.grid(True, linestyle=":", alpha=0.65)

    fig.suptitle(
        f"Rainfall Analysis — Vijayawada (2025) | Annual Total: {total_rain:.1f} mm",
        fontsize=13,
        fontweight="bold",
    )
    return fig


def create_wind_speed_figure(df: pd.DataFrame) -> Figure:
    """Build Graph 4: Daily wind speed trend, distribution, and relationship with temperature."""
    fig = Figure(figsize=(11, 6.4), dpi=120, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    ax_trend = fig.add_subplot(gs[0, :])
    ax_dist = fig.add_subplot(gs[1, 0])
    ax_rel = fig.add_subplot(gs[1, 1])

    mean_wind = float(df["wind_speed"].mean())
    max_row = df.loc[df["wind_speed"].idxmax()]
    min_row = df.loc[df["wind_speed"].idxmin()]
    corr_temp = float(df["temperature"].corr(df["wind_speed"]))

    # Panel 1: Daily wind speed trend
    ax_trend.plot(
        df["date_time"],
        df["wind_speed"],
        color="#6a51a3",
        linewidth=1.5,
        label="Daily Avg Wind Speed",
    )
    ax_trend.axhline(
        mean_wind,
        color="#238b45",
        linestyle="--",
        linewidth=1.4,
        label=f"Annual Avg Wind Speed ({mean_wind:.2f} km/h)",
    )
    ax_trend.scatter([max_row["date_time"]], [max_row["wind_speed"]], color="#99000d", s=45, zorder=5)
    ax_trend.annotate(
        f"Peak: {max_row['wind_speed']:.1f} km/h\n({max_row['date_time'].strftime('%d %b')})",
        xy=(max_row["date_time"], max_row["wind_speed"]),
        xytext=(-90, -18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#99000d",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f0", ec="#99000d", alpha=0.9),
    )
    ax_trend.set_title(
        f"Daily Wind Speed Trend (Min: {min_row['wind_speed']:.2f} km/h | Max: {max_row['wind_speed']:.2f} km/h)",
        fontsize=11,
        fontweight="bold",
    )
    ax_trend.set_xlabel("Date (2025)", fontsize=9.5, fontweight="bold")
    ax_trend.set_ylabel("Wind Speed (km/h)", fontsize=9.5, fontweight="bold")
    _format_monthly_date_axis(ax_trend)
    ax_trend.grid(True, linestyle=":", alpha=0.65)
    ax_trend.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel 2: Wind speed distribution
    sns.histplot(df["wind_speed"], bins=20, kde=True, color="#807dba", ax=ax_dist)
    ax_dist.axvline(mean_wind, color="#238b45", linestyle="--", linewidth=1.3, label=f"Mean: {mean_wind:.2f} km/h")
    ax_dist.set_title("Wind Speed Distribution", fontsize=10.5, fontweight="bold")
    ax_dist.set_xlabel("Wind Speed (km/h)", fontsize=9.5, fontweight="bold")
    ax_dist.set_ylabel("Number of Days", fontsize=9.5, fontweight="bold")
    ax_dist.grid(True, linestyle=":", alpha=0.65)
    ax_dist.legend(frameon=True, fontsize=8.5)

    # Panel 3: Wind speed vs Temperature (colored by Humidity)
    scatter = ax_rel.scatter(
        df["temperature"],
        df["wind_speed"],
        c=df["humidity"],
        cmap="YlGnBu",
        alpha=0.75,
        s=28,
        edgecolors="none",
    )
    fig.colorbar(scatter, ax=ax_rel, label="Humidity (%)")
    ax_rel.set_title(
        f"Wind Speed vs Temperature (Pearson r = {corr_temp:+.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_rel.set_xlabel("Daily Average Temperature (°C)", fontsize=9.5, fontweight="bold")
    ax_rel.set_ylabel("Wind Speed (km/h)", fontsize=9.5, fontweight="bold")
    ax_rel.grid(True, linestyle=":", alpha=0.65)

    fig.suptitle("Wind Speed Analysis — Vijayawada (2025)", fontsize=13, fontweight="bold")
    return fig


def build_graph_insights(df: pd.DataFrame) -> dict[str, str]:
    """Generate factual, beginner-friendly storytelling insights directly from df."""
    monthly = (
        df.assign(month=df["date_time"].dt.month, month_name=df["date_time"].dt.strftime("%B"))
        .groupby(["month", "month_name"], as_index=False)
        .agg(
            avg_temp=("temperature", "mean"),
            avg_hum=("humidity", "mean"),
            total_rain=("daily_rainfall", "sum"),
            avg_wind=("wind_speed", "mean"),
        )
        .sort_values("month")
    )

    hottest_m = monthly.loc[monthly["avg_temp"].idxmax()]
    coolest_m = monthly.loc[monthly["avg_temp"].idxmin()]
    max_temp_row = df.loc[df["max_temperature"].idxmax()]
    min_temp_row = df.loc[df["min_temperature"].idxmin()]
    avg_temp = float(df["temperature"].mean())
    avg_swing = float((df["max_temperature"] - df["min_temperature"]).mean())

    most_hum_m = monthly.loc[monthly["avg_hum"].idxmax()]
    least_hum_m = monthly.loc[monthly["avg_hum"].idxmin()]
    avg_hum = float(df["humidity"].mean())
    temp_hum_r = float(df["temperature"].corr(df["humidity"]))

    total_rain = float(df["daily_rainfall"].sum())
    wettest_m = monthly.loc[monthly["total_rain"].idxmax()]
    driest_m = monthly.loc[monthly["total_rain"].idxmin()]
    rainy_days = int((df["daily_rainfall"] > 0).sum())
    dry_days = int((df["daily_rainfall"] == 0).sum())
    wettest_d = df.loc[df["daily_rainfall"].idxmax()]

    avg_wind = float(df["wind_speed"].mean())
    windiest_m = monthly.loc[monthly["avg_wind"].idxmax()]
    calmest_m = monthly.loc[monthly["avg_wind"].idxmin()]
    windiest_d = df.loc[df["wind_speed"].idxmax()]
    circ_wind = compute_circular_wind_stats(df["wind_direction"])
    wind_temp_r = float(df["wind_speed"].corr(df["temperature"]))
    wind_hum_r = float(df["wind_speed"].corr(df["humidity"]))

    return {
        "temperature": (
            f"Temperature Insight: In 2025, Vijayawada averaged {avg_temp:.2f} °C with an average daily "
            f"high-low swing of {avg_swing:.2f} °C. {hottest_m['month_name']} was the hottest month by "
            f"average temperature ({hottest_m['avg_temp']:.2f} °C), while {coolest_m['month_name']} was the "
            f"coolest ({coolest_m['avg_temp']:.2f} °C). Temperatures climbed steadily from winter into "
            f"the pre-monsoon peak ({max_temp_row['max_temperature']:.1f} °C on "
            f"{max_temp_row['date_time'].strftime('%Y-%m-%d')}), cooled with monsoon clouds, and reached "
            f"a yearly low of {min_temp_row['min_temperature']:.1f} °C on "
            f"{min_temp_row['date_time'].strftime('%Y-%m-%d')}."
        ),
        "humidity": (
            f"Humidity Insight: Relative humidity averaged {avg_hum:.2f}% across 2025. "
            f"{most_hum_m['month_name']} was the most humid month ({most_hum_m['avg_hum']:.2f}%), whereas "
            f"{least_hum_m['month_name']} was the least humid ({least_hum_m['avg_hum']:.2f}%). Daily "
            f"temperature and humidity show a moderate negative correlation (Pearson r = {temp_hum_r:+.3f}): "
            "hotter pre-monsoon days tend to be drier, while rainy monsoon and post-monsoon days bring "
            "cooler air and higher atmospheric moisture."
        ),
        "rainfall": (
            f"Rainfall Insight: Vijayawada recorded {total_rain:.1f} mm of total rainfall in 2025 across "
            f"{rainy_days} rainy days (daily rainfall > 0 mm) and {dry_days} dry days. "
            f"{wettest_m['month_name']} was the wettest month ({wettest_m['total_rain']:.1f} mm), while "
            f"{driest_m['month_name']} was the driest ({driest_m['total_rain']:.1f} mm). Rainfall was "
            f"strongly right-skewed, peaking at {wettest_d['daily_rainfall']:.1f} mm on "
            f"{wettest_d['date_time'].strftime('%Y-%m-%d')}."
        ),
        "wind_speed": (
            f"Wind Speed Insight: Daily wind speed averaged {avg_wind:.2f} km/h in 2025, with a circular "
            f"mean wind direction of {circ_wind['circular_mean_deg']:.1f}°. {windiest_m['month_name']} was "
            f"the windiest month ({windiest_m['avg_wind']:.2f} km/h) during the active Southwest monsoon, "
            f"while {calmest_m['month_name']} was the calmest ({calmest_m['avg_wind']:.2f} km/h). The "
            f"windiest single day reached {windiest_d['wind_speed']:.2f} km/h on "
            f"{windiest_d['date_time'].strftime('%Y-%m-%d')}, and wind speed showed weak linear correlation "
            f"with temperature (r = {wind_temp_r:+.3f}) and humidity (r = {wind_hum_r:+.3f})."
        ),
    }


def generate_all_charts(
    df: pd.DataFrame | None = None,
    output_dir: Path = GRAPHS_DIR,
    save_png: bool = True,
) -> list[WeatherChartBundle]:
    """Build all four weather figures once, save PNGs if requested, and return ordered bundles."""
    source_df = load_cleaned_weather_data() if df is None else df
    validated_df = validate_visualization_dataset(source_df)
    insights = build_graph_insights(validated_df)

    if save_png:
        output_dir.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, str, Callable[[pd.DataFrame], Figure]]] = [
        ("temperature", "Temperature Analysis", create_temperature_figure),
        ("humidity", "Humidity Analysis", create_humidity_figure),
        ("rainfall", "Rainfall Analysis", create_rainfall_figure),
        ("wind_speed", "Wind Speed Analysis", create_wind_speed_figure),
    ]

    bundles: list[WeatherChartBundle] = []
    for key, title, builder in specs:
        fig = builder(validated_df)
        img_path = output_dir / GRAPH_FILENAMES[key]
        if save_png:
            fig.savefig(img_path, dpi=150, bbox_inches="tight")
        bundles.append(
            WeatherChartBundle(
                key=key,
                title=title,
                image_path=img_path,
                figure=fig,
                insight=insights[key],
            )
        )
    return bundles


def main() -> None:
    bundles = generate_all_charts(save_png=True)
    print("=== STAGE 5: WEATHER VISUALIZATION GENERATION ===")
    for idx, bundle in enumerate(bundles, start=1):
        size_kb = bundle.image_path.stat().st_size / 1024.0
        print(f"Graph {idx} of {len(bundles)}: {bundle.title} -> {bundle.image_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()

"""Main entry point for the Vijayawada Weather Analysis Dashboard (Stage 5)."""

from __future__ import annotations

from src.dashboard import launch_dashboard
from src.statistical_analysis import load_cleaned_weather_data
from src.visualization import generate_all_charts, validate_visualization_dataset


def main() -> None:
    """Load and validate cleaned data, generate all four graphs, and launch the UI."""
    df = load_cleaned_weather_data()
    validated_df = validate_visualization_dataset(df)
    bundles = generate_all_charts(df=validated_df, save_png=True)
    launch_dashboard(bundles=bundles)


if __name__ == "__main__":
    main()

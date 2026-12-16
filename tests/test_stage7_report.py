"""Automated verification tests for Stage 7 weather report outputs."""

from __future__ import annotations

import unittest

from src.weather_report import (
    EXECUTIVE_SUMMARY_TXT,
    REPORT_HTML,
    REPORT_MD,
    REPORT_PDF,
    generate_weather_reports,
)

REQUIRED_HEADINGS = [
    "1. Title Page",
    "2. Introduction",
    "3. Dataset Description",
    "4. Exploratory Data Analysis",
    "5. Statistical Analysis",
    "6. Machine Learning Evaluation",
    "7. Important Findings",
    "8. Conclusion",
    "9. Future Scope",
]


class TestStage7WeatherReports(unittest.TestCase):
    """Verify report generation, required sections, chart links, and factual metrics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.result = generate_weather_reports()

    def test_expected_report_files_exist(self) -> None:
        for path in (REPORT_MD, REPORT_HTML, EXECUTIVE_SUMMARY_TXT):
            self.assertTrue(path.exists(), f"Missing report file: {path}")
            self.assertGreater(path.stat().st_size, 500)
        if self.result["pdf_created"]:
            self.assertTrue(REPORT_PDF.exists())
            self.assertGreater(REPORT_PDF.stat().st_size, 10_000)

    def test_markdown_contains_all_sections_and_verified_numbers(self) -> None:
        md_text = REPORT_MD.read_text(encoding="utf-8")
        for heading in REQUIRED_HEADINGS:
            self.assertIn(heading, md_text)

        # Verify key factual metrics and warning strings appear accurately
        for expected_snippet in (
            "1207.7 mm",
            "28.55 °C",
            "69.50%",
            "Decision Tree Regressor",
            "1.4824",
            "-0.0039",
            "../graphs/temperature_analysis.png",
            "../model_results/model_performance_comparison.png",
            "Correlation does not establish causation",
            "does not establish reliable long-term",
        ):
            self.assertIn(expected_snippet, md_text)

    def test_html_contains_sections_and_image_tags(self) -> None:
        html_text = REPORT_HTML.read_text(encoding="utf-8")
        self.assertIn("<title>Vijayawada Weather Data Analysis and Prediction (2025)</title>", html_text)
        self.assertIn("../graphs/rainfall_analysis.png", html_text)
        self.assertIn("../model_results/prediction_residuals.png", html_text)
        self.assertIn("9. Future Scope", html_text)


if __name__ == "__main__":
    unittest.main()

"""Automated tests for Stage 6 machine learning pipeline and outputs."""

from __future__ import annotations

import unittest

import joblib
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

from src.machine_learning import (
    ACTUAL_VS_PRED_PNG,
    BEST_MODEL_JOBLIB,
    EVALUATION_REPORT_TXT,
    EXCLUDED_LEAKAGE_COLUMNS,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_PNG,
    PREDICTIONS_CSV,
    RESIDUALS_PNG,
    prepare_features_and_chronological_split,
    run_machine_learning,
)
from src.statistical_analysis import load_cleaned_weather_data


class TestStage6MachineLearning(unittest.TestCase):
    """Verify chronological split, zero target leakage, metrics, files, and model reload."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.results = run_machine_learning()

    def test_chronological_split_and_no_target_leakage(self) -> None:
        prepared = self.results["prepared"]
        self.assertEqual(len(prepared.X_train), 292)
        self.assertEqual(len(prepared.X_test), 73)
        self.assertLess(prepared.train_dates.max(), prepared.test_dates.min())

        for leaked_col in EXCLUDED_LEAKAGE_COLUMNS + [prepared.target_column]:
            self.assertNotIn(leaked_col, prepared.feature_columns)

    def test_all_output_files_exist_and_charts_are_non_blank(self) -> None:
        for file_path in (
            MODEL_COMPARISON_CSV,
            PREDICTIONS_CSV,
            EVALUATION_REPORT_TXT,
            BEST_MODEL_JOBLIB,
        ):
            self.assertTrue(file_path.exists(), f"Missing output file: {file_path}")
            self.assertGreater(file_path.stat().st_size, 100)

        for png_path in (ACTUAL_VS_PRED_PNG, MODEL_COMPARISON_PNG, RESIDUALS_PNG):
            self.assertTrue(png_path.exists(), f"Missing ML chart: {png_path}")
            img = mpimg.imread(png_path)
            self.assertGreater(float(np.std(img)), 0.01)

    def test_saved_model_loads_and_matches_predictions(self) -> None:
        df = load_cleaned_weather_data()
        prepared = prepare_features_and_chronological_split(df)
        bundle = joblib.load(BEST_MODEL_JOBLIB)
        preds_reloaded = bundle["estimator"].predict(prepared.X_test)
        preds_csv = pd.read_csv(PREDICTIONS_CSV)

        best_slug = bundle["model_name"].lower().replace(" ", "_")
        np.testing.assert_allclose(
            np.round(preds_reloaded, 4),
            preds_csv[f"pred_{best_slug}"].to_numpy(),
            atol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()

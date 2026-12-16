"""Automated unit and Tkinter widget navigation tests for Stage 5."""

from __future__ import annotations

import tkinter as tk
import unittest

import matplotlib.image as mpimg
import numpy as np

from src.dashboard import APP_TITLE, GraphNavigator, WeatherDashboardApp
from src.visualization import GRAPHS_DIR, generate_all_charts

EXPECTED_TITLES = [
    "Temperature Analysis",
    "Humidity Analysis",
    "Rainfall Analysis",
    "Wind Speed Analysis",
]


class TestStage5VisualizationAndNavigation(unittest.TestCase):
    """Verify generated graphs, GraphNavigator logic, and Tkinter button callbacks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bundles = generate_all_charts(output_dir=GRAPHS_DIR, save_png=True)

    def test_four_png_files_exist_and_have_plotted_content(self) -> None:
        self.assertEqual(len(self.bundles), 4)
        for idx, bundle in enumerate(self.bundles):
            self.assertEqual(bundle.title, EXPECTED_TITLES[idx])
            self.assertTrue(bundle.image_path.exists(), f"Missing PNG: {bundle.image_path}")
            self.assertGreater(bundle.image_path.stat().st_size, 10_000)

            img = mpimg.imread(bundle.image_path)
            self.assertGreater(img.shape[0], 300)
            self.assertGreater(img.shape[1], 500)
            # Non-blank verification: pixel standard deviation must be strictly positive
            self.assertGreater(float(np.std(img)), 0.01)

    def test_navigator_logic_sequence_and_boundaries(self) -> None:
        nav = GraphNavigator(self.bundles)

        # Initial Graph 1
        snap = nav.snapshot()
        self.assertEqual(snap.index, 0)
        self.assertEqual(snap.title, "Temperature Analysis")
        self.assertEqual(snap.counter_text, "Graph 1 of 4")
        self.assertFalse(snap.can_go_previous)
        self.assertTrue(snap.can_go_next)

        # Clamp at lower boundary
        snap = nav.previous_graph()
        self.assertEqual(snap.index, 0)
        self.assertEqual(snap.counter_text, "Graph 1 of 4")

        # Forward 1 -> 2 -> 3 -> 4
        for expected_idx, expected_title in enumerate(EXPECTED_TITLES[1:], start=1):
            snap = nav.next_graph()
            self.assertEqual(snap.index, expected_idx)
            self.assertEqual(snap.title, expected_title)
            self.assertEqual(snap.counter_text, f"Graph {expected_idx + 1} of 4")
            self.assertTrue(snap.can_go_previous)
            self.assertEqual(snap.can_go_next, expected_idx < 3)

        # Clamp at upper boundary
        snap = nav.next_graph()
        self.assertEqual(snap.index, 3)
        self.assertEqual(snap.counter_text, "Graph 4 of 4")
        self.assertFalse(snap.can_go_next)

        # Backward 4 -> 3 -> 2 -> 1
        for expected_idx in (2, 1, 0):
            snap = nav.previous_graph()
            self.assertEqual(snap.index, expected_idx)
            self.assertEqual(snap.title, EXPECTED_TITLES[expected_idx])
            self.assertEqual(snap.counter_text, f"Graph {expected_idx + 1} of 4")

    def test_tkinter_dashboard_buttons_and_single_graph_rendering(self) -> None:
        root = tk.Tk()
        root.withdraw()
        try:
            app = WeatherDashboardApp(root, self.bundles)
            root.update_idletasks()

            self.assertEqual(root.title(), APP_TITLE)
            self.assertEqual(app.graph_title_label.cget("text"), "Temperature Analysis")
            self.assertEqual(app.counter_label.cget("text"), "Graph 1 of 4")
            self.assertEqual(str(app.prev_button.cget("state")), tk.DISABLED)
            self.assertEqual(str(app.next_button.cget("state")), tk.NORMAL)
            self.assertEqual(len(app.graph_frame.winfo_children()), 1)
            seen_insights = {app.insight_label.cget("text")}

            # Click Next across Graphs 2, 3, 4
            for expected_idx in (1, 2, 3):
                app.next_button.invoke()
                root.update_idletasks()
                self.assertEqual(app.graph_title_label.cget("text"), EXPECTED_TITLES[expected_idx])
                self.assertEqual(app.counter_label.cget("text"), f"Graph {expected_idx + 1} of 4")
                self.assertEqual(len(app.graph_frame.winfo_children()), 1)
                self.assertEqual(str(app.prev_button.cget("state")), tk.NORMAL)
                expected_next_state = tk.NORMAL if expected_idx < 3 else tk.DISABLED
                self.assertEqual(str(app.next_button.cget("state")), expected_next_state)
                seen_insights.add(app.insight_label.cget("text"))

            # Verify all 4 insights are distinct and non-empty
            self.assertEqual(len(seen_insights), 4)
            self.assertTrue(all(len(text.strip()) > 50 for text in seen_insights))

            # Extra Next click at boundary stays safely on Graph 4
            app.next_button.invoke()
            root.update_idletasks()
            self.assertEqual(app.counter_label.cget("text"), "Graph 4 of 4")

            # Click Previous back to Graph 3 -> 2 -> 1
            for expected_idx in (2, 1, 0):
                app.prev_button.invoke()
                root.update_idletasks()
                self.assertEqual(app.graph_title_label.cget("text"), EXPECTED_TITLES[expected_idx])
                self.assertEqual(app.counter_label.cget("text"), f"Graph {expected_idx + 1} of 4")
                self.assertEqual(len(app.graph_frame.winfo_children()), 1)
                expected_prev_state = tk.NORMAL if expected_idx > 0 else tk.DISABLED
                self.assertEqual(str(app.prev_button.cget("state")), expected_prev_state)
                self.assertEqual(str(app.next_button.cget("state")), tk.NORMAL)

            # Repeated cycle without crash
            for _ in range(2):
                app.next_button.invoke()
                app.next_button.invoke()
                app.prev_button.invoke()
                app.prev_button.invoke()
            root.update_idletasks()
            self.assertEqual(app.counter_label.cget("text"), "Graph 1 of 4")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()

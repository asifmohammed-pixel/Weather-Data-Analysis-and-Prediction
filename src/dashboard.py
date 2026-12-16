"""Stage 5: Interactive Tkinter + Matplotlib (TkAgg) single-graph weather dashboard."""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from typing import Sequence

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402

from src.visualization import WeatherChartBundle, generate_all_charts

APP_TITLE = "Vijayawada Weather Analysis Dashboard – 2025"


@dataclass(frozen=True)
class NavigationSnapshot:
    """Immutable view state returned by GraphNavigator."""

    index: int
    total: int
    title: str
    insight: str
    counter_text: str
    can_go_previous: bool
    can_go_next: bool


class GraphNavigator:
    """Pure state controller for sequential single-graph navigation."""

    def __init__(self, bundles: Sequence[WeatherChartBundle]) -> None:
        if not bundles:
            raise ValueError("GraphNavigator requires at least one chart bundle.")
        self._bundles = list(bundles)
        self._index = 0

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def total(self) -> int:
        return len(self._bundles)

    @property
    def can_go_previous(self) -> bool:
        return self._index > 0

    @property
    def can_go_next(self) -> bool:
        return self._index < len(self._bundles) - 1

    @property
    def current_bundle(self) -> WeatherChartBundle:
        return self._bundles[self._index]

    def snapshot(self) -> NavigationSnapshot:
        bundle = self.current_bundle
        return NavigationSnapshot(
            index=self._index,
            total=self.total,
            title=bundle.title,
            insight=bundle.insight,
            counter_text=f"Graph {self._index + 1} of {self.total}",
            can_go_previous=self.can_go_previous,
            can_go_next=self.can_go_next,
        )

    def next_graph(self) -> NavigationSnapshot:
        """Advance to the next graph without exceeding the last graph."""
        if self.can_go_next:
            self._index += 1
        return self.snapshot()

    def previous_graph(self) -> NavigationSnapshot:
        """Return to the previous graph without going before the first graph."""
        if self.can_go_previous:
            self._index -= 1
        return self.snapshot()


class WeatherDashboardApp:
    """Desktop Tkinter dashboard displaying one weather visualization at a time."""

    def __init__(self, root: tk.Tk, bundles: Sequence[WeatherChartBundle]) -> None:
        self.root = root
        self.navigator = GraphNavigator(bundles)
        self._canvas: FigureCanvasTkAgg | None = None

        self.root.title(APP_TITLE)
        self.root.geometry("1160x820")
        self.root.minsize(920, 680)
        self.root.configure(bg="#f4f6f9")

        self._build_ui()
        self._bind_shortcuts()
        self.render_current_graph()

    def _build_ui(self) -> None:
        # Top application banner
        header_frame = tk.Frame(self.root, bg="#16324f", padx=20, pady=12)
        header_frame.pack(fill=tk.X)

        self.app_title_label = tk.Label(
            header_frame,
            text=APP_TITLE,
            font=("Segoe UI", 16, "bold"),
            fg="#ffffff",
            bg="#16324f",
        )
        self.app_title_label.pack(side=tk.LEFT)

        subtitle_label = tk.Label(
            header_frame,
            text="Daily Weather Data (Jan–Dec 2025 | 365 Records)",
            font=("Segoe UI", 10),
            fg="#d0e1f9",
            bg="#16324f",
        )
        subtitle_label.pack(side=tk.RIGHT)

        # Graph title and counter bar
        subheader_frame = tk.Frame(self.root, bg="#f4f6f9", padx=20, pady=10)
        subheader_frame.pack(fill=tk.X)

        self.graph_title_label = tk.Label(
            subheader_frame,
            text="",
            font=("Segoe UI", 14, "bold"),
            fg="#1b2a4a",
            bg="#f4f6f9",
        )
        self.graph_title_label.pack(side=tk.LEFT)

        self.counter_label = tk.Label(
            subheader_frame,
            text="",
            font=("Segoe UI", 10, "bold"),
            fg="#16324f",
            bg="#dce6f2",
            padx=12,
            pady=4,
        )
        self.counter_label.pack(side=tk.RIGHT)

        # Single-graph container
        self.graph_frame = tk.Frame(
            self.root,
            bg="#ffffff",
            highlightbackground="#cbd5e1",
            highlightthickness=1,
            padx=6,
            pady=6,
        )
        self.graph_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 10))

        # Key insights panel below the active graph
        self.insight_frame = tk.Frame(
            self.root,
            bg="#ffffff",
            highlightbackground="#cbd5e1",
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        self.insight_frame.pack(fill=tk.X, padx=20, pady=(0, 10))

        insight_heading = tk.Label(
            self.insight_frame,
            text="Key Insights",
            font=("Segoe UI", 11, "bold"),
            fg="#16324f",
            bg="#ffffff",
            anchor="w",
        )
        insight_heading.pack(fill=tk.X)

        self.insight_label = tk.Label(
            self.insight_frame,
            text="",
            font=("Segoe UI", 10),
            fg="#2d3748",
            bg="#ffffff",
            justify=tk.LEFT,
            anchor="w",
            wraplength=1060,
        )
        self.insight_label.pack(fill=tk.X, pady=(4, 0))
        self.insight_frame.bind(
            "<Configure>",
            lambda event: self.insight_label.configure(wraplength=max(400, event.width - 36)),
        )

        # Navigation bar with Previous and Next buttons
        nav_frame = tk.Frame(self.root, bg="#f4f6f9", padx=20, pady=10)
        nav_frame.pack(fill=tk.X)

        self.prev_button = tk.Button(
            nav_frame,
            text="◀  Previous",
            command=self.on_previous,
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            bg="#1f4e78",
            activebackground="#16324f",
            activeforeground="#ffffff",
            disabledforeground="#a0aec0",
            relief=tk.FLAT,
            padx=18,
            pady=8,
            cursor="hand2",
        )
        self.prev_button.pack(side=tk.LEFT)

        self.nav_hint_label = tk.Label(
            nav_frame,
            text="Use Previous / Next buttons (or Left / Right arrow keys) to switch graphs",
            font=("Segoe UI", 9),
            fg="#4a5568",
            bg="#f4f6f9",
        )
        self.nav_hint_label.pack(side=tk.LEFT, expand=True)

        self.next_button = tk.Button(
            nav_frame,
            text="Next  ▶",
            command=self.on_next,
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            bg="#1f4e78",
            activebackground="#16324f",
            activeforeground="#ffffff",
            disabledforeground="#a0aec0",
            relief=tk.FLAT,
            padx=18,
            pady=8,
            cursor="hand2",
        )
        self.next_button.pack(side=tk.RIGHT)

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Left>", lambda _event: self.on_previous())
        self.root.bind("<Right>", lambda _event: self.on_next())

    def render_current_graph(self) -> None:
        """Display the single active graph, title, insight, counter, and button states."""
        snap = self.navigator.snapshot()
        bundle = self.navigator.current_bundle

        # Ensure only one graph canvas exists in graph_frame at any time
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
            self._canvas = None

        canvas = FigureCanvasTkAgg(bundle.figure, master=self.graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas = canvas

        self.graph_title_label.configure(text=snap.title)
        self.counter_label.configure(text=snap.counter_text)
        self.insight_label.configure(text=snap.insight)

        self.prev_button.configure(
            state=tk.NORMAL if snap.can_go_previous else tk.DISABLED,
            bg="#1f4e78" if snap.can_go_previous else "#cbd5e1",
        )
        self.next_button.configure(
            state=tk.NORMAL if snap.can_go_next else tk.DISABLED,
            bg="#1f4e78" if snap.can_go_next else "#cbd5e1",
        )

    def on_next(self) -> None:
        """Navigate to the next graph when available."""
        if self.navigator.can_go_next:
            self.navigator.next_graph()
            self.render_current_graph()

    def on_previous(self) -> None:
        """Navigate to the previous graph when available."""
        if self.navigator.can_go_previous:
            self.navigator.previous_graph()
            self.render_current_graph()


def launch_dashboard(bundles: Sequence[WeatherChartBundle] | None = None) -> None:
    """Create the Tkinter window and start the interactive dashboard event loop."""
    chart_bundles = list(bundles) if bundles is not None else generate_all_charts(save_png=True)
    root = tk.Tk()
    WeatherDashboardApp(root, chart_bundles)
    root.mainloop()


if __name__ == "__main__":
    launch_dashboard()

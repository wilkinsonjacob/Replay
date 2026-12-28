from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field, replace
from time import monotonic

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.coordinate import Coordinate
from textual.events import Resize
from textual.geometry import Offset
from textual.timer import Timer
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    OptionList,
    Static,
    TabbedContent,
    TabPane,
)
from textual.widgets._footer import FooterKey

from replay.agent import diff_with_debugger, inspect_anomalies
from replay.debugger import Debugger
from replay.exceptions import DebuggerClosedError, ReplayError, StageNotFoundError
from replay.exploration import Exploration, Filter
from replay.models import Operation, StageResult
from replay.tui.screens import HelpScreen
from replay.tui.screens.edit import EditSqlScreen, ForkDiffScreen
from replay.tui.screens.explore import AnomalyRowsScreen, DataDetail
from replay.tui.screens.find import FindScreen
from replay.tui.screens.settings import Settings, SettingsScreen
from replay.tui.widgets import (
    DataView,
    MetricsView,
    SchemaView,
    SQLView,
    StageNavigator,
)


class NavigationFooter(Footer):
    """Keep clickable shortcuts in sync with the focused panel."""

    def on_mount(self) -> None:
        """Recompose footer shortcuts when focus changes."""
        self.watch(self.screen, "focused", self.recompose, init=False)

    def compose(self) -> ComposeResult:
        """Compose context-sensitive footer key bindings."""
        focused = self.screen.focused
        if focused is None or isinstance(focused, StageNavigator):
            keys = [
                ("down", "↑↓", "Move"),
                ("enter", "Enter", "Inspect"),
                ("slash", "/", "Find"),
                ("g", "g", "Jump"),
                ("left", "←→", "Fold"),
            ]
        else:
            keys = []
            if focused.id == "data-table":
                keys.extend(
                    [
                        ("down", "↑↓", "Rows"),
                        ("right", "←→", "Scroll"),
                        ("slash", "/", "Search"),
                        ("enter", "Enter", "Explore"),
                    ]
                )
            elif isinstance(focused, DataTable):
                keys.extend([("down", "↑↓", "Rows"), ("right", "←→", "Scroll")])
            elif isinstance(focused, (SQLView, MetricsView)):
                keys.append(("down", "↑↓", "Scroll"))
            else:
                keys.append(("tab", "Tab", "Focus"))
            if any(isinstance(node, DataView) for node in focused.ancestors_with_self):
                keys.append(("n", "p/n", "Page"))
            if focused.id == "data-table" and self.app.size.width >= 96:
                keys.extend(
                    [
                        ("ctrl+f", "Ctrl+F", "Filter"),
                        ("c", "c", "Columns"),
                        ("space", "Space", "Inspect"),
                        ("y", "y", "Copy"),
                    ]
                )
            keys.extend(
                [
                    ("right_square_bracket", "[ ]", "Stage"),
                    ("escape", "Esc", "Back"),
                ]
            )
        keys.extend(
            [("?", "?", "Help"), ("comma", ",", "Settings"), ("q", "q", "Quit")]
        )
        self.styles.grid_size_columns = len(keys)
        for key, display, description in keys:
            yield FooterKey(key, display, description, "")


@dataclass
class StagePosition:
    tab: str
    page: int = 1
    view: Exploration = Exploration()
    offsets: dict[str, Offset] = field(default_factory=dict)
    cursors: dict[str, Coordinate] = field(default_factory=dict)


class ReplayApp(App[None]):
    """Interactive SQL pipeline debugger."""

    TITLE = "Replay"
    SUB_TITLE = "SQL Pipeline Debugger"
    CSS_PATH = "app.tcss"

    BINDINGS = [
        Binding("escape", "cancel_load", "Cancel", show=False),
        Binding("s", "focus_stages", "Stages"),
        Binding("slash", "find_stage(False)", "Find"),
        Binding("g", "find_stage(True)", "Jump", show=False),
        Binding("e", "edit_sql", "Edit"),
        Binding("left_square_bracket", "step(-1)", "Previous stage", show=False),
        Binding("right_square_bracket", "step(1)", "Next stage", show=False),
        Binding("f", "toggle_sidebar", "Sidebar"),
        Binding("1", "show_data", "Data", show=False),
        Binding("2", "show_sql", "SQL", show=False),
        Binding("3", "show_metrics", "Metrics", show=False),
        Binding("4", "show_schema", "Schema", show=False),
        Binding("p", "previous_page", "Previous page", show=False),
        Binding("n", "next_page", "Next page", show=False),
        Binding("?", "show_help", "Help"),
        Binding("comma", "settings", "Settings"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        debugger: Debugger | None = None,
        *,
        page_size: int | None = None,
    ) -> None:
        """Initialize the Replay TUI application."""
        super().__init__()
        self._preferences = Settings.load()
        if page_size is None:
            page_size = self._preferences.page_size
        if page_size <= 0:
            raise ValueError("Page size must be positive")
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._job: Future[Callable[[], None]] | None = None
        self._pending: int | None = None
        self._loading_stage: int | None = None
        self._navigation: Timer | None = None
        self._loading_timer: Timer | None = None
        self._execution_token = 0
        self._cancelling = False
        self._busy = ""
        self._debugger = debugger
        self._page_size = page_size
        self._selected_stage_id: int | None = None
        self._operation: Operation | None = None
        self._tab_loaders: dict[str, Callable[[], None]] = {}
        self._positions: dict[int, StagePosition] = {}
        self._follow: tuple[Filter, str] | None = None
        self._fork_history: list[str] = []

    @property
    def page_size(self) -> int:
        """Return the configured number of rows per page."""
        return self._page_size

    @property
    def selected_stage_id(self) -> int | None:
        """Return the currently selected stage ID."""
        return self._selected_stage_id

    @property
    def _active_tab(self) -> str:
        """Return the ID of the active inspector tab."""
        return self.query_one("#inspector", TabbedContent).active

    def _safe_interrupt(self) -> None:
        """Interrupt active DuckDB work if the debugger is still open."""
        if self._debugger is None:
            return
        with suppress(DebuggerClosedError):
            self._debugger.interrupt()

    def _stop_loading_timer(self) -> None:
        """Stop any pending stage loading popup timer."""
        if self._loading_timer:
            self._loading_timer.stop()
            self._loading_timer = None

    def compose(self) -> ComposeResult:
        """Compose the application layout and inspector tabs."""
        yield Header()
        with Horizontal(id="workspace"):
            with Vertical(id="sidebar"):
                yield Static("Pipeline Stages", id="sidebar-title")
                yield StageNavigator(id="stage-list")
            with Vertical(id="main"):
                yield Static("No stage selected", id="stage-title")
                with TabbedContent(id="inspector", initial=self._preferences.startup):
                    with TabPane("1 Data", id="data-tab"):
                        yield DataView(id="data-view")
                    with TabPane("2 SQL", id="sql-tab"):
                        yield SQLView(id="sql-view")
                    with TabPane("3 Metrics", id="metrics-tab"):
                        yield MetricsView(id="metrics-view")
                    with TabPane("4 Schema", id="schema-tab"):
                        yield SchemaView(id="schema-view")
                yield Static(id="stage-loading")
        yield Static("No execution loaded", id="status-bar")
        yield NavigationFooter(show_command_palette=False)

    def on_mount(self) -> None:
        """Apply theme, load the initial execution, and focus stages."""
        if self._preferences.theme in self.available_themes:
            self.theme = self._preferences.theme
        self.load_execution()
        self.query_one(StageNavigator).focus()

    def on_resize(self, event: Resize) -> None:
        """Adjust compact and narrow layout classes for terminal size."""
        screen = self.default_screen
        if not screen.query("#status-bar"):
            return
        screen.set_class(event.size.width < 96, "compact")
        narrow = event.size.width < 68
        if width := self._preferences.sidebar_width:
            styles = screen.query_one("#sidebar").styles
            styles.width = None if narrow else width
            styles.min_width = None if narrow else 25
            styles.max_width = None if narrow else 44
        if screen.has_class("narrow") != narrow:
            screen.set_class(narrow, "narrow")
            screen.query_one("#sidebar").display = not narrow
        if self.screen is screen:
            self._update_status()

    def load_execution(self) -> None:
        """Load the debugger's most recent execution."""
        self._stop_navigation()
        self._stop_loading_timer()
        self._execution_token += 1
        self._pending = None
        self._loading_stage = None
        if self._job is not None:
            self._cancelling = True
            self._job.cancel()
            self._safe_interrupt()
        self._positions.clear()
        self._follow = None
        navigator = self.query_one(StageNavigator)
        self._selected_stage_id = None
        result = self._debugger.result if self._debugger is not None else None
        if result is None or not result.stages:
            navigator.load(())
            self._clear_inspector()
            self._update_status()
            return
        navigator.load(result.stages, result.plan)
        self.select_stage(result.stages[0].stage.id)
        self._update_status()

    def _stop_navigation(self) -> None:
        """Cancel any pending debounced stage navigation timer."""
        if self._navigation:
            self._navigation.stop()
            self._navigation = None

    def _snapshot_stage_request(
        self, stage_id: int
    ) -> tuple[StagePosition | None, tuple[Filter, str] | None, int]:
        """Snapshot UI-owned stage state on the main thread before worker execution."""
        return (self._positions.get(stage_id), self._follow, self._page_size)

    def select_stage(self, stage_id: int, *, background: bool = False) -> None:
        """Select a stage and refresh the inspector."""
        self._stop_navigation()
        debugger = self._debugger
        if debugger is None:
            return
        result = debugger.result
        if result is None:
            return
        if not any(stage.id == stage_id for stage in result.plan):
            raise StageNotFoundError(stage_id)
        navigator = self.query_one(StageNavigator)
        if background or result.planned_stages or self._job is not None:
            with navigator.prevent(OptionList.OptionHighlighted):
                navigator.reveal(stage_id)
        if self._job is not None:
            duplicate = stage_id == self._loading_stage and not self._cancelling
            self._pending = None if duplicate else stage_id
            return
        position, follow, page_size = self._snapshot_stage_request(stage_id)
        if (
            (background or result.planned_stages)
            and stage_id != self._selected_stage_id
            and self._selected_stage_id is not None
        ):
            self._loading_stage = stage_id
            navigator.mark_loading(stage_id)
            job = self._start_job(
                f"Loading stage {stage_id:02d}",
                lambda: self._read_stage(
                    debugger,
                    stage_id,
                    position=position,
                    follow=follow,
                    page_size=page_size,
                ),
            )

            def show_loading() -> None:
                """Show the loading indicator if the stage job is still running."""
                self._loading_timer = None
                if (
                    self.is_running
                    and job is self._job
                    and not job.done()
                    and not self._cancelling
                    and self.query("#stage-loading")
                ):
                    popup = self.query_one("#stage-loading", Static)
                    target = self._pending or stage_id
                    popup.update(f"Loading stage {target:02d}  |  Esc to cancel")
                    popup.display = True

            self._stop_loading_timer()
            self._loading_timer = self.set_timer(0.25, show_loading)
            return
        self._read_stage(
            debugger,
            stage_id,
            position=position,
            follow=follow,
            page_size=page_size,
        )()

    def _start_job(
        self, label: str, work: Callable[[], Callable[[], None]]
    ) -> Future[Callable[[], None]]:
        """Serialize DuckDB work and apply its result on the UI thread."""
        self._cancelling = False
        self._busy = label + "  |  Esc to cancel"
        self.query_one(MetricsView).disabled = True
        self._update_status()
        self._job_token = self._execution_token
        self._job = self._executor.submit(work)
        self.set_timer(0.02, self._finish_job)
        return self._job

    def on_metrics_view_requested(self, event: MetricsView.Requested) -> None:
        """Run a background metrics report calculation."""
        debugger = self._debugger
        if debugger is None or self._job or event.stage_id != self._selected_stage_id:
            return

        def calculate() -> Callable[[], None]:
            """Compute the metrics report on the worker thread."""
            report = debugger.metric_report(event.stage_id, event.mode)
            return lambda: self.query_one(MetricsView).show_report(event.mode, report)

        self._start_job(f"Calculating {event.mode}", calculate)

    def on_metrics_view_drill_down_requested(
        self, event: MetricsView.DrillDownRequested
    ) -> None:
        """Load culprit rows for a join or filter diagnostic on the worker thread."""
        debugger = self._debugger
        if debugger is None or self._job or event.stage_id != self._selected_stage_id:
            return
        labels = {
            "unmatched_left": "Unmatched left rows",
            "fanout": "Duplicate right join keys",
            "removed_rows": "Removed filter rows",
        }
        title = f"{labels.get(event.kind, event.kind)} · Stage {event.stage_id:02d}"

        def fetch() -> Callable[[], None]:
            """Query culprit rows on the background thread."""
            payload = inspect_anomalies(
                debugger,
                event.stage_id,
                kind=event.kind,
                limit=self._page_size,
            )
            block = payload["data"]

            def show_modal() -> None:
                """Open the culprit-rows modal table."""
                self.push_screen(
                    AnomalyRowsScreen(
                        title,
                        block["columns"],
                        block["rows"],
                        total_rows=block["total_rows"],
                        truncated=block["truncated"],
                    )
                )

            return show_modal

        self._start_job(title, fetch)

    def on_data_view_requested(self, event: DataView.Requested) -> None:
        """Run a background data stats, export, or query job."""
        debugger = self._debugger
        if (
            not debugger
            or self._job
            or self._navigation
            or event.source is not self.query_one(DataView).current_page
        ):
            return
        stage_id = event.source.stage_id
        if stage_id != self._selected_stage_id:
            return
        view = event.view

        def calculate() -> Callable[[], None]:
            """Execute the requested data operation on the worker thread."""
            if event.stats:
                stats = debugger.column_stats(stage_id, event.stats, view)

                def show_stats() -> None:
                    """Open the column statistics modal."""
                    self.push_screen(
                        DataDetail(f"{event.stats} · Matching rows", stats)
                    )

                return show_stats
            if event.export:
                debugger.export_csv(stage_id, view, event.export)
                return lambda: self.notify(
                    f"Exported {event.source.total_rows:,} rows to {event.export}"
                )
            page = debugger.page(stage_id, page_size=self._page_size, view=view)

            def display() -> None:
                """Update the data view with the new page and exploration state."""
                position = self._positions.setdefault(
                    stage_id, StagePosition(self._active_tab)
                )
                position.view = view
                position.page = 1
                self._follow = view.follow
                self.query_one(DataView).load(page, view)
                if self._active_tab == "data-tab":
                    self._focus_inspector()

            return display

        if event.stats:
            label = "Column statistics"
        elif event.export:
            label = "Exporting CSV"
        else:
            label = "Updating view"
        self._start_job(label, calculate)

    def _finish_job(self) -> None:
        """Clean up after a background job and apply its UI callback."""
        job = self._job
        if job is None:
            return
        if not self.is_running:
            return
        if not job.done() or not self.query(MetricsView):
            if self._cancelling:
                self._safe_interrupt()
            self.set_timer(0.03, self._finish_job)
            return
        self._stop_loading_timer()
        stage_id = self._loading_stage
        stale = self._job_token != self._execution_token
        if stage_id is not None:
            self.query_one(StageNavigator).mark_loading(None)
        self._loading_stage = None
        self._job = None
        self.query_one("#stage-loading").display = False
        self._busy = ""
        self.query_one(MetricsView).disabled = False
        self._update_status()
        if stale:
            if not job.cancelled():
                job.exception()
            return
        if stage_id is not None and self._navigation:
            if not job.cancelled():
                job.exception()
            return
        if stage_id is not None and self._pending is not None:
            if not job.cancelled():
                job.exception()
            pending, self._pending = self._pending, None
            self._navigate(pending)
            return
        if self._cancelling and (job.cancelled() or job.exception() is not None):
            if self._selected_stage_id is not None:
                self.query_one(StageNavigator).reveal(self._selected_stage_id)
            self.notify("Cancelled")
            return
        # The highlight can move before its message reaches this app.
        if (
            stage_id is not None
            and self.query_one(StageNavigator).selected_stage_id != stage_id
        ):
            if not job.cancelled():
                job.exception()
            return
        try:
            job.result()()
        except Exception as exc:
            title = (
                "Stage selection failed"
                if stage_id is not None
                else "Inspection failed"
            )
            self._notify_error(title, exc)
            if self._selected_stage_id is not None:
                self.query_one(StageNavigator).reveal(self._selected_stage_id)

    def action_cancel_load(self) -> None:
        """Cancel an active stage load or focus the stage list."""
        if not self._navigation and self._job is None:
            self.action_focus_stages()
            return
        if self._navigation:
            self._stop_navigation()
            if self._selected_stage_id is not None:
                self.query_one(StageNavigator).reveal(self._selected_stage_id)
        if self._job is None or self._debugger is None:
            return
        self._pending = None
        self._cancelling = True
        self._stop_loading_timer()
        self.query_one("#stage-loading").display = False
        self._busy = "Cancelling"
        self._update_status()
        self._job.cancel()
        self._safe_interrupt()

    def on_unmount(self) -> None:
        """Interrupt active work and shut down the worker executor."""
        self._stop_navigation()
        self._stop_loading_timer()
        # Never close the connection underneath the worker.
        if self._job and self._debugger:
            self._job.cancel()
            deadline = monotonic() + 5.0
            while not self._job.done() and monotonic() < deadline:
                self._safe_interrupt()
                wait([self._job], timeout=0.05)
        wait_for_worker = self._job is None or self._job.done()
        self._executor.shutdown(wait=wait_for_worker, cancel_futures=True)

    @staticmethod
    def _stage_title(
        stage_id: int,
        label: str,
        current: StageResult,
        previous: StageResult | None,
        anomaly: tuple[str, str, str] | None = None,
    ) -> Text:
        """Build the formatted stage heading with row and column deltas."""
        title = Text()
        title.append(f"Stage {stage_id:02d}  ", style="bold cyan")
        title.append(label, style="bold")
        if anomaly is not None:
            glyph, severity, summary = anomaly
            badge_style = {
                "high": "bold red",
                "medium": "bold yellow",
                "low": "bold cyan",
            }[severity]
            title.append(f"  {glyph} {summary}", style=badge_style)
        title.append("\n")
        if previous and previous.row_count != current.row_count:
            title.append(f"{previous.row_count:,} → ", style="dim")
        title.append(f"{current.row_count:,} rows", style="bold")
        delta = current.row_count - previous.row_count if previous else 0
        if delta:
            title.append(
                f"  ({delta:+,})",
                style="bold yellow" if delta < 0 else "bold green",
            )
        title.append(f"  ·  {len(current.columns):,} columns")
        if (
            previous
            and not delta
            and (column_change := len(current.columns) - len(previous.columns))
        ):
            title.append(f"  ({column_change:+,})", style="cyan")
        return title

    def _read_stage(
        self,
        debugger: Debugger,
        stage_id: int,
        *,
        position: StagePosition | None = None,
        follow: tuple[Filter, str] | None = None,
        page_size: int | None = None,
    ) -> Callable[[], None]:
        """Load stage data and metadata on the worker thread."""
        current = debugger.get_stage(stage_id)
        previous = (
            debugger.get_stage(stage_id - 1)
            if stage_id > 1 and not current.stage.starts_branch
            else None
        )
        result = debugger.result
        assert result is not None
        schema = debugger.schema(stage_id)
        saved = position.view if position else Exploration()
        paused = False
        if follow:
            key, dtype = follow
            paused = (key.column, dtype) not in schema
        view = replace(saved, follow=follow, paused=paused)
        page = debugger.page(
            stage_id,
            page=position.page if position and view == saved else 1,
            page_size=page_size if page_size is not None else self._page_size,
            view=view,
        )
        previous_schema = debugger.schema(previous.stage.id) if previous else None

        def display() -> None:
            """Apply the loaded stage data and metadata to the UI."""
            self._save_position()
            self._selected_stage_id = stage_id
            if position and view != saved:
                position.page = 1
                position.view = view
                position.offsets.pop("data-tab", None)
            navigator = self.query_one(StageNavigator)
            # Rebuilding the list posts highlight events that can otherwise
            # supersede a newer request after this callback returns.
            with navigator.prevent(OptionList.OptionHighlighted):
                navigator.sync_loaded(result.stages)
                navigator.reveal(stage_id)

            self.query_one("#sidebar-title", Static).update(
                f"Pipeline   {stage_id:02d} / {len(result.plan):02d}"
            )
            self.sub_title = current.stage.scope or self.SUB_TITLE or ""
            title = self._stage_title(
                stage_id,
                navigator.stage_title(stage_id),
                current,
                previous,
                anomaly=navigator.anomaly_summary(stage_id),
            )
            self.query_one("#stage-title", Static).update(title)
            self._operation = current.stage.operation
            self._tab_loaders = {
                "data-tab": lambda: self.query_one(DataView).load(
                    page, view, schema=schema, total=current.row_count
                ),
                "sql-tab": lambda: self.query_one(SQLView).load(
                    current.stage, previous.stage if previous else None
                ),
                "metrics-tab": lambda: self.query_one(MetricsView).load(
                    current, previous, debugger=debugger
                ),
                "schema-tab": lambda: self.query_one(SchemaView).load(
                    schema, previous_schema
                ),
            }
            if position and position.tab != self._active_tab:
                self._show_tab(position.tab)
            self._load_active_tab()
            self._update_status()

        return display

    def load_page(self, page: int) -> None:
        """Load a different page of the selected stage."""
        debugger = self._debugger
        stage_id = self._selected_stage_id
        if (
            debugger is None
            or stage_id is None
            or self._job is not None
            or self._navigation
        ):
            return
        data = self.query_one(DataView)
        view = data.view
        deep = (page - 1) * self._page_size >= 10_000
        if view != Exploration() or deep:

            def read() -> Callable[[], None]:
                """Fetch the requested data page on the worker thread."""
                result = debugger.page(
                    stage_id, page=page, page_size=self._page_size, view=view
                )

                def apply() -> None:
                    if self._selected_stage_id == stage_id:
                        data.load(result, view)

                return apply

            self._start_job(f"Loading page {page}", read)
            return
        data_page = debugger.page(
            stage_id,
            page=page,
            page_size=self._page_size,
        )
        self.query_one(DataView).load(data_page)

    def on_option_list_option_highlighted(
        self,
        event: OptionList.OptionHighlighted,
    ) -> None:
        """Update the inspector when the highlighted stage changes."""
        navigator = self.query_one(StageNavigator)
        if event.option_list is not navigator:
            return
        if event.option_index != navigator.highlighted:
            return
        stage_id = navigator.selected_stage_id
        self._stop_navigation()
        self._pending = None
        if stage_id is None:
            return
        popup = self.query_one("#stage-loading", Static)
        if popup.display:
            popup.update(f"Loading stage {stage_id:02d}  |  Esc to cancel")
        if stage_id == self._selected_stage_id and self._job is None:
            return

        self._navigation = self.set_timer(0.075, lambda: self._navigate(stage_id))

    def _navigate(self, stage_id: int) -> None:
        """Select the highlighted stage if it is still active."""
        self._navigation = None
        if not self.is_running or not self.query(StageNavigator):
            return
        if self.query_one(StageNavigator).selected_stage_id != stage_id:
            return
        if stage_id != self._selected_stage_id:
            self.select_stage(stage_id, background=True)

    def on_data_view_page_requested(
        self,
        event: DataView.PageRequested,
    ) -> None:
        """Handle pagination requests from the data widget."""
        if not self.query_one(DataView).consume_request(event):
            return
        if (
            event.source is not None
            and event.source.stage_id != self._selected_stage_id
        ):
            return
        try:
            self.load_page(event.page)
        except (ReplayError, ValueError) as exc:
            self._notify_error("Pagination failed", exc)

    def _clear_inspector(self) -> None:
        """Reset the inspector to its empty state."""
        self._selected_stage_id = None
        self._operation = None
        self._tab_loaders.clear()
        self.sub_title = self.SUB_TITLE or ""
        self.query_one("#sidebar-title", Static).update("Pipeline")
        self.query_one("#stage-title", Static).update("No stage selected")
        self.query_one(DataView).clear()
        self.query_one(SQLView).clear()
        self.query_one(MetricsView).clear()
        self.query_one(SchemaView).clear()

    def _update_status(self) -> None:
        """Display execution and equivalence verification status."""
        status = self.query_one("#status-bar", Static)
        if self._busy:
            status.update(self._busy + "...")
            return
        debugger = self._debugger

        if debugger is None or debugger.result is None:
            status.update("No execution loaded")
            return

        result = debugger.result
        content = Text()

        if len(result.stages) < len(result.plan):
            content.append(f"{len(result.stages)}/{len(result.plan)} stages loaded")
        else:
            content.append(f"{len(result.stages):,} stages")
        content.append(" · ", style="dim")
        content.append(f"{len(debugger.datasets):,} datasets")
        content.append(" · ", style="dim")

        match result.equivalent:
            case True:
                content.append("Verified", style="bold green")
            case False:
                content.append("Verification failed", style="bold red")
            case None:
                content.append("Not verified", style="yellow")

        guidance = {
            Operation.JOIN: "3 Metrics → Matches for unmatched rows",
            Operation.FILTER: "3 Metrics → Filters for rows removed",
            Operation.AGGREGATE: "3 Metrics → Groups for group sizes",
            Operation.PROJECT: "4 Schema for changed columns",
            Operation.WINDOW: "2 SQL for window calculations",
            Operation.QUALIFY: "2 SQL for the window filter",
            Operation.HAVING: "2 SQL for the group filter",
            Operation.UNION: "2 SQL to compare union inputs",
        }
        hints = {
            "data-tab": guidance.get(self._operation, "↑ ↓  Move through stages")
            if self._operation
            else "",
            "sql-tab": "Green lines show changes",
            "metrics-tab": "Choose a report above",
            "schema-tab": "Compare column names and types",
        }
        hint = hints.get(self._active_tab, "")
        if not self.query_one("#sidebar").display:
            hint = "f  Show pipeline"
        elif self.default_screen.has_class("narrow"):
            hint = "Enter  View stage"
        if content.cell_len + len(hint) + 6 <= self.size.width:
            content.append("    " + hint, style="dim")
        status.update(content)

    def _save_position(self) -> None:
        """Save the active tab, page, scroll offsets, and cursors."""
        stage_id = self._selected_stage_id
        if stage_id is None:
            return
        position = self._positions.setdefault(stage_id, StagePosition(self._active_tab))
        position.tab = self._active_tab
        page = self.query_one(DataView).current_page
        if page and page.stage_id == stage_id:
            position.page = page.page
            position.view = self.query_one(DataView).view
        for tab in ("data-tab", "sql-tab", "metrics-tab", "schema-tab"):
            if tab in self._tab_loaders:
                continue
            panel = self.query_one(f"#{tab}").query_one(
                "DataTable, SQLView, MetricsView"
            )
            position.offsets[tab] = panel.scroll_offset
            if isinstance(panel, DataTable):
                position.cursors[tab] = panel.cursor_coordinate

    def _load_active_tab(self) -> None:
        """Load the active tab's content and restore its scroll position."""
        tab = self._active_tab
        if load := self._tab_loaders.pop(tab, None):
            load()
            stage_id = self._selected_stage_id
            position = self._positions.get(stage_id) if stage_id is not None else None
            if not position or tab not in position.offsets:
                return
            panel = self.query_one(f"#{tab}").query_one(
                "DataTable, SQLView, MetricsView"
            )
            if isinstance(panel, DataTable):
                panel.cursor_coordinate = position.cursors[tab]
            offset = position.offsets[tab]

            def restore() -> None:
                """Restore the saved scroll offset if the stage and tab match."""
                if (
                    self.is_running
                    and panel.is_mounted
                    and self._selected_stage_id == stage_id
                    and self._active_tab == tab
                ):
                    panel.scroll_to(*offset, animate=False, force=True)

            self.call_after_refresh(restore)

    def on_tabbed_content_tab_activated(self) -> None:
        """Load tab content and refresh the status bar on tab switch."""
        self._load_active_tab()
        self._update_status()

    def _show_tab(self, tab_id: str) -> None:
        """Switch to the given inspector tab and focus it if inspecting."""
        inspecting = not self.query_one(StageNavigator).has_focus
        self.query_one("#inspector", TabbedContent).active = tab_id
        if (
            self.default_screen.has_class("narrow")
            and self.query_one("#sidebar").display
        ):
            self.action_toggle_sidebar()
        elif inspecting:
            self.call_after_refresh(self._focus_inspector)

    def action_find_stage(self, number: bool) -> None:
        """Open the stage search or jump-by-number modal."""
        result = self._debugger.result if self._debugger else None
        if not result:
            return
        navigator = self.query_one(StageNavigator)
        choices = {
            stage.id: f"{stage.id:02d}  {navigator.stage_title(stage.id)}  "
            f"{stage.operation.value}  {stage.scope or stage.cte_name or ''}"
            for stage in result.plan
        }

        def jump(stage_id: int | None) -> None:
            """Reveal the chosen stage in the navigator."""
            current = self._debugger.result if self._debugger else None
            if (
                stage_id is not None
                and current is not None
                and any(stage.id == stage_id for stage in current.plan)
            ):
                navigator.reveal(stage_id)

        prompt = "Stage number" if number else "Find stage, operation, table or CTE"
        self.push_screen(FindScreen(prompt, choices, number=number), jump)

    def on_edit_sql_screen_highlighting_changed(
        self, event: EditSqlScreen.HighlightingChanged
    ) -> None:
        """Persist the user's SQL syntax highlighting preference."""
        self._preferences = replace(
            self._preferences, syntax_highlighting=event.enabled
        )
        with suppress(OSError):
            self._preferences.save()

    def action_edit_sql(self) -> None:
        """Open the SQL Edit & Fork scratchpad and compare changes against baseline."""
        debugger = self._debugger
        result = debugger.result if debugger is not None else None
        if debugger is None or result is None or self._job is not None:
            return
        baseline_sql = result.original_sql

        def on_submitted(edited_sql: str | None) -> None:
            if edited_sql is None or edited_sql.strip() == baseline_sql.strip():
                return
            if not self._fork_history or self._fork_history[-1] != edited_sql:
                self._fork_history.append(edited_sql)
                if len(self._fork_history) > 20:
                    del self._fork_history[:-20]

            def run_diff() -> Callable[[], None]:
                try:
                    diff = diff_with_debugger(debugger, baseline_sql, edited_sql)
                except Exception:
                    debugger.run(baseline_sql, verify=False)
                    raise

                def on_choice(adopt: bool | None) -> None:
                    if adopt:
                        self.load_execution()
                        self.notify("Adopted forked SQL")
                        return

                    def restore_baseline() -> Callable[[], None]:
                        debugger.run(baseline_sql, verify=False)
                        return self.load_execution

                    self._start_job("Restoring baseline", restore_baseline)

                def show_diff() -> None:
                    self.push_screen(
                        ForkDiffScreen(
                            diff,
                            baseline_sql=baseline_sql,
                            fork_sql=edited_sql,
                        ),
                        on_choice,
                    )

                return show_diff

            self._start_job("Comparing fork", run_diff)

        self.push_screen(
            EditSqlScreen(
                baseline_sql,
                syntax_highlighting=self._preferences.syntax_highlighting,
                history=tuple(self._fork_history),
            ),
            on_submitted,
        )

    def action_step(self, delta: int) -> None:
        """Move the stage selection by a relative step."""
        navigator = self.query_one(StageNavigator)
        current = navigator.selected_stage_id or self._selected_stage_id
        result = self._debugger.result if self._debugger else None
        if current and result and 1 <= current + delta <= len(result.plan):
            navigator.reveal(current + delta)

    def _focus_inspector(self) -> None:
        """Focus the active inspector tab's primary widget."""
        if not self.is_running or not self.query("#inspector"):
            return
        self.query_one(f"#{self._active_tab}").query_one(
            "DataTable, SQLView, MetricsView"
        ).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Focus the inspector when a stage is explicitly selected."""
        if (
            isinstance(event.option_list, StageNavigator)
            and event.option_id
            and event.option_id.isdecimal()
        ):
            if self.default_screen.has_class("narrow"):
                self.action_toggle_sidebar()
            else:
                self._focus_inspector()

    def action_focus_stages(self) -> None:
        """Show the sidebar and focus the stage navigator."""
        self.query_one("#sidebar").display = True
        self.query_one(StageNavigator).focus()
        self._update_status()

    def action_toggle_sidebar(self) -> None:
        """Toggle sidebar visibility and update focus."""
        sidebar = self.query_one("#sidebar")
        if sidebar.display:
            sidebar.display = False
            self._focus_inspector()
            self._update_status()
        else:
            self.action_focus_stages()

    def action_show_data(self) -> None:
        """Switch to the Data inspector tab."""
        self._show_tab("data-tab")

    def action_show_sql(self) -> None:
        """Switch to the SQL inspector tab."""
        self._show_tab("sql-tab")

    def action_show_metrics(self) -> None:
        """Switch to the Metrics inspector tab."""
        self._show_tab("metrics-tab")

    def action_show_schema(self) -> None:
        """Switch to the Schema inspector tab."""
        self._show_tab("schema-tab")

    def action_next_page(self) -> None:
        """Request the next page of data."""
        if self._active_tab == "data-tab":
            self.query_one(DataView).request_next_page()

    def action_show_help(self) -> None:
        """Open the keyboard shortcuts help modal."""
        self.push_screen(HelpScreen())

    def action_settings(self) -> None:
        """Open the settings modal."""
        self.push_screen(SettingsScreen())

    def action_previous_page(self) -> None:
        """Request the previous page of data."""
        if self._active_tab == "data-tab":
            self.query_one(DataView).request_previous_page()

    def _notify_error(self, title: str, error: Exception) -> None:
        """Display a recoverable error without closing the application."""
        self.notify(str(error), title=title, severity="error", timeout=5)

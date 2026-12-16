from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, OptionList, Static, TabbedContent, TabPane

from replay.debugger import Debugger
from replay.exceptions import ReplayError
from replay.tui.screens import HelpScreen
from replay.tui.widgets import (
    DataView,
    MetricsView,
    SchemaView,
    SQLView,
    StageNavigator,
)


class ReplayApp(App[None]):
    """Interactive SQL pipeline debugger."""

    TITLE = "Replay"
    SUB_TITLE = "SQL Pipeline Debugger"
    CSS_PATH = "app.tcss"

    BINDINGS = [
        Binding("s", "focus_stages", "Stages"),
        Binding("1", "show_data", "Data"),
        Binding("2", "show_sql", "SQL"),
        Binding("3", "show_metrics", "Metrics"),
        Binding("4", "show_schema", "Schema"),
        Binding("p", "previous_page", "Prev"),
        Binding("n", "next_page", "Next"),
        Binding("q", "quit", "Quit"),
        Binding("?", "show_help", "Help"),
    ]

    def __init__(
        self,
        debugger: Debugger | None = None,
        *,
        page_size: int = 100,
    ) -> None:
        super().__init__()
        if page_size <= 0:
            raise ValueError("Page size must be positive")
        self._debugger = debugger
        self._page_size = page_size
        self._selected_stage_id: int | None = None

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def selected_stage_id(self) -> int | None:
        return self._selected_stage_id

    @property
    def _active_tab(self) -> str:
        return self.query_one("#inspector", TabbedContent).active

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="workspace"):
            with Vertical(id="sidebar"):
                yield Static("Pipeline Stages", id="sidebar-title")
                yield StageNavigator(id="stage-list")
            with Vertical(id="main"):
                yield Static("No stage selected", id="stage-title")
                with TabbedContent(id="inspector"):
                    with TabPane("Data", id="data-tab"):
                        yield DataView(id="data-view")
                    with TabPane("SQL", id="sql-tab"):
                        yield SQLView(id="sql-view")
                    with TabPane("Metrics", id="metrics-tab"):
                        yield MetricsView(id="metrics-view")
                    with TabPane("Schema", id="schema-tab"):
                        yield SchemaView(id="schema-view")
        yield Static("No execution loaded", id="status-bar")
        yield Footer()

    def on_mount(self) -> None:
        self.load_execution()
        self.query_one(StageNavigator).focus()

    def load_execution(self) -> None:
        """Load the debugger's most recent execution."""
        navigator = self.query_one(StageNavigator)
        self._selected_stage_id = None
        if self._debugger is None:
            navigator.load(())
            self._clear_inspector()
            self._update_status()
            return
        result = self._debugger.result
        if result is None or not result.stages:
            navigator.load(())
            self._clear_inspector()
            self._update_status()
            return
        navigator.load(result.stages)
        self.select_stage(result.stages[0].stage.id)
        self._update_status()

    def select_stage(self, stage_id: int) -> None:
        """Select a stage and refresh all inspector widgets."""
        debugger = self._debugger
        if debugger is None:
            return
        result = debugger.result
        if result is None:
            return
        current = debugger.get_stage(stage_id)
        stage_index = next(
            index
            for index, stage in enumerate(result.stages)
            if stage.stage.id == stage_id
        )
        previous = result.stages[stage_index - 1] if stage_index > 0 else None
        page = debugger.page(
            stage_id,
            page=1,
            page_size=self._page_size,
        )
        schema = debugger.schema(stage_id)
        self._selected_stage_id = stage_id
        navigator = self.query_one(StageNavigator)
        navigator.reveal(stage_id)

        title = Text()

        title.append(f"{stage_id:02d}", style="bold cyan")
        title.append(" · ", style="dim")
        if current.stage.cte_name:
            title.append(current.stage.cte_name + "  /  ", style="cyan")
        title.append(navigator.stage_title(stage_id), style="bold")
        title.append(" · ", style="dim")
        title.append(f"{current.row_count:,} rows")
        title.append(" · ", style="dim")
        title.append(f"{len(current.columns):,} columns")

        self.query_one("#stage-title", Static).update(title)
        self.query_one(DataView).load(page)
        self.query_one(SQLView).load(
            current.stage, previous.stage if previous else None
        )
        self.query_one(MetricsView).load(current, previous, debugger=debugger)
        self.query_one(SchemaView).load(schema)
        self._update_status()

    def load_page(self, page: int) -> None:
        """Load a different page of the selected stage."""
        debugger = self._debugger
        stage_id = self._selected_stage_id
        if debugger is None or stage_id is None:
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
        if stage_id is None:
            return
        if stage_id == self._selected_stage_id:
            return

        try:
            self.select_stage(stage_id)
        except ReplayError as exc:
            self._notify_error("Stage selection failed", exc)

            if self._selected_stage_id is not None:
                navigator.reveal(self._selected_stage_id)

    def on_data_view_page_requested(
        self,
        event: DataView.PageRequested,
    ) -> None:
        """Handle pagination requests from the data widget."""
        try:
            self.load_page(event.page)
        except (ReplayError, ValueError) as exc:
            self._notify_error("Pagination failed", exc)

    def _clear_inspector(self) -> None:
        """Reset the inspector to its empty state."""
        self._selected_stage_id = None
        self.query_one("#stage-title", Static).update("No stage selected")
        self.query_one(DataView).clear()
        self.query_one(SQLView).clear()
        self.query_one(MetricsView).clear()
        self.query_one(SchemaView).clear()

    def _update_status(self) -> None:
        """Display execution and equivalence verification status."""

        status = self.query_one("#status-bar", Static)
        debugger = self._debugger

        if debugger is None or debugger.result is None:
            status.update("No execution loaded")
            return

        result = debugger.result
        content = Text()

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

        status.update(content)

    def _show_tab(self, tab_id: str) -> None:
        self.query_one("#inspector", TabbedContent).active = tab_id

    def action_focus_stages(self) -> None:
        self.query_one(StageNavigator).focus()

    def action_show_data(self) -> None:
        self._show_tab("data-tab")

    def action_show_sql(self) -> None:
        self._show_tab("sql-tab")

    def action_show_metrics(self) -> None:
        self._show_tab("metrics-tab")

    def action_show_schema(self) -> None:
        self._show_tab("schema-tab")

    def action_next_page(self) -> None:
        if self._active_tab == "data-tab":
            self.query_one(DataView).request_next_page()

    def action_show_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_previous_page(self) -> None:
        if self._active_tab == "data-tab":
            self.query_one(DataView).request_previous_page()

    def _notify_error(self, title: str, error: Exception) -> None:
        """Display a recoverable error without closing the application."""

        self.notify(str(error), title=title, severity="error", timeout=5)

"""Live preparation view for remote debugging."""

from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from threading import Event, Lock
from time import monotonic

from rich.filesize import decimal
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.events import Resize
from textual.widgets import Footer, Header, Static

from replay.connectors import (
    ExtractionCancelledError,
    ExtractionProgress,
    ExtractionStatus,
    TableReference,
)
from replay.exceptions import ReplayError
from replay.tui.screens.settings import Settings


def _bar(width: int, percentage: float | None, elapsed: float, color: str) -> Text:
    """Sweep a highlight across the track when the row count is unknown."""
    width = max(1, width)
    if percentage is None:
        span = min(width, max(3, width // 5))
        start = round((width - span) * (1 - abs(elapsed % 2 - 1)))
    else:
        start = 0
        span = int(width * percentage / 100)
    bar = Text("─" * start, style="dim")
    bar.append("━" * span, style=f"bold not dim {color}")
    bar.append("─" * (width - start - span))
    if percentage is not None:
        bar.append(f" {int(percentage):3}%", style=f"not dim {color}")
    return bar


def _row(left: Text, right: str, width: int) -> Text:
    """Align a right-hand label with the left text within width."""
    gap = width - left.cell_len - Text(right).cell_len
    left.append(" " * gap if gap > 0 else "\n   ")
    left.append(right, style="not bold")
    return left


class Preparation:
    """Keep only the latest event per table, even for fast concurrent producers."""

    def __init__(self, tables: Iterable[TableReference]) -> None:
        """Initialize thread-safe progress tracking for tables."""
        self.cancel = Event()
        self._lock = Lock()
        self._events = {
            t: ExtractionProgress(t, ExtractionStatus.PENDING) for t in tables
        }
        self._phase = "Connecting to Teradata"

    def update(self, event: ExtractionProgress) -> None:
        """Record the latest progress event for a table."""
        with self._lock:
            self._events[event.table] = event

    def phase(self, label: str) -> None:
        """Update the current preparation phase label."""
        self.check()
        with self._lock:
            self._phase = label

    def check(self) -> None:
        """Raise ExtractionCancelledError if cancellation was requested."""
        if self.cancel.is_set():
            raise ExtractionCancelledError("Preparation cancelled")

    def snapshot(self) -> tuple[str, tuple[ExtractionProgress, ...]]:
        """Return the current phase and table progress events."""
        with self._lock:
            return self._phase, tuple(self._events.values())


class ExtractionApp(App[bool]):
    TITLE = "Replay"
    SUB_TITLE = "SQL Pipeline Debugger"
    BINDINGS = [
        Binding("escape", "cancel", "Cancel / Close", priority=True),
        Binding("ctrl+c,q", "cancel", "Cancel", show=False, priority=True),
    ]
    CSS = """
    Screen { align: center middle; }
    #transfer { width: 100%; max-width: 94; height: auto; max-height: 100%; border: round $primary; }
    #phase { padding: 1 2 0 2; text-style: bold; background: $panel; }
    #tables { padding: 0 2 1 2; height: auto; max-height: 65vh; }
    #transfer.compact { height: 1fr; }
    #transfer.compact #tables { height: 1fr; max-height: 100%; padding: 0 1; }
    #transfer.compact #phase, #transfer.compact #summary { padding: 0 1; }
    .source { height: auto; margin-top: 1; }
    #summary { padding: 0 2 1 2; height: auto; background: $panel; }
    #failure { color: $error; padding: 0 2; height: auto; }
    """

    def __init__(self, state: Preparation, job: Callable[[], None]) -> None:
        """Initialize the live extraction progress app."""
        super().__init__()
        self.state = state
        self.job = job
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.preparation_task: Future[None] | None = None
        self.failed = False
        self.started = monotonic()

    def compose(self) -> ComposeResult:
        """Compose the progress header, table list, and footer."""
        yield Header()
        with Vertical(id="transfer"):
            yield Static("Preparing execution", id="phase", markup=False)
            yield Static("", id="summary")
            with VerticalScroll(id="tables"):
                for i, event in enumerate(self.state.snapshot()[1]):
                    yield Static(
                        event.table.qualified_name,
                        markup=False,
                        classes="source",
                        id=f"source-{i}",
                    )
            yield Static("", id="failure", markup=False)
        yield Footer()

    def on_resize(self, event: Resize) -> None:
        """Toggle compact layout for small terminals or many tables."""
        if not self.query("#transfer"):
            return
        compact = (
            event.size.height < 22
            or event.size.width < 70
            or len(self.state.snapshot()[1]) > 3
        )
        self.query_one("#transfer").set_class(compact, "compact")

    def on_mount(self) -> None:
        """Apply theme, start the background job, and schedule refreshes."""
        theme = Settings.load().theme
        if theme in self.available_themes:
            self.theme = theme
        self.preparation_task = self.pool.submit(self.job)
        self._timer = self.set_interval(0.1, self.refresh_progress)

    def on_unmount(self) -> None:
        """Cancel any running job and shut down the worker pool."""
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        if self.preparation_task is not None and not self.preparation_task.done():
            self.state.cancel.set()
            wait([self.preparation_task], timeout=5.0)
        wait_for_worker = self.preparation_task is None or self.preparation_task.done()
        self.pool.shutdown(wait=wait_for_worker, cancel_futures=True)

    def action_cancel(self) -> None:
        """Request cancellation or close a failed extraction view."""
        if self.failed:
            self.exit(False)
        else:
            self.state.cancel.set()

    def _format_event(
        self, event: ExtractionProgress, spinner: str, elapsed: float, width: int
    ) -> Text:
        """Format a single table's progress row and optional transfer bar."""
        status = event.status
        symbol, color = {
            ExtractionStatus.COMPLETE: ("✓", "green"),
            ExtractionStatus.PENDING: ("○", "dim"),
            ExtractionStatus.FAILED: ("×", "red"),
            ExtractionStatus.CANCELLED: ("–", "yellow"),
        }.get(status, (spinner, "cyan"))
        label = Text(f"{symbol}  {event.table.qualified_name}", style=f"bold {color}")
        if status == ExtractionStatus.COMPLETE:
            detail = f"{event.rows_fetched:,} rows  ·  {decimal(event.bytes_written)}  ·  {event.elapsed_seconds:.1f}s  100%"
        elif status == ExtractionStatus.EXTRACTING:
            detail = (
                f"{event.rows_fetched / event.elapsed_seconds:,.0f} rows/s avg"
                if event.elapsed_seconds > 0 and event.rows_fetched
                else "Downloading"
            )
        else:
            detail = status.value.capitalize()
        line = _row(label, detail, width)
        if status == ExtractionStatus.EXTRACTING:
            line.append("\n   ")
            line.append_text(
                _bar(
                    width - (8 if event.percentage is not None else 3),
                    event.percentage,
                    elapsed,
                    color,
                )
            )
            batches = "batch" if event.batches_fetched == 1 else "batches"
            line.append(
                f"\n   {event.rows_fetched:,} rows · {event.batches_fetched:,} {batches} · {decimal(event.bytes_written)} · {event.elapsed_seconds:.1f}s",
                style="not bold",
            )
        return line

    def refresh_progress(self) -> None:
        """Redraw table progress and exit or display errors on completion."""
        if (
            self.failed
            or self.preparation_task is None
            or not self.is_running
            or not self.query("#phase")
        ):
            return
        raw_phase, events = self.state.snapshot()
        elapsed = monotonic() - self.started
        spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(elapsed * 10) % 10]
        phase = (
            "Cancelling · waiting for active operations"
            if self.state.cancel.is_set()
            else raw_phase
        )
        heading = self.query_one("#phase", Static)
        heading.update(
            _row(
                Text(f"{spinner}  {phase}"),
                f"{int(elapsed) // 60:02}:{int(elapsed) % 60:02}",
                heading.content_size.width,
            )
        )

        complete = sum(e.status == ExtractionStatus.COMPLETE for e in events)
        for i, event in enumerate(events):
            widget = self.query_one(f"#source-{i}", Static)
            widget.update(
                self._format_event(event, spinner, elapsed, widget.content_size.width)
            )
        summary = self.query_one("#summary", Static)
        overall = _row(
            Text(f"{complete}/{len(events)} tables complete"),
            f"{sum(e.rows_fetched for e in events):,} rows  ·  {decimal(sum(e.bytes_written for e in events))}",
            summary.content_size.width,
        )
        overall.append("\n")
        overall.append_text(
            _bar(
                summary.content_size.width - 5,
                100 * complete / max(1, len(events)),
                elapsed,
                "green" if complete == len(events) else "cyan",
            )
        )
        summary.update(overall)
        if not self.preparation_task.done():
            return
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        error = self.preparation_task.exception()
        if isinstance(error, ExtractionCancelledError) or (
            not error and self.state.cancel.is_set()
        ):
            self.exit(False)
            return
        if error:
            self.failed = True
            self.query_one("#transfer").add_class("compact")
            self.query_one("#phase", Static).update(f"Failed while {raw_phase.lower()}")
            self.query_one("#failure", Static).update(
                str(error)
                if isinstance(error, ReplayError)
                else "Preparation failed. Press Esc to close."
            )
            return
        self.exit(True)

    def prepare(self) -> None:
        """Run the progress UI until preparation completes or is cancelled."""
        success = self.run()
        if self.preparation_task is not None:
            self.preparation_task.result()
        if not success:
            raise ExtractionCancelledError("Preparation cancelled")

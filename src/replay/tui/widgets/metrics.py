from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Static

from replay.debugger import Debugger
from replay.metrics import Report, percent
from replay.models import Operation, StageResult
from replay.tui.widgets.stages import describe_stage


class MetricsView(VerticalScroll):
    """Overview and opt-in reports for the selected stage."""

    class Requested(Message):
        def __init__(self, stage_id: int, mode: str) -> None:
            super().__init__()
            self.stage_id = stage_id
            self.mode = mode

    current: StageResult | None = None
    previous: StageResult | None = None
    _debugger: Debugger | None = None

    @property
    def row_delta(self) -> int | None:
        if self.current and self.previous:
            return self.current.row_count - self.previous.row_count
        return None

    @property
    def row_change_percent(self) -> float | None:
        delta = self.row_delta
        if delta is None or not self.previous or not self.previous.row_count:
            return None
        return delta / self.previous.row_count * 100

    @property
    def column_delta(self) -> int | None:
        if self.current and self.previous:
            return len(self.current.columns) - len(self.previous.columns)
        return None

    def compose(self) -> ComposeResult:
        with Horizontal(id="metrics-menu"):
            for name in (
                "Overview",
                "Details",
                "Size",
                "Columns",
                "Profile",
                "Pipeline",
            ):
                yield Button(name, id="metrics-" + name.lower(), compact=True)
        yield Static("No stage selected", id="metrics-content", markup=False)

    def load(
        self,
        current: StageResult,
        previous: StageResult | None = None,
        *,
        debugger: Debugger | None = None,
    ) -> None:
        self.current = current
        self.previous = None if current.stage.starts_branch else previous
        self._debugger = debugger
        details = self.query_one("#metrics-details", Button)
        details.label = {
            Operation.JOIN: "Matches",
            Operation.FILTER: "Filters",
            Operation.AGGREGATE: "Groups",
        }.get(current.stage.operation, "Details")
        details.display = current.stage.operation in (
            Operation.JOIN,
            Operation.FILTER,
            Operation.AGGREGATE,
        )
        details.tooltip = "Calculate stage diagnostics"
        self.query_one(
            "#metrics-size", Button
        ).tooltip = "Scan the output to estimate Arrow size"
        self.query_one(
            "#metrics-columns", Button
        ).tooltip = "Profile values and missing data in each column"
        self.query_one(
            "#metrics-profile", Button
        ).tooltip = "Run this stage again to rank DuckDB operators by time"
        self._show("overview")

    def clear(self) -> None:
        self.current = self.previous = self._debugger = None
        self.query_one("#metrics-content", Static).update("No stage selected")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id:
            self._show(event.button.id.removeprefix("metrics-"))

    def _overview(
        self, current: StageResult, stages: tuple[StageResult, ...], total: float
    ) -> Report:
        rows = current.row_count
        ms = current.execution_time_ms
        report = [("", "ROW IMPACT")]
        if self.previous:
            before = self.previous.row_count
            delta = rows - before
            report.extend(
                [
                    ("Input rows", f"{before:,}"),
                    ("Output rows", f"{rows:,}"),
                    (
                        "Net row change",
                        f"{delta:+,} ({delta / before:+.2%})"
                        if before
                        else f"{delta:+,}",
                    ),
                    (
                        "Retention"
                        if current.stage.operation
                        in (
                            Operation.FILTER,
                            Operation.QUALIFY,
                            Operation.HAVING,
                            Operation.DISTINCT,
                        )
                        else "Output / input",
                        percent(rows, before),
                    ),
                    ("Expansion", f"{rows / before:.3f}x" if before else "N/A"),
                    ("Column change", f"{self.column_delta:+d}"),
                ]
            )
            # A skipped branch start must never borrow a different branch's count.
            baseline = None
            expected = current.stage.id
            for item in reversed(stages):
                if item.stage.id > expected:
                    continue
                if item.stage.id != expected:
                    break
                if item.stage.starts_branch:
                    baseline = item.row_count
                    break
                expected -= 1
            if baseline is not None:
                report.append(("Output / branch start", percent(rows, baseline)))
        else:
            report.append(("Output rows", f"{rows:,}"))
        elapsed = sum(
            s.execution_time_ms for s in stages if s.stage.id <= current.stage.id
        )
        report.extend(
            [
                ("Output columns", f"{len(current.columns):,}"),
                ("Output table", current.stage.output_table),
                ("", "PERFORMANCE"),
                ("Stage query", f"{ms:,.3f} ms"),
                ("Time through stage", f"{elapsed:,.3f} ms"),
                ("Pipeline share", percent(ms, total)),
                ("Output rows/sec", f"{rows * 1000 / ms:,.0f}" if ms else "N/A"),
            ]
        )
        return tuple(report)

    def _show(self, mode: str) -> None:
        current = self.current
        if current is None:
            return
        for button in self.query(Button):
            button.variant = "primary" if button.id == "metrics-" + mode else "default"
        content = Text()
        result = self._debugger.result if self._debugger else None
        stages = result.stages if result else (current,)
        partial = result is not None and len(stages) < len(result.plan)
        total = sum(s.execution_time_ms for s in stages)
        report: Report = ()
        if mode == "pipeline":
            if partial:
                content.append("Loaded stages only\n", style="yellow")
            content.append(f"PIPELINE  /  {total:,.3f} ms\n", style="bold cyan")
            for item in stages:
                ms = item.execution_time_ms
                scope = f"{item.stage.cte_name} / " if item.stage.cte_name else ""
                content.append(
                    f"\n{item.stage.id:02d}  {scope}{describe_stage(item.stage)}\n",
                    style="bold cyan",
                )
                share = ms / total if total else 0
                content.append("█" * round(share * 20), style="green")
                content.append(
                    f"  {ms:,.3f} ms   {percent(ms, total)}   {item.row_count:,} rows\n"
                )
        elif mode == "overview":
            report = self._overview(current, stages, total)
            if partial:
                content.append(
                    "Timings and shares cover loaded stages only.\n", style="yellow"
                )
        elif self._debugger:
            self.post_message(self.Requested(current.stage.id, mode))
            return
        self.show_report(mode, report, content)

    def show_report(
        self, mode: str, report: Report, content: Text | None = None
    ) -> None:
        if content is None:
            content = Text()
        for label, value in report:
            if label:
                content.append(f"{label:<22}", style="dim")
                content.append(f"{value}\n", style="bold")
            else:
                content.append(
                    ("\n" if content else "") + f"{value}\n", style="bold cyan"
                )
        if mode in ("pipeline", "overview"):
            content.append(
                "\nTimes include repeated work in cumulative queries. Extraction and verification are excluded.",
                style="dim",
            )
        self.query_one("#metrics-content", Static).update(content)
        self.scroll_home(animate=False)

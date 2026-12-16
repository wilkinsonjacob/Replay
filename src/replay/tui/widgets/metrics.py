from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Static

from replay.debugger import Debugger
from replay.exceptions import InspectionError
from replay.metrics import Report, percent
from replay.models import Operation, StageResult
from replay.tui.widgets.stages import describe_stage


class MetricsView(VerticalScroll):
    """Overview and opt-in reports for the selected stage."""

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
            for name in ("Overview", "Details", "Columns", "Pipeline"):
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
                    ("Net added / removed", f"{max(delta, 0):,} / {max(-delta, 0):,}"),
                    (
                        "Row change",
                        f"{delta:+,} ({delta / before:+.2%})"
                        if before
                        else f"{delta:+,}",
                    ),
                    (
                        "Retention"
                        if current.stage.operation == Operation.FILTER
                        else "Output / input",
                        percent(rows, before),
                    ),
                    ("Expansion", f"{rows / before:.3f}x" if before else "N/A"),
                    ("Column change", f"{self.column_delta:+d}"),
                ]
            )
            baseline = next(
                (
                    s.row_count
                    for s in reversed(stages)
                    if s.stage.id <= current.stage.id and s.stage.starts_branch
                ),
                None,
            )
            if baseline is not None:
                report.append(("Output / scan", percent(rows, baseline)))
        elapsed = sum(
            s.execution_time_ms for s in stages if s.stage.id <= current.stage.id
        )
        report.extend(
            [
                ("Output rows", f"{rows:,}"),
                ("Output columns", f"{len(current.columns):,}"),
                ("Output table", current.stage.output_table),
                ("", "PERFORMANCE"),
                ("Stage query", f"{ms:,.3f} ms"),
                ("Elapsed stage sum", f"{elapsed:,.3f} ms"),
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
        total = sum(s.execution_time_ms for s in stages)
        report: Report = ()
        if mode == "pipeline":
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
        elif self._debugger:
            try:
                report = self._debugger.diagnostics(
                    current.stage.id, columns=mode == "columns"
                )
            except InspectionError as exc:
                content.append(str(exc))
        for label, value in report:
            if label:
                content.append(f"{label:<22}", style="dim")
                content.append(f"{value}\n", style="bold")
            else:
                content.append(f"\n{value}\n", style="bold cyan")
        if mode in ("pipeline", "overview"):
            content.append(
                "\nTimes include repeated work in cumulative queries. Extraction and verification are excluded.",
                style="dim",
            )
        self.query_one("#metrics-content", Static).update(content)
        self.scroll_home(animate=False)

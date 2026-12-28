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
        """Request for an async stage metrics report."""

        def __init__(self, stage_id: int, mode: str) -> None:
            """Initialize a metrics report request."""
            super().__init__()
            self.stage_id = stage_id
            self.mode = mode

    class DrillDownRequested(Message):
        """Request to inspect culprit rows behind a stage diagnostic count."""

        def __init__(self, stage_id: int, kind: str) -> None:
            """Initialize a culprit-row drill-down request."""
            super().__init__()
            self.stage_id = stage_id
            self.kind = kind

    current: StageResult | None = None
    previous: StageResult | None = None
    _debugger: Debugger | None = None
    _profile: Report = ()

    @property
    def row_delta(self) -> int | None:
        """Return the row count change from the previous stage."""
        if self.current and self.previous:
            return self.current.row_count - self.previous.row_count
        return None

    @property
    def row_change_percent(self) -> float | None:
        """Return the percentage row count change from the previous stage."""
        delta = self.row_delta
        if delta is None or not self.previous or not self.previous.row_count:
            return None
        return delta / self.previous.row_count * 100

    @property
    def column_delta(self) -> int | None:
        """Return the column count change from the previous stage."""
        if self.current and self.previous:
            return len(self.current.columns) - len(self.previous.columns)
        return None

    def compose(self) -> ComposeResult:
        """Compose the report mode buttons and content area."""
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
        with Horizontal(id="metrics-actions"):
            yield Button(
                "Show unmatched left",
                id="drill-unmatched_left",
                compact=True,
                variant="warning",
            )
            yield Button(
                "Show duplicate keys",
                id="drill-fanout",
                compact=True,
                variant="warning",
            )
            yield Button(
                "Show removed rows",
                id="drill-removed_rows",
                compact=True,
                variant="warning",
            )
        yield Static("No stage selected", id="metrics-content", markup=False)

    def load(
        self,
        current: StageResult,
        previous: StageResult | None = None,
        *,
        debugger: Debugger | None = None,
    ) -> None:
        """Load stage metrics and display the overview report."""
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
        ).tooltip = "Rank operators by time. Reruns this stage unless already profiled."
        self._show("overview")

    def clear(self) -> None:
        """Reset the metrics view to its empty state."""
        self.current = self.previous = self._debugger = None
        self._profile = ()
        if self.query("#metrics-actions"):
            self.query_one("#metrics-actions").display = False
        self.query_one("#metrics-content", Static).update("No stage selected")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Switch the active report or trigger a culprit-row drill-down."""
        event.stop()
        if not event.button.id:
            return
        if event.button.id.startswith("drill-"):
            if self.current is not None:
                kind = event.button.id.removeprefix("drill-")
                self.post_message(self.DrillDownRequested(self.current.stage.id, kind))
            return
        self._show(event.button.id.removeprefix("metrics-"))

    def _overview(
        self, current: StageResult, stages: tuple[StageResult, ...], total: float
    ) -> Report:
        """Build the overview report for the current stage."""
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
        """Render a built-in report or request an async report from the debugger."""
        current = self.current
        if current is None:
            return
        for button in self.query_one("#metrics-menu").query(Button):
            button.variant = "primary" if button.id == "metrics-" + mode else "default"
        if self.query("#metrics-actions"):
            self.query_one("#metrics-actions").display = False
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

    @staticmethod
    def _parse_count(value: str | None) -> int:
        """Parse a comma-formatted count from a diagnostic report, returning 0 if N/A."""
        if value is None:
            return 0
        try:
            return int(value.replace(",", ""))
        except ValueError:
            return 0

    def _update_actions(self, mode: str, report: Report) -> None:
        """Toggle culprit-row drill-down buttons for JOIN and FILTER detail reports."""
        if not self.is_mounted or not self.query("#metrics-actions"):
            return
        bar = self.query_one("#metrics-actions")
        unmatched_btn = self.query_one("#drill-unmatched_left", Button)
        fanout_btn = self.query_one("#drill-fanout", Button)
        removed_btn = self.query_one("#drill-removed_rows", Button)
        unmatched_btn.display = fanout_btn.display = removed_btn.display = False
        current = self.current
        if mode != "details" or current is None:
            bar.display = False
            return
        entries = dict(report)
        if current.stage.operation == Operation.JOIN:
            unmatched = self._parse_count(entries.get("Unmatched left"))
            duplicates = self._parse_count(entries.get("Duplicate right keys"))
            if unmatched > 0:
                unmatched_btn.label = f"Show unmatched left ({unmatched:,})"
                unmatched_btn.display = True
            if duplicates > 0:
                fanout_btn.label = f"Show duplicate keys ({duplicates:,})"
                fanout_btn.display = True
        elif current.stage.operation == Operation.FILTER and self.previous is not None:
            removed = self.previous.row_count - current.row_count
            if removed > 0:
                removed_btn.label = f"Show removed rows ({removed:,})"
                removed_btn.display = True
        bar.display = unmatched_btn.display or fanout_btn.display or removed_btn.display

    def show_report(
        self, mode: str, report: Report, content: Text | None = None
    ) -> None:
        """Display a generated report and scroll to the top."""
        self._profile = report if mode == "profile" else ()
        self._update_actions(mode, report)
        self._render_report(mode, report, content)
        self.scroll_home(animate=False)

    def on_resize(self) -> None:
        """Reflow the profile report when the widget is resized."""
        if self._profile:
            self._render_report("profile", self._profile)

    def _render_report(
        self, mode: str, report: Report, content: Text | None = None
    ) -> None:
        """Format and render report entries into the content widget."""
        if not self.is_mounted or not self.query("#metrics-content"):
            return
        if content is None:
            content = Text()
        target = self.query_one("#metrics-content", Static)
        width = target.content_size.width
        if mode == "profile":
            content.append("STAGE PROFILE\n", style="bold cyan")
            content.append(
                "Stage rerun excludes writing output. Operator times can overlap.\n\n",
                style="dim",
            )
        for index, (label, value) in enumerate(report):
            if mode == "profile" and label[:1].isdigit():
                bar, _, numbers = value.partition("  ")
                elapsed, _, rows = numbers.partition(" · ")
                if width >= max(len(label) + 2, 26) + len(value):
                    content.append(f"{label:<26}", style="bold")
                else:
                    content.append(f"\n{label}\n", style="bold")
                # Separate adjacent bars even when they occupy the full cell height.
                content.append(
                    bar.rstrip("─"), style="green" if index % 2 else "dim green"
                )
                content.append("─" * bar.count("─"), style="dim")
                content.append(f"  {elapsed}", style="bold")
                content.append((" · " if len(value) <= width else "\n") + rows + "\n")
            elif label:
                content.append(
                    f"{label:<18}" if mode == "profile" else f"{label:<22}", style="dim"
                )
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
        target.update(content)

from difflib import SequenceMatcher

import sqlglot
from rich.syntax import Syntax
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Static

from replay.models import Operation, Stage


def _format_sql(sql: str) -> str:
    """Format SQL for display using DuckDB syntax."""
    try:
        return sqlglot.parse_one(sql, read="duckdb").sql(dialect="duckdb", pretty=True)
    except SqlglotError:
        return sql


def _block_lines(formatted: str, operation: Operation) -> set[int]:
    """Find the new query outside earlier WITH definitions and derived inputs."""
    try:
        tokens = sqlglot.tokenize(formatted, dialect="duckdb")
    except SqlglotError:
        return set()
    depth = 0
    started = False
    changed: set[int] = set()
    for token in tokens:
        kind = token.token_type
        if kind == TokenType.R_PAREN:
            depth -= 1
        if not depth and kind == TokenType.SELECT:
            started = True
        if operation == Operation.UNION:
            # Both inputs have already been shown in their own stages.
            if not depth and kind == TokenType.UNION:
                changed.add(token.line)
        elif started and (not depth or operation != Operation.SCAN):
            changed.add(token.line)
        if kind == TokenType.L_PAREN:
            depth += 1
    return changed


class SQLView(VerticalScroll):
    """Syntax-highlighted SQL for a transformation stage."""

    def __init__(self, *, id: str | None = None) -> None:
        """Initialize the SQL view."""
        super().__init__(id=id)
        self._sql: str | None = None
        self._first_change = 1

    @property
    def sql(self) -> str | None:
        """Return the raw SQL of the loaded stage."""
        return self._sql

    def compose(self) -> ComposeResult:
        """Compose the SQL summary and syntax-highlighted content."""
        yield Static("", id="sql-summary", markup=False)
        yield Static("No stage selected", id="sql-content", markup=False)

    def load(self, stage: Stage, previous: Stage | None = None) -> None:
        """Load and highlight a stage's SQL against an optional previous stage."""
        self._sql = stage.sql
        formatted = _format_sql(stage.sql)
        lines = formatted.splitlines()
        changed: set[int] = set()
        if stage.starts_branch:
            changed = _block_lines(formatted, stage.operation)
            summary = "New query block"
            if stage.operation == Operation.UNION:
                summary = "Combine query blocks"
            if changed:
                summary += (
                    f"  ·  {len(changed)} new line{'s' if len(changed) != 1 else ''}"
                )
        elif previous:
            before = _format_sql(previous.sql).splitlines()
            diff = SequenceMatcher(None, before, lines, autojunk=False)
            ranges = []
            for tag, _, _, start, end in diff.get_opcodes():
                if tag in ("insert", "replace"):
                    changed.update(range(start + 1, end + 1))
                    ranges.append(
                        str(end) if end == start + 1 else f"{start + 1}–{end}"
                    )
            detail = "No added or modified lines"
            if ranges:
                detail = "Changed lines " + ", ".join(ranges)
            summary = f"vs stage {previous.id:02d}  ·  {detail}"
        else:
            summary = "Stage SQL"
        self.query_one("#sql-summary", Static).update(summary)
        syntax = Syntax(
            formatted,
            "sql",
            theme="monokai",
            line_numbers=True,
            highlight_lines=changed,
            word_wrap=True,
            background_color="default",
        )
        for number in changed:
            syntax.stylize_range(
                "bold on #154534", (number, 0), (number, len(lines[number - 1]))
            )
        self.query_one("#sql-content", Static).update(syntax)
        self._first_change = min(changed, default=1)
        self.call_after_refresh(self._reveal_change)

    def on_show(self) -> None:
        """Scroll to the first changed line when the view becomes visible."""
        self.call_after_refresh(self._reveal_change)

    def _reveal_change(self) -> None:
        """Scroll the view to reveal the first highlighted line."""
        if (
            not self.is_mounted
            or not self.app.is_running
            or not self.query("#sql-content")
        ):
            return
        # Wrapped SQL can occupy many more screen rows than source lines.
        content = self.query_one("#sql-content", Static)
        target = self._first_change - 1
        if target and content.size.width:
            for row in range(target, content.size.height):
                if content.render_line(row).text.startswith(("❱ ", "> ")):
                    target = row
                    break
        self.scroll_to(y=max(0, target - 3), animate=False)

    def clear(self) -> None:
        """Reset the SQL view to its empty state."""
        self._sql = None
        self._first_change = 1
        self.query_one("#sql-summary", Static).update("")
        self.query_one("#sql-content", Static).update("No stage selected")

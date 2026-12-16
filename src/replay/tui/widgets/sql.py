from difflib import SequenceMatcher

import sqlglot
from rich.syntax import Syntax
from sqlglot.errors import SqlglotError
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Static

from replay.models import Stage


def _format_sql(sql: str) -> str:
    try:
        return sqlglot.parse_one(sql, read="duckdb").sql(dialect="duckdb", pretty=True)
    except SqlglotError:
        return sql


class SQLView(VerticalScroll):
    """Syntax-highlighted SQL for a transformation stage."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._sql: str | None = None
        self._first_change = 1

    @property
    def sql(self) -> str | None:
        return self._sql

    def compose(self) -> ComposeResult:
        yield Static("", id="sql-summary", markup=False)
        yield Static("No stage selected", id="sql-content", markup=False)

    def load(self, stage: Stage, previous: Stage | None = None) -> None:
        self._sql = stage.sql
        formatted = _format_sql(stage.sql)
        lines = formatted.splitlines()
        changed: set[int] = set()
        summary = "Initial SQL"
        if previous:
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
                detail = "New or modified · " + ", ".join(ranges)
            summary = f"vs stage {previous.id:02d}  ·  {detail}"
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
        self.call_after_refresh(self._reveal_change)

    def _reveal_change(self) -> None:
        self.scroll_to(y=max(0, self._first_change - 4), animate=False)

    def clear(self) -> None:
        self._sql = None
        self._first_change = 1
        self.query_one("#sql-summary", Static).update("")
        self.query_one("#sql-content", Static).update("No stage selected")

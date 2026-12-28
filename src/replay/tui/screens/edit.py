"""Interactive Edit & Fork SQL scratchpad and diff modal screens."""

from difflib import unified_diff
from pathlib import Path
from typing import Any

from pygments.lexers.sql import SqlLexer
from pygments.token import Token, _TokenType
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Static, TextArea

from replay.tui.screens.explore import DataPrompt
from replay.tui.widgets.sql import _format_sql

_SQL_LEXER = SqlLexer(ensurenl=False)
_BRACKETS = frozenset("()[]{}")


def _sql_highlight_name(token_type: _TokenType, value: str) -> str | None:
    """Map a Pygments SQL token to a TextArea theme syntax style name."""
    if token_type in Token.Comment:
        return "comment"
    if token_type in Token.Keyword:
        upper = value.upper()
        if upper in {"TRUE", "FALSE"}:
            return "boolean"
        if upper == "NULL":
            return "constant.builtin"
        return "keyword"
    if token_type in Token.Name.Builtin:
        return "type.builtin"
    if token_type in Token.Literal.String:
        # Double-quoted SQL tokens are identifiers, not string literals.
        if token_type in Token.Literal.String.Symbol:
            return None
        return "string"
    if token_type in Token.Literal.Number.Float:
        return "float"
    if token_type in Token.Literal.Number:
        return "number"
    if token_type in Token.Operator.Word:
        return "keyword.operator"
    if token_type in Token.Operator:
        return "operator"
    if token_type in Token.Punctuation:
        return "punctuation.bracket" if value in _BRACKETS else "punctuation.delimiter"
    return None


class SqlTextArea(TextArea):
    """TextArea with undo-safe SQL highlighting via tree-sitter or Pygments."""

    def __init__(
        self,
        text: str = "",
        *,
        syntax_highlighting: bool = True,
        id: str | None = None,
        show_line_numbers: bool = False,
    ) -> None:
        """Initialize the SQL editor with an optional syntax highlighting state."""
        self._syntax_enabled = syntax_highlighting
        super().__init__(
            text,
            language="sql",
            id=id,
            show_line_numbers=show_line_numbers,
        )

    @property
    def syntax_highlighting(self) -> bool:
        """Return whether SQL syntax highlighting is currently enabled."""
        return self._syntax_enabled

    def set_syntax_highlighting(self, enabled: bool) -> None:
        """Toggle syntax highlighting without resetting document, cursor, or undo."""
        self._syntax_enabled = enabled
        self._build_highlight_map()
        self.refresh()

    def _build_highlight_map(self) -> None:
        """Populate syntax highlights using tree-sitter or Pygments SQL lexing."""
        if not self._syntax_enabled:
            self._line_cache.clear()
            self._highlights.clear()
            return
        super()._build_highlight_map()
        if self._highlight_query or self.language != "sql":
            return
        highlights = self._highlights
        row = 0
        byte_col = 0
        for token_type, value in _SQL_LEXER.get_tokens(self.document.text):
            name = _sql_highlight_name(token_type, value)
            parts = value.split("\n")
            for idx, part in enumerate(parts):
                if name and part:
                    end_byte = byte_col + len(part.encode("utf-8"))
                    row_highlights = highlights[row]
                    if (
                        row_highlights
                        and row_highlights[-1][1] == byte_col
                        and row_highlights[-1][2] == name
                    ):
                        start_byte = row_highlights[-1][0]
                        row_highlights[-1] = (start_byte, end_byte, name)
                    else:
                        row_highlights.append((byte_col, end_byte, name))
                if idx < len(parts) - 1:
                    row += 1
                    byte_col = 0
                else:
                    byte_col += len(part.encode("utf-8"))


def _save_sql_file(screen: ModalScreen[Any], sql: str) -> None:
    """Prompt for a file path and write SQL text to disk."""

    def on_path(raw_path: str | None) -> None:
        if raw_path is None or not raw_path.strip():
            return
        target = Path(raw_path.strip()).expanduser()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(sql, encoding="utf-8")
        except OSError as exc:
            screen.notify(f"Failed to save SQL: {exc}", severity="error")
            return
        screen.notify(f"Saved SQL to {target}")

    screen.app.push_screen(
        DataPrompt("Save SQL script", "Path to .sql file", value="fork.sql"),
        on_path,
    )


class EditSqlScreen(ModalScreen[str | None]):
    """Modal SQL scratchpad for forking and comparing a modified query."""

    class HighlightingChanged(Message):
        """Posted when the user toggles SQL syntax highlighting."""

        def __init__(self, enabled: bool) -> None:
            super().__init__()
            self.enabled = enabled

    BINDINGS = [
        ("escape", "dismiss", "Cancel"),
        ("ctrl+l", "toggle_highlighting", "Syntax"),
        ("f2", "format_sql", "Format"),
        ("ctrl+s", "save_sql", "Save .sql"),
    ]
    DEFAULT_CSS = """
    EditSqlScreen {
        align: center middle;
    }
    EditSqlScreen > Vertical {
        width: 90%;
        max-width: 112;
        height: 82%;
        max-height: 32;
        padding: 0 1;
        border: round $primary;
        background: $surface;
    }
    EditSqlScreen TextArea {
        height: 1fr;
    }
    EditSqlScreen #fork-toolbar,
    EditSqlScreen #fork-actions {
        height: auto;
        align-horizontal: left;
    }
    EditSqlScreen #toggle-highlight,
    EditSqlScreen #save-sql {
        margin-left: 0;
    }
    EditSqlScreen #toggle-highlight {
        min-width: 13;
    }
    EditSqlScreen #format-sql,
    EditSqlScreen #save-sql,
    EditSqlScreen #prev-fork,
    EditSqlScreen #next-fork {
        min-width: 6;
    }
    EditSqlScreen #fork-actions-spacer {
        width: 1fr;
    }
    """

    def __init__(
        self,
        sql: str,
        *,
        syntax_highlighting: bool = True,
        history: tuple[str, ...] = (),
    ) -> None:
        """Initialize the editor with baseline SQL, highlighting state, and history."""
        super().__init__(classes="data-dialog")
        self._initial_sql = sql
        self._highlighting = syntax_highlighting
        self._entries = [*history, sql]
        self._history_index = len(self._entries) - 1

    def compose(self) -> ComposeResult:
        """Compose the SQL editor and action buttons."""
        with Vertical():
            yield Static("Edit & Fork SQL", markup=False, classes="dialog-title")
            yield Static(
                self._hint_text(),
                id="fork-hint",
                markup=False,
                classes="dialog-hint",
            )
            with Horizontal(id="fork-toolbar"):
                yield Button("Syntax: On", id="toggle-highlight")
                yield Button("Format", id="format-sql")
                yield Button("Prev", id="prev-fork")
                yield Button("Next", id="next-fork")
            yield SqlTextArea(
                self._initial_sql,
                syntax_highlighting=self._highlighting,
                id="fork-sql-input",
                show_line_numbers=True,
            )
            with Horizontal(id="fork-actions"):
                yield Button("Save .sql", id="save-sql")
                yield Static("", id="fork-actions-spacer")
                yield Button("Cancel", id="cancel")
                yield Button("Run & Compare", id="compare", variant="primary")

    def _hint_text(self) -> str:
        """Return the context hint including fork history position when relevant."""
        base = "Modify the query, then run and compare. Ctrl+L syntax · F2 format · Ctrl+S save."
        if len(self._entries) > 1:
            return (
                f"History {self._history_index + 1}/{len(self._entries)} · "
                "Ctrl+L syntax · F2 format · Ctrl+S save."
            )
        return base

    def _sync_controls(self) -> None:
        """Refresh toggle label, history buttons, and hint text."""
        self.query_one("#toggle-highlight", Button).label = (
            "Syntax: On" if self._highlighting else "Syntax: Off"
        )
        self.query_one("#prev-fork", Button).disabled = self._history_index <= 0
        self.query_one("#next-fork", Button).disabled = (
            self._history_index >= len(self._entries) - 1
        )
        self.query_one("#fork-hint", Static).update(self._hint_text())

    def on_mount(self) -> None:
        """Sync controls and focus the SQL editor on open."""
        self._sync_controls()
        self.query_one("#fork-sql-input", SqlTextArea).focus()

    def action_toggle_highlighting(self) -> None:
        """Toggle SQL syntax highlighting without resetting cursor or undo history."""
        self._highlighting = not self._highlighting
        editor = self.query_one("#fork-sql-input", SqlTextArea)
        editor.set_syntax_highlighting(self._highlighting)
        self._sync_controls()
        self.post_message(self.HighlightingChanged(self._highlighting))
        editor.focus()

    def action_format_sql(self) -> None:
        """Pretty-print the SQL in the editor as an undoable edit."""
        editor = self.query_one("#fork-sql-input", SqlTextArea)
        formatted = _format_sql(editor.text)
        if formatted != editor.text:
            editor.replace(
                formatted,
                (0, 0),
                editor.document.end,
                maintain_selection_offset=False,
            )
        editor.focus()

    def action_save_sql(self) -> None:
        """Save the current editor SQL to a user-chosen file path."""
        editor = self.query_one("#fork-sql-input", SqlTextArea)
        _save_sql_file(self, editor.text)

    def _step_history(self, delta: int) -> None:
        """Navigate to a previous or next fork entry while preserving edits."""
        target = self._history_index + delta
        if not 0 <= target < len(self._entries):
            return
        editor = self.query_one("#fork-sql-input", SqlTextArea)
        self._entries[self._history_index] = editor.text
        self._history_index = target
        editor.load_text(self._entries[target])
        self._sync_controls()
        editor.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle editor actions, history navigation, submit, or cancel."""
        button_id = event.button.id
        if button_id == "toggle-highlight":
            self.action_toggle_highlighting()
        elif button_id == "format-sql":
            self.action_format_sql()
        elif button_id == "save-sql":
            self.action_save_sql()
        elif button_id == "prev-fork":
            self._step_history(-1)
        elif button_id == "next-fork":
            self._step_history(1)
        elif button_id == "compare":
            sql = self.query_one("#fork-sql-input", SqlTextArea).text
            self.dismiss(sql if sql.strip() else None)
        else:
            self.dismiss(None)


def _format_diff(
    diff: dict[str, Any],
    *,
    baseline_sql: str = "",
    fork_sql: str = "",
) -> Text:
    """Render a diff_with_debugger payload and optional SQL diff into Rich Text."""
    content = Text()
    equivalent = diff["outputs_equivalent"]
    content.append("Equivalence: ", style="dim")
    content.append(
        "IDENTICAL" if equivalent else "DIFFERENT",
        style="bold green" if equivalent else "bold yellow",
    )
    content.append("\nRow delta: ", style="dim")
    content.append(f"{diff['row_delta']:+,}", style="bold")
    content.append(
        f"  ({diff['left']['final_rows']:,} -> {diff['right']['final_rows']:,})\n"
    )
    content.append("Stages: ", style="dim")
    content.append(f"{diff['left']['stage_count']} -> {diff['right']['stage_count']}")
    divergence = diff["first_divergence_stage_id"]
    if divergence is not None:
        content.append(
            f"  ·  First divergence: Stage {divergence:02d}", style="bold cyan"
        )
    content.append("\n")
    if baseline_sql and fork_sql and baseline_sql != fork_sql:
        sql_lines = list(
            unified_diff(
                baseline_sql.splitlines(),
                fork_sql.splitlines(),
                fromfile="baseline",
                tofile="fork",
                lineterm="",
                n=2,
            )
        )
        if sql_lines:
            content.append("\nSQL DIFF\n", style="bold cyan")
            for line in sql_lines:
                if line.startswith(("+++", "---", "@@")):
                    content.append(f"{line}\n", style="cyan")
                elif line.startswith("+"):
                    content.append(f"{line}\n", style="green")
                elif line.startswith("-"):
                    content.append(f"{line}\n", style="red")
                else:
                    content.append(f"{line}\n", style="dim")
    schema_delta = diff["schema_diff"]
    if any(schema_delta.values()):
        content.append("\nSCHEMA CHANGES\n", style="bold cyan")
        for col in schema_delta["added"]:
            content.append(f"  + {col['name']} ({col['type']})\n", style="green")
        for col in schema_delta["removed"]:
            content.append(f"  - {col['name']} ({col['type']})\n", style="red")
        for col in schema_delta["type_changed"]:
            content.append(
                f"  ~ {col['name']}: {col['from']} -> {col['to']}\n", style="yellow"
            )
    for key, heading in (
        ("sample_only_in_left", "SAMPLE ONLY IN BASELINE"),
        ("sample_only_in_right", "SAMPLE ONLY IN FORK"),
    ):
        block = diff.get(key)
        if block and block["rows"]:
            content.append(f"\n{heading}\n", style="bold cyan")
            content.append(" | ".join(block["columns"]) + "\n", style="dim")
            for row in block["rows"]:
                content.append(
                    " | ".join("NULL" if v is None else str(v) for v in row) + "\n"
                )
    return content


class ForkDiffScreen(ModalScreen[bool]):
    """Modal summarizing baseline vs forked SQL execution with Adopt option."""

    BINDINGS = [
        ("escape", "keep", "Keep baseline"),
        ("ctrl+s", "save_sql", "Save .sql"),
    ]
    DEFAULT_CSS = """
    ForkDiffScreen {
        align: center middle;
    }
    ForkDiffScreen > Vertical {
        width: 86;
        max-width: 95%;
        height: 26;
        max-height: 90%;
        padding: 0 1;
        border: round $primary;
        background: $surface;
    }
    ForkDiffScreen #diff-actions {
        height: auto;
        align-horizontal: left;
    }
    ForkDiffScreen #save-fork-sql {
        margin-left: 0;
    }
    ForkDiffScreen #diff-actions-spacer {
        width: 1fr;
    }
    """

    def __init__(
        self,
        diff: dict[str, Any],
        *,
        baseline_sql: str = "",
        fork_sql: str = "",
    ) -> None:
        """Initialize the diff summary modal."""
        super().__init__(classes="data-dialog")
        self._diff = diff
        self._baseline_sql = baseline_sql
        self._fork_sql = fork_sql

    def compose(self) -> ComposeResult:
        """Compose the diff report and action buttons."""
        with Vertical():
            yield Static("Fork Comparison", markup=False, classes="dialog-title")
            with VerticalScroll():
                yield Static(
                    _format_diff(
                        self._diff,
                        baseline_sql=self._baseline_sql,
                        fork_sql=self._fork_sql,
                    ),
                    id="fork-diff-content",
                )
            with Horizontal(id="diff-actions"):
                yield Button(
                    "Save .sql",
                    id="save-fork-sql",
                    disabled=not self._fork_sql.strip(),
                )
                yield Static("", id="diff-actions-spacer")
                yield Button("Keep baseline", id="keep")
                yield Button("Adopt fork", id="adopt", variant="primary")

    def action_save_sql(self) -> None:
        """Save the forked SQL script to disk."""
        if self._fork_sql.strip():
            _save_sql_file(self, self._fork_sql)

    def action_keep(self) -> None:
        """Dismiss the modal keeping the baseline execution."""
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle saving SQL, adopting the fork, or restoring baseline."""
        if event.button.id == "save-fork-sql":
            self.action_save_sql()
            return
        self.dismiss(event.button.id == "adopt")

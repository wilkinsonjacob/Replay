"""Interactive Edit & Fork SQL scratchpad and diff modal screens."""

from typing import Any

from pygments.lexers.sql import SqlLexer
from pygments.token import Token, _TokenType
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static, TextArea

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
    """TextArea that highlights SQL via Pygments when tree-sitter is absent."""

    def _build_highlight_map(self) -> None:
        """Populate syntax highlights using tree-sitter or Pygments SQL lexing."""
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


class EditSqlScreen(ModalScreen[str | None]):
    """Modal SQL scratchpad for forking and comparing a modified query."""

    BINDINGS = [
        ("escape", "dismiss", "Cancel"),
        ("ctrl+l", "toggle_highlighting", "Syntax"),
    ]
    DEFAULT_CSS = """
    EditSqlScreen {
        align: center middle;
    }
    EditSqlScreen > Vertical {
        width: 90%;
        max-width: 110;
        height: 80%;
        max-height: 30;
        padding: 0 1;
        border: round $primary;
        background: $surface;
    }
    EditSqlScreen TextArea {
        height: 1fr;
    }
    EditSqlScreen #fork-actions {
        height: auto;
        align-horizontal: left;
    }
    EditSqlScreen #toggle-highlight {
        margin-left: 0;
        min-width: 14;
    }
    EditSqlScreen #fork-actions-spacer {
        width: 1fr;
    }
    """

    def __init__(self, sql: str, *, syntax_highlighting: bool = True) -> None:
        """Initialize the editor with the current baseline SQL."""
        super().__init__(classes="data-dialog")
        self._initial_sql = sql
        self._highlighting = syntax_highlighting

    def compose(self) -> ComposeResult:
        """Compose the SQL editor and action buttons."""
        with Vertical():
            yield Static("Edit & Fork SQL", markup=False, classes="dialog-title")
            yield Static(
                "Modify the query, then run and compare against the current execution.",
                markup=False,
                classes="dialog-hint",
            )
            yield SqlTextArea(
                self._initial_sql,
                id="fork-sql-input",
                show_line_numbers=True,
            )
            with Horizontal(id="fork-actions"):
                yield Button("Syntax: On", id="toggle-highlight")
                yield Static("", id="fork-actions-spacer")
                yield Button("Cancel", id="cancel")
                yield Button("Run & Compare", id="compare", variant="primary")

    def _apply_highlighting(self, editor: TextArea) -> None:
        """Apply the current syntax highlighting state while keeping cursor/scroll."""
        cursor = editor.cursor_location
        scroll = editor.scroll_offset
        editor.language = "sql" if self._highlighting else None
        editor.move_cursor(cursor)
        editor.scroll_to(x=scroll.x, y=scroll.y, animate=False)
        button = self.query_one("#toggle-highlight", Button)
        button.label = "Syntax: On" if self._highlighting else "Syntax: Off"

    def on_mount(self) -> None:
        """Apply syntax highlighting and focus the SQL editor on open."""
        editor = self.query_one("#fork-sql-input", TextArea)
        self._apply_highlighting(editor)
        editor.focus()

    def action_toggle_highlighting(self) -> None:
        """Toggle SQL syntax highlighting and keep focus in the editor."""
        self._highlighting = not self._highlighting
        editor = self.query_one("#fork-sql-input", TextArea)
        self._apply_highlighting(editor)
        editor.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle highlighting toggle, submit, or cancel."""
        if event.button.id == "toggle-highlight":
            self.action_toggle_highlighting()
        elif event.button.id == "compare":
            sql = self.query_one("#fork-sql-input", TextArea).text
            self.dismiss(sql if sql.strip() else None)
        else:
            self.dismiss(None)


def _format_diff(diff: dict[str, Any]) -> Text:
    """Render a diff_with_debugger payload into readable Rich Text."""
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

    BINDINGS = [("escape", "keep", "Keep baseline")]
    DEFAULT_CSS = """
    ForkDiffScreen {
        align: center middle;
    }
    ForkDiffScreen > Vertical {
        width: 86;
        max-width: 95%;
        height: 24;
        max-height: 90%;
        padding: 0 1;
        border: round $primary;
        background: $surface;
    }
    """

    def __init__(self, diff: dict[str, Any]) -> None:
        """Initialize the diff summary modal."""
        super().__init__(classes="data-dialog")
        self._diff = diff

    def compose(self) -> ComposeResult:
        """Compose the diff report and Keep/Adopt buttons."""
        with Vertical():
            yield Static("Fork Comparison", markup=False, classes="dialog-title")
            with VerticalScroll():
                yield Static(_format_diff(self._diff), id="fork-diff-content")
            with Horizontal():
                yield Button("Keep baseline", id="keep")
                yield Button("Adopt fork", id="adopt", variant="primary")

    def action_keep(self) -> None:
        """Dismiss the modal keeping the baseline execution."""
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Return True to adopt the fork, False to restore baseline."""
        self.dismiss(event.button.id == "adopt")

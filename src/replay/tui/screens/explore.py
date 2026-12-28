from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key
from textual.geometry import Offset
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Input,
    OptionList,
    Select,
    SelectionList,
    Static,
)
from textual.widgets.option_list import Option

from replay.exploration import Filter


class DataMenu(ModalScreen[str | None]):
    BINDINGS = [("escape", "dismiss", "Cancel")]
    # Avoid .data-dialog's center alignment — offset is absolute from the top-left.
    DEFAULT_CSS = """
    DataMenu {
        align: left top;
        background: transparent;
    }
    DataMenu #data-menu-panel {
        width: 40;
        height: auto;
        max-height: 100%;
        padding: 0 1;
        border: round $primary;
        background: $surface;
        /* Hidden until placed — avoids a top-left flash. */
        visibility: hidden;
    }
    DataMenu .dialog-title {
        text-style: bold;
        color: $accent;
        padding: 0 1;
        max-height: 3;
    }
    DataMenu .dialog-hint {
        color: $text-muted;
        padding: 0 1;
    }
    """

    def __init__(
        self,
        title: str,
        actions: list[tuple[str, str]],
        *,
        anchor: Offset | None = None,
    ) -> None:
        """Initialize the context menu with an optional anchor offset."""
        super().__init__()
        self.heading = title
        self.actions = actions
        self._anchor = anchor

    def compose(self) -> ComposeResult:
        """Compose the menu title, options, and hint."""
        with Vertical(id="data-menu-panel"):
            yield Static(self.heading, markup=False, classes="dialog-title")
            yield OptionList(
                *(Option(Text(label), id=key) for key, label in self.actions)
            )
            yield Static("↑↓ Select   Enter Apply   Esc Cancel", classes="dialog-hint")

    def _menu_height(self) -> int:
        """Estimate the height needed for the menu panel."""
        # Title lines + one row per action + OptionList/hint chrome + round
        # border. max-height is border-box, so leave slack or the bottom edge
        # clips.
        title_lines = self.heading.count("\n") + 1
        return title_lines + len(self.actions) + 7

    @staticmethod
    def _fit_vertically(
        *, height: int, cell_top: int, screen_h: int
    ) -> tuple[int, int]:
        """Return (y, height) so the menu never covers the anchored cell row."""
        cell_bottom = cell_top + 1
        space_below = max(screen_h - cell_bottom, 0)
        space_above = max(cell_top, 0)
        # Prefer below; otherwise open fully above. Shrink into the larger gap
        # when the menu is taller than either side.
        if height <= space_below:
            return cell_bottom, height
        if height <= space_above:
            return cell_top - height, height
        if space_above >= space_below and space_above > 0:
            return 0, space_above
        if space_below > 0:
            return cell_bottom, space_below
        return 0, height

    def on_mount(self) -> None:
        """Position and reveal the menu panel."""
        panel = self.query_one("#data-menu-panel")
        if self._anchor is None:
            panel.styles.visibility = "visible"
            return
        height = max(8, min(self._menu_height(), self.size.height))
        self._place(self._anchor, width=40, height=height)
        panel.styles.visibility = "visible"

    def _place(self, anchor: Offset, *, width: int, height: int) -> None:
        """Place the menu panel within screen bounds near the anchor."""
        panel = self.query_one("#data-menu-panel")
        screen_w = max(self.size.width, 1)
        screen_h = max(self.size.height, 1)
        width = min(width, screen_w)
        height = min(height, screen_h)
        cell_x, cell_top = anchor.x, anchor.y
        x = cell_x
        if x + width > screen_w:
            x = cell_x - width
        x = min(max(x, 0), screen_w - width)
        y, height = self._fit_vertically(
            height=height, cell_top=cell_top, screen_h=screen_h
        )
        y = min(max(y, 0), screen_h - height)
        panel.styles.max_height = height
        panel.styles.offset = (x, y)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Dismiss the menu with the selected action key."""
        self.dismiss(event.option_id)


class DataPrompt(ModalScreen[str | None]):
    BINDINGS = [("escape", "dismiss", "Cancel")]

    def __init__(self, heading: str, hint: str, value: str = "") -> None:
        """Initialize a single-input modal prompt."""
        super().__init__(classes="data-dialog")
        self.heading, self.hint, self.value = heading, hint, value

    def compose(self) -> ComposeResult:
        """Compose the prompt input and action buttons."""
        with Vertical():
            yield Static(self.heading, classes="dialog-title")
            yield Input(self.value, placeholder=self.hint)
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Apply", id="apply", variant="primary")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Submit the entered value."""
        self.dismiss(event.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply the input value or cancel the prompt."""
        self.dismiss(
            self.query_one(Input).value if event.button.id == "apply" else None
        )


class FilterScreen(ModalScreen[Filter | None]):
    BINDINGS = [("escape", "dismiss", "Cancel")]

    def __init__(self, column: str, dtype: str) -> None:
        """Initialize the column filter modal."""
        super().__init__(classes="data-dialog")
        self.column, self.dtype = column, dtype

    def _comparisons(self) -> list[tuple[str, str]]:
        """Return comparison operators supported for the column type."""
        comparisons = [("Equals", "="), ("Does not equal", "!=")]
        if self.dtype == "VARCHAR":
            comparisons.extend(
                [("Contains", "contains"), ("Starts with", "starts with")]
            )
        elif self.dtype in ("DATE", "TIMESTAMP", "TIMESTAMP WITH TIME ZONE"):
            comparisons.extend(
                [
                    ("On or after", ">="),
                    ("On or before", "<="),
                    ("After", ">"),
                    ("Before", "<"),
                    ("Between (inclusive)", "between"),
                ]
            )
        elif self.dtype != "BOOLEAN":
            comparisons.extend(
                [
                    ("Greater than", ">"),
                    ("At least", ">="),
                    ("Less than", "<"),
                    ("At most", "<="),
                    ("Between (inclusive)", "between"),
                ]
            )
        comparisons.extend([("Is NULL", "is null"), ("Is not NULL", "is not null")])
        return comparisons

    def compose(self) -> ComposeResult:
        """Compose the filter operator and value inputs."""
        date_like = self.dtype.startswith(("DATE", "TIMESTAMP"))
        with VerticalScroll():
            yield Static(
                f"Filter {self.column} · {self.dtype}",
                markup=False,
                classes="dialog-title",
            )
            yield Select(self._comparisons(), value="=", allow_blank=False)
            yield Input(
                placeholder="YYYY-MM-DD" if date_like else "Value",
                id="value",
            )
            yield Input(placeholder="Upper bound", id="upper")
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Apply", id="apply", variant="primary")

    def on_mount(self) -> None:
        """Hide the upper bound input and focus the value input."""
        self.query_one("#upper").display = False
        self.query_one("#value").focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Show or hide value inputs for the selected operator."""
        self.query_one("#value").display = event.value not in ("is null", "is not null")
        self.query_one("#upper").display = event.value == "between"

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Advance to the upper bound or apply the filter."""
        if event.input.id == "value" and self.query_one("#upper").display:
            self.query_one("#upper").focus()
        else:
            self._apply()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply the filter or cancel the dialog."""
        if event.button.id == "apply":
            self._apply()
        else:
            self.dismiss()

    def _apply(self) -> None:
        """Build and return the configured Filter."""
        op = str(self.query_one(Select).value)
        value = self.query_one("#value", Input)
        upper = self.query_one("#upper", Input)
        self.dismiss(
            Filter(
                self.column,
                op,
                value.value if value.display else None,
                upper.value if upper.display else None,
            )
        )


class ColumnsScreen(ModalScreen[tuple[str, ...] | None]):
    BINDINGS = [("escape", "dismiss", "Cancel")]

    def __init__(
        self,
        columns: tuple[str, ...],
        hidden: tuple[str, ...],
        *,
        pinned: tuple[str, ...] = (),
    ) -> None:
        """Initialize the column visibility selector."""
        super().__init__(classes="data-dialog")
        self.columns = columns
        self.hidden = set(hidden)
        self.pinned = set(pinned)
        self._initial_hidden = set(hidden)
        self.matches: list[str] = []

    def compose(self) -> ComposeResult:
        """Compose the column search input and selection list."""
        with Vertical():
            yield Static("Columns", classes="dialog-title")
            yield Input(placeholder="Search: column name")
            yield SelectionList[str]()
            yield Static(classes="dialog-hint")
            with Horizontal():
                yield Button("Show all", id="all")
                yield Button("Hide all", id="none")
                yield Button("Reset", id="reset")
                yield Button("Cancel", id="cancel")
                yield Button("Apply", variant="primary", id="apply-columns")

    def on_mount(self) -> None:
        """Populate the initial column list."""
        self._show("")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter the column list as the search text changes."""
        self._show(event.value.casefold())

    def _label(self, column: str) -> Text:
        """Format a column label with its pinned indicator."""
        label = Text(column)
        if column in self.pinned:
            label.append("  Pinned", style="dim italic")
        return label

    def _show(self, search: str) -> None:
        """Render matching columns into the selection list."""
        options = self.query_one(SelectionList)
        self.matches = [c for c in self.columns if search in c.casefold()]
        options.clear_options()
        options.add_options(
            [(self._label(c), c, c not in self.hidden) for c in self.matches]
        )
        options.highlighted = 0 if self.matches else None
        self._count()

    def on_selection_list_selected_changed(self) -> None:
        """Sync hidden columns with the selection list state."""
        self.hidden.update(self.matches)
        self.hidden.difference_update(self.query_one(SelectionList).selected)
        self._count()

    def _count(self) -> None:
        """Update the visible column count and Apply button state."""
        count = len(self.columns) - len(self.hidden)
        self.query_one(".dialog-hint", Static).update(
            f"{count} of {len(self.columns)} columns visible · Space toggles"
        )
        self.query_one("#apply-columns").disabled = not count

    def on_key(self, event: Key) -> None:
        """Move focus from the search input into the column list."""
        if event.key == "down" and self.query_one(Input).has_focus:
            self.query_one(SelectionList).focus()
            event.stop()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle bulk selection, reset, apply, and cancel buttons."""
        options = self.query_one(SelectionList)
        match event.button.id:
            case "all":
                options.select_all()
            case "none":
                options.deselect_all()
            case "reset":
                self.hidden = set(self._initial_hidden)
                self._show(self.query_one(Input).value.casefold())
            case "apply-columns":
                self.dismiss(tuple(c for c in self.columns if c in self.hidden))
            case _:
                self.dismiss()


class DataDetail(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss", "Close"), ("y", "copy", "Copy")]

    def __init__(self, heading: str, value: str) -> None:
        """Initialize the full-value inspection modal."""
        super().__init__(classes="data-dialog")
        self.heading, self.value = heading, value

    def compose(self) -> ComposeResult:
        """Compose the scrollable value view and action buttons."""
        with Vertical():
            yield Static(self.heading, markup=False, classes="dialog-title")
            with VerticalScroll():
                yield Static(self.value, id="detail-value", markup=False)
            with Horizontal():
                yield Button("Copy", id="copy")
                yield Button("Close", id="close", variant="primary")

    def action_copy(self) -> None:
        """Copy the inspected value to the clipboard."""
        self.app.copy_to_clipboard(self.value)
        self.notify("Copied")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Copy the value or close the modal."""
        if event.button.id == "copy":
            self.action_copy()
        else:
            self.dismiss()


class AnomalyRowsScreen(ModalScreen[None]):
    """Modal table showing actual culprit rows from a metric drill-down."""

    BINDINGS = [("escape", "dismiss", "Close")]
    DEFAULT_CSS = """
    AnomalyRowsScreen {
        align: center middle;
    }
    AnomalyRowsScreen > Vertical {
        width: 90%;
        max-width: 120;
        height: 80%;
        max-height: 30;
        padding: 0 1;
        border: round $primary;
        background: $surface;
    }
    AnomalyRowsScreen DataTable {
        height: 1fr;
    }
    """

    def __init__(
        self,
        heading: str,
        columns: list[str],
        rows: list[list[object]],
        *,
        total_rows: int,
        truncated: bool,
    ) -> None:
        """Initialize the culprit-rows modal with tabular drill-down results."""
        super().__init__(classes="data-dialog")
        self.heading = heading
        self.columns = columns
        self.rows = rows
        self.total_rows = total_rows
        self.truncated = truncated

    def compose(self) -> ComposeResult:
        """Compose the heading, summary hint, scrollable DataTable, and Close button."""
        hint = (
            f"Showing {len(self.rows):,} of {self.total_rows:,} rows · Esc to close"
            if self.truncated
            else f"{self.total_rows:,} {'row' if self.total_rows == 1 else 'rows'} · Esc to close"
        )
        with Vertical():
            yield Static(self.heading, markup=False, classes="dialog-title")
            yield Static(hint, markup=False, classes="dialog-hint")
            yield DataTable(id="anomaly-table", zebra_stripes=True)
            with Horizontal():
                yield Button("Close", id="close", variant="primary")

    def on_mount(self) -> None:
        """Populate the DataTable with drill-down columns and rows."""
        table = self.query_one("#anomaly-table", DataTable)
        table.add_columns(*self.columns)
        for row in self.rows:
            table.add_row(*("NULL" if value is None else str(value) for value in row))
        table.focus()

    def on_button_pressed(self) -> None:
        """Close the modal when Close is pressed."""
        self.dismiss()

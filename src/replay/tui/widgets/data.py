import re
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalScroll, Vertical
from textual.geometry import Offset
from textual.message import Message
from textual.strip import Strip
from textual.widgets import Button, DataTable, Static
from textual.widgets.data_table import RowKey

from replay.exploration import DEFAULT_VIEW, Exploration, Filter
from replay.models import DataPage
from replay.tui.screens.explore import (
    ColumnsScreen,
    DataDetail,
    DataMenu,
    DataPrompt,
    FilterScreen,
)


class PreviewTable(DataTable[Text]):
    """Render only visible cells for wide, single-line previews."""

    def _update_dimensions(self, new_rows: Iterable[RowKey]) -> None:
        """Compute column widths quickly for wide preview tables."""
        if len(self.columns) < 24:
            super()._update_dimensions(new_rows)
            return
        # Fixed-height preview rows only need the widest line, not Rich's
        # minimum wrapping width or a renderable for every offscreen cell.
        columns = self.ordered_columns
        for key in new_rows:
            if key in self.rows:
                for column, cell in zip(columns, self.get_row(key), strict=True):
                    plain = cell.plain
                    if "\n" not in plain:
                        if len(plain) * 2 <= column.content_width:
                            continue
                        width = len(plain) if plain.isascii() else cell_len(plain)
                    else:
                        width = max(
                            (
                                len(line) if line.isascii() else cell_len(line)
                                for line in plain.splitlines()
                            ),
                            default=0,
                        )
                    column.content_width = max(column.content_width, width)
        super()._update_dimensions(())

    def _render_line(self, y: int, x1: int, x2: int, base_style: Style) -> Strip:
        """Render only the horizontally visible cells for wide tables."""
        # Textual normally renders every cell before cropping the row.
        if len(self.columns) < 24 or self.virtual_size.width <= self.size.width:
            return super()._render_line(y, x1, x2, base_style)
        view_width = self.size.width
        row = y - 1
        if row >= self.row_count:
            return Strip.blank(view_width, base_style)
        cache_key = (
            y,
            x1,
            x2,
            view_width,
            self.cursor_coordinate,
            self.hover_coordinate,
            base_style,
            self.cursor_type,
            self._show_hover_cursor,
            self._update_count,
            self._pseudo_class_state,
        )
        if cache_key in self._line_cache:
            return self._line_cache[cache_key]
        style = self._get_row_style(row, base_style)
        columns = self.ordered_columns
        fixed_count = self.fixed_columns
        fixed_segments = []
        fixed_width = 0
        for index, column in enumerate(columns[:fixed_count]):
            width = column.get_render_width(self)
            cell = self._render_cell(
                row,
                index,
                style,
                width,
                cursor=(row, index) == self.cursor_coordinate,
                hover=(row, index) == self.hover_coordinate,
            )
            fixed_segments.extend(cell[0])
            fixed_width += width
        scroll_x1 = x1 + fixed_width
        segments = []
        left = fixed_width
        start = None
        for index, column in enumerate(columns[fixed_count:], start=fixed_count):
            width = column.get_render_width(self)
            if left >= x2:
                break
            if left + width > scroll_x1:
                if start is None:
                    start = left
                cell = self._render_cell(
                    row,
                    index,
                    style,
                    width,
                    cursor=(row, index) == self.cursor_coordinate,
                    hover=(row, index) == self.hover_coordinate,
                )
                segments.extend(cell[0])
            left += width
        offset = scroll_x1 - (start if start is not None else scroll_x1)
        scroll_width = max(0, view_width - fixed_width)
        scroll_strip = Strip(segments).crop(offset, offset + scroll_width)
        strip = (
            Strip(fixed_segments + list(scroll_strip))
            .adjust_cell_length(view_width, base_style)
            .simplify()
        )
        self._line_cache[cache_key] = strip
        return strip


class _ChipButton(Button):
    """Chip button carrying its target view to avoid recompose index races."""

    def __init__(
        self, label: Text, target: Exploration, *, id: str, tooltip: str
    ) -> None:
        """Initialize a chip button with the exploration view it applies."""
        super().__init__(label, id=id, tooltip=tooltip, compact=True)
        self.target = target


class ViewChips(HorizontalScroll):
    """Removable chips summarizing active exploration settings."""

    def __init__(self) -> None:
        """Initialize the active exploration chips container."""
        super().__init__()
        self.changes: list[tuple[str, Exploration]] = []

    def compose(self) -> ComposeResult:
        """Compose a removable chip button for each active exploration setting."""
        for index, (label, target) in enumerate(self.changes):
            yield _ChipButton(
                Text(f"{label} ×"),
                target,
                id=f"remove-{index}",
                tooltip=label,
            )

    def set_view(self, view: Exploration) -> None:
        """Rebuild chips to reflect the current exploration state."""
        self.changes = []
        if view.search:
            self.changes.append((f"Find: {view.search}", replace(view, search="")))
        for i, item in enumerate(view.filters):
            self.changes.append(
                (
                    str(item),
                    replace(view, filters=view.filters[:i] + view.filters[i + 1 :]),
                )
            )
        if view.follow:
            state = "Paused" if view.paused else "Follow"
            self.changes.append(
                (f"{state}: {view.follow[0]}", replace(view, follow=None, paused=False))
            )
        if view.sort:
            self.changes.append(
                (
                    f"{view.sort} {'↓' if view.descending else '↑'}",
                    replace(view, sort="", descending=False),
                )
            )
        for column in view.pinned:
            self.changes.append(
                (
                    f"Pin: {column}",
                    replace(view, pinned=tuple(c for c in view.pinned if c != column)),
                )
            )
        if view.hidden:
            self.changes.append(
                (f"{len(view.hidden)} hidden", replace(view, hidden=()))
            )
        self.refresh(recompose=True)


class DataView(Vertical):
    """Paginated view of a materialized SQL stage."""

    BINDINGS = [
        ("slash", "explore('search')", "Search"),
        ("ctrl+f", "explore('filter')", "Filter"),
        ("space", "explore('inspect')", "Inspect"),
        ("y", "explore('copy')", "Copy"),
        ("c", "explore('columns')", "Columns"),
        ("ctrl+r", "explore('reset')", "Clear all"),
    ]

    class Requested(Message):
        """Request for an updated data view, statistics, or CSV export."""

        def __init__(
            self,
            source: DataPage,
            view: Exploration,
            *,
            stats: str = "",
            export: Path | None = None,
        ) -> None:
            """Initialize a data exploration or export request."""
            super().__init__()
            self.source, self.view = source, view
            self.stats, self.export = stats, export

    class PageRequested(Message):
        """Request for a specific page of the current stage."""

        def __init__(self, page: int, source: DataPage | None = None) -> None:
            """Initialize a page navigation request."""
            super().__init__()
            self.page = page
            self.source = source

    def __init__(self, *, id: str | None = None) -> None:
        """Initialize the paginated data view."""
        super().__init__(id=id)
        self._page: DataPage | None = None
        self._pending: DataView.PageRequested | None = None
        self.view = Exploration()
        self._schema: dict[str, str] = {}
        self._total = 0

    @property
    def current_page(self) -> DataPage | None:
        """Return the currently displayed data page."""
        return self._page

    def compose(self) -> ComposeResult:
        """Compose the exploration bar, data table, and pagination controls."""
        with Horizontal(id="exploration"):
            yield ViewChips()
            yield Button("Clear all", id="clear-exploration", compact=True)
        yield PreviewTable(id="data-table", zebra_stripes=True, cursor_type="cell")
        with Horizontal(id="pagination"):
            yield Button("p ‹ Prev", id="previous-page", disabled=True, compact=True)
            yield Static("No data", id="page-label")
            yield Button("Next › n", id="next-page", disabled=True, compact=True)

    def load(
        self,
        page: DataPage,
        view: Exploration = DEFAULT_VIEW,
        *,
        schema: tuple[tuple[str, str], ...] | None = None,
        total: int | None = None,
    ) -> None:
        """Load a data page and update the table, chips, and pagination."""
        self._pending = None
        previous = self._page
        self._page = page
        if schema is not None:
            self._schema = dict(schema)
        if total is not None:
            self._total = total
        changed = view != self.view
        if changed:
            self.view = view
            self.query_one("#exploration").display = view != Exploration()
            self.query_one(ViewChips).set_view(view)
        table = self.query_one("#data-table", DataTable)
        # A filter may leave the visible page unchanged. Equality alone
        # isn't enough: e.g. 1 and 1.0 compare equal but render differently.
        if (
            previous is not None
            and not changed
            and previous.columns == page.columns
            and previous.rows == page.rows
            and all(
                a is b or str(a) == str(b)
                for old, new in zip(previous.rows, page.rows, strict=True)
                for a, b in zip(old, new, strict=True)
            )
        ):
            table.move_cursor(row=0, column=0, scroll=False)
            table.scroll_to(0, 0, animate=False, immediate=True)
        else:
            table.clear(columns=True)
            table.fixed_columns = len(view.pinned)
            arrow = " ↓" if view.descending else " ↑"
            table.add_columns(
                *(Text(c + (arrow if c == view.sort else "")) for c in page.columns)
            )
            pattern = (
                re.compile(re.escape(view.search), re.IGNORECASE)
                if view.search
                else None
            )
            for row in page.rows:
                cells = [self._format_value(value) for value in row]
                if pattern:
                    for cell in cells:
                        cell.highlight_regex(pattern, style="bold black on yellow")
                table.add_row(*cells)
        self._update_pagination()

    def clear(self) -> None:
        """Reset the data view to its empty state."""
        self._pending = None
        self._page = None
        self.view = Exploration()
        self.query_one("#exploration").display = False
        self.query_one("#data-table", DataTable).clear(columns=True)
        self._update_pagination()

    @staticmethod
    def _format_value(value: object) -> Text:
        """Format a cell value for table display."""
        if value is None:
            return Text("NULL", style="italic yellow")
        return Text(str(value))

    def _update_pagination(self) -> None:
        """Update the pagination label and button states."""
        label = self.query_one("#page-label", Static)
        previous = self.query_one("#previous-page", Button)
        next_button = self.query_one("#next-page", Button)
        page = self._page
        previous.display = next_button.display = bool(page and page.total_pages > 1)
        if page is None:
            label.update("No data")
            previous.disabled = True
            next_button.disabled = True
            return
        if self.view.filtered:
            text = f"{page.total_rows:,} matching rows of {self._total:,}"
            if page.total_pages > 1:
                text += f"               Page {page.page:,} / {page.total_pages:,}"
            label.update(text)
        elif page.total_rows == 0:
            label.update("0 rows · No records at this stage")
        elif page.total_pages == 1:
            label.update(f"1 page · {page.total_rows:,} rows")
        else:
            start = page.offset + 1
            end = page.offset + len(page.rows)
            text = f"Page {page.page:,} / {page.total_pages:,}"
            if self.size.width >= 58:
                text += f" · {start:,}–{end:,} of {page.total_rows:,}"
            label.update(text)
        previous.disabled = not page.has_previous
        next_button.disabled = not page.has_next

    def _step_page(self, step: int) -> None:
        """Request a relative page offset within valid bounds."""
        page = self._page
        if page is None:
            return
        target = (self._pending.page if self._pending else page.page) + step
        if not 1 <= target <= page.total_pages:
            return
        # Keys and buttons can arrive before the first request bubbles to the app.
        if self._pending:
            self._pending.page = target
        else:
            self._pending = self.PageRequested(target, page)
            self.post_message(self._pending)

    def consume_request(self, event: PageRequested) -> bool:
        """Acknowledge a page request and return whether it is still relevant."""
        if event.source is not None and event.source is not self._page:
            return False
        self._pending = None
        return event.source is None or event.page != event.source.page

    def request_previous_page(self) -> None:
        """Request the previous page of data."""
        self._step_page(-1)

    def request_next_page(self) -> None:
        """Request the next page of data."""
        self._step_page(1)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle pagination, chip removal, and clear-all button clicks."""
        match event.button.id:
            case "previous-page":
                event.stop()
                self.request_previous_page()
            case "next-page":
                event.stop()
                self.request_next_page()
            case "clear-exploration":
                self.action_explore("reset")
            case str(key) if (
                key.startswith("remove-")
                and self._page
                and isinstance(event.button, _ChipButton)
            ):
                self.post_message(self.Requested(self._page, event.button.target))

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        """Move the cursor to the clicked column and open the action menu."""
        self.query_one(PreviewTable).move_cursor(column=event.column_index)
        self.action_explore("menu")

    def on_data_table_cell_selected(self) -> None:
        """Open the action menu for the selected cell."""
        self.action_explore("menu")

    @staticmethod
    def _menu_choices(
        *,
        column: str,
        view: Exploration,
        page: DataPage,
        value: object,
        text: str,
    ) -> list[tuple[str, str]]:
        """Build context menu choices for the active cell and view."""
        choices = [("asc", "Sort ascending"), ("desc", "Sort descending")]
        if view.sort:
            choices.append(("unsort", "Restore original order"))
        choices.append(("filter", "Filter by value…"))
        if page.rows:
            shown = "NULL" if value is None else text
            if len(shown) > 32:
                shown = shown[:29] + "…"
            quoted = shown if value is None else f'"{shown}"'
            choices.extend(
                [
                    ("keep", f"Keep only {quoted}"),
                    ("exclude", f"Exclude {quoted}"),
                    ("follow", "Follow value across compatible stages"),
                    ("inspect", "Inspect cell"),
                    ("copy", "Copy value"),
                    ("row", "Copy row"),
                ]
            )
        choices.extend(
            [
                ("name", "Copy column name"),
                ("stats", "Column statistics"),
                ("pin", "Unpin column" if column in view.pinned else "Pin column"),
            ]
        )
        if len(page.columns) > 1:
            choices.append(("hide", "Hide column"))
        choices.extend(
            [
                ("columns", "Choose columns…"),
                ("search", "Search data…"),
                ("page", "Copy visible page"),
                ("export", "Export matching rows to CSV…"),
                ("reset", "Clear all"),
            ]
        )
        return choices

    @staticmethod
    def _cell_anchor(table: PreviewTable, column_index: int) -> Offset:
        """Compute the screen offset for anchoring the cell context menu."""
        # Anchor at the active cell's top; the menu opens below or fully above.
        region = table.region
        left = region.x
        for index, ordered in enumerate(table.ordered_columns):
            if index >= column_index:
                break
            left += ordered.get_render_width(table)
        return Offset(
            left - table.scroll_offset.x,
            region.y + table.cursor_coordinate.row + 1 - table.scroll_offset.y,
        )

    def _copy_selection(
        self,
        action: str,
        table: PreviewTable,
        page: DataPage,
        row: int,
        column: str,
        text: str,
    ) -> None:
        """Copy the selected cell, row, column name, or visible page to the clipboard."""
        if action == "name":
            text = column
        elif not page.rows:
            return
        elif action == "row":
            text = "\t".join(cell.plain for cell in table.get_row_at(row))
        elif action == "page":
            lines = [
                "\t".join(page.columns),
                *(
                    "\t".join(cell.plain for cell in table.get_row_at(i))
                    for i in range(len(page.rows))
                ),
            ]
            text = "\n".join(lines)
        self.app.copy_to_clipboard(text)
        self.notify("Copied", timeout=1)

    def action_explore(self, action: str | None) -> None:
        """Execute or prompt for a data exploration action."""
        page = self._page
        if not page or not action:
            return
        table = self.query_one(PreviewTable)
        row, index = table.cursor_coordinate
        column = page.columns[index]
        dtype = self._schema.get(column, "")
        view = self.view
        value = page.rows[row][index] if page.rows else None
        text = self._format_value(value).plain

        def apply(new: Exploration) -> None:
            """Post a view update request for the current page."""
            self.post_message(self.Requested(page, new))

        def columns(hidden: tuple[str, ...] | None) -> None:
            """Apply updated hidden columns and prune unpinned entries."""
            if hidden is not None:
                apply(
                    replace(
                        view,
                        hidden=hidden,
                        pinned=tuple(c for c in view.pinned if c not in hidden),
                    )
                )

        def add_filter(item: Filter | None) -> None:
            """Append a new filter to the active view if not already present."""
            if item is not None and item not in view.filters:
                apply(replace(view, filters=(*view.filters, item)))

        if action == "menu":
            heading = f"{column} · {dtype}"
            if page.rows:
                heading += f"\n{text[:80]}"
            choices = self._menu_choices(
                column=column,
                view=view,
                page=page,
                value=value,
                text=text,
            )
            self.app.push_screen(
                DataMenu(heading, choices, anchor=self._cell_anchor(table, index)),
                self.action_explore,
            )
            return

        if action == "reset":
            apply(Exploration())
        elif action == "search":
            self.app.push_screen(
                DataPrompt("Search entire stage", "Text in any column", view.search),
                lambda term: (
                    apply(replace(view, search=term)) if term is not None else None
                ),
            )
        elif action == "filter":
            self.app.push_screen(FilterScreen(column, dtype), add_filter)
        elif action in ("keep", "exclude", "follow"):
            if value is None:
                op = "is not null" if action == "exclude" else "is null"
            else:
                op = "!=" if action == "exclude" else "="
            item = Filter(column, op, value)
            if action == "follow":
                apply(replace(view, follow=(item, dtype), paused=False))
            else:
                add_filter(item)
        elif action in ("asc", "desc", "unsort"):
            apply(
                replace(
                    view,
                    sort="" if action == "unsort" else column,
                    descending=action == "desc",
                )
            )
        elif action == "pin":
            if column in view.pinned:
                pins = tuple(c for c in view.pinned if c != column)
            else:
                pins = (*view.pinned, column)
            apply(replace(view, pinned=pins))
        elif action == "hide":
            columns((*view.hidden, column))
        elif action == "columns":
            self.app.push_screen(
                ColumnsScreen(tuple(self._schema), view.hidden, pinned=view.pinned),
                columns,
            )
        elif action == "stats":
            self.post_message(self.Requested(page, view, stats=column))
        elif action == "export":

            def export(path: str | None) -> None:
                """Post a CSV export request when a path is provided."""
                if path:
                    self.post_message(
                        self.Requested(page, view, export=Path(path).expanduser())
                    )

            self.app.push_screen(
                DataPrompt(
                    "Export visible columns · all matching rows",
                    "New file path, e.g. results.csv",
                ),
                export,
            )
        elif action == "inspect" and page.rows:
            self.app.push_screen(DataDetail(f"{column} · {dtype}", text))
        elif action in ("copy", "row", "name", "page"):
            self._copy_selection(action, table, page, row, column, text)

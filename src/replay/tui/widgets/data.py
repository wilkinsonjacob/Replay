from collections.abc import Iterable

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.strip import Strip
from textual.widgets import Button, DataTable, Static
from textual.widgets.data_table import RowKey

from replay.models import DataPage


class PreviewTable(DataTable[Text]):
    """Render only visible cells for wide, single-line, row-cursor previews."""

    def _update_dimensions(self, new_rows: Iterable[RowKey]) -> None:
        if len(self.columns) < 24:
            super()._update_dimensions(new_rows)
            return
        # Fixed-height preview rows only need the widest line, not Rich's
        # minimum wrapping width or a renderable for every offscreen cell.
        columns = self.ordered_columns
        for key in new_rows:
            if key in self.rows:
                for column, cell in zip(columns, self.get_row(key), strict=True):
                    width = max(map(cell_len, cell.plain.splitlines()), default=0)
                    column.content_width = max(column.content_width, width)
        super()._update_dimensions(())

    def _render_line(self, y: int, x1: int, x2: int, base_style: Style) -> Strip:
        # Textual normally renders every cell before cropping the row.
        if len(self.columns) < 24 or self.virtual_size.width <= self.size.width:
            return super()._render_line(y, x1, x2, base_style)
        row = y - 1
        if row >= self.row_count:
            return Strip.blank(self.size.width, base_style)
        style = self._get_row_style(row, base_style)
        segments = []
        left = 0
        start = None
        for index, column in enumerate(self.ordered_columns):
            width = column.get_render_width(self)
            if left >= x2:
                break
            if left + width > x1:
                if start is None:
                    start = left
                cell = self._render_cell(
                    row,
                    index,
                    style,
                    width,
                    cursor=row == self.cursor_coordinate.row,
                    hover=row == self.hover_coordinate.row,
                )
                segments.extend(cell[0])
            left += width
        offset = x1 - (start or 0)
        return (
            Strip(segments)
            .crop(offset, offset + self.size.width)
            .adjust_cell_length(self.size.width, base_style)
        )


class DataView(Vertical):
    """Paginated view of a materialized SQL stage."""

    class PageRequested(Message):
        def __init__(self, page: int, source: DataPage | None = None) -> None:
            super().__init__()
            self.page = page
            self.source = source

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._page: DataPage | None = None
        self._pending: DataView.PageRequested | None = None

    @property
    def current_page(self) -> DataPage | None:
        return self._page

    def compose(self) -> ComposeResult:
        yield PreviewTable(id="data-table", zebra_stripes=True, cursor_type="row")
        with Horizontal(id="pagination"):
            yield Button("p ‹ Prev", id="previous-page", disabled=True, compact=True)
            yield Static("No data", id="page-label")
            yield Button("Next › n", id="next-page", disabled=True, compact=True)

    def load(self, page: DataPage) -> None:
        self._pending = None
        previous = self._page
        self._page = page
        table = self.query_one("#data-table", DataTable)
        # A filter may leave the visible page unchanged. Equality alone
        # isn't enough: e.g. 1 and 1.0 compare equal but render differently.
        if (
            previous is not None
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
            table.add_columns(*page.columns)
            for row in page.rows:
                table.add_row(*(self._format_value(value) for value in row))
        self._update_pagination()

    def clear(self) -> None:
        self._pending = None
        self._page = None
        self.query_one("#data-table", DataTable).clear(columns=True)
        self._update_pagination()

    @staticmethod
    def _format_value(value: object) -> Text:
        if value is None:
            return Text("NULL", style="italic yellow")
        return Text(str(value))

    def _update_pagination(self) -> None:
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
        if page.total_rows == 0:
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
        if event.source is not None and event.source is not self._page:
            return False
        self._pending = None
        return event.source is None or event.page != event.source.page

    def request_previous_page(self) -> None:
        self._step_page(-1)

    def request_next_page(self) -> None:
        self._step_page(1)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        match event.button.id:
            case "previous-page":
                event.stop()
                self.request_previous_page()
            case "next-page":
                event.stop()
                self.request_next_page()

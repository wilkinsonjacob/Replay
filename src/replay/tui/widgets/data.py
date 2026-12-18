from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.strip import Strip
from textual.widgets import Button, DataTable, Static

from replay.models import DataPage


class PreviewTable(DataTable[Text]):
    """Render only visible cells for wide, single-line, row-cursor previews."""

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
        def __init__(self, page: int) -> None:
            super().__init__()
            self.page = page

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._page: DataPage | None = None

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
        self._page = page
        table = self.query_one("#data-table", DataTable)
        table.clear(columns=True)
        table.add_columns(*page.columns)
        for row in page.rows:
            table.add_row(*(self._format_value(value) for value in row))
        self._update_pagination()

    def clear(self) -> None:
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

    def request_previous_page(self) -> None:
        page = self._page
        if page is not None and page.has_previous:
            self.post_message(self.PageRequested(page.page - 1))

    def request_next_page(self) -> None:
        page = self._page
        if page is not None and page.has_next:
            self.post_message(self.PageRequested(page.page + 1))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        match event.button.id:
            case "previous-page":
                event.stop()
                self.request_previous_page()
            case "next-page":
                event.stop()
                self.request_next_page()

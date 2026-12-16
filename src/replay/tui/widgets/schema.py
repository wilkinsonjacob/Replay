from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import DataTable, Static


class SchemaView(Vertical):
    """Column schema for a materialized stage."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._schema: tuple[tuple[str, str], ...] = ()

    @property
    def schema(self) -> tuple[tuple[str, str], ...]:
        return self._schema

    def compose(self) -> ComposeResult:
        yield Static("No stage selected", id="schema-summary")
        yield DataTable(id="schema-table", zebra_stripes=True, cursor_type="row")

    def load(self, schema: tuple[tuple[str, str], ...]) -> None:
        self._schema = schema
        table = self.query_one("#schema-table", DataTable)
        table.clear(columns=True)
        table.add_columns("#", "Column", "Data Type")
        for index, (name, dtype) in enumerate(schema, start=1):
            table.add_row(str(index), Text(name), Text(dtype, style="cyan"))
        self.query_one("#schema-summary", Static).update(f"{len(schema):,} columns")

    def clear(self) -> None:
        self._schema = ()
        self.query_one("#schema-table", DataTable).clear(columns=True)
        self.query_one("#schema-summary", Static).update("No stage selected")

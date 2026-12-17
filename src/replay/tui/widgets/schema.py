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

    def load(
        self,
        schema: tuple[tuple[str, str], ...],
        previous: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        self._schema = schema
        table = self.query_one("#schema-table", DataTable)
        table.clear(columns=True)
        table.add_columns("#", "Column", "Data Type")
        before = dict(previous or ())
        after = dict(schema)
        summary = Text(f"{len(schema):,} columns")
        if previous is not None:
            table.add_column("Change")
            added = after.keys() - before.keys()
            removed = [name for name in before if name not in after]
            changed = sum(
                before[name] != after[name] for name in before.keys() & after.keys()
            )
            if not added and not removed and not changed:
                summary.append(" · Unchanged")
            if added:
                summary.append(f" · {len(added)} added", style="green")
            if changed:
                summary.append(f" · {changed} retyped", style="cyan")
            if removed:
                summary.append(f" · {len(removed)} removed", style="yellow")
                summary.append(
                    "\n" + ", ".join(removed[:5]) + (" …" if len(removed) > 5 else ""),
                    style="dim",
                )
        for index, (name, dtype) in enumerate(schema, start=1):
            cells = [Text(name), Text(dtype, style="cyan")]
            if previous is not None:
                change = Text("")
                if name not in before:
                    change = Text("+ Added", style="green")
                elif before[name] != dtype:
                    change = Text(f"Was {before[name]}", style="yellow")
                cells.append(change)
            table.add_row(str(index), *cells)
        self.query_one("#schema-summary", Static).update(summary)

    def clear(self) -> None:
        self._schema = ()
        self.query_one("#schema-table", DataTable).clear(columns=True)
        self.query_one("#schema-summary", Static).update("No stage selected")

"""Tests for the individual Replay Textual widgets."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Button, DataTable, Static

from replay.debugger import Debugger
from replay.planner import Planner
from replay.tui.widgets import (
    DataView,
    MetricsView,
    SchemaView,
    SQLView,
    StageNavigator,
)
from replay.tui.widgets.data import PreviewTable


class WidgetApp(App[None]):
    """Mount widgets independently of ReplayApp's orchestration."""

    def __init__(self) -> None:
        super().__init__()
        self.requested_pages: list[int] = []

    def compose(self) -> ComposeResult:
        yield StageNavigator(id="stage-list")
        yield DataView(id="data-view")
        yield SQLView(id="sql-view")
        yield MetricsView(id="metrics-view")
        yield SchemaView(id="schema-view")

    def on_data_view_page_requested(self, event: DataView.PageRequested) -> None:
        if self.query_one(DataView).consume_request(event):
            self.requested_pages.append(event.page)


@pytest.fixture
def debugger(tmp_path: Path) -> Iterator[Debugger]:
    (tmp_path / "flights.csv").write_text(
        "flight_id,origin,passengers\n"
        "1,ATL,180\n"
        "2,JFK,120\n"
        "3,ATL,220\n"
        "4,LAX,190\n"
        "5,JFK,100\n",
        encoding="utf-8",
    )
    with Debugger() as instance:
        instance.register_directory(tmp_path)
        instance.run("SELECT origin, passengers FROM flights WHERE passengers > 150")
        yield instance


@pytest.mark.asyncio
async def test_stage_navigator_initially_empty() -> None:
    app = WidgetApp()
    async with app.run_test():
        navigator = app.query_one(StageNavigator)
        assert navigator.option_count == 0
        assert navigator.selected_stage_id is None


@pytest.mark.asyncio
async def test_stage_navigator_load(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    app = WidgetApp()
    async with app.run_test():
        navigator = app.query_one(StageNavigator)
        navigator.load(result.stages)
        assert navigator.option_count == 3
        assert navigator.highlighted == 0
        assert navigator.selected_stage_id == result.stages[0].stage.id


@pytest.mark.asyncio
async def test_stage_navigator_selection(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    app = WidgetApp()
    async with app.run_test() as pilot:
        navigator = app.query_one(StageNavigator)
        navigator.load(result.stages)
        navigator.focus()
        await pilot.press("down")
        assert navigator.selected_stage_id == result.stages[1].stage.id


@pytest.mark.asyncio
async def test_stage_navigator_reload(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    app = WidgetApp()
    async with app.run_test():
        navigator = app.query_one(StageNavigator)
        navigator.load(result.stages)
        navigator.highlighted = 2
        navigator.load(result.stages[:1])
        assert navigator.option_count == 1
        assert navigator.selected_stage_id == result.stages[0].stage.id
        navigator.load(())
        assert navigator.option_count == 0
        assert navigator.selected_stage_id is None


@pytest.mark.asyncio
async def test_data_view_initially_empty() -> None:
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(DataView)
        assert view.current_page is None
        assert view.query_one("#data-table", DataTable).row_count == 0
        assert view.query_one("#previous-page", Button).disabled
        assert view.query_one("#next-page", Button).disabled


@pytest.mark.asyncio
async def test_data_view_load(debugger: Debugger) -> None:
    page = debugger.page(1, page=1, page_size=2)
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(DataView)
        view.load(page)
        table = view.query_one("#data-table", DataTable)
        assert view.current_page == page
        assert table.row_count == 2
        assert len(table.columns) == len(page.columns)
        assert [cell.plain for cell in table.get_row_at(0)] == [
            "NULL" if value is None else str(value) for value in page.rows[0]
        ]


@pytest.mark.asyncio
async def test_data_view_replaces_rows(debugger: Debugger) -> None:
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(DataView)
        view.load(debugger.page(1, page=1, page_size=2))
        view.load(debugger.page(1, page=3, page_size=2))
        table = view.query_one("#data-table", DataTable)
        assert table.row_count == 1
        assert view.query_one("#next-page", Button).disabled
        assert not view.query_one("#previous-page", Button).disabled


@pytest.mark.asyncio
async def test_data_view_pagination_buttons(debugger: Debugger) -> None:
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(DataView)
        previous = view.query_one("#previous-page", Button)
        next_button = view.query_one("#next-page", Button)

        view.load(debugger.page(1, page=1, page_size=2))
        assert previous.disabled
        assert not next_button.disabled

        view.load(debugger.page(1, page=2, page_size=2))
        assert not previous.disabled
        assert not next_button.disabled

        view.load(debugger.page(1, page=3, page_size=2))
        assert not previous.disabled
        assert next_button.disabled


@pytest.mark.asyncio
async def test_data_view_requests_pages(debugger: Debugger) -> None:
    app = WidgetApp()
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        view.load(debugger.page(1, page=2, page_size=2))
        view.request_previous_page()
        await pilot.pause()
        view.request_next_page()
        await pilot.pause()
        assert app.requested_pages == [1, 3]

        view.request_previous_page()
        view.request_next_page()
        await pilot.pause()
        assert app.requested_pages == [1, 3]


@pytest.mark.asyncio
async def test_data_view_blocks_invalid_requests(debugger: Debugger) -> None:
    app = WidgetApp()
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        view.request_previous_page()
        view.request_next_page()
        view.load(debugger.page(1, page=1, page_size=2))
        view.request_previous_page()
        view.load(debugger.page(1, page=3, page_size=2))
        view.request_next_page()
        await pilot.pause()
        assert app.requested_pages == []


@pytest.mark.asyncio
async def test_data_view_clear(debugger: Debugger) -> None:
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(DataView)
        view.load(debugger.page(1, page=1, page_size=2))
        view.clear()
        table = view.query_one("#data-table", DataTable)
        assert view.current_page is None
        assert table.row_count == 0
        assert len(table.columns) == 0
        assert view.query_one("#previous-page", Button).disabled
        assert view.query_one("#next-page", Button).disabled


@pytest.mark.asyncio
async def test_data_view_empty_result(debugger: Debugger) -> None:
    result = debugger.run("SELECT * FROM flights WHERE passengers > 1000")
    stage_id = result.stages[-1].stage.id
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(DataView)
        view.load(debugger.page(stage_id, page=1, page_size=2))
        table = view.query_one("#data-table", DataTable)
        assert table.row_count == 0
        assert len(table.columns) == 3
        assert view.query_one("#previous-page", Button).disabled
        assert view.query_one("#next-page", Button).disabled


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "NULL"), (42, "42"), ("ATL", "ATL"), ("[bold]", "[bold]")],
)
def test_data_view_value_formatting(value: object, expected: str) -> None:
    assert DataView._format_value(value).plain == expected


@pytest.mark.asyncio
async def test_sql_view_highlights_only_new_filter(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    first, second = result.stages[:2]
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(SQLView)
        content = view.query_one("#sql-content", Static)
        view.load(second.stage, first.stage)
        syntax = content.content
        assert isinstance(syntax, Syntax)
        assert [
            syntax.code.splitlines()[i - 1].strip()
            for i in sorted(syntax.highlight_lines)
        ] == ["WHERE", "passengers > 150"]
        view.load(first.stage)
        assert isinstance(content.content, Syntax)
        assert content.content.highlight_lines == {1, 2, 3}


@pytest.mark.asyncio
async def test_sql_view_highlights_new_blocks_in_advanced_example() -> None:
    path = Path(__file__).parents[1] / "examples/network/advanced.sql"
    stages = Planner().plan(path.read_text(encoding="utf-8"), dialect="teradata")
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(SQLView)

        def highlighted(number: int) -> list[str]:
            view.load(stages[number - 1])
            syntax = view.query_one("#sql-content", Static).content
            assert isinstance(syntax, Syntax)
            lines = syntax.code.splitlines()
            return [lines[i - 1].strip() for i in sorted(syntax.highlight_lines)]

        assert highlighted(6) == ["SELECT", "*", "FROM route_month AS m"]
        for number, month in [(10, "2026-02-01"), (11, "2026-03-01")]:
            lines = highlighted(number)
            assert "FROM ranked" in lines
            assert any(month in line for line in lines)
            assert "FROM route_month AS m" not in lines
        assert highlighted(12) == ["UNION ALL"]
        assert highlighted(13) == ["SELECT", "*", "FROM (", ") AS finalists"]


@pytest.mark.asyncio
async def test_sql_view_load_and_clear(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    stage = result.stages[-1].stage
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(SQLView)
        assert view.sql is None
        view.load(stage)
        assert view.sql == stage.sql
        view.clear()
        assert view.sql is None


@pytest.mark.asyncio
async def test_metrics_view_first_stage(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    current = result.stages[0]
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(MetricsView)
        view.load(current)
        assert view.current == current
        assert view.previous is None
        assert view.row_delta is None
        assert view.row_change_percent is None
        assert view.column_delta is None


@pytest.mark.asyncio
async def test_metrics_view_filter_comparison(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    scan, filtered, _ = result.stages
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(MetricsView)
        view.load(filtered, scan)
        assert view.current == filtered
        assert view.previous == scan
        assert view.row_delta == -2
        assert view.row_change_percent == pytest.approx(-40.0)
        assert view.column_delta == 0


@pytest.mark.asyncio
async def test_metrics_view_projection_comparison(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    _, filtered, projected = result.stages
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(MetricsView)
        view.load(projected, filtered)
        assert view.row_delta == 0
        assert view.row_change_percent == pytest.approx(0.0)
        assert view.column_delta == -1


@pytest.mark.asyncio
async def test_metrics_view_zero_previous_rows(debugger: Debugger) -> None:
    result = debugger.run("SELECT origin FROM flights WHERE passengers > 1000")
    _, filtered, projected = result.stages
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(MetricsView)
        view.load(projected, filtered)
        assert view.row_delta == 0
        assert view.row_change_percent is None
        assert view.column_delta == -2


@pytest.mark.asyncio
async def test_metrics_view_clear(debugger: Debugger) -> None:
    result = debugger.result
    assert result is not None
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(MetricsView)
        view.load(result.stages[1], result.stages[0])
        view.clear()
        assert view.current is None
        assert view.previous is None
        assert view.row_delta is None
        assert view.column_delta is None
        assert view.row_change_percent is None


@pytest.mark.asyncio
async def test_schema_view_load(debugger: Debugger) -> None:
    schema = debugger.schema(1)
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(SchemaView)
        assert view.schema == ()
        view.load(schema)
        table = view.query_one("#schema-table", DataTable)
        assert view.schema == schema
        assert table.row_count == len(schema)
        assert len(table.columns) == 3
        row = table.get_row_at(0)
        assert row[0] == "1"
        assert row[1].plain == schema[0][0]
        assert row[2].plain == schema[0][1]


@pytest.mark.asyncio
async def test_schema_view_replaces_schema(debugger: Debugger) -> None:
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(SchemaView)
        view.load(debugger.schema(1))
        schema = debugger.schema(3)
        view.load(schema)
        table = view.query_one("#schema-table", DataTable)
        assert view.schema == schema
        assert table.row_count == 2
        assert len(table.columns) == 3


@pytest.mark.asyncio
async def test_schema_view_clear(debugger: Debugger) -> None:
    app = WidgetApp()
    async with app.run_test():
        view = app.query_one(SchemaView)
        view.load(debugger.schema(1))
        view.clear()
        table = view.query_one("#schema-table", DataTable)
        assert view.schema == ()
        assert table.row_count == 0
        assert len(table.columns) == 0


@pytest.mark.asyncio
async def test_preview_table_virtualizes_fixed_columns_and_caches() -> None:
    class TableApp(App[None]):
        def compose(self) -> ComposeResult:
            yield PreviewTable(id="preview")

    app = TableApp()
    async with app.run_test(size=(50, 15)) as pilot:
        table = app.query_one("#preview", PreviewTable)
        table.add_columns(*(f"col_{i:02d}" for i in range(30)))
        for row in range(5):
            table.add_row(*(Text(f"r{row}c{col:02d}_val") for col in range(30)))
        for fixed in (0, 2):
            table.fixed_columns = fixed
            table._line_cache.clear()
            await pilot.pause()
            for scroll_x in (0, 5, 40):
                table.scroll_to(x=scroll_x, animate=False, immediate=True)
                await pilot.pause()
                x1, x2 = scroll_x, scroll_x + table.size.width
                got = table._render_line(1, x1, x2, Style())
                want = DataTable._render_line(table, 1, x1, x2, Style())
                assert got.text == want.text
                assert table._render_line(1, x1, x2, Style()) is got


@pytest.mark.asyncio
async def test_stage_navigator_anomaly_badges_and_folded_groups(
    tmp_path: Path,
) -> None:
    orders = tmp_path / "orders.csv"
    dup = tmp_path / "dup.csv"
    orders.write_text("id,k\n1,a\n2,b\n", encoding="utf-8")
    dup.write_text("k,v\na,1\na,2\na,3\n", encoding="utf-8")
    with Debugger() as db:
        db.register("orders", orders)
        db.register("dup", dup)
        result = db.run(
            "WITH joined AS ("
            "  SELECT o.id, d.v FROM orders o LEFT JOIN dup d ON o.k = d.k"
            ") SELECT * FROM joined WHERE id > 999"
        )
        app = WidgetApp()
        async with app.run_test(size=(60, 20)) as pilot:
            nav = app.query_one(StageNavigator)
            nav.load(result.stages, result.plan)
            await pilot.pause()
            # Stage 2 multiplies 2 -> 4 (join fanout)
            fanout = nav.anomaly_summary(2)
            assert fanout is not None and fanout[0] == "×"
            # Final filter drops all rows to 0
            empty = nav.anomaly_summary(result.stages[-1].stage.id)
            assert empty is not None and empty[0] == "!" and empty[1] == "high"
            # Collapse all groups and verify the badge surfaces on the folded header
            nav.action_fold_all(True)
            await pilot.pause()
            headers = [str(opt.prompt) for opt in nav.options]
            assert any("CTE: joined" in h and "×" in h for h in headers)

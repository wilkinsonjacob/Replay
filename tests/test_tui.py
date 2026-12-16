from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import PropertyMock, patch

import pytest
from rich.text import Text
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Static,
    TabbedContent,
    TabPane,
)

from replay.connectors import (
    ExtractionLimitError,
    ExtractionProgress,
    ExtractionStatus,
    TableReference,
)
from replay.debugger import Debugger
from replay.engine import Engine
from replay.exceptions import InspectionError, StageNotFoundError
from replay.tui import ReplayApp
from replay.tui.extraction import ExtractionApp, Preparation
from replay.tui.screens import HelpScreen
from replay.tui.widgets import (
    DataView,
    MetricsView,
    SchemaView,
    SQLView,
    StageNavigator,
)


def test_app_initialization() -> None:
    app = ReplayApp()
    assert app.TITLE == "Replay"
    assert app.SUB_TITLE == "SQL Pipeline Debugger"


@pytest.mark.asyncio
async def test_app_mounts() -> None:
    app = ReplayApp()
    async with app.run_test():
        assert app.is_running


@pytest.mark.asyncio
async def test_app_header() -> None:
    app = ReplayApp()
    async with app.run_test():
        assert len(app.query(Header)) == 1


@pytest.mark.asyncio
async def test_app_footer() -> None:
    app = ReplayApp()
    async with app.run_test():
        assert len(app.query(Footer)) == 1


@pytest.mark.asyncio
async def test_app_workspace() -> None:
    app = ReplayApp()
    async with app.run_test():
        workspace = app.query_one(
            "#workspace",
            Horizontal,
        )
        assert workspace.is_mounted


@pytest.mark.asyncio
async def test_app_sidebar() -> None:
    app = ReplayApp()
    async with app.run_test():
        sidebar = app.query_one(
            "#sidebar",
            Vertical,
        )
        assert sidebar.is_mounted


@pytest.mark.asyncio
async def test_app_main_container() -> None:
    app = ReplayApp()
    async with app.run_test():
        main = app.query_one(
            "#main",
            Vertical,
        )
        assert main.is_mounted


@pytest.mark.asyncio
async def test_app_inspector() -> None:
    app = ReplayApp()
    async with app.run_test():
        inspector = app.query_one(
            "#inspector",
            TabbedContent,
        )
        assert inspector.is_mounted
        assert len(inspector.query(TabPane)) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tab_id",
    [
        "data-tab",
        "sql-tab",
        "metrics-tab",
        "schema-tab",
    ],
)
async def test_app_inspector_tabs(
    tab_id: str,
) -> None:
    app = ReplayApp()
    async with app.run_test():
        tab = app.query_one(
            f"#{tab_id}",
            TabPane,
        )
        assert tab.is_mounted


@pytest.mark.asyncio
async def test_app_default_tab() -> None:
    app = ReplayApp()
    async with app.run_test():
        inspector = app.query_one(
            "#inspector",
            TabbedContent,
        )
        assert inspector.active == "data-tab"


@pytest.mark.asyncio
async def test_app_status_bar() -> None:
    app = ReplayApp()
    async with app.run_test():
        status = app.query_one(
            "#status-bar",
            Static,
        )
        assert status.is_mounted


@pytest.mark.asyncio
async def test_app_switch_tabs() -> None:
    app = ReplayApp()
    async with app.run_test() as pilot:
        inspector = app.query_one(
            "#inspector",
            TabbedContent,
        )
        for tab_id in (
            "sql-tab",
            "metrics-tab",
            "schema-tab",
            "data-tab",
        ):
            inspector.active = tab_id
            await pilot.pause()
            assert inspector.active == tab_id


@pytest.fixture
def tui_debugger(
    tmp_path: Path,
) -> Iterator[Debugger]:
    flights = tmp_path / "flights.csv"

    flights.write_text(
        "flight_id,origin,passengers\n"
        "1001,ATL,180\n"
        "1002,ATL,150\n"
        "1003,JFK,200\n"
        "1004,LAX,175\n"
        "1005,ORD,\n"
        "1006,MIA,120\n",
        encoding="utf-8",
    )

    airports = tmp_path / "airports.parquet"

    with Engine() as engine:
        engine.execute(
            """
            COPY (
                SELECT *
                FROM (
                    VALUES
                        ('ATL', 'South'),
                        ('ATL', 'Southeast'),
                        ('JFK', 'Northeast'),
                        ('LAX', 'West'),
                        ('ORD', 'Midwest')
                ) AS t(airport_code, region)
            ) TO ? (FORMAT PARQUET)
            """,
            [str(airports)],
        )

    with Debugger() as debugger:
        debugger.register_directory(tmp_path)

        debugger.run("""
            SELECT
                f.origin,
                SUM(f.passengers) AS passengers,
                COUNT(*) AS flights
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
            WHERE f.passengers > 150
            GROUP BY f.origin
        """)

        yield debugger


def test_app_default_page_size() -> None:
    app = ReplayApp()

    assert app.page_size == 100


def test_app_custom_page_size() -> None:
    app = ReplayApp(page_size=25)

    assert app.page_size == 25


@pytest.mark.parametrize(
    "page_size",
    [0, -1, -100],
)
def test_app_invalid_page_size(
    page_size: int,
) -> None:
    with pytest.raises(ValueError):
        ReplayApp(page_size=page_size)


@pytest.mark.asyncio
async def test_app_without_debugger() -> None:
    app = ReplayApp()

    async with app.run_test():
        assert app.selected_stage_id is None

        assert app.query_one(StageNavigator).option_count == 0

        assert app.query_one(DataView).current_page is None


@pytest.mark.asyncio
async def test_app_without_execution() -> None:
    with Debugger() as debugger:
        app = ReplayApp(debugger)

        async with app.run_test():
            assert app.selected_stage_id is None

            assert app.query_one(StageNavigator).option_count == 0


@pytest.mark.asyncio
async def test_app_loads_execution(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        navigator = app.query_one(StageNavigator)

        assert navigator.option_count == 4
        assert app.selected_stage_id == 1


@pytest.mark.asyncio
async def test_app_default_stage_data(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        view = app.query_one(DataView)

        assert view.current_page == (tui_debugger.page(1))


@pytest.mark.asyncio
async def test_app_default_stage_sql(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        view = app.query_one(SQLView)

        assert view.sql == (tui_debugger.get_stage(1).stage.sql)


@pytest.mark.asyncio
async def test_app_default_stage_metrics(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        view = app.query_one(MetricsView)

        assert view.current == (tui_debugger.get_stage(1))

        assert view.previous is None


@pytest.mark.asyncio
async def test_app_default_stage_schema(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        view = app.query_one(SchemaView)

        assert view.schema == (tui_debugger.schema(1))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage_id",
    [1, 2, 3, 4],
)
async def test_app_select_stage(
    tui_debugger: Debugger,
    stage_id: int,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        app.select_stage(stage_id)

        await pilot.pause()

        assert app.selected_stage_id == stage_id

        assert app.query_one(StageNavigator).selected_stage_id == stage_id

        assert app.query_one(DataView).current_page == (tui_debugger.page(stage_id))

        assert app.query_one(SQLView).sql == (
            tui_debugger.get_stage(stage_id).stage.sql
        )

        assert app.query_one(MetricsView).current == (tui_debugger.get_stage(stage_id))

        assert app.query_one(SchemaView).schema == (tui_debugger.schema(stage_id))


@pytest.mark.asyncio
async def test_app_stage_metrics_comparison(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        app.select_stage(2)

        view = app.query_one(MetricsView)

        assert view.row_delta == 2

        assert view.row_change_percent == (pytest.approx(33.333333))

        assert view.column_delta == 2


@pytest.mark.asyncio
async def test_app_filter_metrics_comparison(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        app.select_stage(3)

        view = app.query_one(MetricsView)

        assert view.row_delta == -4

        assert view.row_change_percent == (pytest.approx(-50.0))


@pytest.mark.asyncio
async def test_app_stage_navigation_event(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        navigator = app.query_one(StageNavigator)

        navigator.highlighted = 2

        await pilot.pause()

        assert app.selected_stage_id == 3

        assert app.query_one(DataView).current_page == (tui_debugger.page(3))


@pytest.mark.asyncio
async def test_app_stage_keyboard_navigation(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        app.query_one(StageNavigator).focus()

        await pilot.press("down")
        await pilot.pause()

        assert app.selected_stage_id == 2

        await pilot.press("down")
        await pilot.pause()

        assert app.selected_stage_id == 3

        await pilot.press("up")
        await pilot.pause()

        assert app.selected_stage_id == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage_id",
    [0, -1, 5, 100],
)
async def test_app_invalid_stage(
    tui_debugger: Debugger,
    stage_id: int,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        with pytest.raises(StageNotFoundError):
            app.select_stage(stage_id)

        assert app.selected_stage_id == 1


@pytest.mark.asyncio
async def test_app_custom_pagination(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test():
        view = app.query_one(DataView)
        page = view.current_page

        assert page is not None
        assert page.page_size == 2
        assert page.total_pages == 3
        assert len(page.rows) == 2


@pytest.mark.asyncio
async def test_app_load_page(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test():
        app.load_page(2)

        assert app.query_one(DataView).current_page == (
            tui_debugger.page(
                1,
                page=2,
                page_size=2,
            )
        )


@pytest.mark.asyncio
async def test_app_next_page_request(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test() as pilot:
        view = app.query_one(DataView)

        view.request_next_page()

        await pilot.pause()

        page = view.current_page

        assert page is not None
        assert page.page == 2


@pytest.mark.asyncio
async def test_app_previous_page_request(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test() as pilot:
        app.load_page(2)

        view = app.query_one(DataView)

        view.request_previous_page()

        await pilot.pause()

        page = view.current_page

        assert page is not None
        assert page.page == 1


@pytest.mark.asyncio
async def test_app_next_page_button(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.click("#next-page")
        await pilot.pause()

        page = app.query_one(DataView).current_page

        assert page is not None
        assert page.page == 2


@pytest.mark.asyncio
async def test_app_previous_page_button(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test(size=(120, 40)) as pilot:
        app.load_page(2)

        await pilot.pause()
        await pilot.click("#previous-page")
        await pilot.pause()

        page = app.query_one(DataView).current_page

        assert page is not None
        assert page.page == 1


@pytest.mark.asyncio
async def test_app_page_resets_on_stage_change(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test() as pilot:
        app.load_page(3)
        app.select_stage(2)

        await pilot.pause()

        page = app.query_one(DataView).current_page

        assert page is not None
        assert page.stage_id == 2
        assert page.page == 1


@pytest.mark.asyncio
async def test_app_pagination_preserves_stage(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test():
        app.select_stage(2)
        app.load_page(2)

        assert app.selected_stage_id == 2

        assert app.query_one(SQLView).sql == (tui_debugger.get_stage(2).stage.sql)

        assert app.query_one(SchemaView).schema == (tui_debugger.schema(2))


@pytest.mark.asyncio
async def test_app_final_page(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test():
        app.load_page(3)

        view = app.query_one(DataView)
        page = view.current_page

        assert page is not None
        assert page.has_next is False

        assert view.query_one(
            "#next-page",
            Button,
        ).disabled


@pytest.mark.asyncio
async def test_app_invalid_page(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test():
        with pytest.raises(ValueError):
            app.load_page(100)

        page = app.query_one(DataView).current_page

        assert page is not None
        assert page.page == 1


@pytest.mark.asyncio
async def test_app_empty_stage(
    tui_debugger: Debugger,
) -> None:
    tui_debugger.run("""
        SELECT *
        FROM flights
        WHERE passengers > 1000
    """)

    app = ReplayApp(tui_debugger)

    async with app.run_test():
        app.select_stage(2)

        view = app.query_one(DataView)
        page = view.current_page

        assert page is not None
        assert page.rows == ()
        assert page.total_rows == 0

        assert view.query_one(DataTable).row_count == 0

        assert view.query_one(
            "#next-page",
            Button,
        ).disabled


@pytest.mark.asyncio
async def test_app_aggregate_result(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        app.select_stage(4)

        page = app.query_one(DataView).current_page

        assert page is not None

        assert page.rows == (
            ("ATL", 360, 2),
            ("JFK", 200, 1),
            ("LAX", 175, 1),
        )


@pytest.mark.asyncio
async def test_app_reload_execution(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        app.select_stage(4)

        tui_debugger.run("SELECT * FROM flights")

        app.load_execution()

        await pilot.pause()

        assert app.selected_stage_id == 1

        assert app.query_one(StageNavigator).option_count == 1

        assert app.query_one(DataView).current_page == (tui_debugger.page(1))


@pytest.mark.asyncio
async def test_app_tab_switch_preserves_stage(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        app.select_stage(3)

        inspector = app.query_one(
            "#inspector",
            TabbedContent,
        )

        for tab_id in (
            "sql-tab",
            "metrics-tab",
            "schema-tab",
            "data-tab",
        ):
            inspector.active = tab_id

            await pilot.pause()

            assert app.selected_stage_id == 3


@pytest.mark.asyncio
async def test_app_tab_switch_preserves_page(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(
        tui_debugger,
        page_size=2,
    )

    async with app.run_test() as pilot:
        app.load_page(2)

        inspector = app.query_one(
            "#inspector",
            TabbedContent,
        )

        inspector.active = "sql-tab"
        await pilot.pause()

        inspector.active = "data-tab"
        await pilot.pause()

        page = app.query_one(DataView).current_page

        assert page is not None
        assert page.page == 2


@pytest.mark.asyncio
async def test_app_does_not_close_debugger(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        assert tui_debugger.closed is False

    assert tui_debugger.closed is False

    assert tui_debugger.preview(1)


@pytest.mark.asyncio
async def test_app_does_not_modify_execution(
    tui_debugger: Debugger,
) -> None:
    original = tui_debugger.result

    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        app.select_stage(2)
        app.select_stage(3)
        app.select_stage(4)

        await pilot.pause()

        assert tui_debugger.result is original

    assert tui_debugger.result is original

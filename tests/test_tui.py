import asyncio
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import PropertyMock, patch

import pytest
from rich.text import Text
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    OptionList,
    Select,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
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
from replay.exploration import Exploration
from replay.models import Operation, Stage, StageResult
from replay.tui import ReplayApp
from replay.tui.extraction import ExtractionApp, Preparation
from replay.tui.screens import HelpScreen
from replay.tui.screens.edit import EditSqlScreen, ForkDiffScreen, SqlTextArea
from replay.tui.screens.explore import AnomalyRowsScreen, DataPrompt
from replay.tui.screens.settings import Settings
from replay.tui.widgets import (
    DataView,
    MetricsView,
    SchemaView,
    SQLView,
    StageNavigator,
)
from replay.tui.widgets.stages import describe_stage


@pytest.fixture(autouse=True)
def preferences_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("typer.get_app_dir", lambda name: str(tmp_path))


@pytest.mark.asyncio
async def test_saved_settings(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger, page_size=17)
    async with app.run_test(size=(120, 32)) as pilot:
        await pilot.press("comma")
        screen = app.screen
        assert screen.query_one("#rows", Input).value == "100"
        screen.query_one("#rows", Input).value = "2"
        screen.query_one("#width", Input).value = "39"
        screen.query_one("#theme", Select).value = "nord"
        screen.query_one("#startup", Select).value = "sql-tab"
        await pilot.click("#save")

    loader = ExtractionApp(Preparation([]), lambda: None)
    async with loader.run_test():
        assert loader.theme == "nord"

    saved = ReplayApp(tui_debugger)
    async with saved.run_test(size=(120, 32)):
        assert saved.page_size == 2
        assert saved.theme == "nord"
        assert saved.query_one("#sidebar").region.width == 39
        assert saved.query_one(TabbedContent).active == "sql-tab"
        assert saved.query_one(SQLView).sql
    assert ReplayApp(page_size=7).page_size == 7


@pytest.mark.asyncio
async def test_invalid_settings_and_cancel(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{broken")
    app = ReplayApp()
    async with app.run_test(size=(100, 32)) as pilot:
        assert app.page_size == 100
        await pilot.press("comma")
        app.screen.query_one("#rows", Input).value = "0"
        await pilot.click("#save")
        assert app.screen.query("#save")
        await pilot.press("escape")
        assert not app.screen.query("#save")
        assert path.read_text() == "{broken"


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

    async with app.run_test() as pilot:
        await pilot.press("2")
        view = app.query_one(SQLView)

        assert view.sql == (tui_debugger.get_stage(1).stage.sql)


@pytest.mark.asyncio
async def test_app_default_stage_metrics(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        await pilot.press("3")
        view = app.query_one(MetricsView)

        assert view.current == (tui_debugger.get_stage(1))

        assert view.previous is None


@pytest.mark.asyncio
async def test_app_default_stage_schema(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        await pilot.press("4")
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

        assert not app.query_one(SQLView).sql
        await pilot.press("2")
        assert app.query_one(SQLView).sql == (
            tui_debugger.get_stage(stage_id).stage.sql
        )

        await pilot.press("3")
        assert app.query_one(MetricsView).current == (tui_debugger.get_stage(stage_id))

        await pilot.press("4")
        assert app.query_one(SchemaView).schema == (tui_debugger.schema(stage_id))


@pytest.mark.asyncio
async def test_app_stage_metrics_comparison(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        app.select_stage(2)

        await pilot.press("3")
        view = app.query_one(MetricsView)

        assert view.row_delta == 2

        assert view.row_change_percent == (pytest.approx(33.333333))

        assert view.column_delta == 2


@pytest.mark.asyncio
async def test_app_filter_metrics_comparison(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test() as pilot:
        app.select_stage(3)

        await pilot.press("3")
        view = app.query_one(MetricsView)

        assert view.row_delta == -4

        assert view.row_change_percent == (pytest.approx(-50.0))


@pytest.mark.asyncio
async def test_app_stage_navigation_event(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)

    async with app.run_test():
        navigator = app.query_one(StageNavigator)

        navigator.highlighted = 2

        await wait_for_stage(app, 3)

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
        await wait_for_stage(app, 2)

        assert app.selected_stage_id == 2

        await pilot.press("down")
        await wait_for_stage(app, 3)

        assert app.selected_stage_id == 3

        await pilot.press("up")
        await wait_for_stage(app, 2)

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

    async with app.run_test() as pilot:
        app.select_stage(2)
        app.load_page(2)

        assert app.selected_stage_id == 2

        await pilot.press("2")
        assert app.query_one(SQLView).sql == (tui_debugger.get_stage(2).stage.sql)

        await pilot.press("4")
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "tab_id"),
    [
        ("1", "data-tab"),
        ("2", "sql-tab"),
        ("3", "metrics-tab"),
        ("4", "schema-tab"),
    ],
)
async def test_app_tab_shortcuts(
    key: str,
    tab_id: str,
) -> None:
    app = ReplayApp()

    async with app.run_test() as pilot:
        await pilot.press(key)
        await pilot.pause()

        inspector = app.query_one(TabbedContent)
        assert inspector.active == tab_id


@pytest.mark.asyncio
async def test_app_focus_stages_shortcut() -> None:
    app = ReplayApp()

    async with app.run_test() as pilot:
        await pilot.press("s")
        await pilot.pause()

        navigator = app.query_one(StageNavigator)
        assert navigator.has_focus


@pytest.mark.asyncio
async def test_rapid_page_steps_follow_the_requested_page(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=1)
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        for _ in range(3):
            app.action_next_page()
        await pilot.pause()
        assert view.current_page == tui_debugger.page(1, page=4, page_size=1)

        for _ in range(4):
            app.action_previous_page()
        app.action_next_page()
        await pilot.pause()
        assert view.current_page == tui_debugger.page(1, page=2, page_size=1)


@pytest.mark.asyncio
async def test_page_buttons_and_keys_share_the_same_target(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=1)
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        view.request_next_page()
        app.action_next_page()
        view.request_next_page()
        await pilot.pause()
        assert view.current_page == tui_debugger.page(1, page=4, page_size=1)


@pytest.mark.asyncio
async def test_app_next_page_shortcut(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)

    async with app.run_test() as pilot:
        await pilot.press("n")
        await pilot.pause()

        view = app.query_one(DataView)

        assert view.current_page is not None
        assert view.current_page.page == 2


@pytest.mark.asyncio
async def test_app_previous_page_shortcut(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)

    async with app.run_test() as pilot:
        app.load_page(2)
        await pilot.pause()

        await pilot.press("p")
        await pilot.pause()

        view = app.query_one(DataView)

        assert view.current_page is not None
        assert view.current_page.page == 1


@pytest.mark.asyncio
async def test_app_previous_page_shortcut_at_boundary(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)

    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.pause()

        view = app.query_one(DataView)

        assert view.current_page is not None
        assert view.current_page.page == 1


@pytest.mark.asyncio
async def test_app_next_page_shortcut_at_boundary(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)

    async with app.run_test() as pilot:
        view = app.query_one(DataView)

        assert view.current_page is not None

        last_page = view.current_page.total_pages

        app.load_page(last_page)
        await pilot.pause()

        await pilot.press("n")
        await pilot.pause()

        assert view.current_page is not None
        assert view.current_page.page == last_page


@pytest.mark.asyncio
async def test_app_pagination_shortcuts_without_execution() -> None:
    app = ReplayApp()

    async with app.run_test() as pilot:
        await pilot.press("n", "p")
        await pilot.pause()

        assert app.query_one(DataView).current_page is None


@pytest.mark.asyncio
async def test_app_notify_error() -> None:
    app = ReplayApp()
    async with app.run_test():
        with patch.object(app, "notify") as notify:
            app._notify_error(
                "Test error",
                ValueError("Invalid value"),
            )
            notify.assert_called_once_with(
                "Invalid value",
                title="Test error",
                severity="error",
                timeout=5,
            )


@pytest.mark.asyncio
async def test_app_pagination_error_notification(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test() as pilot:
        with patch.object(app, "notify") as notify:
            view = app.query_one(DataView)
            view.post_message(DataView.PageRequested(100))
            await pilot.pause()
            notify.assert_called_once()
            assert notify.call_args.kwargs["title"] == ("Pagination failed")
            assert notify.call_args.kwargs["severity"] == "error"


@pytest.mark.asyncio
async def test_app_pagination_error_preserves_page(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        assert view.current_page is not None
        original_page = view.current_page
        view.post_message(DataView.PageRequested(100))
        await pilot.pause()
        assert view.current_page == original_page


@pytest.mark.asyncio
async def test_app_stage_selection_error_notification(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        with (
            patch.object(app, "notify") as notify,
            patch.object(
                tui_debugger,
                "page",
                side_effect=InspectionError("Inspection failed"),
            ),
        ):
            await pilot.press("down")
            await pilot.pause(0.2)
            notify.assert_called_once()
            assert notify.call_args.kwargs["title"] == ("Stage selection failed")


@pytest.mark.asyncio
async def test_app_stage_error_preserves_selection(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        original_stage = app.selected_stage_id
        with patch.object(
            tui_debugger,
            "page",
            side_effect=InspectionError("Inspection failed"),
        ):
            await pilot.press("down")
            await pilot.pause(0.2)
        assert app.selected_stage_id == original_stage
        navigator = app.query_one(StageNavigator)
        assert navigator.selected_stage_id == original_stage


@pytest.mark.asyncio
async def test_app_recovers_after_pagination_error(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        view.post_message(DataView.PageRequested(100))
        await pilot.pause()
        view.request_next_page()
        await pilot.pause()
        assert view.current_page is not None
        assert view.current_page.page == 2


@pytest.mark.asyncio
async def test_app_recovers_after_stage_error(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        with patch.object(
            tui_debugger,
            "page",
            side_effect=InspectionError("Inspection failed"),
        ):
            await pilot.press("down")
            await pilot.pause(0.2)
        assert app.selected_stage_id == 1
        await pilot.press("down")
        await wait_for_stage(app, 2)
        assert app.selected_stage_id == 2


@pytest.mark.asyncio
async def test_app_help_shortcut() -> None:
    app = ReplayApp()
    async with app.run_test() as pilot:
        await pilot.press("?")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["escape", "?"])
async def test_app_close_help(key: str) -> None:
    app = ReplayApp()
    async with app.run_test() as pilot:
        await pilot.press("?")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)
        await pilot.press(key)
        await pilot.pause()
        assert not isinstance(app.screen, HelpScreen)


@pytest.mark.asyncio
async def test_app_help_preserves_selection(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        app.select_stage(2)
        await pilot.press("?")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.selected_stage_id == 2


@pytest.mark.asyncio
async def test_app_help_preserves_page(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test() as pilot:
        app.load_page(2)
        await pilot.press("?")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        view = app.query_one(DataView)
        assert view.current_page is not None
        assert view.current_page.page == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("tab_key", ["2", "3", "4"])
@pytest.mark.parametrize("page_key", ["p", "n"])
async def test_app_pagination_ignored_outside_data_tab(
    tui_debugger: Debugger,
    tab_key: str,
    page_key: str,
) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test() as pilot:
        app.load_page(2)
        await pilot.press(tab_key)
        await pilot.pause()
        await pilot.press(page_key)
        await pilot.pause()
        view = app.query_one(DataView)
        assert view.current_page is not None
        assert view.current_page.page == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("equivalent", "expected"),
    [
        (True, "Verified"),
        (False, "Verification failed"),
        (None, "Not verified"),
    ],
)
async def test_app_verification_status(
    tui_debugger: Debugger,
    equivalent: bool | None,
    expected: str,
) -> None:
    result = tui_debugger.result
    assert result is not None
    modified_result = replace(
        result,
        equivalent=equivalent,
    )
    with patch.object(
        type(tui_debugger),
        "result",
        new_callable=PropertyMock,
        return_value=modified_result,
    ):
        app = ReplayApp(tui_debugger)
        async with app.run_test():
            status = app.query_one("#status-bar", Static)
            content = status.content
            assert isinstance(content, Text)
            assert expected in content.plain


@pytest.mark.asyncio
async def test_app_stage_title_contains_metrics(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test():
        app.select_stage(1)
        title = app.query_one("#stage-title", Static)
        content = title.content
        assert isinstance(content, Text)
        assert "01" in content.plain
        assert "6 rows" in content.plain
        assert "3 columns" in content.plain


@pytest.mark.asyncio
async def test_preparation_cancel() -> None:
    a, b = TableReference("a"), TableReference("b")
    state = Preparation([a, b])
    stopped = Event()

    def work() -> None:
        state.phase("Extracting source tables")
        state.update(ExtractionProgress(b, ExtractionStatus.COMPLETE, rows_fetched=12))
        state.update(
            ExtractionProgress(
                a,
                ExtractionStatus.EXTRACTING,
                rows_fetched=1234,
                batches_fetched=3,
                bytes_written=555,
            )
        )
        state.cancel.wait(5)
        stopped.set()
        state.check()

    app = ExtractionApp(state, work)
    async with app.run_test() as pilot:
        await pilot.pause(0.25)
        assert "1,234 rows" in str(app.query_one("#source-0", Static).content)
        assert "1/2 tables complete" in str(app.query_one("#summary", Static).content)
        assert "50%" in str(app.query_one("#summary", Static).content)
        assert "100%" in str(app.query_one("#source-1", Static).content)
        active = str(app.query_one("#source-0", Static).content)
        assert "━" in active and "%" not in active
        state.update(
            ExtractionProgress(
                a, ExtractionStatus.EXTRACTING, rows_fetched=1500, total_rows=2000
            )
        )
        await pilot.pause(0.2)
        assert "75%" in str(app.query_one("#source-0", Static).content)
        await pilot.press("escape")
        await pilot.pause(0.2)
    assert stopped.is_set() and app.return_value is False


@pytest.mark.asyncio
async def test_preparation_limit_error() -> None:
    def work() -> None:
        raise ExtractionLimitError("max_total_rows", 10, 11)

    app = ExtractionApp(Preparation([TableReference("t")]), work)
    async with app.run_test() as pilot:
        await pilot.pause(0.25)
        assert "11 > 10" in str(app.query_one("#failure", Static).content)
        await pilot.press("escape")
    assert app.return_value is False


@pytest.mark.asyncio
async def test_preparation_success() -> None:
    app = ExtractionApp(Preparation([TableReference("t")]), lambda: None)
    async with app.run_test() as pilot:
        await pilot.pause(0.25)
    assert app.return_value is True


async def wait_for_stage(app: ReplayApp, stage_id: int) -> None:
    async with asyncio.timeout(3):
        while app.selected_stage_id != stage_id:
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_unchanged_grid_reuses_cells_but_not_position(
    tui_debugger: Debugger,
) -> None:
    columns = ", ".join(f"{i} AS field_{i}" for i in range(123))
    result = tui_debugger.run(f"SELECT {columns} FROM flights")
    page = tui_debugger.page(len(result.plan))
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        table = view.query_one(DataTable)
        view.load(page)
        await pilot.pause()
        table.move_cursor(row=2)
        table.scroll_to(x=100, animate=False)
        await pilot.pause()
        assert table.scroll_x > 0

        with patch.object(table, "clear", wraps=table.clear) as clear:
            view.load(replace(page, stage_id=page.stage_id + 1))
            await pilot.pause()
            clear.assert_not_called()
        assert table.cursor_row == 0 and table.scroll_x == 0

        # Numerically equal values may have different visible text.
        changed = (0.0, *page.rows[0][1:])
        view.load(replace(page, rows=(changed, *page.rows[1:])))
        assert table.get_row_at(0)[0].plain == "0.0"


@pytest.mark.asyncio
async def test_wide_page_skips_per_cell_rich_measurement(
    tui_debugger: Debugger,
) -> None:
    columns = ", ".join(f"{i} AS field_{i}" for i in range(122))
    result = tui_debugger.run(f"SELECT {columns}, '東京東京東京' AS city FROM flights")
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        table = app.query_one(DataTable)
        with patch.object(
            Text, "__rich_measure__", autospec=True, side_effect=Text.__rich_measure__
        ) as measure:
            app.select_stage(len(result.plan))
            await pilot.pause()
            assert measure.call_count < 2 * len(table.columns)
        table.scroll_to(x=table.max_scroll_x, animate=False)
        await pilot.pause()
        assert "東京東京東京" in table.render_line(1).text


@pytest.mark.asyncio
async def test_wide_table_only_renders_visible_cells(tui_debugger: Debugger) -> None:
    columns = ", ".join(f"{i} AS field_{i}" for i in range(123))
    result = tui_debugger.run(f"SELECT {columns} FROM flights")
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        table = app.query_one(DataTable)
        with patch.object(table, "_render_cell", wraps=table._render_cell) as render:
            app.select_stage(len(result.plan))
            await pilot.pause()
            assert "field_0" in table.render_line(0).text
            assert render.call_count < 123
            render.reset_mock()
            table.scroll_to(x=table.max_scroll_x, animate=False)
            await pilot.pause()
            assert "field_122" in table.render_line(0).text
            assert render.call_count < 123


@pytest.mark.asyncio
async def test_cancel_active_query(tui_debugger: Debugger) -> None:
    tui_debugger.run(
        "SELECT origin FROM flights WHERE passengers > 150 ORDER BY origin", lazy=True
    )
    original = Engine.materialize
    started = Event()

    def slow(engine: Engine, name: str, sql: str) -> None:
        started.set()
        original(engine, name, "SELECT sum(hash(i)) FROM range(10000000000) t(i)")

    app = ReplayApp(tui_debugger)
    async with app.run_test():
        with patch.object(Engine, "materialize", slow):
            app.select_stage(2)
            assert await asyncio.to_thread(started.wait, 3)
            app.action_cancel_load()
            assert app.selected_stage_id == 1
        app.select_stage(2)
        await wait_for_stage(app, 2)
        assert tui_debugger.preview(2)


@pytest.mark.asyncio
async def test_background_navigation(tui_debugger: Debugger) -> None:
    tui_debugger.run(
        "SELECT origin FROM flights WHERE passengers > 150 ORDER BY origin", lazy=True
    )
    app = ReplayApp(tui_debugger)
    started, release = Event(), Event()
    original = tui_debugger.get_stage

    def delayed(stage_id: int) -> StageResult:
        if stage_id == 2:
            started.set()
            assert release.wait(3)
        return original(stage_id)

    async with app.run_test() as pilot:
        with patch.object(tui_debugger, "get_stage", side_effect=delayed):
            app.select_stage(2)
            try:
                popup = app.query_one("#stage-loading")
                assert not popup.display
                await pilot.press("2")
                assert started.is_set()
                assert app.selected_stage_id == 1
                await pilot.pause(0.3)
                assert popup.display
                nav = app.query_one(StageNavigator)
                assert "Loading" in str(nav.get_option("2").prompt)
                assert app.query_one(StageNavigator).selected_stage_id == 2
                assert app.query_one(TabbedContent).active == "sql-tab"
                app.select_stage(3)
            finally:
                release.set()
            await wait_for_stage(app, 3)
            assert not popup.display


@pytest.mark.asyncio
async def test_lazy_navigation(tui_debugger: Debugger) -> None:
    snapshot = tui_debugger.run(
        "SELECT origin FROM flights WHERE passengers > 150 ORDER BY origin", lazy=True
    )
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        nav = app.query_one(StageNavigator)
        assert nav.option_count == len(snapshot.plan)
        assert "On demand" in str(nav.get_option_at_index(1).prompt)
        assert tui_debugger.result is snapshot
        await pilot.press("down")
        await wait_for_stage(app, 2)
        assert nav.selected_stage_id == 2
        assert "On demand" not in str(nav.get_option_at_index(1).prompt)
        assert tui_debugger.result and len(tui_debugger.result.stages) == 3
        app.select_stage(len(snapshot.plan))
        await wait_for_stage(app, len(snapshot.plan))
        assert nav.selected_stage_id == len(snapshot.plan)
        await pilot.press("3")
        assert app.query_one(MetricsView).previous == tui_debugger.get_stage(
            len(snapshot.plan) - 1
        )


@pytest.mark.asyncio
async def test_cte_groups_and_stage_selection(tui_debugger: Debugger) -> None:
    tui_debugger.run("""
        WITH busy AS (SELECT * FROM flights WHERE passengers > 150),
        totals AS (SELECT origin, COUNT(*) AS n FROM busy GROUP BY origin)
        SELECT origin FROM totals
    """)
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        nav = app.query_one(StageNavigator)
        assert nav.option_count == 9
        assert nav.stage_title(2) == "Filter passengers > 150"
        assert nav.stage_title(3) == "Read CTE busy"
        assert nav.stage_title(4) == "Group by origin"
        assert nav.stage_title(6) == "Select 1 column"
        assert "\n" not in str(nav.get_option("2").prompt)
        assert "↓" in str(nav.get_option("2").prompt)
        await pilot.press("z")
        assert nav.option_count == 3
        await pilot.press("x")
        assert nav.option_count == 9
        nav.reveal(1)
        await pilot.press("left")
        assert nav.option_count == 7
        assert app.selected_stage_id == 1
        await pilot.press("down", "down")
        await wait_for_stage(app, 3)
        assert app.selected_stage_id == 3
        await pilot.press("left", "enter", "down", "down")
        await wait_for_stage(app, 4)
        assert app.selected_stage_id == 4
        app.select_stage(2)
        await pilot.pause()
        assert nav.option_count == 9
        assert nav.selected_stage_id == 2
        assert app.selected_stage_id == 2


@pytest.mark.asyncio
async def test_metrics_reports(tui_debugger: Debugger) -> None:
    tui_debugger.run("SELECT * FROM flights WHERE passengers > 100")
    app = ReplayApp(tui_debugger)
    async with app.run_test(size=(110, 32)) as pilot:
        app.select_stage(2)
        await pilot.press("3")
        for mode, expected in [
            ("details", "Remaining"),
            ("profile", "OPERATORS"),
            ("size", "Arrow estimate"),
            ("columns", "Median"),
            ("pipeline", "Scan flights"),
            ("overview", "Expansion"),
        ]:
            await pilot.click("#metrics-" + mode)
            await pilot.pause(0.15)
            assert expected in str(app.query_one("#metrics-content", Static).content)


@pytest.mark.asyncio
async def test_profile_breakdown_resizes(tui_debugger: Debugger) -> None:
    tui_debugger.run("SELECT * FROM flights WHERE passengers > 100")
    app = ReplayApp(tui_debugger)
    async with app.run_test(size=(140, 32)) as pilot:
        app.select_stage(2)
        await pilot.press("3")
        await pilot.click("#metrics-profile")
        await pilot.pause(0.15)
        content = str(app.query_one("#metrics-content", Static).content)
        assert "Stage rerun" in content and "overlap" in content
        assert "Full bar" in content and "slowest" in content
        for width in (140, 80, 70, 50):
            await pilot.resize_terminal(width, 32)
            await pilot.pause()
            lines = [strip.text for strip in app.screen._compositor.render_strips()]
            assert any("Profile" in line for line in lines)
            if width >= 80:
                assert any("Columns" in line and "Filters" in line for line in lines)
            assert any("Sequential scan" in line for line in lines)
            assert any("█" in line and ("ms" in line or "µs" in line) for line in lines)
            assert any("rows out" in line for line in lines)
            assert app.query_one(MetricsView).max_scroll_x == 0


@pytest.mark.asyncio
async def test_script_navigation(tui_debugger: Debugger) -> None:
    result = tui_debugger.run("""
        CREATE TEMP TABLE ranked AS
        SELECT origin, ROW_NUMBER() OVER (ORDER BY flight_id) AS rn FROM flights QUALIFY rn <= 2;
        SELECT origin FROM ranked UNION ALL SELECT origin FROM ranked ORDER BY origin
    """)
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        nav = app.query_one(StageNavigator)
        assert nav.stage_title(2) == "Window ROW_NUMBER"
        assert nav.stage_title(3) == "QUALIFY rn <= 2"
        await pilot.press("left", "down", "down")
        assert nav.selected_stage_id == 4
        await wait_for_stage(app, 4)
        for item in result.stages:
            app.select_stage(item.stage.id)
            await pilot.pause()
            assert nav.selected_stage_id == item.stage.id
        assert nav.stage_title(len(result.stages)).startswith("Order by origin")


@pytest.mark.asyncio
async def test_compact_inspector_navigation(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("4", "down", "f")
        await wait_for_stage(app, 2)
        assert app.selected_stage_id == 2
        assert not app.query_one("#sidebar").display
        assert app.query_one(TabbedContent).active == "schema-tab"
        assert "added" in str(app.query_one("#schema-summary", Static).content)
        await pilot.press("s", "down")
        await wait_for_stage(app, 3)
        assert "→" in str(app.query_one("#stage-title", Static).content)
        await pilot.press("up")
        assert app.query_one(StageNavigator).has_focus
        assert app.query_one(StageNavigator).selected_stage_id == 2
        assert (
            app.query_one("#status-bar").region.bottom <= app.query_one(Footer).region.y
        )
        assert not app.query_one("#next-page", Button).display


@pytest.mark.asyncio
async def test_new_input_resets_comparisons(tui_debugger: Debugger) -> None:
    tui_debugger.run("SELECT origin FROM flights; SELECT * FROM airports")
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        app.select_stage(3)
        await pilot.press("3")
        assert app.query_one(MetricsView).previous is None
        await pilot.press("2")
        assert "New query block" in str(app.query_one("#sql-summary", Static).content)
        await pilot.press("4")
        assert "added" not in str(app.query_one("#schema-summary", Static).content)
        assert "→" not in str(app.query_one("#stage-title", Static).content)


@pytest.mark.asyncio
async def test_narrow_stage_picker(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test(size=(60, 18)) as pilot:
        sidebar = app.query_one("#sidebar")
        assert not sidebar.display
        await pilot.press("s", "down", "enter")
        await wait_for_stage(app, 2)
        assert app.selected_stage_id == 2
        assert not sidebar.display
        await pilot.press("s", "2")
        assert not sidebar.display
        assert app.query_one(TabbedContent).active == "sql-tab"
        await pilot.resize_terminal(110, 30)
        await pilot.pause()
        assert sidebar.display
        assert app.selected_stage_id == 2


@pytest.mark.asyncio
async def test_restore_wide_scroll(tui_debugger: Debugger) -> None:
    columns = ", ".join(f"a.flight_id AS field_{i}" for i in range(40))
    result = tui_debugger.run(
        f"SELECT {columns} FROM flights a JOIN flights b ON 1 = 1"
    )
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        app.select_stage(len(result.plan))
        await pilot.pause()
        table = app.query_one("#data-table", DataTable)
        assert table.cursor_type == "cell"
        table.move_cursor(row=30)
        await pilot.pause()
        table.scroll_to(x=100, animate=False)
        await pilot.pause()
        offset = table.scroll_offset
        assert offset.x > 0 and offset.y > 0
        app.select_stage(1)
        await pilot.pause()
        app.select_stage(len(result.plan))
        await pilot.pause()
        assert table.cursor_row == 30
        assert table.scroll_offset == offset


@pytest.mark.asyncio
async def test_stage_positions(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger, page_size=3)
    async with app.run_test() as pilot:
        app.load_page(2)
        table = app.query_one("#data-table", DataTable)
        table.move_cursor(row=1, column=2)
        await pilot.press("2", "right_square_bracket")
        await wait_for_stage(app, 2)
        await pilot.press("1", "left_square_bracket")
        await wait_for_stage(app, 1)
        assert app.query_one(TabbedContent).active == "sql-tab"
        await pilot.press("1")
        page = app.query_one(DataView).current_page
        assert page and page.page == 2 and table.cursor_coordinate == (1, 2)
        app.load_execution()
        await pilot.pause()
        page = app.query_one(DataView).current_page
        assert page and page.page == 1 and table.cursor_coordinate == (0, 0)


@pytest.mark.asyncio
async def test_find_stage(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        await pilot.press("slash", *"airports", "enter")
        await wait_for_stage(app, 2)
        await pilot.press("g", "9", "enter", "escape")
        assert app.selected_stage_id == 2
        await pilot.press("g", "4", "enter")
        await wait_for_stage(app, 4)


@pytest.mark.asyncio
async def test_contextual_footer(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test() as pilot:
        footer = app.query_one(Footer)

        def labels() -> str:
            return " ".join(str(item.render()) for item in footer.children)

        assert "Find" in labels() and "Inspect" in labels()
        await pilot.press("enter")
        assert "Rows" in labels() and "Page" in labels()
        await pilot.press("2")
        await pilot.pause()
        assert app.query_one(SQLView).has_focus
        assert "Scroll" in labels() and "Page" not in labels()
        await pilot.press("escape")
        assert "Inspect" in labels()


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [60, 120])
async def test_footer_spacing_and_clicks(tui_debugger: Debugger, width: int) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test(size=(width, 24)) as pilot:
        await pilot.press("s")
        row = app.screen._compositor.render_strips()[-1].text
        assert row.startswith("↑↓ Move  Enter Inspect  / Find  g Jump  ←→ Fold  ? Help")
        await pilot.click(Footer, offset=(row.index("Inspect"), 0))
        assert app.query_one(DataTable).has_focus
        row = app.screen._compositor.render_strips()[-1].text
        assert row.startswith("↑↓ Rows  ←→ Scroll  / Search  Enter Explore")
        await pilot.click(Footer, offset=(row.index("p/n"), 0))
        page = app.query_one(DataView).current_page
        assert page and page.page == 2


@pytest.mark.asyncio
async def test_data_search_and_reset(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger, page_size=1)
    async with app.run_test(size=(105, 30)) as pilot:
        view = app.query_one(DataView)
        original = view.current_page
        assert not view.query_one("#exploration").display
        await pilot.press("enter", "slash", "a", "t", "l", "enter")
        await pilot.pause(0.2)
        page = view.current_page
        assert page and page.total_rows == 2 and page.rows[0][0] == 1001
        assert view.query_one("#exploration").display
        assert view.query_one(DataTable).get_row_at(0)[1].spans
        await pilot.press("n")
        await pilot.pause(0.2)
        assert view.current_page and view.current_page.rows[0][0] == 1002
        await pilot.press("right_square_bracket")
        await wait_for_stage(app, 2)
        assert view.current_page == tui_debugger.page(2, page_size=1)
        await pilot.press("left_square_bracket")
        await wait_for_stage(app, 1)
        assert (
            view.current_page
            and view.current_page.page == 2
            and view.current_page.total_rows == 2
        )
        await pilot.pause()
        assert await pilot.click("#clear-exploration")
        await pilot.pause(0.2)
        assert view.current_page == original
        assert not view.query_one("#exploration").display


@pytest.mark.asyncio
async def test_cell_actions_and_columns(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test(size=(105, 34)) as pilot:
        view = app.query_one(DataView)
        await pilot.press("enter", "right", "y")
        assert app.clipboard == "ATL"
        await pilot.press("space")
        assert "ATL" in str(app.screen.query_one("#detail-value", Static).content)
        await pilot.press("escape", "enter")
        await pilot.pause()
        menu = app.screen.query_one(OptionList)
        menu.highlighted = menu.get_option_index("keep")
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert view.current_page and view.current_page.total_rows == 2
        await pilot.click("#data-table", offset=(13, 0))
        await pilot.pause()
        menu = app.screen.query_one(OptionList)
        menu.highlighted = menu.get_option_index("pin")
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert view.current_page and view.current_page.columns[0] == "origin"
        assert view.query_one(DataTable).fixed_columns == 1
        await pilot.press("c", *"passengers", "down", "space")
        await pilot.click("#apply-columns")
        await pilot.pause(0.2)
        assert view.current_page and view.current_page.columns == (
            "origin",
            "flight_id",
        )
        await pilot.press("ctrl+r")
        await pilot.pause(0.2)
        assert view.current_page == tui_debugger.page(1)


@pytest.mark.asyncio
async def test_explore_menu_stays_on_screen(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger, page_size=20)
    async with app.run_test(size=(70, 22)) as pilot:
        table = app.query_one("#data-table", DataTable)
        await pilot.press("enter")
        table.move_cursor(row=table.row_count - 1, column=len(table.columns) - 1)
        await pilot.press("enter")
        await pilot.pause()
        panel = app.screen.query_one("#data-menu-panel")
        region = panel.region
        assert region.x >= 0 and region.y >= 0
        assert region.right <= app.size.width
        assert region.bottom <= app.size.height
        assert panel.styles.visibility == "visible"
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_explore_menu_does_not_jump_from_bottom(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger, page_size=20)
    async with app.run_test(size=(100, 40)) as pilot:
        table = app.query_one("#data-table", DataTable)
        await pilot.press("enter")
        table.move_cursor(row=table.row_count - 1, column=0)
        cell_top = table.region.y + table.cursor_coordinate.row + 1
        cell_bottom = cell_top + 1
        await pilot.press("enter")
        await pilot.pause()
        panel = app.screen.query_one("#data-menu-panel")
        first = panel.styles.offset
        assert panel.styles.visibility == "visible"
        assert (first.x.value, first.y.value) != (0, 0)
        # Below or fully above — never covering the selected cell.
        assert panel.region.y >= cell_bottom or panel.region.bottom <= cell_top
        await pilot.pause()
        assert panel.styles.offset == first
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_explore_menu_opens_above_bottom_cell(
    tui_debugger: Debugger, tmp_path: Path
) -> None:
    """Near the bottom of a short terminal, the menu sits above the cell."""
    rows = "\n".join(f"{i},ATL,{100 + i}" for i in range(1, 40))
    (tmp_path / "flights.csv").write_text("flight_id,origin,passengers\n" + rows + "\n")
    with Debugger() as db:
        db.register("flights", tmp_path / "flights.csv")
        db.run("SELECT * FROM flights")
        app = ReplayApp(db, page_size=30)
        async with app.run_test(size=(90, 24)) as pilot:
            table = app.query_one("#data-table", DataTable)
            await pilot.press("enter")
            table.move_cursor(row=table.row_count - 1, column=0)
            cell_top = (
                table.region.y + table.cursor_coordinate.row + 1 - table.scroll_offset.y
            )
            cell_bottom = cell_top + 1
            await pilot.press("enter")
            await pilot.pause()
            panel = app.screen.query_one("#data-menu-panel")
            assert panel.styles.visibility == "visible"
            assert panel.region.bottom <= cell_top
            assert panel.region.y >= 0
            assert panel.region.bottom <= app.size.height
            # Cell itself must stay clear of the menu.
            assert not (panel.region.y < cell_bottom and panel.region.bottom > cell_top)
            await pilot.press("escape")


@pytest.mark.asyncio
async def test_filter_no_matches_and_remove(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("enter", "ctrl+f", *"12345", "enter")
        await pilot.pause(0.2)
        view = app.query_one(DataView)
        assert view.current_page and view.current_page.total_rows == 0
        assert "0 matching rows of 6" in str(
            view.query_one("#page-label", Static).content
        )
        await pilot.click("#remove-0")
        await pilot.pause(0.2)
        assert view.current_page == tui_debugger.page(1)


@pytest.mark.asyncio
async def test_follow_across_compatible_stages(tui_debugger: Debugger) -> None:
    result = tui_debugger.run(
        "SELECT origin FROM flights WHERE passengers > 100; SELECT * FROM flights",
        lazy=True,
    )
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        view = app.query_one(DataView)
        await pilot.press("enter", "enter")
        menu = app.screen.query_one(OptionList)
        menu.highlighted = menu.get_option_index("follow")
        await pilot.press("enter")
        await pilot.pause(0.2)
        for stage, count, paused in [(2, 1, False), (3, 5, True), (4, 1, False)]:
            await pilot.press("right_square_bracket")
            await wait_for_stage(app, stage)
            assert view.view.paused == paused
            assert view.current_page and view.current_page.total_rows == count
        assert len(result.plan) == 4
        await pilot.press("ctrl+r", "left_square_bracket")
        await wait_for_stage(app, 3)
        await pilot.press("left_square_bracket")
        await wait_for_stage(app, 2)
        assert view.current_page == tui_debugger.page(2)
        assert not view.view.follow


@pytest.mark.asyncio
async def test_sort_stats_and_export(tui_debugger: Debugger, tmp_path: Path) -> None:
    app = ReplayApp(tui_debugger, page_size=2)
    async with app.run_test(size=(100, 26)) as pilot:
        await pilot.press("enter", "enter", "down", "enter")
        await pilot.pause(0.2)
        view = app.query_one(DataView)
        assert view.current_page and view.current_page.rows[0][0] == 1006
        await pilot.press("enter")
        menu = app.screen.query_one(OptionList)
        menu.highlighted = menu.get_option_index("stats")
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert "Distinct: 6" in str(
            app.screen.query_one("#detail-value", Static).content
        )
        await pilot.press("escape", "enter")
        menu = app.screen.query_one(OptionList)
        menu.highlighted = menu.get_option_index("export")
        await pilot.press("enter")
        path = tmp_path / "export.csv"
        app.screen.query_one(Input).value = str(path)
        await pilot.press("enter")
        await pilot.pause(0.2)
        rows = path.read_text().splitlines()
        assert len(rows) == 7 and rows[1].startswith("1006,")
        await pilot.press("slash")
        assert app.screen.query_one(Input).has_focus
        await pilot.press("escape")
        assert view.current_page and view.current_page.rows[0][0] == 1006


@pytest.mark.asyncio
async def test_inspector_navigation(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        await pilot.press("enter")
        assert app.query_one(DataTable).has_focus
        await pilot.press("right_square_bracket")
        await wait_for_stage(app, 2)
        assert app.query_one(DataTable).has_focus
        await pilot.press("left_square_bracket")
        await wait_for_stage(app, 1)
        await pilot.press("escape")
        assert app.query_one(StageNavigator).has_focus


@pytest.mark.asyncio
async def test_expired_timer_cannot_rewind_highlight(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test():
        nav = app.query_one(StageNavigator)
        nav.reveal(3)
        app._navigate(2)
        assert nav.selected_stage_id == 3
        await wait_for_stage(app, 3)


@pytest.mark.asyncio
async def test_completed_job_cannot_rewind_highlight(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test():
        nav = app.query_one(StageNavigator)
        app.select_stage(2, background=True)
        assert app._job is not None
        app._job.result(timeout=3)
        # The highlight has moved, but its message hasn't reached the app yet.
        nav.reveal(3)
        app._finish_job()
        assert nav.selected_stage_id == 3
        assert app.selected_stage_id == 1
        await wait_for_stage(app, 3)


@pytest.mark.asyncio
async def test_direct_stage_selection_supersedes_active_job(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test():
        app.select_stage(2, background=True)
        app.select_stage(3)
        await wait_for_stage(app, 3)
        assert app.query_one(StageNavigator).selected_stage_id == 3


@pytest.mark.asyncio
async def test_skip_transient_stage(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test() as pilot:
        nav = app.query_one(StageNavigator)
        with patch.object(tui_debugger, "page", wraps=tui_debugger.page) as page:
            nav.highlighted = 1
            await pilot.pause(0.01)
            nav.highlighted = 2
            await wait_for_stage(app, 3)
            page.assert_called_once_with(3, page=1, page_size=100, view=Exploration())


@pytest.mark.asyncio
async def test_navigation_reads_off_ui_thread(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    threads: list[int] = []
    original = tui_debugger.get_stage

    def record(stage_id: int) -> StageResult:
        threads.append(get_ident())
        return original(stage_id)

    async with app.run_test() as pilot:
        with patch.object(tui_debugger, "get_stage", side_effect=record):
            await pilot.press("down")
            await wait_for_stage(app, 2)
            assert threads and get_ident() not in threads


@pytest.mark.asyncio
async def test_select_stage_rejects_invalid_id_before_mutating_navigator(
    tui_debugger: Debugger,
) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test():
        with pytest.raises(StageNotFoundError):
            app.select_stage(999, background=True)
        assert app.selected_stage_id == 1


def test_describe_stage_handles_select_without_from() -> None:
    stage = Stage(
        id=1,
        operation=Operation.SCAN,
        name="Constant scan",
        sql="SELECT 1 AS x",
        output_table="stage_01",
    )
    assert describe_stage(stage) == "Constant scan"


@pytest.mark.asyncio
async def test_navigate_guard_after_shutdown(tui_debugger: Debugger) -> None:
    app = ReplayApp(tui_debugger)
    async with app.run_test():
        pass
    app._navigate(2)


@pytest.mark.asyncio
async def test_metrics_culprit_drill_down_join_and_filter(tmp_path: Path) -> None:
    orders = tmp_path / "orders.csv"
    customers = tmp_path / "customers.csv"
    orders.write_text(
        "order_id,customer_id,amount\n1,10,100\n2,20,200\n3,30,\n4,99,50\n",
        encoding="utf-8",
    )
    customers.write_text(
        "customer_id,name\n10,Alice\n10,Alice Dup\n20,Bob\n",
        encoding="utf-8",
    )
    with Debugger() as db:
        db.register("orders", orders)
        db.register("customers", customers)
        db.run(
            "SELECT o.order_id, c.name, o.amount "
            "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
            "WHERE o.amount >= 100"
        )
        app = ReplayApp(db)
        async with app.run_test(size=(100, 30)) as pilot:
            # Stage 2: JOIN
            app.select_stage(2)
            await pilot.press("3")
            await pilot.click("#metrics-details")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()

            bar = app.query_one("#metrics-actions")
            unmatched_btn = app.query_one("#drill-unmatched_left", Button)
            fanout_btn = app.query_one("#drill-fanout", Button)
            assert bar.display
            assert unmatched_btn.display and "2" in str(unmatched_btn.label)
            assert fanout_btn.display and "1" in str(fanout_btn.label)

            await pilot.click("#drill-fanout")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()
            assert isinstance(app.screen, AnomalyRowsScreen)
            table = app.screen.query_one("#anomaly-table", DataTable)
            assert table.row_count == 1
            assert table.get_row_at(0) == ["10", "2"]

            await pilot.press("escape")
            assert not isinstance(app.screen, AnomalyRowsScreen)

            await pilot.click("#metrics-overview")
            await pilot.pause()
            assert not app.query_one("#metrics-actions").display

            # Stage 3: FILTER (drops NULL amount row 3 and row 4)
            app.select_stage(3)
            await pilot.click("#metrics-details")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()

            removed_btn = app.query_one("#drill-removed_rows", Button)
            assert removed_btn.display and "2" in str(removed_btn.label)
            await pilot.click("#drill-removed_rows")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()
            assert isinstance(app.screen, AnomalyRowsScreen)
            removed_table = app.screen.query_one("#anomaly-table", DataTable)
            assert removed_table.row_count == 2
            order_ids = {removed_table.get_row_at(i)[0] for i in range(2)}
            assert order_ids == {"3", "4"}


@pytest.mark.asyncio
async def test_edit_and_fork_compare_keep_and_adopt(tmp_path: Path) -> None:
    items = tmp_path / "items.csv"
    items.write_text("id,val\n1,10\n2,20\n3,30\n", encoding="utf-8")
    baseline = "SELECT id, val FROM items WHERE val >= 20"
    forked = "SELECT id, val FROM items WHERE val >= 30"
    with Debugger() as db:
        db.register("items", items)
        db.run(baseline)
        app = ReplayApp(db)
        async with app.run_test(size=(100, 30)) as pilot:
            # First run: compare and keep baseline
            await pilot.press("e")
            assert isinstance(app.screen, EditSqlScreen)
            app.screen.query_one("#fork-sql-input", TextArea).load_text(forked)
            await pilot.click("#compare")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()
            assert isinstance(app.screen, ForkDiffScreen)
            diff_text = str(app.screen.query_one("#fork-diff-content", Static).content)
            assert "DIFFERENT" in diff_text
            assert "-1" in diff_text
            await pilot.click("#keep")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()
            assert db.result is not None and db.result.original_sql == baseline

            # Second run: compare and adopt fork
            await pilot.press("e")
            assert isinstance(app.screen, EditSqlScreen)
            app.screen.query_one("#fork-sql-input", TextArea).load_text(forked)
            await pilot.click("#compare")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()
            assert isinstance(app.screen, ForkDiffScreen)
            await pilot.click("#adopt")
            await pilot.pause()
            assert db.result is not None and db.result.original_sql == forked
            assert db.result.stages[-1].row_count == 1


@pytest.mark.asyncio
async def test_edit_sql_syntax_highlighting_toggle(tmp_path: Path) -> None:
    items = tmp_path / "items.csv"
    items.write_text("id,val\n1,10\n", encoding="utf-8")
    sql = "-- header\nSELECT COALESCE(val, 0), 'hi', TRUE, NULL, \"id\" FROM items"
    with Debugger() as db:
        db.register("items", items)
        db.run(sql)
        app = ReplayApp(db)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("e")
            await pilot.pause()
            assert isinstance(app.screen, EditSqlScreen)
            editor = app.screen.query_one("#fork-sql-input", SqlTextArea)
            toggle = app.screen.query_one("#toggle-highlight", Button)
            assert editor.syntax_highlighting is True
            assert str(toggle.label) == "Syntax: On"
            assert not toggle.disabled
            assert editor._highlights[0]
            assert any(name == "comment" for _, _, name in editor._highlights[0])
            select_colors = {
                s.style.color.name
                for s in editor.render_line(1)
                if s.style
                and s.style.color
                and s.text.strip() in {"SELECT", "'hi'", "0", "TRUE"}
            }
            assert len(select_colors) >= 3

            editor.move_cursor((1, 7))
            editor.insert("/*x*/")
            edited_sql = editor.text
            await pilot.click("#toggle-highlight")
            await pilot.pause()
            assert editor.syntax_highlighting is False
            assert str(toggle.label) == "Syntax: Off"
            assert not editor._highlights
            assert editor.cursor_location == (1, 12)
            assert app.focused is editor
            assert Settings.load().syntax_highlighting is False

            # Undo history must survive toggling syntax highlighting.
            editor.undo()
            await pilot.pause()
            assert editor.text != edited_sql

            await pilot.press("ctrl+l")
            await pilot.pause()
            assert editor.syntax_highlighting is True
            assert str(toggle.label) == "Syntax: On"
            assert editor._highlights[1]
            assert Settings.load().syntax_highlighting is True
            assert app.focused is editor


@pytest.mark.asyncio
async def test_edit_sql_syntax_highlighting_multiline_and_utf8(tmp_path: Path) -> None:
    items = tmp_path / "items.csv"
    items.write_text("id,val\n1,10\n", encoding="utf-8")
    with Debugger() as db:
        db.register("items", items)
        db.run("SELECT id FROM items")
        app = ReplayApp(db)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("e")
            await pilot.pause()
            editor = app.screen.query_one("#fork-sql-input", TextArea)
            editor.load_text("/* café\nline 2 */\nSELECT 'héllo', 42")
            await pilot.pause()
            assert editor._highlights[0] == [(0, 8, "comment")]
            assert editor._highlights[1] == [(0, 9, "comment")]
            # 'héllo' is 8 UTF-8 bytes (é is 2 bytes).
            assert (7, 15, "string") in editor._highlights[2]
            assert (17, 19, "number") in editor._highlights[2]


@pytest.mark.asyncio
async def test_edit_sql_format_history_save_and_diff(tmp_path: Path) -> None:
    items = tmp_path / "items.csv"
    items.write_text("id,val\n1,10\n2,20\n3,30\n", encoding="utf-8")
    baseline = "SELECT id, val FROM items WHERE val >= 10"
    messy_fork = "select id,val from items where val>=20"
    saved_path = tmp_path / "saved" / "my_fork.sql"
    with Debugger() as db:
        db.register("items", items)
        db.run(baseline)
        app = ReplayApp(db)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("e")
            await pilot.pause()
            assert isinstance(app.screen, EditSqlScreen)
            editor = app.screen.query_one("#fork-sql-input", SqlTextArea)
            editor.load_text(messy_fork)
            await pilot.click("#format-sql")
            await pilot.pause()
            formatted = editor.text
            assert "\n" in formatted
            assert "SELECT" in formatted

            # Save the formatted SQL via DataPrompt.
            await pilot.click("#save-sql")
            await pilot.pause()
            assert isinstance(app.screen, DataPrompt)
            app.screen.query_one(Input).value = str(saved_path)
            await pilot.click("#apply")
            await pilot.pause()
            assert saved_path.read_text(encoding="utf-8") == formatted

            # Compare fork and confirm SQL DIFF appears in ForkDiffScreen.
            await pilot.click("#compare")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()
            assert isinstance(app.screen, ForkDiffScreen)
            diff_text = str(app.screen.query_one("#fork-diff-content", Static).content)
            assert "SQL DIFF" in diff_text
            assert "val >= 20" in diff_text
            await pilot.click("#keep")
            while app._job is not None:
                await pilot.pause(0.02)
            await pilot.pause()

            # Reopen Edit & Fork and cycle back through history.
            await pilot.press("e")
            await pilot.pause()
            assert isinstance(app.screen, EditSqlScreen)
            assert not app.screen.query_one("#prev-fork", Button).disabled
            await pilot.click("#prev-fork")
            await pilot.pause()
            assert (
                app.screen.query_one("#fork-sql-input", SqlTextArea).text == formatted
            )
            await pilot.click("#next-fork")
            await pilot.pause()
            assert app.screen.query_one("#fork-sql-input", SqlTextArea).text == baseline

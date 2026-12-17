import os
from pathlib import Path
from unittest.mock import Mock, patch

import duckdb
import pytest
from typer.testing import CliRunner

from replay.cli import app
from replay.config import load_config
from replay.connectors import TeradataConnector
from replay.connectors.discovery import discover_sources
from replay.connectors.local import LocalFileConnector
from replay.connectors.manager import ExtractionManager
from replay.connectors.models import ExtractionLimits, ExtractionRequest
from replay.debugger import Debugger
from replay.engine import Engine
from replay.exceptions import (
    InternalTableReferenceError,
    InvalidSQLError,
    StageExecutionError,
    StageNotFoundError,
    UnregisteredDatasetError,
    UnsupportedSQLError,
)
from replay.models import Operation


@pytest.mark.skipif(
    not os.getenv("REPLAY_LIVE_TEST_CONFIG"), reason="Live Teradata test is opt-in"
)
def test_live_teradata(tmp_path: Path) -> None:
    settings = load_config(Path(os.environ["REPLAY_LIVE_TEST_CONFIG"]))
    assert len(settings.tables) == 1, "Configure one small filtered test table"
    name, rule = next(iter(settings.tables.items()))
    assert not rule.full_table
    assert all(part.isidentifier() for part in name.split(".")) and name.count(".") <= 1
    sql = f"SELECT * FROM {name}"
    (table,) = discover_sources(sql)
    request = settings.request(table)
    limits = ExtractionLimits(
        batch_size=10, max_total_rows=100, max_total_bytes=5_000_000, timeout_seconds=30
    )
    with TeradataConnector(settings.teradata_config()) as connector:
        results = ExtractionManager(connector, limits).extract([request], tmp_path)
    assert 0 < results[0].row_count <= 100
    with Debugger() as debugger:
        debugger.register_extractions(results)
        assert debugger.run(sql, dialect="teradata").equivalent


@pytest.mark.parametrize("workers", [1, 2])
def test_remote_pipeline_and_offline_replay(tmp_path: Path, workers: int) -> None:
    """Exercise generated SQL and bound dates using DuckDB behind the driver boundary."""
    sql = tmp_path / "report.sql"
    sql.write_text("""SELECT a.city, ZEROIFNULL(f.seats) AS seats
        FROM ops.flights f JOIN ref.airports a ON f.id=a.id""")
    config = tmp_path / "settings.toml"
    config.write_text("""
[connection]
host="example"
secret_name="demo"
[limits]
batch_size=1
[tables."ops.flights"]
date_column="flight_day"
predicate="id > 0"
[tables."ref.airports"]
full_table=true
""")
    snapshot = tmp_path / "saved"
    driver = Mock()

    def connect(**kwargs: str) -> Mock:
        db = duckdb.connect(":memory:")
        db.execute("CREATE SCHEMA ops")
        db.execute("CREATE SCHEMA ref")
        db.execute("""CREATE TABLE ops.flights AS SELECT * FROM (VALUES
            (1,NULL, TIMESTAMP '2026-01-01 23:59:59'),
            (2,12, TIMESTAMP '2026-01-01 00:00:00'),
            (2,99, TIMESTAMP '2026-01-02 00:00:00'),
            (0,50, TIMESTAMP '2026-01-01 12:00:00')) t(id,seats,flight_day)""")
        db.execute(
            "CREATE TABLE ref.airports AS SELECT * FROM (VALUES (0,'X'), (1,'A'), (2,'B')) t(id,city)"
        )
        connection = Mock()
        connection.close.side_effect = db.close
        cursor = connection.cursor.return_value

        def execute(query: str, params: tuple[object, ...]) -> None:
            db.execute(query, params)
            cursor.description = db.description
            cursor.columntypename = [str(c[1]) for c in db.description]

        cursor.execute.side_effect = execute
        cursor.fetchmany.side_effect = db.fetchmany
        return connection

    driver.connect.side_effect = connect
    outputs = []

    def inspect(debugger: Debugger, *, page_size: int) -> Mock:
        assert debugger.result and debugger.result.equivalent
        outputs.append(debugger.preview(len(debugger.result.stages)))
        return Mock()

    runner = CliRunner()
    args = [
        "debug",
        str(sql),
        "--source",
        "teradata",
        "--config",
        str(config),
        "--date",
        "2026-01-01",
        "--max-concurrent-tables",
        str(workers),
        "--save-snapshot",
        str(snapshot),
    ]
    with (
        patch(
            "replay.connectors.teradata._load_credentials",
            return_value=("user", "password"),
        ) as loader,
        patch.object(TeradataConnector, "_load_driver", return_value=driver),
        patch("replay.cli.ReplayApp", side_effect=inspect),
    ):
        failed = runner.invoke(app, [*args, "--max-total-rows", "4"])
        assert failed.exit_code == 1 and "max_total_rows" in failed.output, (
            failed.output
        )
        assert not snapshot.exists()
        saved = runner.invoke(app, args)
        assert saved.exit_code == 0, saved.output
        loader.reset_mock()
        driver.reset_mock()
        offline = runner.invoke(app, ["debug", str(sql), "--snapshot", str(snapshot)])
        assert offline.exit_code == 0, offline.output
        loader.assert_not_called()
        driver.connect.assert_not_called()
    assert outputs == [(("A", 0), ("B", 12))] * 2


@pytest.fixture
def etl_data(tmp_path: Path) -> Path:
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
                        ('ATL', 'Southeast'),
                        ('ATL', 'South'),
                        ('JFK', 'Northeast'),
                        ('LAX', 'West'),
                        ('ORD', 'Midwest')
                ) AS t(airport_code, region)
            ) TO ? (FORMAT PARQUET)
            """,
            [str(airports)],
        )

    return tmp_path


def test_integration_register_mixed_formats(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        registered = debugger.register_directory(etl_data)

        assert registered == (
            "airports",
            "flights",
        )

        assert set(debugger.datasets) == {
            "airports",
            "flights",
        }

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is True
        assert result.stages[0].row_count == 6


def test_integration_complete_etl_pipeline(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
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

        assert result.equivalent is True

        assert [stage.stage.operation for stage in result.stages] == [
            Operation.SCAN,
            Operation.JOIN,
            Operation.FILTER,
            Operation.AGGREGATE,
        ]

        assert [stage.row_count for stage in result.stages] == [6, 8, 4, 3]

        assert debugger.preview(4) == (
            ("ATL", 360, 2),
            ("JFK", 200, 1),
            ("LAX", 175, 1),
        )


def test_integration_join_cardinality_explosion(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT *
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
        """)

        assert result.equivalent is True
        assert result.stages[0].row_count == 6
        assert result.stages[1].row_count == 8

        rows = debugger.preview(2)

        atl_rows = [row for row in rows if row[1] == "ATL"]

        assert len(atl_rows) == 4

        assert {row[0] for row in atl_rows} == {1001, 1002}


def test_integration_inner_join_drops_unmatched(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT f.origin, a.region
            FROM flights AS f
            INNER JOIN airports AS a
                ON f.origin = a.airport_code
        """)

        assert result.equivalent is True

        assert [stage.row_count for stage in result.stages] == [6, 7, 7]

        assert all(row[0] != "MIA" for row in debugger.preview(3))


def test_integration_left_join_preserves_unmatched(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT f.origin, a.region
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
        """)

        assert result.equivalent is True

        assert [stage.row_count for stage in result.stages] == [6, 8, 8]

        assert ("MIA", None) in debugger.preview(3)


def test_integration_null_propagation(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT
                origin,
                passengers * 2 AS doubled
            FROM flights
        """)

        assert result.equivalent is True
        assert ("ORD", None) in debugger.preview(2)


def test_integration_null_filter(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT *
            FROM flights
            WHERE passengers IS NULL
        """)

        assert result.equivalent is True
        assert result.stages[-1].row_count == 1

        assert debugger.preview(2) == ((1005, "ORD", None),)


def test_integration_null_replacement(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT
                origin,
                COALESCE(passengers, 0) AS passengers
            FROM flights
        """)

        assert result.equivalent is True
        assert ("ORD", 0) in debugger.preview(2)

        assert all(row[1] is not None for row in debugger.preview(2))


def test_integration_null_aggregation(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(passengers) AS populated_rows,
                SUM(passengers) AS total_passengers
            FROM flights
        """)

        assert result.equivalent is True

        assert debugger.preview(2) == ((6, 5, 825),)


def test_integration_join_inflates_aggregation(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        original = debugger.run("""
            SELECT
                origin,
                SUM(passengers) AS passengers
            FROM flights
            GROUP BY origin
        """)

        assert original.equivalent is True

        before = dict(debugger.preview(2))

        joined = debugger.run("""
            SELECT
                f.origin,
                SUM(f.passengers) AS passengers
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
            GROUP BY f.origin
        """)

        assert joined.equivalent is True

        after = dict(debugger.preview(3))

        assert before["ATL"] == 330
        assert after["ATL"] == 660

        assert before["JFK"] == after["JFK"]
        assert before["LAX"] == after["LAX"]
        assert before["MIA"] == after["MIA"]


def test_integration_empty_filter(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT *
            FROM flights
            WHERE passengers > 1000
        """)

        assert result.equivalent is True
        assert result.stages[-1].row_count == 0

        page = debugger.page(2)

        assert page.rows == ()
        assert page.total_rows == 0
        assert page.total_pages == 0
        assert page.has_next is False
        assert page.has_previous is False


def test_integration_empty_grouped_aggregation(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT
                origin,
                SUM(passengers) AS passengers
            FROM flights
            WHERE passengers > 1000
            GROUP BY origin
        """)

        assert result.equivalent is True

        assert [stage.row_count for stage in result.stages] == [6, 0, 0]

        assert debugger.preview(3) == ()


def test_integration_empty_global_aggregation(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT
                COUNT(*) AS flights,
                SUM(passengers) AS passengers
            FROM flights
            WHERE passengers > 1000
        """)

        assert result.equivalent is True

        assert [stage.row_count for stage in result.stages] == [6, 0, 1]

        assert debugger.preview(3) == ((0, None),)


def test_integration_complete_projection_pipeline(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT
                f.flight_id,
                f.origin,
                a.region
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
            WHERE f.passengers > 150
        """)

        assert result.equivalent is True

        assert [stage.stage.operation for stage in result.stages] == [
            Operation.SCAN,
            Operation.JOIN,
            Operation.FILTER,
            Operation.PROJECT,
        ]

        assert [stage.row_count for stage in result.stages] == [6, 8, 4, 4]

        assert debugger.preview(4) == (
            (1001, "ATL", "South"),
            (1001, "ATL", "Southeast"),
            (1003, "JFK", "Northeast"),
            (1004, "LAX", "West"),
        )


def test_integration_inspect_every_stage(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        result = debugger.run("""
            SELECT
                f.origin,
                SUM(f.passengers) AS passengers
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
            WHERE f.passengers > 100
            GROUP BY f.origin
        """)

        for stage in result.stages:
            stage_id = stage.stage.id

            assert debugger.get_stage(stage_id) is stage

            schema = debugger.schema(stage_id)

            assert tuple(name for name, _ in schema) == stage.columns

            rows = debugger.preview(stage_id)

            assert len(rows) == stage.row_count

            assert all(len(row) == len(stage.columns) for row in rows)

            assert stage.execution_time_ms >= 0

            page = debugger.page(stage_id)

            assert page.rows == rows
            assert page.columns == stage.columns
            assert page.total_rows == stage.row_count


def test_integration_paginate_join_results(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        debugger.run("""
            SELECT *
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
        """)

        first = debugger.page(
            2,
            page_size=3,
        )

        assert first.total_rows == 8
        assert first.total_pages == 3

        rows = tuple(
            row
            for number in range(1, first.total_pages + 1)
            for row in debugger.page(
                2,
                page=number,
                page_size=3,
            ).rows
        )

        assert rows == debugger.preview(2)
        assert len(rows) == 8


def test_integration_paginate_duplicate_rows(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        debugger.run("""
            SELECT f.origin
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
        """)

        first = debugger.page(
            3,
            page=1,
            page_size=3,
        )

        second = debugger.page(
            3,
            page=2,
            page_size=3,
        )

        third = debugger.page(
            3,
            page=3,
            page_size=3,
        )

        rows = first.rows + second.rows + third.rows

        assert rows == debugger.preview(3)
        assert rows.count(("ATL",)) == 4
        assert len(rows) == 8


def test_integration_schema_preserved_after_filter(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        debugger.run("""
            SELECT *
            FROM flights
            WHERE passengers > 150
        """)

        assert debugger.schema(1) == (debugger.schema(2))


def test_integration_schema_after_projection(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        debugger.run("""
            SELECT
                origin AS airport,
                passengers AS passenger_count
            FROM flights
        """)

        assert debugger.schema(2) == (
            ("airport", "VARCHAR"),
            ("passenger_count", "BIGINT"),
        )


def test_integration_source_snapshot_stability(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        original = debugger.run("SELECT * FROM flights")

        rows = debugger.preview(1)

        (etl_data / "flights.csv").write_text(
            "flight_id,origin,passengers\n9999,SEA,300\n",
            encoding="utf-8",
        )

        repeated = debugger.run("SELECT * FROM flights")

        assert original.stages[0].row_count == 6
        assert repeated.stages[0].row_count == 6
        assert debugger.preview(1) == rows


def test_integration_source_file_removed(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        (etl_data / "flights.csv").unlink()

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is True
        assert result.stages[0].row_count == 6


def test_integration_repeatable_execution(
    etl_data: Path,
) -> None:
    sql = """
        SELECT
            origin,
            SUM(passengers) AS passengers
        FROM flights
        GROUP BY origin
    """

    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        original = debugger.run(sql)

        expected = debugger.preview(2)

        for _ in range(3):
            repeated = debugger.run(sql)

            assert repeated.equivalent is True

            assert [stage.row_count for stage in repeated.stages] == [
                stage.row_count for stage in original.stages
            ]

            assert debugger.preview(2) == expected


def test_integration_replace_previous_execution(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        debugger.run("""
            SELECT
                f.origin,
                SUM(f.passengers) AS passengers
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
            GROUP BY f.origin
        """)

        previous = debugger.preview(3)

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is True
        assert len(result.stages) == 1
        assert len(debugger.preview(1)) == 6
        assert len(previous) == 5

        with pytest.raises(StageNotFoundError):
            debugger.preview(3)


def test_integration_recover_from_execution_failure(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT missing_column
                FROM flights
            """)

        assert debugger.result is None

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is True
        assert result.stages[0].row_count == 6


def test_integration_failed_join_preserves_execution(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        previous = debugger.run("""
            SELECT origin
            FROM flights
        """)

        rows = debugger.preview(2)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT *
                FROM flights AS f
                JOIN airports AS a
                    ON f.missing_column = a.airport_code
            """)

        assert debugger.result is previous
        assert debugger.preview(2) == rows


def test_integration_failed_aggregation_preserves_execution(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        previous = debugger.run("""
            SELECT
                origin,
                SUM(passengers) AS passengers
            FROM flights
            GROUP BY origin
        """)

        rows = debugger.preview(2)
        schema = debugger.schema(2)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT
                    origin,
                    SUM(missing_column) AS passengers
                FROM flights
                GROUP BY origin
            """)

        assert debugger.result is previous
        assert debugger.preview(2) == rows
        assert debugger.schema(2) == schema


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        (
            "",
            InvalidSQLError,
        ),
        (
            "SELECT * FROM (",
            InvalidSQLError,
        ),
        (
            "SELECT * FROM flights LIMIT 1",
            UnsupportedSQLError,
        ),
        (
            "SELECT * FROM missing",
            UnregisteredDatasetError,
        ),
        (
            "SELECT * FROM stage_01",
            InternalTableReferenceError,
        ),
        (
            "SELECT * FROM expected_result",
            InternalTableReferenceError,
        ),
        (
            "SELECT missing_column FROM flights",
            StageExecutionError,
        ),
    ],
)
def test_integration_failure_preserves_public_state(
    etl_data: Path,
    sql: str,
    error: type[Exception],
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        previous = debugger.run("""
            SELECT
                f.origin,
                SUM(f.passengers) AS passengers
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
            GROUP BY f.origin
        """)

        datasets = debugger.datasets

        pages = tuple(debugger.page(stage.stage.id) for stage in previous.stages)

        schemas = tuple(debugger.schema(stage.stage.id) for stage in previous.stages)

        with pytest.raises(error):
            debugger.run(sql)

        assert debugger.result is previous
        assert debugger.datasets == datasets

        for index, stage in enumerate(previous.stages):
            stage_id = stage.stage.id

            assert debugger.page(stage_id) == pages[index]

            assert debugger.schema(stage_id) == schemas[index]


def test_integration_multiple_failures_and_recovery(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        for _ in range(3):
            with pytest.raises(StageExecutionError):
                debugger.run("""
                    SELECT missing_column
                    FROM flights
                """)

            result = debugger.run("SELECT * FROM flights")

            assert result.equivalent is True
            assert result.stages[0].row_count == 6


def test_integration_toggle_verification(
    etl_data: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register_directory(etl_data)

        sql = "SELECT * FROM flights"

        verified = debugger.run(sql)
        expected = debugger.preview(1)

        assert verified.equivalent is True

        unverified = debugger.run(
            sql,
            verify=False,
        )

        assert unverified.equivalent is None
        assert debugger.preview(1) == expected

        verified_again = debugger.run(sql)

        assert verified_again.equivalent is True
        assert debugger.preview(1) == expected


def test_integration_independent_debuggers(
    etl_data: Path,
) -> None:
    with Debugger() as first, Debugger() as second:
        first.register_directory(etl_data)
        second.register_directory(etl_data)

        first_result = first.run("""
            SELECT *
            FROM flights
            WHERE passengers > 150
        """)

        second_result = second.run("""
            SELECT *
            FROM flights
            WHERE passengers IS NULL
        """)

        assert first_result.equivalent is True
        assert second_result.equivalent is True

        assert first_result.stages[-1].row_count == 3
        assert second_result.stages[-1].row_count == 1

        assert first.preview(2) != second.preview(2)

        first.close()

        assert second.preview(2) == ((1005, "ORD", None),)


def test_discover_extract_and_debug_two_local_tables(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    (data / "flights.csv").write_text("id\n1\n2\n", encoding="utf-8")
    (data / "airports.csv").write_text("id\n2\n", encoding="utf-8")
    sql = "select f.id from flights f join airports a on f.id = a.id"
    requests = [
        ExtractionRequest(table=table, full_table=True)
        for table in discover_sources(sql, dialect="duckdb")
    ]

    with LocalFileConnector(data) as connector:
        results = ExtractionManager(
            connector, ExtractionLimits(max_total_rows=3)
        ).extract(requests, output)

    assert len(results) == 2
    assert sum(result.row_count for result in results) == 3
    with Debugger() as debugger:
        debugger.register_extractions(results)
        execution = debugger.run(sql)
        assert execution is not None


def test_complex_airline_example(tmp_path: Path) -> None:
    root = Path(__file__).parents[1] / "examples" / "network"
    sql = (root / "complex.sql").read_text(encoding="utf8")
    tables = discover_sources(sql)
    assert len(tables) == 5
    with duckdb.connect() as db:
        db.execute((root / "complex_data.sql").read_text(encoding="utf8"))
        for table in tables:
            db.execute(
                f"COPY {table.name} TO ? (FORMAT CSV, HEADER)",
                [str(tmp_path / f"{table.name}.csv")],
            )
    with Debugger() as debugger:
        debugger.register_directory(tmp_path)
        result = debugger.run(sql, dialect="teradata")
        assert result.equivalent is True
        assert len(result.stages) == 50
        assert len(debugger.get_stage(1).columns) == 123
        assert len(debugger.get_stage(6).columns) == 116
        assert debugger.get_stage(20).row_count < debugger.get_stage(19).row_count
        assert debugger.get_stage(50).row_count > 0

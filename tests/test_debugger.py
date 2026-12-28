from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from replay.connectors.models import ExtractionResult, TableReference
from replay.debugger import Debugger
from replay.engine import Engine
from replay.exceptions import (
    DebuggerClosedError,
    DuplicateDatasetError,
    InspectionError,
    InternalTableReferenceError,
    InvalidSQLError,
    NoExecutionError,
    ReservedDatasetNameError,
    SourceValidationError,
    StageExecutionError,
    StageNotFoundError,
    UnregisteredDatasetError,
    UnsupportedSQLError,
    VerificationError,
)
from replay.exploration import Exploration
from replay.models import DataPage, ExecutionResult, Operation, Stage, StageResult
from replay.planner import Planner


def test_teradata_execution(csv_file: Path) -> None:
    sql = """SELECT f.flight_id (INTEGER) AS id,
        OREPLACE(f.origin, 'T', 'X') AS city,
        ZEROIFNULL(NULLIFZERO(f.passengers MOD 200)) AS remainder,
        DATE '2024-02-28' + 1 AS next_day
        FROM ops.flights AS f WHERE f.passengers > 100"""
    with Debugger() as debugger:
        debugger.register("ops.flights", csv_file)
        result = debugger.run(sql, dialect="teradata")
        assert result.original_sql == sql
        assert result.equivalent is True
        assert debugger.preview(len(result.stages)) == (
            (1001, "AXL", 180, date(2024, 2, 29)),
            (1002, "JFK", 0, date(2024, 2, 29)),
        )


@pytest.fixture
def csv_file(tmp_path: Path) -> Path:
    path = tmp_path / "flights.csv"

    path.write_text(
        "flight_id,origin,passengers\n1001,ATL,180\n1002,JFK,200\n", encoding="utf-8"
    )
    return path


@pytest.fixture
def parquet_file(tmp_path: Path) -> Path:
    path = tmp_path / "airports.parquet"

    with Engine() as engine:
        engine.execute(
            """
            COPY (
                SELECT *
                FROM (
                    VALUES
                    ('ATL', 'Southeast'),
                    ('JFK', 'Northeast')
                ) AS t(airport_code, region)
            ) TO ? (FORMAT PARQUET)
            """,
            [str(path)],
        )

    return path


def test_debugger_initialization() -> None:
    with Debugger() as debugger:
        assert not debugger.closed


def test_debugger_close() -> None:
    debugger = Debugger()
    debugger.close()
    assert debugger.closed


def test_debugger_close_idempotent() -> None:
    debugger = Debugger()

    debugger.close()
    debugger.close()

    assert debugger.closed


def test_debugger_context_manager() -> None:
    with Debugger() as debugger:
        assert not debugger.closed

    assert debugger.closed


def test_debugger_context_manager_identity() -> None:
    debugger = Debugger()

    with debugger as entered:
        assert entered is debugger

    assert debugger.closed


def test_debugger_context_manager_exception() -> None:
    debugger = Debugger()

    with pytest.raises(RuntimeError, match="Test error"), debugger:
        raise RuntimeError("Test error")

    assert debugger.closed


def test_debugger_enter_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    with (
        pytest.raises(
            DebuggerClosedError,
            match="Debugger is closed",
        ),
        debugger,
    ):
        pytest.fail("Closed debugger was entered")


def test_debugger_independent_instances() -> None:
    with Debugger() as first, Debugger() as second:
        first.close()

        assert first.closed
        assert not second.closed

    assert second.closed


def test_debugger_manual_close_inside_context() -> None:
    with Debugger() as debugger:
        debugger.close()

        assert debugger.closed

    assert debugger.closed


def test_debugger_initial_datasets() -> None:
    with Debugger() as debugger:
        assert debugger.datasets == {}


def test_debugger_register_csv(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        assert debugger.datasets == {
            "flights": csv_file.resolve(),
        }


def test_debugger_register_parquet(
    parquet_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("airports", parquet_file)

        assert debugger.datasets == {
            "airports": parquet_file.resolve(),
        }


def test_debugger_register_string_path(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", str(csv_file))

        assert debugger.datasets == {
            "flights": csv_file.resolve(),
        }


def test_debugger_register_multiple_datasets(
    csv_file: Path,
    parquet_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.register("airports", parquet_file)

        assert debugger.datasets == {
            "flights": csv_file.resolve(),
            "airports": parquet_file.resolve(),
        }


def test_debugger_datasets_returns_copy(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        datasets = debugger.datasets
        datasets.clear()

        assert debugger.datasets == {
            "flights": csv_file.resolve(),
        }


def test_debugger_register_duplicate(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(DuplicateDatasetError):
            debugger.register("flights", csv_file)


def test_debugger_register_case_insensitive_duplicate(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(DuplicateDatasetError):
            debugger.register("FLIGHTS", csv_file)


def test_debugger_register_normalizes_name(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("Flights", csv_file)

        assert debugger.datasets == {
            "flights": csv_file.resolve(),
        }


@pytest.mark.parametrize(
    "name",
    [
        "stage_01",
        "stage_02",
        "stage_100",
        "stage_1",
        "STAGE_01",
        "expected_result",
        "EXPECTED_RESULT",
    ],
)
def test_debugger_register_reserved_name(
    csv_file: Path,
    name: str,
) -> None:
    with Debugger() as debugger:
        with pytest.raises(ReservedDatasetNameError):
            debugger.register(name, csv_file)

        assert debugger.datasets == {}


@pytest.mark.parametrize(
    "name",
    [
        "",
        "invalid table",
        "123flights",
        "flights-data",
    ],
)
def test_debugger_register_invalid_name(
    csv_file: Path,
    name: str,
) -> None:
    with Debugger() as debugger:
        with pytest.raises(ValueError):
            debugger.register(name, csv_file)

        assert debugger.datasets == {}


def test_debugger_register_missing_file(
    tmp_path: Path,
) -> None:
    with Debugger() as debugger:
        with pytest.raises(FileNotFoundError):
            debugger.register(
                "flights",
                tmp_path / "missing.csv",
            )

        assert debugger.datasets == {}


def test_debugger_register_unsupported_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "flights.json"
    path.write_text("[]", encoding="utf-8")

    with Debugger() as debugger:
        with pytest.raises(ValueError):
            debugger.register("flights", path)

        assert debugger.datasets == {}


def test_debugger_register_after_close(
    csv_file: Path,
) -> None:
    debugger = Debugger()
    debugger.close()

    with pytest.raises(DebuggerClosedError):
        debugger.register("flights", csv_file)


def test_debugger_register_directory(
    tmp_path: Path,
    csv_file: Path,
    parquet_file: Path,
) -> None:
    with Debugger() as debugger:
        registered = debugger.register_directory(tmp_path)

        assert registered == ("airports", "flights")

        assert debugger.datasets == {
            "airports": parquet_file.resolve(),
            "flights": csv_file.resolve(),
        }


def test_debugger_register_directory_string_path(
    tmp_path: Path,
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        registered = debugger.register_directory(str(tmp_path))

        assert registered == ("flights",)


def test_debugger_register_directory_empty(
    tmp_path: Path,
) -> None:
    with Debugger() as debugger:
        assert debugger.register_directory(tmp_path) == ()
        assert debugger.datasets == {}


def test_debugger_register_directory_ignores_unsupported(
    tmp_path: Path,
    csv_file: Path,
) -> None:
    (tmp_path / "README.md").write_text(
        "# Data",
        encoding="utf-8",
    )

    (tmp_path / "metadata.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with Debugger() as debugger:
        assert debugger.register_directory(tmp_path) == ("flights",)


def test_debugger_register_directory_ignores_subdirectories(
    tmp_path: Path,
    csv_file: Path,
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()

    (nested / "routes.csv").write_text(
        "origin,destination\nATL,JFK\n",
        encoding="utf-8",
    )

    with Debugger() as debugger:
        assert debugger.register_directory(tmp_path) == ("flights",)


def test_debugger_register_directory_missing(
    tmp_path: Path,
) -> None:
    with Debugger() as debugger, pytest.raises(FileNotFoundError):
        debugger.register_directory(tmp_path / "missing")


def test_debugger_register_directory_not_directory(
    csv_file: Path,
) -> None:
    with Debugger() as debugger, pytest.raises(NotADirectoryError):
        debugger.register_directory(csv_file)


def test_debugger_register_directory_duplicate(
    tmp_path: Path,
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(DuplicateDatasetError):
            debugger.register_directory(tmp_path)


def test_debugger_register_directory_after_close(
    tmp_path: Path,
) -> None:
    debugger = Debugger()
    debugger.close()

    with pytest.raises(DebuggerClosedError):
        debugger.register_directory(tmp_path)


def test_debugger_register_directory_uppercase_extension(
    tmp_path: Path,
) -> None:
    path = tmp_path / "flights.CSV"

    path.write_text(
        "flight_id,origin\n1001,ATL\n",
        encoding="utf-8",
    )

    with Debugger() as debugger:
        assert debugger.register_directory(tmp_path) == ("flights",)


def test_debugger_independent_datasets(
    csv_file: Path,
) -> None:
    with Debugger() as first, Debugger() as second:
        first.register("flights", csv_file)

        assert first.datasets == {
            "flights": csv_file.resolve(),
        }

        assert second.datasets == {}

        second.register("flights", csv_file)

        assert first.datasets == second.datasets


def test_debugger_execute_scan(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stage = Planner().plan("SELECT * FROM flights")[0]

        result = debugger._execute_stage(stage)

        assert isinstance(result, StageResult)
        assert result.stage == stage
        assert result.row_count == 2
        assert result.columns == (
            "flight_id",
            "origin",
            "passengers",
        )
        assert result.execution_time_ms >= 0


def test_debugger_execute_join(
    csv_file: Path,
    parquet_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.register("airports", parquet_file)

        stages = Planner().plan("""
            SELECT *
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
        """)

        result = debugger._execute_stage(stages[1])

        assert result.stage.operation == Operation.JOIN
        assert result.row_count == 2

        assert result.columns == (
            "flight_id",
            "origin",
            "passengers",
            "airport_code",
            "region",
        )


def test_debugger_execute_filter(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stages = Planner().plan("""
            SELECT *
            FROM flights
            WHERE passengers > 180
        """)

        result = debugger._execute_stage(stages[1])

        assert result.stage.operation == Operation.FILTER
        assert result.row_count == 1

        assert result.columns == (
            "flight_id",
            "origin",
            "passengers",
        )


def test_debugger_execute_aggregate(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stages = Planner().plan("""
            SELECT
                COUNT(*) AS flights,
                SUM(passengers) AS total
            FROM flights
        """)

        result = debugger._execute_stage(stages[1])

        assert result.stage.operation == Operation.AGGREGATE
        assert result.row_count == 1
        assert result.columns == ("flights", "total")


def test_debugger_execute_project(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stages = Planner().plan("""
            SELECT
                origin,
                passengers * 2 AS adjusted
            FROM flights
        """)

        result = debugger._execute_stage(stages[1])

        assert result.stage.operation == Operation.PROJECT
        assert result.row_count == 2
        assert result.columns == ("origin", "adjusted")


def test_debugger_execute_empty_stage(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stages = Planner().plan("""
            SELECT *
            FROM flights
            WHERE passengers > 1000
        """)

        result = debugger._execute_stage(stages[1])

        assert result.row_count == 0

        assert result.columns == (
            "flight_id",
            "origin",
            "passengers",
        )

        assert result.execution_time_ms >= 0


def test_debugger_execute_stage_timing(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stage = Planner().plan("SELECT * FROM flights")[0]

        result = debugger._execute_stage(stage)

        assert isinstance(result.execution_time_ms, float)
        assert result.execution_time_ms >= 0


def test_debugger_execute_missing_table() -> None:
    with Debugger() as debugger:
        stage = Planner().plan("SELECT * FROM missing_table")[0]

        with pytest.raises(StageExecutionError) as exc:
            debugger._execute_stage(stage)

        assert isinstance(exc.value.__cause__, duckdb.CatalogException)


def test_debugger_execute_invalid_sql() -> None:
    with Debugger() as debugger:
        stage = Stage(
            id=1,
            operation=Operation.SCAN,
            name="Invalid stage",
            sql="SELECT * FROM (",
            output_table="stage_01",
        )

        with pytest.raises(StageExecutionError) as exc:
            debugger._execute_stage(stage)

        assert isinstance(
            exc.value.__cause__,
            duckdb.ParserException,
        )


def test_debugger_execute_stage_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    stage = Planner().plan("SELECT * FROM flights")[0]

    with pytest.raises(DebuggerClosedError):
        debugger._execute_stage(stage)


def test_debugger_execute_multiple_stages(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stages = Planner().plan("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        results = [debugger._execute_stage(stage) for stage in stages]

        assert len(results) == 3

        assert [result.row_count for result in results] == [2, 1, 1]

        assert [result.stage.operation for result in results] == [
            Operation.SCAN,
            Operation.FILTER,
            Operation.PROJECT,
        ]

        assert results[-1].columns == ("origin",)


def test_debugger_execute_stage_materializes_table(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        stage = Planner().plan("SELECT * FROM flights")[0]

        debugger._execute_stage(stage)

        assert debugger._engine.count(stage.output_table) == 2

        assert sorted(debugger._engine.preview(stage.output_table)) == [
            (1001, "ATL", 180),
            (1002, "JFK", 200),
        ]


def test_debugger_initial_result() -> None:
    with Debugger() as debugger:
        assert debugger.result is None


def test_debugger_run_scan(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT * FROM flights")

        assert isinstance(result, ExecutionResult)
        assert len(result.stages) == 1
        assert result.stages[0].row_count == 2

        assert result.stages[0].stage.operation == Operation.SCAN


def test_debugger_run_preserves_sql(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        sql = """
            SELECT origin
            FROM flights
        """

        result = debugger.run(sql)

        assert result.original_sql == sql


def test_debugger_run_stores_result(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT * FROM flights")

        assert debugger.result is result


def test_debugger_run_unverified_equivalence(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT * FROM flights", verify=False)

        assert result.equivalent is None


def test_debugger_run_projection_pipeline(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("""
            SELECT origin, passengers * 2 AS adjusted
            FROM flights
            WHERE passengers > 180
        """)

        assert [stage.stage.operation for stage in result.stages] == [
            Operation.SCAN,
            Operation.FILTER,
            Operation.PROJECT,
        ]

        assert [stage.row_count for stage in result.stages] == [2, 1, 1]

        assert result.stages[-1].columns == (
            "origin",
            "adjusted",
        )


def test_debugger_run_aggregate_pipeline(
    csv_file: Path,
    parquet_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.register("airports", parquet_file)

        result = debugger.run("""
            SELECT
                a.region,
                SUM(f.passengers) AS total
            FROM flights AS f
            LEFT JOIN airports AS a
                ON f.origin = a.airport_code
            WHERE f.passengers > 100
            GROUP BY a.region
        """)

        assert [stage.stage.operation for stage in result.stages] == [
            Operation.SCAN,
            Operation.JOIN,
            Operation.FILTER,
            Operation.AGGREGATE,
        ]

        assert [stage.row_count for stage in result.stages] == [2, 2, 2, 2]

        assert result.stages[-1].columns == (
            "region",
            "total",
        )


def test_debugger_run_stage_order(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        assert [stage.stage.id for stage in result.stages] == [1, 2, 3]

        assert [stage.stage.output_table for stage in result.stages] == [
            "stage_01",
            "stage_02",
            "stage_03",
        ]


def test_debugger_run_preserves_intermediate_tables(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        for stage in result.stages:
            assert debugger._engine.count(stage.stage.output_table) == stage.row_count

        assert debugger._engine.preview("stage_03") == [
            ("JFK",),
        ]


def test_debugger_run_execution_timings(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        assert all(stage.execution_time_ms >= 0 for stage in result.stages)


def test_debugger_run_empty_result(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 1000
        """)

        assert [stage.row_count for stage in result.stages] == [2, 0, 0]

        assert result.stages[-1].columns == ("origin",)


def test_debugger_run_invalid_sql() -> None:
    with Debugger() as debugger:
        with pytest.raises(InvalidSQLError):
            debugger.run("SELECT * FROM (")

        assert debugger.result is None


def test_debugger_run_unsupported_sql() -> None:
    with Debugger() as debugger:
        with pytest.raises(UnsupportedSQLError):
            debugger.run("SELECT * FROM flights LIMIT 10")

        assert debugger.result is None


def test_debugger_run_empty_sql() -> None:
    with Debugger() as debugger:
        with pytest.raises(InvalidSQLError):
            debugger.run("")

        assert debugger.result is None


def test_debugger_run_missing_dataset() -> None:
    with Debugger() as debugger:
        with pytest.raises(UnregisteredDatasetError) as exc:
            debugger.run("SELECT * FROM missing_table")

        assert exc.value.name == "missing_table"
        assert exc.value.__cause__ is None
        assert debugger.result is None


def test_debugger_run_intermediate_failure(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(StageExecutionError) as exc:
            debugger.run("""
                SELECT *
                FROM flights
                WHERE nonexistent_column > 100
            """)

        assert isinstance(exc.value.__cause__, duckdb.BinderException)

        assert debugger.result is None


def test_debugger_run_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    with pytest.raises(DebuggerClosedError):
        debugger.run("SELECT * FROM flights")


def test_debugger_independent_execution_results(
    csv_file: Path,
) -> None:
    with Debugger() as first, Debugger() as second:
        first.register("flights", csv_file)
        second.register("flights", csv_file)

        first_result = first.run("SELECT * FROM flights")

        second_result = second.run("""
            SELECT *
            FROM flights
            WHERE passengers > 180
        """)

        assert first.result is first_result
        assert second.result is second_result

        assert first_result.stages[-1].row_count == 2
        assert second_result.stages[-1].row_count == 1


def test_debugger_run_default_verification(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is True


def test_debugger_run_explicit_verification(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run(
            "SELECT * FROM flights",
            verify=True,
        )

        assert result.equivalent is True


def test_debugger_run_materializes_reference_table(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        assert debugger._engine.count("expected_result") == 2

        assert sorted(debugger._engine.preview("expected_result")) == [
            (1001, "ATL", 180),
            (1002, "JFK", 200),
        ]


def test_debugger_run_skips_reference_table(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run(
            "SELECT * FROM flights",
            verify=False,
        )

        with pytest.raises(duckdb.CatalogException):
            debugger._engine.count("expected_result")


def test_debugger_verification_not_in_stages(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT * FROM flights")

        assert len(result.stages) == 1

        assert result.stages[0].stage.operation == (Operation.SCAN)

        assert result.equivalent is True


@pytest.mark.parametrize(
    "sql",
    [
        # SCAN
        "SELECT * FROM flights",
        # PROJECT
        "SELECT origin FROM flights",
        # FILTER
        """
        SELECT *
        FROM flights
        WHERE passengers > 180
        """,
        # Calculated projection
        """
        SELECT
            origin,
            passengers * 2 AS adjusted
        FROM flights
        """,
        # Global aggregation
        """
        SELECT COUNT(*) AS flights
        FROM flights
        """,
        # Grouped aggregation
        """
        SELECT
            origin,
            SUM(passengers) AS total
        FROM flights
        GROUP BY origin
        """,
        # INNER JOIN
        """
        SELECT *
        FROM flights AS f
        INNER JOIN airports AS a
            ON f.origin = a.airport_code
        """,
        # LEFT JOIN
        """
        SELECT *
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        """,
        # Complete pipeline
        """
        SELECT
            a.region,
            SUM(f.passengers) AS total
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 100
        GROUP BY a.region
        """,
        # Empty result
        """
        SELECT *
        FROM flights
        WHERE passengers > 1000
        """,
        # Empty global aggregation
        """
        SELECT
            COUNT(*) AS flights,
            SUM(passengers) AS total
        FROM flights
        WHERE passengers > 1000
        """,
        # Duplicate result rows
        """
        SELECT 1 AS value
        FROM flights
        """,
        # NULL result values
        """
        SELECT NULL AS value
        FROM flights
        """,
    ],
)
def test_debugger_run_equivalent_queries(
    csv_file: Path,
    parquet_file: Path,
    sql: str,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.register("airports", parquet_file)

        result = debugger.run(sql)

        assert result.equivalent is True


def test_debugger_verify_modified_values(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        sql = "SELECT * FROM flights"
        stage = Planner().plan(sql)[0]

        result = debugger._execute_stage(stage)

        debugger._engine.execute("""
            UPDATE stage_01
            SET passengers = passengers + 1
        """)

        assert (
            debugger._verify_equivalence(
                sql,
                result,
            )
            is False
        )


def test_debugger_verify_missing_rows(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        sql = "SELECT * FROM flights"
        stage = Planner().plan(sql)[0]

        result = debugger._execute_stage(stage)

        debugger._engine.execute("""
            DELETE FROM stage_01
            WHERE flight_id = 1001
        """)

        assert (
            debugger._verify_equivalence(
                sql,
                result,
            )
            is False
        )


def test_debugger_verify_additional_rows(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        sql = "SELECT * FROM flights"
        stage = Planner().plan(sql)[0]

        result = debugger._execute_stage(stage)

        debugger._engine.execute("""
            INSERT INTO stage_01
            VALUES (1003, 'LAX', 175)
        """)

        assert (
            debugger._verify_equivalence(
                sql,
                result,
            )
            is False
        )


def test_debugger_verify_different_schema(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        sql = "SELECT * FROM flights"
        stage = Planner().plan(sql)[0]

        result = debugger._execute_stage(stage)

        debugger._engine.execute("""
            ALTER TABLE stage_01
            RENAME COLUMN origin TO airport
        """)

        assert (
            debugger._verify_equivalence(
                sql,
                result,
            )
            is False
        )


def test_debugger_verify_duplicate_mismatch(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        sql = "SELECT * FROM flights"
        stage = Planner().plan(sql)[0]

        result = debugger._execute_stage(stage)

        debugger._engine.execute("""
            DELETE FROM stage_01
            WHERE flight_id = 1002
        """)

        debugger._engine.execute("""
            INSERT INTO stage_01
            SELECT *
            FROM flights
            WHERE flight_id = 1001
        """)

        assert debugger._engine.count("stage_01") == 2

        assert (
            debugger._verify_equivalence(
                sql,
                result,
            )
            is False
        )


def test_debugger_run_equivalence_failure(
    csv_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def always_false(
        self: Engine,
        left: str,
        right: str,
    ) -> bool:
        return False

    monkeypatch.setattr(
        Engine,
        "equivalent",
        always_false,
    )

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is False
        assert debugger.result is result
        assert len(result.stages) == 1
        assert result.stages[0].row_count == 2


def test_debugger_run_does_not_verify_when_disabled(
    csv_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_verification(
        self: Engine,
        left: str,
        right: str,
    ) -> bool:
        raise AssertionError("Verification should not have been called")

    monkeypatch.setattr(
        Engine,
        "equivalent",
        unexpected_verification,
    )

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run(
            "SELECT * FROM flights",
            verify=False,
        )

        assert result.equivalent is None


def test_debugger_verify_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    sql = "SELECT * FROM flights"
    stage = Planner().plan(sql)[0]

    result = StageResult(
        stage=stage,
        row_count=0,
        columns=(),
        execution_time_ms=0.0,
    )

    with pytest.raises(DebuggerClosedError):
        debugger._verify_equivalence(sql, result)


def test_debugger_run_twice(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        first = debugger.run("SELECT * FROM flights")

        second = debugger.run("SELECT origin FROM flights")

        assert first is not second
        assert debugger.result is second

        assert first.equivalent is True
        assert second.equivalent is True

        assert second.stages[-1].columns == ("origin",)


def test_debugger_run_same_query_twice(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        sql = "SELECT * FROM flights"

        first = debugger.run(sql)
        second = debugger.run(sql)

        assert first.equivalent is True
        assert second.equivalent is True

        assert first.stages[-1].row_count == second.stages[-1].row_count


def test_debugger_run_removes_obsolete_stages(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        result = debugger.run("SELECT * FROM flights")

        assert len(result.stages) == 1

        for table in ("stage_02", "stage_03"):
            with pytest.raises(duckdb.CatalogException):
                debugger._engine.count(table)


def test_debugger_run_longer_pipeline(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        result = debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        assert len(result.stages) == 3

        assert [stage.row_count for stage in result.stages] == [2, 1, 1]


def test_debugger_run_disables_verification(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        result = debugger.run(
            "SELECT * FROM flights",
            verify=False,
        )

        assert result.equivalent is None

        with pytest.raises(duckdb.CatalogException):
            debugger._engine.count("expected_result")


def test_debugger_run_enables_verification(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run(
            "SELECT * FROM flights",
            verify=False,
        )

        result = debugger.run(
            "SELECT * FROM flights",
            verify=True,
        )

        assert result.equivalent is True

        assert debugger._engine.count("expected_result") == 2


def test_debugger_run_preserves_datasets(
    csv_file: Path,
    parquet_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.register("airports", parquet_file)

        datasets = debugger.datasets

        debugger.run("SELECT * FROM flights")
        debugger.run("SELECT * FROM airports")

        assert debugger.datasets == datasets

        assert debugger._engine.count("flights") == 2
        assert debugger._engine.count("airports") == 2


def test_debugger_failed_run_removes_partial_stages(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT *
                FROM flights
                WHERE missing_column > 100
            """)

        assert debugger.result is None

        for table in ("stage_01", "stage_02"):
            with pytest.raises(duckdb.CatalogException):
                debugger._engine.count(table)


def test_debugger_run_recovers_after_failure(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT *
                FROM flights
                WHERE missing_column > 100
            """)

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is True
        assert result.stages[-1].row_count == 2


def test_debugger_failed_run_preserves_result(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        previous = debugger.run("SELECT * FROM flights")

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT *
                FROM flights
                WHERE missing_column > 100
            """)

        assert debugger.result is previous


def test_debugger_failed_run_restores_tables(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        previous = debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT missing_column
                FROM flights
            """)

        assert debugger.result is previous

        assert debugger._engine.count("stage_01") == 2
        assert debugger._engine.count("stage_02") == 1

        assert debugger._engine.preview("stage_03") == [
            ("JFK",),
        ]


def test_debugger_failed_run_restores_reference(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT origin FROM flights")

        previous = sorted(debugger._engine.preview("expected_result"))

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT missing_column
                FROM flights
            """)

        assert sorted(debugger._engine.preview("expected_result")) == previous


@pytest.mark.parametrize(
    ("sql", "exception"),
    [
        ("", InvalidSQLError),
        ("SELECT * FROM (", InvalidSQLError),
        (
            "SELECT * FROM flights LIMIT 1",
            UnsupportedSQLError,
        ),
    ],
)
def test_debugger_planning_failure_preserves_result(
    csv_file: Path,
    sql: str,
    exception: type[Exception],
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        previous = debugger.run("SELECT * FROM flights")

        with pytest.raises(exception):
            debugger.run(sql)

        assert debugger.result is previous
        assert debugger._engine.count("stage_01") == 2


def test_debugger_failed_run_preserves_datasets(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT missing_column
                FROM flights
            """)

        assert debugger.datasets == {
            "flights": csv_file.resolve(),
        }

        assert sorted(debugger._engine.preview("flights")) == [
            (1001, "ATL", 180),
            (1002, "JFK", 200),
        ]


def test_debugger_execution_error_contains_stage(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(StageExecutionError) as exc:
            debugger.run("""
                SELECT *
                FROM flights
                WHERE missing_column > 100
            """)

        error = exc.value

        assert error.stage.id == 2
        assert error.stage.operation == Operation.FILTER
        assert error.stage.name == "Filter rows"

        assert "missing_column" in error.stage.sql


def test_debugger_execution_error_preserves_cause(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(StageExecutionError) as exc:
            debugger.run("""
                SELECT missing_column
                FROM flights
            """)

        assert isinstance(
            exc.value.__cause__,
            duckdb.BinderException,
        )


def test_debugger_execution_error_message(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(
            StageExecutionError,
            match=r"Stage 2 \(Project columns\) failed",
        ):
            debugger.run("""
                SELECT missing_column
                FROM flights
            """)


def test_debugger_verification_error(
    csv_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_verification(
        self: Engine,
        left: str,
        right: str,
    ) -> bool:
        raise duckdb.BinderException("Simulated verification error")

    monkeypatch.setattr(
        Engine,
        "equivalent",
        fail_verification,
    )

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(VerificationError) as exc:
            debugger.run("SELECT * FROM flights")

        assert isinstance(
            exc.value.__cause__,
            duckdb.BinderException,
        )

        assert debugger.result is None


def test_debugger_verification_error_rolls_back(
    csv_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_verification(
        self: Engine,
        left: str,
        right: str,
    ) -> bool:
        raise duckdb.BinderException("Simulated verification error")

    monkeypatch.setattr(
        Engine,
        "equivalent",
        fail_verification,
    )

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(VerificationError):
            debugger.run("SELECT * FROM flights")

        for table in ("stage_01", "expected_result"):
            with pytest.raises(duckdb.CatalogException):
                debugger._engine.count(table)


def test_debugger_verification_error_preserves_result(
    csv_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_verification(
        self: Engine,
        left: str,
        right: str,
    ) -> bool:
        raise duckdb.BinderException("Simulated verification error")

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        previous = debugger.run("SELECT * FROM flights")

        monkeypatch.setattr(
            Engine,
            "equivalent",
            fail_verification,
        )

        with pytest.raises(VerificationError):
            debugger.run("SELECT origin FROM flights")

        assert debugger.result is previous

        assert debugger._engine.columns("stage_01") == [
            "flight_id",
            "origin",
            "passengers",
        ]


def test_debugger_equivalence_mismatch_commits(
    csv_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def always_false(
        self: Engine,
        left: str,
        right: str,
    ) -> bool:
        return False

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        monkeypatch.setattr(
            Engine,
            "equivalent",
            always_false,
        )

        result = debugger.run("SELECT origin FROM flights")

        assert result.equivalent is False
        assert debugger.result is result

        assert debugger._engine.columns("stage_02") == ["origin"]


def test_debugger_get_stage(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT origin FROM flights")

        stage = debugger.get_stage(2)

        assert stage is result.stages[1]
        assert stage.stage.operation == Operation.PROJECT
        assert stage.columns == ("origin",)
        assert stage.row_count == 2


def test_debugger_get_multiple_stages(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        for stage in result.stages:
            assert debugger.get_stage(stage.stage.id) is stage


@pytest.mark.parametrize("stage_id", [-1, 0, 2, 100])
def test_debugger_get_missing_stage(
    csv_file: Path,
    stage_id: int,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        with pytest.raises(StageNotFoundError) as exc:
            debugger.get_stage(stage_id)

        assert exc.value.stage_id == stage_id


def test_debugger_get_stage_without_execution() -> None:
    with Debugger() as debugger, pytest.raises(NoExecutionError):
        debugger.get_stage(1)


def test_debugger_get_stage_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    with pytest.raises(DebuggerClosedError):
        debugger.get_stage(1)


def test_debugger_schema(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        assert debugger.schema(1) == (
            ("flight_id", "BIGINT"),
            ("origin", "VARCHAR"),
            ("passengers", "BIGINT"),
        )


def test_debugger_schema_projection(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT origin FROM flights")

        assert debugger.schema(2) == (("origin", "VARCHAR"),)


def test_debugger_schema_empty_stage(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("""
            SELECT *
            FROM flights
            WHERE passengers > 1000
        """)

        assert debugger.schema(2) == debugger.schema(1)


def test_debugger_schema_missing_stage(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        with pytest.raises(StageNotFoundError):
            debugger.schema(2)


def test_debugger_schema_without_execution() -> None:
    with Debugger() as debugger, pytest.raises(NoExecutionError):
        debugger.schema(1)


def test_debugger_schema_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    with pytest.raises(DebuggerClosedError):
        debugger.schema(1)


def test_debugger_preview(csv_file: Path) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        assert sorted(debugger.preview(1)) == [
            (1001, "ATL", 180),
            (1002, "JFK", 200),
        ]


def test_debugger_preview_limit(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        assert len(debugger.preview(1, limit=1)) == 1


def test_debugger_preview_offset(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        assert len(debugger.preview(1, offset=1)) == 1


def test_debugger_preview_offset_beyond_rows(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        assert debugger.preview(1, offset=100) == ()


def test_debugger_preview_empty_stage(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("""
            SELECT *
            FROM flights
            WHERE passengers > 1000
        """)

        assert debugger.preview(2) == ()


@pytest.mark.parametrize("limit", [0, -1])
def test_debugger_preview_invalid_limit(
    csv_file: Path,
    limit: int,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        with pytest.raises(ValueError):
            debugger.preview(1, limit=limit)


def test_debugger_preview_invalid_offset(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        with pytest.raises(ValueError):
            debugger.preview(1, offset=-1)


def test_debugger_preview_missing_stage(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        with pytest.raises(StageNotFoundError):
            debugger.preview(2)


def test_debugger_preview_without_execution() -> None:
    with Debugger() as debugger, pytest.raises(NoExecutionError):
        debugger.preview(1)


def test_debugger_preview_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    with pytest.raises(DebuggerClosedError):
        debugger.preview(1)


@pytest.fixture
def paginated_csv(tmp_path: Path) -> Path:
    path = tmp_path / "numbers.csv"

    content = "value\n" + "\n".join(str(value) for value in range(1, 26))

    path.write_text(
        content + "\n",
        encoding="utf-8",
    )

    return path


def test_debugger_page_first(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        result = debugger.page(
            1,
            page=1,
            page_size=10,
        )

        assert isinstance(result, DataPage)
        assert result.stage_id == 1
        assert result.columns == ("value",)
        assert result.page == 1
        assert result.page_size == 10
        assert result.total_rows == 25
        assert result.total_pages == 3
        assert len(result.rows) == 10
        assert result.has_next is True
        assert result.has_previous is False


def test_debugger_page_middle(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        result = debugger.page(
            1,
            page=2,
            page_size=10,
        )

        assert len(result.rows) == 10
        assert result.offset == 10
        assert result.has_next is True
        assert result.has_previous is True


def test_debugger_page_last(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        result = debugger.page(
            1,
            page=3,
            page_size=10,
        )

        assert len(result.rows) == 5
        assert result.offset == 20
        assert result.has_next is False
        assert result.has_previous is True


def test_debugger_page_single(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        result = debugger.page(
            1,
            page_size=100,
        )

        assert result.total_pages == 1
        assert len(result.rows) == 25
        assert result.has_next is False
        assert result.has_previous is False


def test_debugger_page_exact_boundary(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        result = debugger.page(
            1,
            page=5,
            page_size=5,
        )

        assert result.total_pages == 5
        assert len(result.rows) == 5
        assert result.has_next is False


def test_debugger_page_empty_stage(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)

        debugger.run("""
            SELECT *
            FROM numbers
            WHERE value > 100
        """)

        result = debugger.page(2)

        assert result.rows == ()
        assert result.total_rows == 0
        assert result.total_pages == 0
        assert result.page == 1
        assert result.columns == ("value",)
        assert result.has_next is False
        assert result.has_previous is False


@pytest.mark.parametrize("number", [-1, 0, 4, 100])
def test_debugger_page_invalid_number(
    paginated_csv: Path,
    number: int,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        with pytest.raises(ValueError):
            debugger.page(
                1,
                page=number,
                page_size=10,
            )


@pytest.mark.parametrize("size", [-1, 0])
def test_debugger_page_invalid_size(
    paginated_csv: Path,
    size: int,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        with pytest.raises(ValueError):
            debugger.page(1, page_size=size)


def test_debugger_page_empty_out_of_range(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)

        debugger.run("""
            SELECT *
            FROM numbers
            WHERE value > 100
        """)

        with pytest.raises(ValueError):
            debugger.page(2, page=2)


def test_debugger_page_defaults(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        result = debugger.page(1)

        assert result.page == 1
        assert result.page_size == 100
        assert result.total_rows == 25


def test_debugger_page_missing_stage(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")

        with pytest.raises(StageNotFoundError):
            debugger.page(2)


def test_debugger_page_without_execution() -> None:
    with Debugger() as debugger, pytest.raises(NoExecutionError):
        debugger.page(1)


def test_debugger_page_after_close() -> None:
    debugger = Debugger()
    debugger.close()

    with pytest.raises(DebuggerClosedError):
        debugger.page(1)


def test_debugger_inspect_latest_execution(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        assert debugger.preview(3) == (("JFK",),)

        assert debugger.schema(3) == (("origin", "VARCHAR"),)

        assert debugger.page(3).total_rows == 1


def test_debugger_inspect_obsolete_stage(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT origin FROM flights")
        debugger.run("SELECT * FROM flights")

        with pytest.raises(StageNotFoundError):
            debugger.preview(2)


def test_debugger_inspect_after_failed_execution(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("""
            SELECT origin
            FROM flights
            WHERE passengers > 180
        """)

        previous = debugger.page(3)

        with pytest.raises(StageExecutionError):
            debugger.run("""
                SELECT missing_column
                FROM flights
            """)

        assert debugger.page(3) == previous


def test_debugger_inspect_unverified_execution(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run(
            "SELECT * FROM flights",
            verify=False,
        )

        assert result.equivalent is None
        assert debugger.page(1).total_rows == 2


def test_debugger_inspect_equivalence_mismatch(
    csv_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def always_false(
        self: Engine,
        left: str,
        right: str,
    ) -> bool:
        return False

    monkeypatch.setattr(
        Engine,
        "equivalent",
        always_false,
    )

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is False
        assert debugger.page(1).total_rows == 2


def test_debugger_schema_database_error(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        debugger._engine.drop("stage_01")

        with pytest.raises(InspectionError) as exc:
            debugger.schema(1)

        assert isinstance(
            exc.value.__cause__,
            duckdb.CatalogException,
        )


def test_debugger_preview_database_error(
    csv_file: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("flights", csv_file)
        debugger.run("SELECT * FROM flights")

        debugger._engine.drop("stage_01")

        with pytest.raises(InspectionError) as exc:
            debugger.preview(1)

        assert isinstance(
            exc.value.__cause__,
            duckdb.CatalogException,
        )


def test_debugger_pages_reconstruct_result(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")
        first = debugger.page(1, page_size=7)
        rows = tuple(
            row
            for number in range(1, first.total_pages + 1)
            for row in debugger.page(
                1,
                page=number,
                page_size=7,
            ).rows
        )
        assert rows == debugger.preview(1)
        assert len(rows) == 25


def test_debugger_pages_do_not_overlap(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")
        first = debugger.page(1, page=1, page_size=10)
        second = debugger.page(1, page=2, page_size=10)
        third = debugger.page(1, page=3, page_size=10)
        assert set(first.rows).isdisjoint(second.rows)
        assert set(first.rows).isdisjoint(third.rows)
        assert set(second.rows).isdisjoint(third.rows)


def test_debugger_page_repeatable(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("SELECT * FROM numbers")
        expected = debugger.page(
            1,
            page=2,
            page_size=5,
        )
        for _ in range(5):
            assert (
                debugger.page(
                    1,
                    page=2,
                    page_size=5,
                )
                == expected
            )


def test_debugger_page_preserves_duplicates(
    paginated_csv: Path,
) -> None:
    with Debugger() as debugger:
        debugger.register("numbers", paginated_csv)
        debugger.run("""
           SELECT 1 AS value
           FROM numbers
       """)
        first = debugger.page(2, page=1, page_size=10)
        second = debugger.page(2, page=2, page_size=10)
        third = debugger.page(2, page=3, page_size=10)
        assert first.rows == ((1,),) * 10
        assert second.rows == ((1,),) * 10
        assert third.rows == ((1,),) * 5
        assert first.total_rows == 25


@pytest.mark.parametrize(
    "name",
    [
        "stage_01",
        "stage_02",
        "stage_99",
        "stage_100",
        "stage_1",
        "STAGE_01",
        "Stage_01",
        "expected_result",
        "EXPECTED_RESULT",
    ],
)
def test_debugger_rejects_internal_sources(
    name: str,
) -> None:

    with Debugger() as debugger:
        with pytest.raises(InternalTableReferenceError) as exc:
            debugger.run(f'SELECT * FROM "{name}"')

        assert exc.value.name == name.lower()


@pytest.mark.parametrize(
    "name",
    [
        "missing",
        "airports",
        "unknown_table",
        "duckdb_tables",
    ],
)
def test_debugger_rejects_unregistered_sources(
    name: str,
) -> None:

    with Debugger() as debugger:
        with pytest.raises(UnregisteredDatasetError) as exc:
            debugger.run(f'SELECT * FROM "{name}"')

        assert exc.value.name == name


def test_debugger_rejects_unregistered_join(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(UnregisteredDatasetError) as exc:
            debugger.run("""

                SELECT *

                FROM flights AS f

                LEFT JOIN airports AS a

                    ON f.origin = a.airport_code

            """)

        assert exc.value.name == "airports"


def test_debugger_rejects_internal_join(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(InternalTableReferenceError):
            debugger.run("""

                SELECT *

                FROM flights AS f

                JOIN stage_01 AS s

                    ON f.flight_id = s.flight_id

            """)


def test_debugger_rejects_previous_stage_reference(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        with pytest.raises(InternalTableReferenceError):
            debugger.run("SELECT * FROM stage_01")


def test_debugger_rejects_reference_table(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        with pytest.raises(InternalTableReferenceError):
            debugger.run("SELECT * FROM expected_result")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM flights",
        "SELECT * FROM FLIGHTS",
        'SELECT * FROM "Flights"',
        "SELECT * FROM flights AS f",
        "SELECT f.origin FROM flights AS f",
    ],
)
def test_debugger_accepts_registered_sources(
    csv_file: Path,
    sql: str,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run(sql)

        assert result.equivalent is True

        assert result.stages[-1].row_count == 2


def test_debugger_accepts_self_join(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        result = debugger.run("""

            SELECT f1.flight_id

            FROM flights AS f1

            JOIN flights AS f2

                ON f1.flight_id = f2.flight_id

        """)

        assert result.equivalent is True

        assert result.stages[-1].row_count == 2


def test_debugger_accepts_registered_join(
    csv_file: Path,
    parquet_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.register("airports", parquet_file)

        result = debugger.run("""

            SELECT f.origin, a.region

            FROM flights AS f

            JOIN airports AS a

                ON f.origin = a.airport_code

        """)

        assert result.equivalent is True

        assert result.stages[-1].row_count == 2


def test_debugger_source_validation_without_verification(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(UnregisteredDatasetError):
            debugger.run(
                "SELECT * FROM missing",
                verify=False,
            )


def test_debugger_source_validation_preserves_result(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        previous = debugger.run("SELECT * FROM flights")

        with pytest.raises(UnregisteredDatasetError):
            debugger.run("SELECT * FROM missing")

        assert debugger.result is previous


def test_debugger_source_validation_preserves_data(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        debugger.run("SELECT * FROM flights")

        previous = debugger.page(1)

        with pytest.raises(InternalTableReferenceError):
            debugger.run("SELECT * FROM stage_01")

        assert debugger.page(1) == previous


def test_debugger_source_validation_preserves_datasets(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        previous = debugger.datasets

        with pytest.raises(UnregisteredDatasetError):
            debugger.run("SELECT * FROM missing")

        assert debugger.datasets == previous


def test_debugger_recovers_from_source_validation_error(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        debugger.register("flights", csv_file)

        with pytest.raises(UnregisteredDatasetError):
            debugger.run("SELECT * FROM missing")

        result = debugger.run("SELECT * FROM flights")

        assert result.equivalent is True


def test_debugger_source_validation_error_hierarchy() -> None:

    assert issubclass(
        UnregisteredDatasetError,
        SourceValidationError,
    )

    assert issubclass(
        InternalTableReferenceError,
        SourceValidationError,
    )


def test_debugger_internal_reference_before_execution() -> None:

    with Debugger() as debugger:
        with pytest.raises(InternalTableReferenceError):
            debugger.run("SELECT * FROM stage_01")

        assert debugger.result is None


def test_debugger_register_missing_source_and_retry(
    csv_file: Path,
) -> None:

    with Debugger() as debugger:
        sql = "SELECT * FROM flights"

        with pytest.raises(UnregisteredDatasetError):
            debugger.run(sql)

        debugger.register("flights", csv_file)

        result = debugger.run(sql)

        assert result.equivalent is True

        assert result.stages[-1].row_count == 2


def test_debugger_qualified_sources(tmp_path: Path) -> None:
    for schema, value in (("ops", 1), ("ref", 2)):
        pq.write_table(pa.table({"id": [value]}), tmp_path / f"{schema}.parquet")
    with Debugger() as debugger:
        debugger.register("ops.t", tmp_path / "ops.parquet")
        debugger.register("ref.t", tmp_path / "ref.parquet")
        result = debugger.run("select a.id from ops.t a join ref.t b on a.id < b.id")
        assert result is not None


def result_for(path: Path, schema: str, value: int) -> ExtractionResult:
    pq.write_table(pa.table({"id": [value]}), path)
    return ExtractionResult(
        table=TableReference("flights", schema),
        path=path,
        row_count=1,
        columns=("id",),
        size_bytes=path.stat().st_size,
        elapsed_seconds=0,
    )


def test_register_extractions_supports_same_table_name_in_different_schemas(
    tmp_path: Path,
) -> None:
    first = result_for(tmp_path / "one.parquet", "ops", 1)
    second = result_for(tmp_path / "two.parquet", "ref", 2)
    with Debugger() as debugger:
        debugger.register_extractions([first, second])
        result = debugger.run(
            "select a.id from ops.flights a join ref.flights b on a.id < b.id"
        )
        assert result is not None
        assert set(debugger.datasets) == {"ops.flights", "ref.flights"}


def test_register_extractions_rolls_back_on_duplicate(tmp_path: Path) -> None:
    first = result_for(tmp_path / "one.parquet", "ops", 1)
    with Debugger() as debugger:
        with pytest.raises(DuplicateDatasetError):
            debugger.register_extractions([first, first])
        assert debugger.datasets == {}
        debugger.register_extractions([first])
        assert set(debugger.datasets) == {"ops.flights"}


@pytest.mark.parametrize("dialect", ["duckdb", "teradata"])
def test_chained_ctes(csv_file: Path, dialect: str) -> None:
    value = "ZEROIFNULL(passengers)" if dialect == "teradata" else "passengers"
    sql = f"""
        WITH busy AS (
            SELECT origin, {value} AS pax FROM ops.flights WHERE passengers > 100
        ), totals AS (
            SELECT origin, SUM(pax) AS seats FROM busy GROUP BY origin
        )
        SELECT a.origin, b.seats FROM totals a JOIN totals b ON a.origin = b.origin
    """
    with Debugger() as debugger:
        debugger.register("ops.flights", csv_file)
        result = debugger.run(sql, dialect=dialect)
        assert result.equivalent is True
        assert [s.stage.id for s in result.stages] == list(range(1, 9))
        assert result.stages[1].stage.name == "busy | Filter rows"
        assert result.stages[4].stage.name == "totals | Aggregate rows"
        assert sorted(debugger.preview(8)) == [("ATL", 180), ("JFK", 200)]


@pytest.mark.parametrize("kind", ["LEFT", "INNER"])
def test_join_diagnostics(tmp_path: Path, kind: str) -> None:
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("id\n1\n1\n2\n3\n", encoding="utf8")
    b.write_text("id,city\n1,A\n1,B\n2,C\n4,D\n", encoding="utf8")
    with Debugger() as d:
        d.register("a", a)
        d.register("ops.b", b)
        d.run(f"SELECT * FROM a {kind} JOIN ops.b b ON a.id=b.id")
        report = dict(d.diagnostics(2))
        assert report["Matched left"] == "3"
        assert report["Unmatched left"] == "1"
        assert report["Match rate"] == "75.00%"
        assert report["Fanout rows"] == "2"
        assert report["Duplicate right keys"] == "1"
        assert report["Observed cardinality"] == "many-to-many"
        assert dict(d.diagnostics(2, columns=True))["New column NULLs"] == (
            "1" if kind == "LEFT" else "0"
        )


def test_metric_cache_filters_and_groups(csv_file: Path) -> None:
    with Debugger() as d:
        d.register("flights", csv_file)
        d.run(
            "SELECT origin, count(*) FROM flights WHERE passengers > 150 AND (origin='ATL' OR passengers > 300) GROUP BY origin"
        )
        report = d.diagnostics(2)
        assert report is d.diagnostics(2)
        assert [v for k, v in report if k == "Remaining"] == ["2", "1"]
        assert dict(d.diagnostics(3))["1 row"] == "1"
        assert dict(d.diagnostics(1, columns=True))["Mean"] == "190"
        d.run("SELECT * FROM flights WHERE passengers < 0")
        assert dict(d.diagnostics(2))["Remaining"] == "0"
        assert dict(d.diagnostics(2, columns=True))["NULLs"] == "0 (N/A)"
        d.run(
            "SELECT origin, COUNT(*) FROM flights WHERE passengers < 0 GROUP BY origin"
        )
        assert dict(d.diagnostics(3))["1 row"] == "0"


@pytest.mark.parametrize("dialect", ["duckdb", "teradata"])
def test_analytic_pipeline_and_order(csv_file: Path, dialect: str) -> None:
    sql = """
        SELECT DISTINCT origin, COUNT(*) AS n,
            ROW_NUMBER() OVER (ORDER BY SUM(passengers) DESC) AS ranking
        FROM flights GROUP BY origin HAVING COUNT(*) >= 1
        QUALIFY ranking <= 2 ORDER BY ranking
    """
    with Debugger() as d:
        d.register("flights", csv_file)
        result = d.run(sql, dialect=dialect)
        assert result.equivalent is True
        assert [r.stage.operation for r in result.stages] == [
            Operation.SCAN,
            Operation.AGGREGATE,
            Operation.HAVING,
            Operation.WINDOW,
            Operation.QUALIFY,
            Operation.DISTINCT,
            Operation.ORDER,
        ]
        assert d.page(7, page_size=1).rows == (("JFK", 1, 1),)
        assert d.page(7, page_size=1, page=2).rows == (("ATL", 1, 2),)


def test_qualify_hidden_window(csv_file: Path) -> None:
    with Debugger() as d:
        d.register("flights", csv_file)
        result = d.run(
            "SELECT origin FROM flights QUALIFY ROW_NUMBER() OVER (ORDER BY passengers DESC) = 1"
        )
        assert result.stages[1].columns == ("origin", "_qualify_1")
        assert result.stages[2].columns == ("origin",)
        assert d.preview(3) == (("JFK",),)


@pytest.mark.parametrize(("keyword", "rows"), [("UNION", 2), ("UNION ALL", 4)])
def test_union_and_subqueries(csv_file: Path, keyword: str, rows: int) -> None:
    sql = f"""
        SELECT origin FROM (SELECT origin FROM flights) AS f
        {keyword}
        SELECT origin FROM flights a WHERE EXISTS
            (SELECT 1 FROM flights b WHERE b.flight_id=a.flight_id)
        ORDER BY origin DESC
    """
    with Debugger() as d:
        d.register("flights", csv_file)
        result = d.run(sql)
        assert result.equivalent
        assert result.stages[-1].row_count == rows
        assert d.preview(len(result.stages))[0] == ("JFK",)
        for stage in result.stages:
            assert dict(d.diagnostics(stage.stage.id))["Arrow estimate"]


def test_recursive_pipeline() -> None:
    sql = """WITH RECURSIVE nums(n) AS (
        SELECT 1 UNION ALL SELECT n + 1 FROM nums WHERE n < 5
    ) SELECT n FROM nums ORDER BY n DESC"""
    with Debugger() as d:
        result = d.run(sql, dialect="teradata")
        assert result.equivalent
        assert [s.stage.operation for s in result.stages[:2]] == [
            Operation.SEED,
            Operation.RECURSIVE,
        ]
        assert d.preview(len(result.stages)) == ((5,), (4,), (3,), (2,), (1,))


@pytest.mark.parametrize("lazy", [False, True])
def test_volatile_script_is_local(csv_file: Path, lazy: bool) -> None:
    sql = """
        CREATE MULTISET VOLATILE TABLE vt AS (
            SELECT flight_id, ZEROIFNULL(passengers) AS pax FROM ops.flights
        ) WITH DATA PRIMARY INDEX (flight_id) ON COMMIT PRESERVE ROWS;
        CREATE VOLATILE TABLE totals AS (SELECT SUM(pax) AS n FROM vt)
        WITH DATA NO PRIMARY INDEX ON COMMIT PRESERVE ROWS;
        SELECT * FROM vt;
        SELECT * FROM totals;
    """
    with Debugger() as d:
        d.register("ops.flights", csv_file)
        result = d.run(sql, dialect="teradata", lazy=lazy)
        assert result.equivalent
        assert result.original_sql == sql
        assert d.preview(len(result.plan)) == ((380,),)
        final = result.stages[-1].stage
        assert "temp.main.stage_" in (final.execution_sql or "")
        assert "temp.main.stage_" not in final.sql
        assert d.preview(len(result.plan) - 1) == ((1001, 180), (1002, 200))
        snapshot = d.result
        with pytest.raises(UnregisteredDatasetError):
            d.run("SELECT * FROM vt")
        with pytest.raises(StageExecutionError):
            d.run("SELECT * FROM ops.flights; SELECT missing FROM ops.flights")
        assert d.result is snapshot
        assert d.preview(len(result.plan)) == ((380,),)
        for stage in reversed(result.plan):
            assert d.get_stage(stage.id).stage == stage


def test_operator_profile(csv_file: Path) -> None:
    with Debugger(parquet_stages=True) as d:
        d.register("flights", csv_file)
        result = d.run(
            "SELECT origin, SUM(passengers) AS pax FROM flights GROUP BY origin",
            lazy=True,
        )
        last = len(result.plan)
        rows = d.preview(last)
        report = d.metric_report(last, "profile")
        assert any("GROUP_BY" in value for _, value in report)
        assert any("SCAN" in value for _, value in report)
        assert report is d.metric_report(last, "profile")
        assert d.result is result
        assert d.preview(last) == rows


@pytest.mark.parametrize("slowest", [0.004, 0.0])
def test_operator_profile_scale(
    csv_file: Path, monkeypatch: pytest.MonkeyPatch, slowest: float
) -> None:
    plan = {
        "query": {"total_time": 0.005, "total_rows_scanned": 12000},
        "system": {"total_bytes_spilled": 0},
        "operator": [
            {
                "type": "PROJECTION",
                "name": "PROJECTION",
                "timing": slowest / 2,
                "intermediate_rows": 12000,
                "children": [
                    {
                        "type": "TABLE_SCAN",
                        "name": "SEQ_SCAN",
                        "timing": slowest,
                        "intermediate_rows": 12000,
                        "extra_info": {"Table": "flights"},
                    }
                ],
            }
        ],
    }
    monkeypatch.setattr(Engine, "profile", lambda self, sql: plan)
    with Debugger() as d:
        d.register("flights", csv_file)
        d.run("SELECT * FROM flights")
        report = d.metric_report(1, "profile")
    assert ("Table", "flights") in report
    assert ("Rows scanned", "12,000") in report
    assert "fresh" not in str(report)
    if slowest:
        scan = dict(report)["1. Sequential scan"]
        project = dict(report)["2. Select columns"]
        assert scan.count("█") == 2 * project.count("█") > 0
        assert "4.00 ms" in scan and "12,000 rows out" in scan
    else:
        assert "█" not in str(report)
        assert "0 ms" in str(report)


def test_lazy_size_report(csv_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def measure(engine: Engine, name: str) -> int:
        calls.append(name)
        return 42

    monkeypatch.setattr(Engine, "arrow_size", measure)
    with Debugger() as d:
        d.register("flights", csv_file)
        d.run("SELECT * FROM flights WHERE passengers > 150")
        assert d.metric_report(2, "details")
        assert not calls
        assert dict(d.metric_report(2, "size"))["Arrow estimate"] == "42 bytes"
        assert d.diagnostics(2)
        assert len(calls) == 1


def test_parquet_stages_and_rollback(csv_file: Path, tmp_path: Path) -> None:
    with Debugger(parquet_stages=True, spill_dir=tmp_path, stage_cache=2) as d:
        d.register("flights", csv_file)
        result = d.run(
            "SELECT flight_id, 12345678901234567890::HUGEINT AS big FROM flights WHERE passengers > 0 ORDER BY flight_id DESC"
        )
        assert result.equivalent
        last = len(result.plan)
        assert d.preview(last)[0] == (1002, 12345678901234567890)
        files = set(tmp_path.glob("replay-stages-*/*.parquet"))
        assert len(files) == 3
        with pytest.raises(StageExecutionError):
            d.run("SELECT missing FROM flights")
        assert set(tmp_path.glob("replay-stages-*/*.parquet")) == files
        assert d.preview(last)[0][0] == 1002
        d.run("SELECT * FROM flights")
        assert not any(path.exists() for path in files)
    assert not list(tmp_path.glob("replay-stages-*"))


def test_lru_stage_eviction(csv_file: Path) -> None:
    with Debugger(stage_cache=2) as d:
        d.register("flights", csv_file)
        result = d.run(
            "WITH f AS (SELECT origin, passengers FROM flights WHERE passengers > 0) SELECT origin FROM f WHERE passengers > 100 ORDER BY origin"
        )
        assert len(result.plan) > 4
        first = d.get_stage(2)
        other = d.get_stage(3)
        assert d.get_stage(2) is first
        d.get_stage(4)
        assert d.result and [s.stage.id for s in d.result.stages] == [
            1,
            2,
            4,
            len(result.plan),
        ]
        assert d.get_stage(3) is not other
        assert d.get_stage(len(result.plan)) is result.stages[-1]
        assert d.preview(1)


def test_lazy_stage_cache_and_rerun(csv_file: Path) -> None:
    sql = "SELECT origin FROM flights WHERE passengers > 190 ORDER BY origin"
    with Debugger() as d:
        d.register("flights", csv_file)
        initial = d.run(sql, lazy=True, verify=False)
        assert initial.equivalent is None
        assert [s.stage.id for s in initial.stages] == [1, len(initial.plan)]
        assert len(initial.plan) > 2
        with pytest.raises(StageNotFoundError):
            d.get_stage(0)
        loaded = d.get_stage(2)
        assert d.preview(2)
        assert d.get_stage(2) is loaded
        assert d.result and len(d.result.stages) == 3
        with pytest.raises(StageExecutionError):
            d.run("SELECT missing FROM flights", lazy=True)
        assert d.get_stage(2) is loaded
        d.run(sql, lazy=True)
        assert d.get_stage(2) is not loaded


def test_deep_preview_survives_rollback_and_resets_on_rerun(tmp_path: Path) -> None:
    path = tmp_path / "events.parquet"
    with duckdb.connect() as conn:
        conn.execute(
            """COPY (SELECT i AS id, nullif(i % 5, 0) AS k
                FROM range(12000) t(i) ORDER BY id DESC) TO ? (FORMAT PARQUET)""",
            [str(path)],
        )
    with Debugger() as d:
        d.register("events", path)
        result = d.run("SELECT k, id FROM events")
        stage = result.stages[-1].stage.id
        expected = d.preview(stage, limit=12000)
        assert d.preview(stage, offset=10000) == expected[10000:10100]
        assert d.preview(stage, offset=11990) == expected[-10:]
        with pytest.raises(StageExecutionError):
            d.run("SELECT missing FROM events")
        assert d.preview(stage, offset=10000) == expected[10000:10100]
        d.run("SELECT id, k FROM events")
        assert d.preview(stage, offset=10000, limit=1) == ((10000, None),)


def test_group_diagnostics_with_select_star(tmp_path: Path) -> None:
    path = tmp_path / "items.csv"
    path.write_text("a,b,c\n1,100,3\n1,100,3\n2,999,4\n", encoding="utf-8")
    with Debugger() as d:
        d.register("items", path)
        result = d.run("SELECT * FROM items GROUP BY a, b, c")
        agg_id = next(
            s.stage.id
            for s in result.stages
            if s.stage.operation == Operation.AGGREGATE
        )
        report = dict(d.metric_report(agg_id, "details"))
        assert report["Groups"] == "2"
        assert report["Smallest"] == "1"
        assert report["Mean"] == "1.50"
        assert report["Largest"] == "2"


def test_column_stats_handles_nan_inf_overflow_and_close_bigints() -> None:
    with Debugger() as d:
        d._engine.execute(
            """CREATE TABLE edge AS SELECT * FROM (VALUES
                (1.0::DOUBLE, -1e308::DOUBLE, 1000000000000000000::BIGINT),
                ('nan'::DOUBLE, 1e308::DOUBLE, 1000000000000000001::BIGINT),
                (2.0::DOUBLE, 0.0::DOUBLE, 1000000000000000000::BIGINT)
            ) t(with_nan, overflow_span, close_big)"""
        )
        d._datasets["edge"] = Path("edge.parquet")
        d.run("SELECT * FROM edge")
        for col in ("with_nan", "overflow_span", "close_big"):
            stats = d.column_stats(1, col, Exploration())
            assert "Value distribution" in stats


def test_constant_cte_stage_one_diagnostics() -> None:
    with Debugger() as d:
        d._engine.execute("CREATE TABLE t AS SELECT 1 AS x")
        d._datasets["t"] = Path("t.parquet")
        result = d.run("WITH a AS (SELECT 1 AS x) SELECT * FROM a JOIN t ON a.x = t.x")
        assert result.stages[0].stage.operation == Operation.PROJECT
        assert d.metric_report(1, "details") == ()
        assert d.metric_report(1, "columns")


def test_cross_schema_self_join_diagnostics() -> None:
    with Debugger() as d:
        d._engine.execute("CREATE SCHEMA s1; CREATE SCHEMA s2;")
        d._engine.execute("CREATE TABLE s1.t AS SELECT 1 AS id UNION ALL SELECT 2")
        d._engine.execute("CREATE TABLE s2.t AS SELECT 1 AS id UNION ALL SELECT 1")
        d._datasets["s1.t"] = Path("s1_t.parquet")
        d._datasets["s2.t"] = Path("s2_t.parquet")
        result = d.run("SELECT * FROM s1.t JOIN s2.t ON s1.t.id = s2.t.id")
        join_id = next(
            s.stage.id for s in result.stages if s.stage.operation == Operation.JOIN
        )
        report = dict(d.metric_report(join_id, "details"))
        assert report["Matched right"] == "2"
        assert report["Matched left"] == "1"


def test_profiles_chunked_wide_table_with_previous() -> None:
    cols = ", ".join(
        f"CASE WHEN i % 5 = 0 THEN NULL ELSE i + {j} END AS c{j}" for j in range(68)
    )
    with Debugger() as d:
        d._engine.execute(f"CREATE TABLE wide AS SELECT {cols} FROM range(20) t(i)")
        d._datasets["wide"] = Path("wide.parquet")
        result = d.run("SELECT * FROM wide WHERE c0 IS NOT NULL")
        report = d.metric_report(result.stages[-1].stage.id, "columns")
        headers = [value for label, value in report if label == ""]
        assert len(headers) == 68
        assert headers[0].startswith("c0  /")
        assert headers[-1].startswith("c67  /")
        null_changes = [
            value for label, value in report if label == "NULL count change"
        ]
        assert len(null_changes) == 68
        assert all(change == "-4" for change in null_changes)


def test_filter_diagnostics_single_pass_and_empty_join_short_circuit() -> None:
    with Debugger() as d:
        d._engine.execute(
            "CREATE TABLE l AS SELECT * FROM (VALUES (1, 10), (2, 20), (3, 30)) t(id, v)"
        )
        d._engine.execute("CREATE TABLE r AS SELECT 1 AS id WHERE 1 = 0")
        d._datasets["l"] = Path("l.parquet")
        d._datasets["r"] = Path("r.parquet")
        res = d.run("SELECT * FROM l WHERE id >= 2 AND v >= 30")
        flt = d.metric_report(res.stages[-1].stage.id, "details")
        assert ("Starting rows", "3") in flt
        assert ("Condition 1", "id >= 2") in flt
        assert ("Condition 2", "v >= 30") in flt
        assert [v for k, v in flt if k == "Removed"] == ["1", "1"]
        assert [v for k, v in flt if k == "Remaining"] == ["2", "1"]

        join_res = d.run("SELECT * FROM l LEFT JOIN r ON l.id = r.id")
        join_id = next(
            s.stage.id for s in join_res.stages if s.stage.operation == Operation.JOIN
        )
        join_report = dict(d.metric_report(join_id, "details"))
        assert join_report["Right rows"] == "0"
        assert join_report["Matched left"] == "0"
        assert join_report["Unmatched left"] == "3"
        assert join_report["Duplicate right keys"] == "0"
        assert join_report["Observed cardinality"] == "N/A"


def test_details_uses_execution_sql_for_volatile_stage() -> None:
    with Debugger() as d:
        d._engine.execute(
            "CREATE TABLE src AS SELECT 1 AS id, 5 AS v UNION ALL SELECT 2, 10"
        )
        d._datasets["src"] = Path("src.parquet")
        res = d.run(
            "CREATE VOLATILE TABLE v AS (SELECT * FROM src) WITH DATA; "
            "SELECT * FROM v WHERE v > 6;"
        )
        filter_stage = next(
            s.stage for s in res.stages if s.stage.operation == Operation.FILTER
        )
        assert filter_stage.execution_sql is not None
        report = dict(d.metric_report(filter_stage.id, "details"))
        assert report["Starting rows"] == "2"
        assert report["Remaining"] == "1"


def test_filtered_page_total_is_cached_across_pages(tmp_path: Path) -> None:
    from unittest.mock import patch

    from replay.exploration import Filter

    csv_path = tmp_path / "rows.csv"
    csv_path.write_text(
        "id,grp\n" + "\n".join(f"{i},a" for i in range(10)) + "\n", encoding="utf-8"
    )
    with Debugger() as d:
        d.register("rows", csv_path)
        d.run("SELECT * FROM rows")
        view = Exploration(filters=(Filter("grp", "=", "a"),))
        count_calls = 0
        original = d._engine.execute

        def spy(
            sql: str, parameters: list[object] | None = None
        ) -> duckdb.DuckDBPyConnection:
            nonlocal count_calls
            if sql.startswith("SELECT count(*)"):
                count_calls += 1
            return original(sql, parameters)

        with patch.object(d._engine, "execute", side_effect=spy):
            p1 = d.page(1, page=1, page_size=4, view=view)
            p2 = d.page(1, page=2, page_size=4, view=view)
        assert p1.total_rows == 10 and p2.total_rows == 10
        assert count_calls == 1

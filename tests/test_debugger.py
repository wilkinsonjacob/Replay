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

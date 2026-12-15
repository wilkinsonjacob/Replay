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

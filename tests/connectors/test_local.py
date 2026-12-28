from datetime import date
from pathlib import Path
from threading import Event
from typing import Any

import duckdb
import pytest

from replay.connectors import (
    ConnectionError,
    ConnectorClosedError,
    DateWindow,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
    ExtractionLimits,
    ExtractionProgress,
    ExtractionRequest,
    ExtractionStatus,
    LocalFileConnector,
    TableNotFoundError,
    TableReference,
)


@pytest.fixture
def data_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "data"
    directory.mkdir()

    (directory / "flights.csv").write_text(
        "flight_id,origin,passengers,flight_date\n"
        "1001,ATL,180,2026-12-01\n"
        "1002,ATL,150,2026-12-02\n"
        "1003,JFK,200,2026-12-03\n"
        "1004,LAX,175,2026-12-04\n"
        "1005,ORD,120,2026-12-05\n",
        encoding="utf-8",
    )

    with duckdb.connect(":memory:") as connection:
        connection.sql(
            """
            SELECT *
            FROM (
                VALUES
                    ('ATL', 'Southeast'),
                    ('JFK', 'Northeast'),
                    ('LAX', 'West')
            ) AS airports(airport_code, region)
            """
        ).write_parquet(str(directory / "airports.parquet"))

    (directory / "README.txt").write_text(
        "Ignored file",
        encoding="utf-8",
    )

    return directory


@pytest.fixture
def connector(
    data_directory: Path,
) -> LocalFileConnector:
    return LocalFileConnector(data_directory)


@pytest.fixture
def output_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "output"
    directory.mkdir()
    return directory


@pytest.fixture
def full_request() -> ExtractionRequest:
    return ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
    )


def read_parquet(path: Path) -> list[tuple[Any, ...]]:
    with duckdb.connect(":memory:") as connection:
        return connection.read_parquet(str(path)).fetchall()


def test_connector_name(
    connector: LocalFileConnector,
) -> None:
    assert connector.name == "local"


def test_initial_state(
    connector: LocalFileConnector,
) -> None:
    assert not connector.connected
    assert connector.datasets == {}
    assert connector.tables == ()


def test_connect(
    connector: LocalFileConnector,
) -> None:
    with connector:
        assert connector.connected


def test_close(
    connector: LocalFileConnector,
) -> None:
    connector.connect()
    connector.close()

    assert not connector.connected
    assert connector.datasets == {}


def test_close_idempotent(
    connector: LocalFileConnector,
) -> None:
    connector.connect()
    connector.close()
    connector.close()

    assert not connector.connected


def test_connect_idempotent(
    connector: LocalFileConnector,
) -> None:
    try:
        connector.connect()
        connector.connect()

        assert connector.connected
        assert len(connector.datasets) == 2
    finally:
        connector.close()


def test_reconnect(
    connector: LocalFileConnector,
) -> None:
    with connector:
        assert connector.connected

    with connector:
        assert connector.connected
        assert len(connector.datasets) == 2


def test_context_manager_cleanup(
    connector: LocalFileConnector,
) -> None:
    with pytest.raises(RuntimeError), connector:
        raise RuntimeError("Failure")

    assert not connector.connected


def test_missing_directory(tmp_path: Path) -> None:
    connector = LocalFileConnector(tmp_path / "missing")

    with pytest.raises(ConnectionError):
        connector.connect()


def test_file_instead_of_directory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "flights.csv"
    path.touch()

    connector = LocalFileConnector(path)

    with pytest.raises(ConnectionError):
        connector.connect()


def test_discover_datasets(
    connector: LocalFileConnector,
) -> None:
    with connector:
        assert set(connector.datasets) == {
            "flights",
            "airports",
        }


def test_discover_tables(
    connector: LocalFileConnector,
) -> None:
    with connector:
        assert connector.tables == (
            TableReference("airports"),
            TableReference("flights"),
        )


def test_dataset_mapping_is_copy(
    connector: LocalFileConnector,
) -> None:
    with connector:
        datasets = connector.datasets
        datasets.clear()

        assert len(connector.datasets) == 2


def test_empty_directory(tmp_path: Path) -> None:
    with LocalFileConnector(tmp_path) as connector:
        assert connector.datasets == {}
        assert connector.tables == ()


def test_ignore_subdirectories(
    data_directory: Path,
) -> None:
    (data_directory / "ignored.csv").mkdir()

    with LocalFileConnector(data_directory) as connector:
        assert "ignored" not in connector.datasets


def test_duplicate_dataset(
    data_directory: Path,
) -> None:
    (data_directory / "flights.parquet").touch()

    connector = LocalFileConnector(data_directory)

    with pytest.raises(ConnectionError, match="Duplicate"):
        connector.connect()


def test_case_insensitive_duplicate(
    data_directory: Path,
) -> None:
    (data_directory / "FLIGHTS.parquet").touch()

    connector = LocalFileConnector(data_directory)

    with pytest.raises(ConnectionError, match="Duplicate"):
        connector.connect()


def test_uppercase_extension(
    data_directory: Path,
) -> None:
    (data_directory / "delays.CSV").write_text(
        "id\n1\n",
        encoding="utf-8",
    )

    with LocalFileConnector(data_directory) as connector:
        assert "delays" in connector.datasets


def test_extract_csv(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    destination = output_directory / "flights.parquet"

    with connector:
        result = connector.extract(
            full_request,
            destination,
        )

    assert destination.is_file()
    assert result.path == destination
    assert result.row_count == 5
    assert result.columns == (
        "flight_id",
        "origin",
        "passengers",
        "flight_date",
    )
    assert result.size_bytes == destination.stat().st_size
    assert result.elapsed_seconds >= 0
    assert len(read_parquet(destination)) == 5


def test_extract_parquet(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("airports"),
        full_table=True,
    )

    destination = output_directory / "airports.parquet"

    with connector:
        result = connector.extract(request, destination)

    assert result.row_count == 3
    assert result.columns == ("airport_code", "region")
    assert len(read_parquet(destination)) == 3


def test_case_insensitive_table_lookup(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("FLIGHTS"),
        full_table=True,
    )

    with connector:
        result = connector.extract(
            request,
            output_directory / "flights.parquet",
        )

    assert result.row_count == 5


def test_extract_without_connection(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    with pytest.raises(ConnectorClosedError):
        connector.extract(
            full_request,
            output_directory / "flights.parquet",
        )


def test_missing_table(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("missing"),
        full_table=True,
    )

    with connector, pytest.raises(TableNotFoundError):
        connector.extract(
            request,
            output_directory / "missing.parquet",
        )


def test_qualified_table_rejected(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights", "operations"),
        full_table=True,
    )

    with connector, pytest.raises(TableNotFoundError):
        connector.extract(
            request,
            output_directory / "flights.parquet",
        )


def test_removed_source_file(
    connector: LocalFileConnector,
    data_directory: Path,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    with connector:
        (data_directory / "flights.csv").unlink()

        with pytest.raises(TableNotFoundError):
            connector.extract(
                full_request,
                output_directory / "flights.parquet",
            )


def test_date_window(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        date_column="flight_date",
        date_window=DateWindow(
            since=date(2026, 12, 2),
            until=date(2026, 12, 4),
        ),
    )

    destination = output_directory / "flights.parquet"

    with connector:
        result = connector.extract(request, destination)

    assert result.row_count == 3
    assert {row[0] for row in read_parquet(destination)} == {1002, 1003, 1004}


def test_single_day_window(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    day = date(2026, 12, 3)

    request = ExtractionRequest(
        table=TableReference("flights"),
        date_column="flight_date",
        date_window=DateWindow(since=day, until=day),
    )

    with connector:
        result = connector.extract(
            request,
            output_directory / "flights.parquet",
        )

    assert result.row_count == 1


def test_timestamp_window_includes_entire_day(
    data_directory: Path,
    output_directory: Path,
) -> None:
    (data_directory / "events.csv").write_text(
        "id,event_time\n"
        "1,2026-12-14 00:00:00\n"
        "2,2026-12-14 23:59:59\n"
        "3,2026-12-15 00:00:00\n",
        encoding="utf-8",
    )

    request = ExtractionRequest(
        table=TableReference("events"),
        date_column="event_time",
        date_window=DateWindow(
            since=date(2026, 12, 14),
            until=date(2026, 12, 14),
        ),
    )

    destination = output_directory / "events.parquet"

    with LocalFileConnector(data_directory) as connector:
        result = connector.extract(request, destination)

    assert result.row_count == 2
    assert {row[0] for row in read_parquet(destination)} == {1, 2}


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        ("origin = 'ATL'", 2),
        ("passengers > 150", 3),
        ("passengers >= 150", 4),
        ("origin = 'ATL' AND passengers > 150", 1),
        ("origin = 'ATL' OR origin = 'JFK'", 3),
        ("origin IN ('ATL', 'JFK')", 3),
        ("passengers BETWEEN 150 AND 180", 3),
        ("origin != 'ATL'", 3),
        ("NOT (origin = 'ATL')", 3),
        ("passengers IS NOT NULL", 5),
    ],
)
def test_custom_predicate(
    connector: LocalFileConnector,
    output_directory: Path,
    predicate: str,
    expected: int,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        predicate=predicate,
    )

    with connector:
        result = connector.extract(
            request,
            output_directory / "flights.parquet",
        )

    assert result.row_count == expected


def test_combined_filters(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        date_column="flight_date",
        date_window=DateWindow(
            since=date(2026, 12, 1),
            until=date(2026, 12, 3),
        ),
        predicate="origin = 'ATL' AND passengers > 150",
    )

    with connector:
        result = connector.extract(
            request,
            output_directory / "flights.parquet",
        )

    assert result.row_count == 1


def test_empty_result(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        predicate="passengers > 10000",
    )

    destination = output_directory / "flights.parquet"

    with connector:
        result = connector.extract(request, destination)

    assert result.row_count == 0
    assert destination.is_file()
    assert len(result.columns) == 4
    assert read_parquet(destination) == []


@pytest.mark.parametrize(
    "predicate",
    [
        "SELECT * FROM flights",
        "1 = 1; DROP TABLE flights",
        "1 = 1",
        "id > 0 OR TRUE",
        "origin = 'ATL",
        "origin IN (SELECT origin FROM flights)",
        "random() > 0.5",
        "passengers >",
        "EXISTS (SELECT 1)",
    ],
)
def test_invalid_predicate(
    connector: LocalFileConnector,
    output_directory: Path,
    predicate: str,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        predicate=predicate,
    )

    destination = output_directory / "flights.parquet"

    with connector, pytest.raises(ExtractionError):
        connector.extract(request, destination)

    assert not destination.exists()


def test_unknown_predicate_column(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        predicate="missing_column = 1",
    )

    with connector, pytest.raises(ExtractionError):
        connector.extract(
            request,
            output_directory / "flights.parquet",
        )


def test_unknown_date_column(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        date_column="missing_date",
        date_window=DateWindow(
            since=date(2026, 12, 1),
            until=date(2026, 12, 5),
        ),
    )

    with connector, pytest.raises(ExtractionError):
        connector.extract(
            request,
            output_directory / "flights.parquet",
        )


def test_row_limit_exceeded(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
        limits=ExtractionLimits(
            max_rows_per_table=3,
        ),
    )

    destination = output_directory / "flights.parquet"

    with connector, pytest.raises(ExtractionLimitError) as exc:
        connector.extract(request, destination)

    assert exc.value.limit == "max_rows_per_table"
    assert exc.value.maximum == 3
    assert exc.value.actual == 4
    assert not destination.exists()


def test_exact_row_limit(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
        limits=ExtractionLimits(
            max_rows_per_table=5,
        ),
    )

    with connector:
        result = connector.extract(
            request,
            output_directory / "flights.parquet",
        )

    assert result.row_count == 5


def test_total_row_limit(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
        limits=ExtractionLimits(
            max_total_rows=2,
        ),
    )

    with connector, pytest.raises(ExtractionLimitError) as exc:
        connector.extract(
            request,
            output_directory / "flights.parquet",
        )

    assert exc.value.limit == "max_total_rows"
    assert exc.value.actual == 3


def test_size_limit(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    request = ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
        limits=ExtractionLimits(
            max_total_bytes=1,
        ),
    )

    destination = output_directory / "flights.parquet"

    with connector, pytest.raises(ExtractionLimitError) as exc:
        connector.extract(request, destination)

    assert exc.value.limit == "max_total_bytes"
    assert not destination.exists()
    assert list(output_directory.iterdir()) == []


def test_existing_destination_preserved(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    destination = output_directory / "flights.parquet"
    destination.write_bytes(b"existing data")

    with (
        connector,
        pytest.raises(
            ExtractionError,
            match="already exists",
        ),
    ):
        connector.extract(full_request, destination)

    assert destination.read_bytes() == b"existing data"


def test_invalid_destination_extension(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    with connector, pytest.raises(ExtractionError):
        connector.extract(
            full_request,
            output_directory / "flights.csv",
        )


def test_missing_destination_directory(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    with connector, pytest.raises(ExtractionError):
        connector.extract(
            full_request,
            output_directory / "missing" / "flights.parquet",
        )


def test_progress_events(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    events: list[ExtractionProgress] = []

    with connector:
        connector.extract(
            full_request,
            output_directory / "flights.parquet",
            on_progress=events.append,
        )

    assert events[0].status == ExtractionStatus.EXTRACTING
    assert events[-1].status == ExtractionStatus.COMPLETE
    assert events[-1].rows_fetched == 5
    assert events[-1].bytes_written > 0
    assert events[-1].percentage == 100.0


def test_failed_progress_event(
    connector: LocalFileConnector,
    output_directory: Path,
) -> None:
    events: list[ExtractionProgress] = []

    request = ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
        limits=ExtractionLimits(
            max_rows_per_table=1,
        ),
    )

    with connector, pytest.raises(ExtractionLimitError):
        connector.extract(
            request,
            output_directory / "flights.parquet",
            on_progress=events.append,
        )

    assert events[-1].status == ExtractionStatus.FAILED
    assert events[-1].message is not None


def test_cancelled_before_extraction(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    event = Event()
    event.set()

    events: list[ExtractionProgress] = []
    destination = output_directory / "flights.parquet"

    with connector, pytest.raises(ExtractionCancelledError):
        connector.extract(
            full_request,
            destination,
            cancel_event=event,
            on_progress=events.append,
        )

    assert not destination.exists()
    assert events[-1].status == ExtractionStatus.CANCELLED


def test_cancelled_during_extraction(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    event = Event()

    def on_progress(progress: ExtractionProgress) -> None:
        if progress.status == ExtractionStatus.EXTRACTING:
            event.set()

    destination = output_directory / "flights.parquet"

    with connector, pytest.raises(ExtractionCancelledError):
        connector.extract(
            full_request,
            destination,
            cancel_event=event,
            on_progress=on_progress,
        )

    assert not destination.exists()
    assert list(output_directory.iterdir()) == []


def test_multiple_sequential_extractions(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    with connector:
        flights = connector.extract(
            full_request,
            output_directory / "flights.parquet",
        )

        airports = connector.extract(
            ExtractionRequest(
                table=TableReference("airports"),
                full_table=True,
            ),
            output_directory / "airports.parquet",
        )

    assert flights.row_count == 5
    assert airports.row_count == 3
    assert len(list(output_directory.iterdir())) == 2


def test_recovery_after_failed_extraction(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    invalid = ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
        limits=ExtractionLimits(
            max_rows_per_table=1,
        ),
    )

    destination = output_directory / "flights.parquet"

    with connector:
        with pytest.raises(ExtractionLimitError):
            connector.extract(invalid, destination)

        result = connector.extract(
            full_request,
            destination,
        )

    assert result.row_count == 5


def test_original_dataset_unchanged(
    connector: LocalFileConnector,
    data_directory: Path,
    output_directory: Path,
    full_request: ExtractionRequest,
) -> None:
    source = data_directory / "flights.csv"
    original = source.read_bytes()

    with connector:
        connector.extract(
            full_request,
            output_directory / "flights.parquet",
        )

    assert source.read_bytes() == original


def test_no_temporary_files_after_success(
    connector: LocalFileConnector,
    full_request: ExtractionRequest,
    output_directory: Path,
) -> None:
    destination = output_directory / "flights.parquet"

    with connector:
        connector.extract(full_request, destination)

    assert list(output_directory.iterdir()) == [destination]


def test_local_publication_and_callback_failure(tmp_path: Path) -> None:
    (tmp_path / "input.csv").write_text("id\n1\n2\n", encoding="utf-8")
    output = tmp_path / "output.parquet"

    def callback(event: ExtractionProgress) -> None:
        if event.status == ExtractionStatus.COMPLETE:
            raise RuntimeError("callback error")

    with LocalFileConnector(tmp_path) as connector:
        result = connector.extract(
            ExtractionRequest(TableReference("input"), full_table=True),
            output,
            on_progress=callback,
        )
    assert result.row_count == 2 and output.is_file()


def test_local_limit_failure_cleans_up(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("id\n1\n2\n", encoding="utf-8")
    with LocalFileConnector(tmp_path) as connector, pytest.raises(ExtractionLimitError):
        connector.extract(
            ExtractionRequest(
                TableReference("input"),
                full_table=True,
                limits=ExtractionLimits(max_rows_per_table=1),
            ),
            tmp_path / "output.parquet",
        )
    assert set(tmp_path.iterdir()) == {source}


def test_local_max_date_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "input.csv").write_text("day\n2026-01-01\n", encoding="utf-8")
    with (
        LocalFileConnector(tmp_path) as connector,
        pytest.raises(ExtractionError, match="date range"),
    ):
        connector.extract(
            ExtractionRequest(
                TableReference("input"),
                date_column="day",
                date_window=DateWindow(date.max, date.max),
            ),
            tmp_path / "output.parquet",
        )


def test_local_does_not_inject_hive_partition_columns(tmp_path: Path) -> None:
    partition_dir = tmp_path / "env=prod"
    partition_dir.mkdir()
    (partition_dir / "input.csv").write_text("x\n1\n2\n", encoding="utf-8")
    destination = tmp_path / "output.parquet"
    with LocalFileConnector(partition_dir) as connector:
        result = connector.extract(
            ExtractionRequest(TableReference("input"), full_table=True),
            destination,
        )
    assert result.columns == ("x",)
    assert read_parquet(destination) == [(1,), (2,)]

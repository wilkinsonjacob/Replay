from pathlib import Path
from threading import Event

import pytest

from replay.connectors.base import Connector
from replay.connectors.discovery import discover_sources
from replay.connectors.exceptions import (
    ConnectorConfigurationError,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
)
from replay.connectors.manager import ExtractionManager
from replay.connectors.models import (
    ExtractionLimits,
    ExtractionRequest,
    ExtractionResult,
    TableReference,
)
from replay.connectors.progress import (
    ExtractionProgress,
    ExtractionStatus,
    ProgressCallback,
)


class FakeConnector(Connector):
    def __init__(self, rows: dict[str, int], *, bytes_per_table: int = 5) -> None:
        self.rows = rows
        self.bytes_per_table = bytes_per_table
        self.calls: list[ExtractionRequest] = []
        self.fail_at: str | None = None
        self.after_extract: Event | None = None

    @property
    def name(self) -> str:
        return "fake"

    @property
    def connected(self) -> bool:
        return True

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def extract(
        self,
        request: ExtractionRequest,
        destination: Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> ExtractionResult:
        self._check_cancelled(cancel_event)
        self.calls.append(request)
        if request.table.qualified_name == self.fail_at:
            raise ExtractionError("simulated connector failure")
        count = self.rows[request.table.qualified_name]
        for name, actual in (
            ("max_rows_per_table", count),
            ("max_total_rows", count),
            ("max_total_bytes", self.bytes_per_table),
        ):
            maximum = getattr(request.limits, name)
            if actual > maximum:
                raise ExtractionLimitError(name, maximum, actual)
        destination.write_bytes(b"x" * self.bytes_per_table)
        if on_progress is not None:
            on_progress(
                ExtractionProgress(
                    request.table, ExtractionStatus.COMPLETE, rows_fetched=count
                )
            )
        if self.after_extract is not None:
            self.after_extract.set()
        return ExtractionResult(
            request.table, destination, count, ("id",), self.bytes_per_table, 0
        )


def requests_for(*names: str) -> tuple[ExtractionRequest, ...]:
    return tuple(
        ExtractionRequest(TableReference(name), full_table=True) for name in names
    )


def test_discovery_multiple_tables_and_progress(tmp_path: Path) -> None:
    tables = discover_sources(
        "SELECT * FROM ops.flights f JOIN ref.flights g ON f.id = g.id"
    )
    requests = tuple(ExtractionRequest(table, full_table=True) for table in tables)
    fake = FakeConnector({"ops.flights": 2, "ref.flights": 3})
    events: list[ExtractionProgress] = []
    results = ExtractionManager(fake).extract(
        requests, tmp_path, on_progress=events.append
    )
    assert [r.table for r in results] == list(tables)
    assert [r.row_count for r in results] == [2, 3]
    assert len({r.path for r in results}) == 2
    assert all(r.path.is_file() and r.path.is_relative_to(tmp_path) for r in results)
    assert {event.table for event in events} == set(tables)


@pytest.mark.parametrize(
    ("limits", "rows"),
    [
        (ExtractionLimits(max_total_rows=3), {"a": 2, "b": 2}),
        (ExtractionLimits(max_total_bytes=9), {"a": 1, "b": 1}),
    ],
)
def test_aggregate_limit_rolls_back_only_run_files(
    tmp_path: Path, limits: ExtractionLimits, rows: dict[str, int]
) -> None:
    existing = tmp_path / "unrelated.parquet"
    existing.write_bytes(b"original")
    with pytest.raises(ExtractionLimitError):
        ExtractionManager(FakeConnector(rows), limits).extract(
            requests_for("a", "b"), tmp_path
        )
    assert existing.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == {existing}


def test_connector_failure_cleans_earlier_outputs(tmp_path: Path) -> None:
    fake = FakeConnector({"a": 1, "b": 1})
    fake.fail_at = "b"
    with pytest.raises(ExtractionError, match="simulated connector failure"):
        ExtractionManager(fake).extract(requests_for("a", "b"), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_cancellation_between_tables_cleans_up(tmp_path: Path) -> None:
    fake = FakeConnector({"a": 1, "b": 1})
    event = Event()
    fake.after_extract = event
    with pytest.raises(ExtractionCancelledError):
        ExtractionManager(fake).extract(
            requests_for("a", "b"), tmp_path, cancel_event=event
        )
    assert len(fake.calls) == 1 and list(tmp_path.iterdir()) == []


def test_duplicate_sources_rejected_before_extraction(tmp_path: Path) -> None:
    fake = FakeConnector({"flights": 1, "FLIGHTS": 1})
    with pytest.raises(ConnectorConfigurationError):
        ExtractionManager(fake).extract(requests_for("flights", "FLIGHTS"), tmp_path)
    assert not fake.calls and list(tmp_path.iterdir()) == []


def test_exact_aggregate_row_limit_allows_an_empty_next_table(tmp_path: Path) -> None:
    fake = FakeConnector({"a": 2, "b": 0})
    manager = ExtractionManager(fake, ExtractionLimits(max_total_rows=2))
    results = manager.extract(requests_for("a", "b"), tmp_path)
    assert [result.row_count for result in results] == [2, 0]


def test_stricter_table_limit_is_not_relaxed(tmp_path: Path) -> None:
    fake = FakeConnector({"a": 2})
    request = ExtractionRequest(
        TableReference("a"),
        full_table=True,
        limits=ExtractionLimits(max_rows_per_table=1),
    )
    with pytest.raises(ExtractionLimitError):
        ExtractionManager(fake).extract((request,), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_successive_runs_do_not_overwrite_previous_snapshots(tmp_path: Path) -> None:
    manager = ExtractionManager(FakeConnector({"a": 1}))
    first = manager.extract(requests_for("a"), tmp_path)[0]
    second = manager.extract(requests_for("a"), tmp_path)[0]
    assert first.path != second.path
    assert first.path.read_bytes() == second.path.read_bytes() == b"xxxxx"


class RecordingConnector(Connector):
    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.received: ExtractionLimits | None = None

    @property
    def name(self) -> str:
        return "recording"

    @property
    def connected(self) -> bool:
        return True

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def extract(
        self,
        request: ExtractionRequest,
        destination: Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> ExtractionResult:
        self.received = request.limits
        destination.write_bytes(b"x")
        return ExtractionResult(request.table, destination, self.rows, (), 1, 0)


@pytest.mark.parametrize(
    ("manager_limits", "request_limits", "expected"),
    [
        (
            ExtractionLimits(batch_size=5, max_rows_per_table=2, timeout_seconds=4),
            ExtractionLimits(batch_size=10, max_rows_per_table=10, timeout_seconds=20),
            (5, 2, 4),
        ),
        (
            ExtractionLimits(batch_size=10, max_rows_per_table=10, timeout_seconds=20),
            ExtractionLimits(batch_size=5, max_rows_per_table=2, timeout_seconds=4),
            (5, 2, 4),
        ),
    ],
)
def test_effective_per_table_limits_use_stricter_setting(
    tmp_path: Path,
    manager_limits: ExtractionLimits,
    request_limits: ExtractionLimits,
    expected: tuple[int, int, int],
) -> None:
    connector = RecordingConnector(1)
    request = ExtractionRequest(
        TableReference("t"), full_table=True, limits=request_limits
    )
    ExtractionManager(connector, manager_limits).extract([request], tmp_path)
    assert connector.received is not None
    assert (
        connector.received.batch_size,
        connector.received.max_rows_per_table,
        connector.received.timeout_seconds,
    ) == expected


def test_manager_enforces_per_table_row_limit_and_rolls_back(tmp_path: Path) -> None:
    connector = RecordingConnector(2)
    manager = ExtractionManager(connector, ExtractionLimits(max_rows_per_table=1))
    with pytest.raises(ExtractionLimitError) as error:
        manager.extract(
            [ExtractionRequest(TableReference("t"), full_table=True)], tmp_path
        )
    assert error.value.limit == "max_rows_per_table"
    assert error.value.maximum == 1 and error.value.actual == 2
    assert not list(tmp_path.iterdir())

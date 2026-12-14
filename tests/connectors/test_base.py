from pathlib import Path
from threading import Event

import pytest

from replay.connectors.base import Connector
from replay.connectors.exceptions import (
    ConnectionError,
    ConnectorClosedError,
    ExtractionCancelledError,
)
from replay.connectors.models import (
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
    """Minimal connector used to test shared behavior."""

    def __init__(self) -> None:

        self._connected = False

        self.connect_calls = 0

        self.close_calls = 0

    @property
    def name(self) -> str:

        return "fake"

    @property
    def connected(self) -> bool:

        return self._connected

    def connect(self) -> None:

        self.connect_calls += 1

        self._connected = True

    def close(self) -> None:

        self.close_calls += 1

        self._connected = False

    def extract(
        self,
        request: ExtractionRequest,
        destination: Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> ExtractionResult:

        self._ensure_connected()

        self._check_cancelled(cancel_event)

        if on_progress is not None:
            on_progress(
                ExtractionProgress(
                    table=request.table,
                    status=ExtractionStatus.COMPLETE,
                    rows_fetched=10,
                    total_rows=10,
                )
            )

        return ExtractionResult(
            table=request.table,
            path=destination,
            row_count=10,
            columns=("id",),
            size_bytes=100,
            elapsed_seconds=0.1,
        )


class FailingConnectionConnector(FakeConnector):
    def connect(self) -> None:

        super().connect()

        raise ConnectionError("Connection failed")


class FailingCleanupConnector(FakeConnector):
    def close(self) -> None:

        super().close()

        raise RuntimeError("Cleanup failed")


class FailingConnector(
    FailingConnectionConnector,
    FailingCleanupConnector,
):
    pass


@pytest.fixture
def connector() -> FakeConnector:

    return FakeConnector()


@pytest.fixture
def request_data() -> ExtractionRequest:

    return ExtractionRequest(
        table=TableReference("flights"),
        full_table=True,
    )


def test_connector_name(
    connector: FakeConnector,
) -> None:

    assert connector.name == "fake"


def test_initial_connection_state(
    connector: FakeConnector,
) -> None:

    assert not connector.connected


def test_connect(
    connector: FakeConnector,
) -> None:

    connector.connect()

    assert connector.connected

    assert connector.connect_calls == 1


def test_close(
    connector: FakeConnector,
) -> None:

    connector.connect()

    connector.close()

    assert not connector.connected

    assert connector.close_calls == 1


def test_context_manager(
    connector: FakeConnector,
) -> None:

    with connector as active:
        assert active is connector

        assert active.connected

    assert not connector.connected

    assert connector.connect_calls == 1

    assert connector.close_calls == 1


def test_context_manager_exception(
    connector: FakeConnector,
) -> None:

    with pytest.raises(RuntimeError), connector:
        raise RuntimeError("Unexpected failure")

    assert not connector.connected

    assert connector.close_calls == 1


def test_failed_connection_cleanup() -> None:

    connector = FailingConnectionConnector()

    with pytest.raises(ConnectionError), connector:
        pytest.fail("Connection should have failed")

    assert not connector.connected

    assert connector.close_calls == 1


def test_connection_and_cleanup_failure() -> None:

    connector = FailingConnector()

    with pytest.raises(ConnectionError) as exc, connector:
        pytest.fail("Connection should have failed")

    assert connector.close_calls == 1

    assert any("Cleanup failed" in note for note in exc.value.__notes__)


def test_cleanup_failure_propagates() -> None:

    connector = FailingCleanupConnector()

    with pytest.raises(RuntimeError, match="Cleanup failed"), connector:
        pass


def test_cleanup_preserves_original_exception() -> None:

    connector = FailingCleanupConnector()

    with pytest.raises(ValueError) as exc, connector:
        raise ValueError("Original failure")

    assert str(exc.value) == "Original failure"

    assert any("Cleanup failed" in note for note in exc.value.__notes__)


def test_extract(
    connector: FakeConnector,
    request_data: ExtractionRequest,
    tmp_path: Path,
) -> None:

    destination = tmp_path / "flights.parquet"

    with connector:
        result = connector.extract(
            request_data,
            destination,
        )

    assert result.table == request_data.table

    assert result.path == destination

    assert result.row_count == 10


def test_extract_without_connection(
    connector: FakeConnector,
    request_data: ExtractionRequest,
    tmp_path: Path,
) -> None:

    with pytest.raises(ConnectorClosedError):
        connector.extract(
            request_data,
            tmp_path / "flights.parquet",
        )


def test_extract_after_close(
    connector: FakeConnector,
    request_data: ExtractionRequest,
    tmp_path: Path,
) -> None:

    connector.connect()

    connector.close()

    with pytest.raises(ConnectorClosedError):
        connector.extract(
            request_data,
            tmp_path / "flights.parquet",
        )


def test_extraction_progress_callback(
    connector: FakeConnector,
    request_data: ExtractionRequest,
    tmp_path: Path,
) -> None:

    events: list[ExtractionProgress] = []

    with connector:
        connector.extract(
            request_data,
            tmp_path / "flights.parquet",
            on_progress=events.append,
        )

    assert len(events) == 1

    assert events[0].status == ExtractionStatus.COMPLETE

    assert events[0].rows_fetched == 10

    assert events[0].percentage == 100.0


def test_cancelled_extraction(
    connector: FakeConnector,
    request_data: ExtractionRequest,
    tmp_path: Path,
) -> None:

    cancel_event = Event()

    cancel_event.set()

    with connector, pytest.raises(ExtractionCancelledError):
        connector.extract(
            request_data,
            tmp_path / "flights.parquet",
            cancel_event=cancel_event,
        )


def test_uncancelled_extraction(
    connector: FakeConnector,
    request_data: ExtractionRequest,
    tmp_path: Path,
) -> None:

    cancel_event = Event()

    with connector:
        result = connector.extract(
            request_data,
            tmp_path / "flights.parquet",
            cancel_event=cancel_event,
        )

    assert result.row_count == 10


def test_cancelled_extraction_closes_connection(
    connector: FakeConnector,
    request_data: ExtractionRequest,
    tmp_path: Path,
) -> None:

    cancel_event = Event()

    cancel_event.set()

    with pytest.raises(ExtractionCancelledError), connector:
        connector.extract(
            request_data,
            tmp_path / "flights.parquet",
            cancel_event=cancel_event,
        )

    assert not connector.connected

    assert connector.close_calls == 1

from pathlib import Path
from threading import Barrier, Event, Lock, Thread
from unittest.mock import patch

import pytest

from replay.connectors.base import Connector
from replay.connectors.exceptions import (
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
)
from replay.connectors.local import LocalFileConnector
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


class Shared:
    def __init__(self) -> None:
        self.barrier = Barrier(2)
        self.lock = Lock()
        self.opened = 0
        self.closed = 0
        self.fail: str | None = None
        self.wait_for_cancel = False
        self.entered = Event()


class ParallelConnector(Connector):
    def __init__(self, shared: Shared, *, worker: bool = False) -> None:
        self.shared = shared
        self.worker = worker

    @property
    def name(self) -> str:
        return "parallel-test"

    @property
    def connected(self) -> bool:
        return True

    def new_worker(self) -> "ParallelConnector":
        return ParallelConnector(self.shared, worker=True)

    def connect(self) -> None:
        with self.shared.lock:
            self.shared.opened += 1

    def close(self) -> None:
        with self.shared.lock:
            self.shared.closed += 1

    def extract(
        self,
        request: ExtractionRequest,
        destination: Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> ExtractionResult:
        assert self.worker
        self.shared.barrier.wait(timeout=5)
        self.shared.entered.set()
        if self.shared.wait_for_cancel:
            assert cancel_event is not None and cancel_event.wait(5)
            self._check_cancelled(cancel_event)
        if self.shared.fail == request.table.name:
            raise ExtractionError("test failure")
        destination.write_bytes(b"12345")
        if on_progress:
            on_progress(
                ExtractionProgress(
                    request.table,
                    ExtractionStatus.EXTRACTING,
                    rows_fetched=2,
                    bytes_written=5,
                )
            )
        return ExtractionResult(request.table, destination, 2, ("id",), 5, 0)


def requests() -> list[ExtractionRequest]:
    return [
        ExtractionRequest(TableReference(name), full_table=True) for name in ("a", "b")
    ]


def test_concurrent_workers_are_independent_and_ordered(tmp_path: Path) -> None:
    shared = Shared()
    events: list[ExtractionProgress] = []
    result = ExtractionManager(
        ParallelConnector(shared), ExtractionLimits(max_concurrent_tables=2)
    ).extract(requests(), tmp_path, on_progress=events.append)
    assert [item.table.name for item in result] == ["a", "b"]
    assert shared.opened == shared.closed == 2
    assert {event.table.name for event in events} == {"a", "b"}


@pytest.mark.parametrize(
    "limits",
    [
        ExtractionLimits(max_concurrent_tables=2, max_total_rows=3),
        ExtractionLimits(max_concurrent_tables=2, max_total_bytes=9),
    ],
)
def test_concurrent_shared_limits_rollback(
    tmp_path: Path, limits: ExtractionLimits
) -> None:
    shared = Shared()
    with pytest.raises(ExtractionLimitError):
        ExtractionManager(ParallelConnector(shared), limits).extract(
            requests(), tmp_path
        )
    assert shared.opened == shared.closed == 2
    assert list(tmp_path.iterdir()) == []


def test_worker_failure_waits_and_cleans_up(tmp_path: Path) -> None:
    shared = Shared()
    shared.fail = "a"
    with pytest.raises(ExtractionError, match="test failure"):
        ExtractionManager(
            ParallelConnector(shared), ExtractionLimits(max_concurrent_tables=2)
        ).extract(requests(), tmp_path)
    assert shared.opened == shared.closed == 2
    assert list(tmp_path.iterdir()) == []


def test_external_cancellation_reaches_workers(tmp_path: Path) -> None:
    shared = Shared()
    shared.wait_for_cancel = True
    cancel = Event()

    def trigger() -> None:
        assert shared.entered.wait(5)
        cancel.set()

    thread = Thread(target=trigger)
    thread.start()
    try:
        with pytest.raises(ExtractionCancelledError):
            ExtractionManager(
                ParallelConnector(shared), ExtractionLimits(max_concurrent_tables=2)
            ).extract(requests(), tmp_path, cancel_event=cancel)
    finally:
        thread.join(timeout=5)
    assert shared.opened == shared.closed == 2
    assert list(tmp_path.iterdir()) == []


def test_parallel_local_connectors_use_separate_connections(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    for name in ("a", "b"):
        (data / f"{name}.csv").write_text("id\n1\n2\n", encoding="utf-8")
    with LocalFileConnector(data) as connector:
        result = ExtractionManager(
            connector, ExtractionLimits(max_concurrent_tables=2)
        ).extract(requests(), out)
    assert [item.row_count for item in result] == [2, 2]


def test_worker_count_is_bounded(tmp_path: Path) -> None:
    release = Event()
    both_started = Event()
    state = {"active": 0, "maximum": 0, "started": 0}
    lock = Lock()

    class GateConnector(ParallelConnector):
        def new_worker(self) -> "GateConnector":
            return GateConnector(self.shared, worker=True)

        def extract(
            self,
            request: ExtractionRequest,
            destination: Path,
            *,
            on_progress: ProgressCallback | None = None,
            cancel_event: Event | None = None,
        ) -> ExtractionResult:
            with lock:
                state["active"] += 1
                state["started"] += 1
                state["maximum"] = max(state["maximum"], state["active"])
                if state["started"] == 2:
                    both_started.set()
            try:
                assert release.wait(5)
                destination.write_bytes(b"x")
                return ExtractionResult(request.table, destination, 1, (), 1, 0)
            finally:
                with lock:
                    state["active"] -= 1

    errors: list[BaseException] = []
    all_requests = requests() + [
        ExtractionRequest(TableReference("c"), full_table=True)
    ]

    def run() -> None:
        try:
            ExtractionManager(
                GateConnector(Shared()), ExtractionLimits(max_concurrent_tables=2)
            ).extract(all_requests, tmp_path)
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=run)
    thread.start()
    try:
        assert both_started.wait(5)
        with lock:
            assert state["started"] == 2
    finally:
        release.set()
        thread.join(timeout=10)
    assert not thread.is_alive() and not errors
    assert state["started"] == 3 and state["maximum"] == 2


def test_extract_concurrently_stops_workers_on_keyboard_interrupt(
    tmp_path: Path,
) -> None:
    started = Event()
    observed_cancel = Event()

    class InterruptConnector(Connector):
        @property
        def name(self) -> str:
            return "interrupt-test"

        @property
        def connected(self) -> bool:
            return True

        def connect(self) -> None:
            pass

        def close(self) -> None:
            pass

        def new_worker(self) -> Connector:
            return InterruptConnector()

        def extract(
            self,
            request: ExtractionRequest,
            destination: Path,
            *,
            on_progress: ProgressCallback | None = None,
            cancel_event: Event | None = None,
        ) -> ExtractionResult:
            started.set()
            if cancel_event is not None and cancel_event.wait(2):
                observed_cancel.set()
            raise ExtractionCancelledError("cancelled")

    with (
        patch(
            "replay.connectors.concurrent.wait",
            side_effect=lambda *args, **kwargs: (
                started.wait(2),
                (_ for _ in ()).throw(KeyboardInterrupt()),
            ),
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        ExtractionManager(
            InterruptConnector(), ExtractionLimits(max_concurrent_tables=2)
        ).extract(
            [
                ExtractionRequest(TableReference("a"), full_table=True),
                ExtractionRequest(TableReference("b"), full_table=True),
            ],
            tmp_path,
        )
    assert observed_cancel.is_set()

"""Concurrent extraction using independent connectors and shared accounting."""

import os
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp
from threading import Event, Lock

from replay.connectors.base import Connector
from replay.connectors.exceptions import (
    ConnectorClosedError,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
)
from replay.connectors.models import (
    ExtractionLimits,
    ExtractionRequest,
    ExtractionResult,
)
from replay.connectors.progress import ExtractionProgress, ProgressCallback


def extract_concurrently(
    connector: Connector,
    limits: ExtractionLimits,
    requests: tuple[ExtractionRequest, ...],
    parent: Path,
    *,
    on_progress: ProgressCallback | None,
    cancel_event: Event | None,
) -> tuple[ExtractionResult, ...]:
    """Extract concurrently; no output survives a failed or cancelled run."""
    if not connector.connected:
        raise ConnectorClosedError(f"{connector.name} connector is not connected")
    directory = Path(mkdtemp(prefix=".replay-run-", dir=parent))
    paths = [directory / f"{index + 1:04d}.parquet" for index in range(len(requests))]
    stop = Event()
    lock = Lock()
    callback_lock = Lock()
    counts: dict[int, tuple[int, int]] = {}
    first_error: BaseException | None = None
    results: dict[int, ExtractionResult] = {}

    def fail(exc: BaseException) -> None:
        nonlocal first_error
        with lock:
            if first_error is None:
                first_error = exc
            stop.set()

    def account(index: int, rows: int, size: int) -> None:
        nonlocal first_error
        with lock:
            counts[index] = (rows, size)
            total_rows = sum(value[0] for value in counts.values())
            total_bytes = sum(value[1] for value in counts.values())
            if first_error is None and total_rows > limits.max_total_rows:
                first_error = ExtractionLimitError(
                    "max_total_rows", limits.max_total_rows, total_rows
                )
                stop.set()
            if first_error is None and total_bytes > limits.max_total_bytes:
                first_error = ExtractionLimitError(
                    "max_total_bytes", limits.max_total_bytes, total_bytes
                )
                stop.set()

    def run(index: int) -> ExtractionResult:
        request = requests[index]
        effective = replace(
            request,
            limits=replace(
                request.limits,
                batch_size=min(request.limits.batch_size, limits.batch_size),
                max_rows_per_table=min(
                    request.limits.max_rows_per_table, limits.max_rows_per_table
                ),
                max_total_rows=min(
                    request.limits.max_total_rows, limits.max_total_rows
                ),
                max_total_bytes=min(
                    request.limits.max_total_bytes, limits.max_total_bytes
                ),
                timeout_seconds=min(
                    request.limits.timeout_seconds, limits.timeout_seconds
                ),
            ),
        )

        def progress(event: ExtractionProgress) -> None:
            account(index, event.rows_fetched, event.bytes_written)
            if on_progress is not None:
                with callback_lock:
                    on_progress(event)

        try:  # ruff: ignore[too-many-statements-in-try-clause]
            if stop.is_set():
                raise ExtractionCancelledError("Extraction was cancelled")
            with connector.new_worker() as worker:
                result = worker.extract(
                    effective, paths[index], on_progress=progress, cancel_event=stop
                )
            path = paths[index]
            if result.table != request.table or result.path != path:
                raise ExtractionError(
                    "Connector returned an unexpected extraction result"
                )
            if not path.is_file() or path.is_symlink():
                raise ExtractionError("Connector did not create a regular output file")
            actual_bytes = path.stat().st_size
            if result.size_bytes != actual_bytes:
                raise ExtractionError("Connector reported an incorrect output size")
            if result.row_count > effective.limits.max_rows_per_table:
                raise ExtractionLimitError(
                    "max_rows_per_table",
                    effective.limits.max_rows_per_table,
                    result.row_count,
                )
            if result.row_count > effective.limits.max_total_rows:
                raise ExtractionLimitError(
                    "max_total_rows", effective.limits.max_total_rows, result.row_count
                )
            if actual_bytes > effective.limits.max_total_bytes:
                raise ExtractionLimitError(
                    "max_total_bytes", effective.limits.max_total_bytes, actual_bytes
                )
            account(index, result.row_count, actual_bytes)
            return result
        except BaseException as exc:
            fail(exc)
            raise

    try:  # ruff: ignore[too-many-statements-in-try-clause]
        with ThreadPoolExecutor(max_workers=limits.max_concurrent_tables) as executor:
            pending: dict[Future[ExtractionResult], int] = {}
            next_index = 0
            while pending or next_index < len(requests):
                if cancel_event is not None and cancel_event.is_set():
                    fail(ExtractionCancelledError("Extraction was cancelled"))
                while (
                    not stop.is_set()
                    and next_index < len(requests)
                    and len(pending) < limits.max_concurrent_tables
                ):
                    pending[executor.submit(run, next_index)] = next_index
                    next_index += 1
                if not pending:
                    break
                done, _ = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    try:
                        results[index] = future.result()
                    except BaseException as exc:
                        fail(exc)
        if first_error is not None:
            raise first_error
        if cancel_event is not None and cancel_event.is_set():
            raise ExtractionCancelledError("Extraction was cancelled")
        return tuple(results[index] for index in range(len(requests)))
    except BaseException as exc:
        for path in reversed(paths):
            try:
                if os.path.lexists(path):
                    path.unlink()
            except OSError as cleanup_error:
                exc.add_note(f"Failed to remove run output {path}: {cleanup_error}")
        try:
            directory.rmdir()
        except OSError as cleanup_error:
            exc.add_note(f"Failed to remove run directory {directory}: {cleanup_error}")
        raise

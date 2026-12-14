"""Coordinate extraction with a shared row and byte budget."""

import os
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp
from threading import Event

from replay.connectors.base import Connector
from replay.connectors.exceptions import (
    ConnectorConfigurationError,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
)
from replay.connectors.models import (
    ExtractionLimits,
    ExtractionRequest,
    ExtractionResult,
)
from replay.connectors.progress import ProgressCallback


class ExtractionManager:
    """Extract tables sequentially using a caller-owned, connected connector.

    Each successful run owns a unique directory below the supplied destination.
    The caller owns that directory and the returned Parquet files after success.
    Row and byte totals apply across the run. The per-table row limit, batch size,
    and per-table timeout use the stricter of manager and request limits.
    Concurrent runs use independent worker connections.
    """

    def __init__(
        self, connector: Connector, limits: ExtractionLimits | None = None
    ) -> None:
        self.connector = connector
        self.limits = limits if limits is not None else ExtractionLimits()

    def extract(
        self,
        requests: Iterable[ExtractionRequest],
        destination: str | Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> tuple[ExtractionResult, ...]:
        """Extract all requests, rolling back this run's files on failure."""
        requests = tuple(requests)
        seen: set[tuple[str | None, str]] = set()
        for request in requests:
            table = request.table
            key = (table.schema.lower() if table.schema else None, table.name.lower())
            if key in seen:
                raise ConnectorConfigurationError(
                    f"Duplicate extraction request: {table.qualified_name}"
                )
            seen.add(key)
        if cancel_event is not None and cancel_event.is_set():
            raise ExtractionCancelledError("Extraction was cancelled")
        parent = Path(destination).resolve()
        if not parent.is_dir():
            raise ConnectorConfigurationError(
                f"Extraction destination is not a directory: {parent}"
            )
        if not requests:
            return ()

        if self.limits.max_concurrent_tables > 1 and len(requests) > 1:
            from replay.connectors.concurrent import extract_concurrently

            return extract_concurrently(
                self.connector,
                self.limits,
                requests,
                parent,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )

        directory = Path(mkdtemp(prefix=".replay-run-", dir=parent))
        paths: list[Path] = []
        results: list[ExtractionResult] = []
        total_rows = total_bytes = 0
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            for index, request in enumerate(requests, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise ExtractionCancelledError("Extraction was cancelled")
                rows_left = self.limits.max_total_rows - total_rows
                bytes_left = self.limits.max_total_bytes - total_bytes
                if bytes_left <= 0:
                    raise ExtractionLimitError(
                        "max_total_bytes", self.limits.max_total_bytes, total_bytes + 1
                    )

                # A zero remaining row budget still permits an empty table; one
                # row is enough to prove a violation if it is not empty.
                row_allowance = min(request.limits.max_total_rows, max(1, rows_left))
                byte_allowance = min(request.limits.max_total_bytes, bytes_left)
                effective = replace(
                    request,
                    limits=replace(
                        request.limits,
                        batch_size=min(
                            request.limits.batch_size, self.limits.batch_size
                        ),
                        max_rows_per_table=min(
                            request.limits.max_rows_per_table,
                            self.limits.max_rows_per_table,
                        ),
                        max_total_rows=row_allowance,
                        max_total_bytes=byte_allowance,
                        timeout_seconds=min(
                            request.limits.timeout_seconds,
                            self.limits.timeout_seconds,
                        ),
                    ),
                )
                path = directory / f"{index:04d}.parquet"
                paths.append(path)
                try:
                    result = self.connector.extract(
                        effective,
                        path,
                        on_progress=on_progress,
                        cancel_event=cancel_event,
                    )
                except ExtractionLimitError as exc:
                    if (
                        exc.limit == "max_total_rows"
                        and total_rows + exc.actual > self.limits.max_total_rows
                    ):
                        raise ExtractionLimitError(
                            exc.limit,
                            self.limits.max_total_rows,
                            total_rows + exc.actual,
                        ) from exc
                    if (
                        exc.limit == "max_total_bytes"
                        and total_bytes + exc.actual > self.limits.max_total_bytes
                    ):
                        raise ExtractionLimitError(
                            exc.limit,
                            self.limits.max_total_bytes,
                            total_bytes + exc.actual,
                        ) from exc
                    raise
                if result.table != request.table or result.path != path:
                    raise ExtractionError(
                        "Connector returned an unexpected extraction result"
                    )
                if not path.is_file() or path.is_symlink():
                    raise ExtractionError(
                        "Connector did not create a regular output file"
                    )
                actual_bytes = path.stat().st_size
                if result.size_bytes != actual_bytes:
                    raise ExtractionError("Connector reported an incorrect output size")
                if result.row_count > effective.limits.max_rows_per_table:
                    raise ExtractionLimitError(
                        "max_rows_per_table",
                        effective.limits.max_rows_per_table,
                        result.row_count,
                    )
                if result.row_count > request.limits.max_total_rows:
                    raise ExtractionLimitError(
                        "max_total_rows",
                        request.limits.max_total_rows,
                        result.row_count,
                    )
                if actual_bytes > request.limits.max_total_bytes:
                    raise ExtractionLimitError(
                        "max_total_bytes", request.limits.max_total_bytes, actual_bytes
                    )
                total_rows += result.row_count
                total_bytes += actual_bytes
                if total_rows > self.limits.max_total_rows:
                    raise ExtractionLimitError(
                        "max_total_rows", self.limits.max_total_rows, total_rows
                    )
                if total_bytes > self.limits.max_total_bytes:
                    raise ExtractionLimitError(
                        "max_total_bytes", self.limits.max_total_bytes, total_bytes
                    )
                results.append(result)
            if cancel_event is not None and cancel_event.is_set():
                raise ExtractionCancelledError("Extraction was cancelled")
            return tuple(results)
        except BaseException as exc:
            for path in reversed(paths):
                try:
                    # Never follow symlinks or delete anything outside this run.
                    if os.path.lexists(path):
                        path.unlink()
                except OSError as cleanup_error:
                    exc.add_note(f"Failed to remove run output {path}: {cleanup_error}")
            try:
                directory.rmdir()
            except OSError as cleanup_error:
                exc.add_note(
                    f"Failed to remove run directory {directory}: {cleanup_error}"
                )
            raise

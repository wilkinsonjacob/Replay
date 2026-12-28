import logging
import os
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import duckdb

from replay.connectors.base import Connector
from replay.connectors.exceptions import (
    ConnectionError,
    ConnectorConfigurationError,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
    ExtractionTimeoutError,
    TableNotFoundError,
)
from replay.connectors.models import (
    ExtractionRequest,
    ExtractionResult,
    TableReference,
)
from replay.connectors.predicates import validate_predicate
from replay.connectors.progress import (
    ExtractionProgress,
    ExtractionStatus,
    ProgressCallback,
)


class LocalFileConnector(Connector):
    """Extract datasets from local CSV and Parquet files."""

    _SUPPORTED_EXTENSIONS = frozenset({".csv", ".parquet"})

    def __init__(self, directory: str | Path) -> None:
        """Initialize the connector for a local dataset directory."""
        self._directory = Path(directory).resolve()
        self._connection: duckdb.DuckDBPyConnection | None = None
        self._datasets: dict[str, Path] = {}

    @property
    def name(self) -> str:
        """Return the connector's source type."""
        return "local"

    @property
    def connected(self) -> bool:
        """Return whether the connector is connected."""
        return self._connection is not None

    @property
    def directory(self) -> Path:
        """Return the resolved dataset directory."""
        return self._directory

    def new_worker(self) -> "LocalFileConnector":
        """Return an independent, disconnected connector for concurrent work."""
        return LocalFileConnector(self._directory)

    @property
    def datasets(self) -> dict[str, Path]:
        """Return a copy of the discovered dataset paths."""
        return self._datasets.copy()

    @property
    def tables(self) -> tuple[TableReference, ...]:
        """Return references to all discovered datasets."""
        return tuple(TableReference(name=name) for name in sorted(self._datasets))

    def connect(self) -> None:
        """Discover datasets and open an in-memory DuckDB connection."""
        if self.connected:
            return
        if not self._directory.is_dir():
            raise ConnectionError(f"Invalid dataset directory: {self._directory}")
        datasets = self._discover_datasets()
        try:
            connection = duckdb.connect(":memory:")
        except duckdb.Error as exc:
            raise ConnectionError(
                f"Failed to initialize local connector: {exc}"
            ) from exc
        self._connection = connection
        self._datasets = datasets

    def close(self) -> None:
        """Close the DuckDB connection and clear discovered datasets."""
        if self._connection is None:
            return
        try:
            self._connection.close()
        finally:
            self._connection = None
            self._datasets.clear()

    def extract(
        self,
        request: ExtractionRequest,
        destination: Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> ExtractionResult:
        """Extract a local dataset into a Parquet file."""
        self._ensure_connected()
        started = perf_counter()
        destination = Path(destination)
        destination = destination.parent.resolve() / destination.name
        rows = 0
        size = 0
        table_created = False
        published = False
        result: ExtractionResult | None = None

        def emit(
            status: ExtractionStatus,
            message: str | None = None,
        ) -> None:
            """Report extraction progress if a callback is registered."""
            if on_progress is not None:
                on_progress(
                    ExtractionProgress(
                        table=request.table,
                        status=status,
                        rows_fetched=rows,
                        bytes_written=size,
                        elapsed_seconds=perf_counter() - started,
                        message=message,
                    )
                )

        def emit_terminal(status: ExtractionStatus, message: str | None = None) -> None:
            """Report a terminal extraction status without propagating callback errors."""
            try:
                emit(status, message)
            except Exception:
                logging.getLogger(__name__).warning(
                    "Extraction progress callback failed"
                )

        try:  # ruff: ignore[too-many-statements-in-try-clause]
            self._check_cancelled(cancel_event)
            source = self._resolve_table(request.table)
            self._validate_destination(destination)
            connection = self._get_connection()
            query, parameters = self._build_query(
                source,
                request,
            )
            emit(ExtractionStatus.EXTRACTING)
            with TemporaryDirectory(
                prefix=".replay-",
                dir=destination.parent,
            ) as temporary:
                temporary_path = Path(temporary) / "dataset.parquet"
                connection.execute(
                    f"""
                   CREATE OR REPLACE TEMP TABLE
                   replay_extraction AS
                   {query}
                   """,
                    parameters,
                )
                table_created = True
                self._check_cancelled(cancel_event)
                self._check_timeout(request, started)
                count = connection.execute(
                    "SELECT COUNT(*) FROM replay_extraction"
                ).fetchone()
                if count is None:
                    raise ExtractionError("Failed to determine extracted row count")
                rows = int(count[0])
                self._validate_row_count(request, rows)
                description = connection.execute(
                    "SELECT * FROM replay_extraction LIMIT 0"
                ).description
                if description is None:
                    raise ExtractionError("Failed to determine extracted columns")
                columns = tuple(column[0] for column in description)
                connection.table("replay_extraction").write_parquet(str(temporary_path))
                size = temporary_path.stat().st_size
                self._validate_size(request, size)
                self._check_cancelled(cancel_event)
                self._check_timeout(request, started)
                result = ExtractionResult(
                    table=request.table,
                    path=destination,
                    row_count=rows,
                    columns=columns,
                    size_bytes=size,
                    elapsed_seconds=perf_counter() - started,
                )
                connection.execute("DROP TABLE replay_extraction")
                table_created = False
                # Both operations fail if another process created the destination.
                if os.name == "nt":
                    temporary_path.rename(destination)
                else:
                    destination.hardlink_to(temporary_path)
                published = True
            emit_terminal(ExtractionStatus.COMPLETE)
            return result
        except ExtractionCancelledError:
            emit_terminal(ExtractionStatus.CANCELLED)
            raise
        except (duckdb.Error, OSError) as exc:
            if published:
                assert result is not None
                logging.getLogger(__name__).warning(
                    "Extraction completed, but staging cleanup failed"
                )
                emit_terminal(ExtractionStatus.COMPLETE)
                return result
            emit_terminal(ExtractionStatus.FAILED, str(exc))
            raise ExtractionError(
                f"Failed to extract {request.table.qualified_name}: {exc}"
            ) from exc
        except (ExtractionError, TableNotFoundError) as exc:
            emit_terminal(ExtractionStatus.FAILED, str(exc))
            raise
        finally:
            connection = self._connection
            if connection is not None and table_created:
                active_error = sys.exception()
                try:
                    connection.execute("DROP TABLE IF EXISTS replay_extraction")
                except Exception as cleanup_error:
                    if active_error is None:
                        raise
                    active_error.add_note(f"Extraction cleanup failed: {cleanup_error}")

    def _discover_datasets(self) -> dict[str, Path]:
        """Scan the directory for supported CSV and Parquet datasets."""
        datasets: dict[str, Path] = {}
        for path in sorted(self._directory.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in self._SUPPORTED_EXTENSIONS:
                continue
            name = path.stem.lower()
            if name in datasets:
                raise ConnectionError(f"Duplicate local dataset: {name}")
            datasets[name] = path
        return datasets

    def _resolve_table(
        self,
        table: TableReference,
    ) -> Path:
        """Resolve a table reference to its local dataset path."""
        if table.schema is not None:
            raise TableNotFoundError(table)
        path = self._datasets.get(table.name.lower())
        if path is None or not path.is_file():
            raise TableNotFoundError(table)
        return path

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        """Return the active DuckDB connection."""
        self._ensure_connected()
        connection = self._connection
        if connection is None:
            raise ConnectionError("Local connection is unavailable")
        return connection

    @staticmethod
    def _validate_destination(destination: Path) -> None:
        """Validate that the destination path is a new Parquet file in an existing directory."""
        if destination.suffix.lower() != ".parquet":
            raise ExtractionError("Extraction destination must be a Parquet file")
        if os.path.lexists(destination):
            raise ExtractionError(f"Destination already exists: {destination}")
        if not destination.parent.is_dir():
            raise ExtractionError(
                f"Destination directory does not exist: {destination.parent}"
            )

    def _build_query(
        self,
        source: Path,
        request: ExtractionRequest,
    ) -> tuple[str, list[object]]:
        """Build a parameterized DuckDB query for the extraction request."""
        reader = "read_csv_auto" if source.suffix.lower() == ".csv" else "read_parquet"
        query = f"SELECT * FROM {reader}(?, hive_partitioning=false)"
        parameters: list[object] = [str(source)]
        conditions: list[str] = []
        if request.date_column is not None and request.date_window is not None:
            column = self._quote_identifier(request.date_column)
            conditions.append(f"{column} >= ? AND {column} < ?")
            try:
                upper_bound = request.date_window.until + timedelta(days=1)
            except OverflowError:
                raise ExtractionError(
                    "Date window exceeds supported date range"
                ) from None
            parameters.extend(
                [
                    request.date_window.since,
                    upper_bound,
                ]
            )
        if request.predicate is not None:
            predicate = self._validate_predicate(request.predicate)
            conditions.append(f"({predicate})")
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        maximum = min(
            request.limits.max_rows_per_table,
            request.limits.max_total_rows,
        )
        query += " LIMIT ?"
        parameters.append(maximum + 1)
        return query, parameters

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        """Quote a SQL identifier for DuckDB."""
        escaped = identifier.replace('"', '""')
        return f'"{escaped}"'

    @staticmethod
    def _validate_predicate(predicate: str) -> str:
        """Validate an extraction predicate using DuckDB syntax."""
        try:
            return validate_predicate(predicate, dialect="duckdb")
        except ConnectorConfigurationError as exc:
            raise ExtractionError(str(exc)) from exc

    @staticmethod
    def _validate_row_count(
        request: ExtractionRequest,
        rows: int,
    ) -> None:
        """Raise an error if extracted rows exceed configured limits."""
        limits = request.limits
        if rows > limits.max_rows_per_table:
            raise ExtractionLimitError(
                limit="max_rows_per_table",
                maximum=limits.max_rows_per_table,
                actual=rows,
            )
        if rows > limits.max_total_rows:
            raise ExtractionLimitError(
                limit="max_total_rows",
                maximum=limits.max_total_rows,
                actual=rows,
            )

    @staticmethod
    def _validate_size(
        request: ExtractionRequest,
        size: int,
    ) -> None:
        """Raise an error if the output file exceeds the byte limit."""
        maximum = request.limits.max_total_bytes
        if size > maximum:
            raise ExtractionLimitError(
                limit="max_total_bytes",
                maximum=maximum,
                actual=size,
            )

    @staticmethod
    def _check_timeout(
        request: ExtractionRequest,
        started: float,
    ) -> None:
        """Raise an error if the extraction has exceeded its timeout."""
        elapsed = perf_counter() - started
        if elapsed > request.limits.timeout_seconds:
            raise ExtractionTimeoutError(
                f"Extraction exceeded {request.limits.timeout_seconds} seconds"
            )

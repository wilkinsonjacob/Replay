import json
import re
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
from types import TracebackType
from typing import Any, Self
from uuid import uuid4

import duckdb


class Engine:
    def __init__(
        self,
        *,
        parquet_stages: bool = False,
        memory_limit: str | None = None,
        threads: int | None = None,
        spill_dir: Path | None = None,
    ) -> None:
        """Initialize an in-memory DuckDB engine with optional spill and Parquet staging."""
        config: dict[str, str | bool | int | float | list[str]] = {}
        if threads is not None:
            if threads < 1:
                raise ValueError("Threads must be positive")
            config["threads"] = str(threads)
        if memory_limit is not None:
            match = re.fullmatch(
                r"(\d+(?:\.\d+)?)\s*(?:[KMGT]i?)?B", memory_limit, re.I
            )
            if not match or float(match[1]) <= 0:
                raise ValueError("Use a positive memory limit such as 512MB")
            config["memory_limit"] = memory_limit
        self._stage_dir: TemporaryDirectory[str] | None = None
        self._files: dict[str, Path] = {}
        self._created: set[Path] | None = None
        self._spill: TemporaryDirectory[str] | None = None
        if spill_dir is not None:
            spill_dir.mkdir(parents=True, exist_ok=True)
        if parquet_stages:
            self._stage_dir = TemporaryDirectory(prefix="replay-stages-", dir=spill_dir)
        if spill_dir is not None or memory_limit is not None:
            self._spill = TemporaryDirectory(prefix="replay-spill-", dir=spill_dir)
            config["temp_directory"] = self._spill.name
        try:
            self._connection = duckdb.connect(":memory:", config=config)
        except duckdb.Error as exc:
            if self._spill:
                self._spill.cleanup()
            if self._stage_dir:
                self._stage_dir.cleanup()
            raise ValueError(f"Cannot initialize DuckDB: {exc}") from exc

    def interrupt(self) -> None:
        """Ask DuckDB to stop the active query from another thread."""
        self._connection.interrupt()

    def close(self) -> None:
        """Close the DuckDB connection and clean up temporary directories."""
        try:
            self._connection.close()
        finally:
            if self._stage_dir:
                self._stage_dir.cleanup()
            if self._spill:
                self._spill.cleanup()

    def __enter__(self) -> Self:
        """Enter the engine context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exit the engine context manager and close resources."""
        self.close()

    def execute(
        self, sql: str, parameters: list[Any] | None = None
    ) -> duckdb.DuckDBPyConnection:
        """Execute a SQL statement with optional parameters."""
        return self._connection.execute(sql, parameters)

    def register(self, name: str, path: str | Path) -> None:
        """Load a CSV or Parquet file into a DuckDB table."""
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        parts = name.split(".")
        if len(parts) > 2:
            raise ValueError(f"Invalid table name: {name!r}")
        for part in parts:
            self._validate_identifier(part)
        if len(parts) == 2:
            self._connection.execute(f'CREATE SCHEMA IF NOT EXISTS "{parts[0]}"')
        table = ".".join(f'"{part}"' for part in parts)

        match path.suffix.lower():
            case ".csv":
                reader = "read_csv"
            case ".parquet":
                reader = "read_parquet"
            case _:
                raise ValueError(f"Unsupported file format: {path.suffix!r}")

        self._connection.execute(
            f"CREATE TABLE {table} AS SELECT * FROM {reader}(?, hive_partitioning=false)",
            [str(path)],
        )

    def materialize(self, name: str, sql: str) -> None:
        """Materialize a stage query as a Parquet-backed view or temp table."""
        self._validate_identifier(name)
        if self._stage_dir and self._write_parquet(
            name, sql, Path(self._stage_dir.name)
        ):
            return
        self._bounded(f'CREATE TEMP TABLE "{name}" AS {sql}')

    def is_parquet(self, name: str) -> bool:
        """Return whether a materialized stage is backed by a Parquet file."""
        return name in self._files

    def _write_parquet(self, name: str, sql: str, directory: Path) -> bool:
        """Write a stage to Parquet and expose it as a temp view when types allow."""
        # Inspect the bound schema without executing the stage. Keep types without
        # a lossless Parquet mapping in DuckDB instead of silently changing them.
        columns = self.execute(f"DESCRIBE SELECT * FROM ({sql}) AS source").fetchall()
        safe = {
            "BOOLEAN",
            "TINYINT",
            "SMALLINT",
            "INTEGER",
            "BIGINT",
            "UTINYINT",
            "USMALLINT",
            "UINTEGER",
            "UBIGINT",
            "FLOAT",
            "DOUBLE",
            "VARCHAR",
            "BLOB",
            "DATE",
            "TIMESTAMP",
            "TIME",
        }
        encode, decode = [], []
        for column, dtype, *_ in columns:
            key = '"' + column.replace('"', '""') + '"'
            if dtype in ("HUGEINT", "UHUGEINT"):
                encode.append(f"{key}::VARCHAR AS {key}")
                decode.append(f"{key}::{dtype} AS {key}")
            elif dtype in safe or dtype.startswith("DECIMAL("):
                encode.append(key)
                decode.append(key)
            else:
                return False
        path = directory / (uuid4().hex + ".parquet")
        literal = str(path).replace("'", "''")
        if self._created is not None:
            self._created.add(path)
        projection = ", ".join(encode)
        self._bounded(
            f"COPY (SELECT {projection} FROM ({sql}) AS source) TO '{literal}' (FORMAT PARQUET)"
        )
        projection = ", ".join(decode)
        self.execute(f"""CREATE TEMP VIEW "{name}" AS SELECT {projection}
                     FROM read_parquet('{literal}', hive_partitioning=false)""")
        self._files[name] = path
        return True

    def _bounded(self, command: str) -> None:
        """Execute a command, interrupting recursive queries after 60 seconds."""
        if not re.search(r"\bWITH\s+RECURSIVE\b", command, re.IGNORECASE):
            self.execute(command)
            return
        # Bound a non-terminating recursive query without altering its results.
        timer = Timer(60, self._connection.interrupt)
        timer.start()
        try:
            self.execute(command)
        finally:
            timer.cancel()
            timer.join()

    def profile(self, sql: str) -> dict[str, Any]:
        """Run a planned stage query without replacing its materialized result."""
        self._bounded(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}")
        row = self._connection.fetchone()
        if row is None:
            raise ValueError("DuckDB returned no profile")
        return json.loads(row[1])

    def arrow_size(self, name: str) -> int:
        """Measure the output in bounded Arrow batches."""
        self._validate_identifier(name)
        self._connection.complete()
        batches = self._connection.table(name).to_arrow_reader(65536)
        assert batches is not None
        return sum(int(batch.nbytes) for batch in batches)

    def count(self, name: str) -> int:
        """Return the row count of a table or view."""
        self._validate_identifier(name)

        result = self.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()

        if result is None:
            raise RuntimeError(f"Failed to count rows in {name!r}")

        return int(result[0])

    def columns(self, name: str) -> list[str]:
        """Return the column names of a table or view."""
        return [column_name for column_name, _ in self.schema(name)]

    def schema(self, name: str) -> list[tuple[str, str]]:
        """Return (column_name, column_type) pairs for a table or view."""
        self._validate_identifier(name)

        result = self.execute(f'DESCRIBE SELECT * FROM "{name}"').fetchall()

        return [(column[0], column[1]) for column in result]

    def equivalent(self, left: str, right: str) -> bool:
        """Return whether two tables have identical schemas and multiset rows."""
        self._validate_identifier(left)
        self._validate_identifier(right)

        if self.schema(left) != self.schema(right):
            return False

        if self.count(left) != self.count(right):
            return False

        result = self.execute(f"""
                              SELECT NOT EXISTS (
                                  SELECT * FROM "{left}"
                                  EXCEPT ALL
                                  SELECT * FROM "{right}"
                              )
                              AND NOT EXISTS (
                                  SELECT * FROM "{right}"
                                  EXCEPT ALL
                                  SELECT * FROM "{left}"
                              )
        """).fetchone()

        if result is None:
            raise RuntimeError("Failed to compare table equivalence")

        return bool(result[0])

    def drop(self, name: str, *, if_exists: bool = False) -> None:
        """Drop a materialized table."""
        self._validate_identifier(name)

        clause = "IF EXISTS " if if_exists else ""

        if name in self._files:
            self.execute(f'DROP VIEW {clause}"{name}"')
            path = self._files.pop(name)
            if self._created is None:
                path.unlink(missing_ok=True)
        else:
            self.execute(f'DROP TABLE {clause}"{name}"')

    def preview(
        self, name: str, *, limit: int = 100, offset: int = 0, ordered: bool = False
    ) -> list[tuple[Any, ...]]:
        """Return a page of rows from a table or view."""
        self._validate_identifier(name)

        if limit <= 0:
            raise ValueError("Limit must be positive")

        if offset < 0:
            raise ValueError("Offset cannot be negative")

        # Ordered CTAS already wrote rows in query order. Keep that sequence.
        order = "" if ordered else "ORDER BY ALL ASC NULLS LAST"
        return self.execute(
            f'''
            SELECT *
            FROM "{name}"
            {order}
            LIMIT ? OFFSET ?
            ''',
            [limit, offset],
        ).fetchall()

    @contextmanager
    def transaction(self) -> Generator[None]:
        """Execute database operations within a transaction."""
        self._connection.begin()
        # DuckDB rolls back views but filesystem changes need their own cleanup.
        before = self._files.copy()
        created: set[Path] = set()
        self._created = created

        try:
            yield
            self._connection.commit()

        except BaseException as exc:
            self._files = before
            try:
                self._connection.rollback()
            except duckdb.Error as rollback_error:
                exc.add_note(f"Transaction rollback failed: {rollback_error}")

            raise
        finally:
            self._created = None
            obsolete = (set(before.values()) | created) - set(self._files.values())
            for path in obsolete:
                # Retry locked files at session cleanup on Windows.
                with suppress(OSError):
                    path.unlink(missing_ok=True)

    @staticmethod
    def _validate_identifier(name: str) -> None:
        """Validate that an identifier matches the allowed unquoted pattern."""
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
            raise ValueError(f"Invalid table name: {name!r}")

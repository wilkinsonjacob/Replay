import re
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from threading import Timer
from types import TracebackType
from typing import Any, Self

import duckdb


class Engine:
    def __init__(self) -> None:
        # each instance gets its own temp db
        self._connection = duckdb.connect(":memory:")

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def execute(
        self, sql: str, parameters: list[Any] | None = None
    ) -> duckdb.DuckDBPyConnection:
        return self._connection.execute(sql, parameters)

    def register(self, name: str, path: str | Path) -> None:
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
            f"CREATE TABLE {table} AS SELECT * FROM {reader}(?)", [str(path)]
        )

    def materialize(self, name: str, sql: str) -> None:
        self._validate_identifier(name)
        command = f'CREATE TEMP TABLE "{name}" AS {sql}'
        if not re.search(r"\bWITH\s+RECURSIVE\b", sql, re.IGNORECASE):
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

    def arrow_size(self, name: str) -> int:
        """Measure the output in bounded Arrow batches."""
        self._validate_identifier(name)
        self._connection.complete()
        batches = self._connection.table(name).to_arrow_reader(65536)
        assert batches is not None
        return sum(int(batch.nbytes) for batch in batches)

    def count(self, name: str) -> int:
        self._validate_identifier(name)

        result = self.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()

        if result is None:
            raise RuntimeError(f"Failed to count rows in {name!r}")

        return int(result[0])

    def columns(self, name: str) -> list[str]:
        return [column_name for column_name, _ in self.schema(name)]

    def schema(self, name: str) -> list[tuple[str, str]]:
        self._validate_identifier(name)

        result = self.execute(f'DESCRIBE SELECT * FROM "{name}"').fetchall()

        return [(column[0], column[1]) for column in result]

    def equivalent(self, left: str, right: str) -> bool:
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

        self.execute(f'DROP TABLE {clause}"{name}"')

    def preview(
        self, name: str, *, limit: int = 100, offset: int = 0, ordered: bool = False
    ) -> list[tuple[Any, ...]]:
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

        try:
            yield
            self._connection.commit()

        except BaseException as exc:
            try:
                self._connection.rollback()
            except duckdb.Error as rollback_error:
                exc.add_note(f"Transaction rollback failed: {rollback_error}")

            raise

    @staticmethod
    def _validate_identifier(name: str) -> None:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
            raise ValueError(f"Invalid table name: {name!r}")

import math
import re
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Self

import duckdb

from replay.connectors.models import ExtractionResult
from replay.engine import Engine
from replay.exceptions import (
    DebuggerClosedError,
    DuplicateDatasetError,
    ExecutionError,
    InspectionError,
    InternalTableReferenceError,
    NoExecutionError,
    ReservedDatasetNameError,
    StageExecutionError,
    StageNotFoundError,
    UnregisteredDatasetError,
    VerificationError,
)
from replay.exploration import DEFAULT_VIEW, Exploration, _quote
from replay.metrics import Report, details, operator_profile, output_size, profiles
from replay.models import DataPage, ExecutionResult, Operation, Stage, StageResult
from replay.planner import Planner


class Debugger:
    """Orchestrates SQL transformation planning and execution."""

    _SUPPORTED_EXTENSIONS = frozenset(
        {
            ".csv",
            ".parquet",
        }
    )

    _REFERENCE_TABLE = "expected_result"

    _RESERVED_NAMES = frozenset(
        {
            "expected_result",
            "_replay_page_order",
        }
    )

    _RESERVED_PATTERN = re.compile(r"stage_\d+")

    _NUMERIC_TYPES = frozenset(
        {
            "TINYINT",
            "SMALLINT",
            "INTEGER",
            "BIGINT",
            "HUGEINT",
            "UTINYINT",
            "USMALLINT",
            "UINTEGER",
            "UBIGINT",
            "UHUGEINT",
            "FLOAT",
            "DOUBLE",
            "DECIMAL",
            "NUMERIC",
            "REAL",
        }
    )

    def __init__(
        self,
        *,
        parquet_stages: bool = False,
        stage_cache: int | None = None,
        memory_limit: str | None = None,
        threads: int | None = None,
        spill_dir: Path | None = None,
    ) -> None:
        """Initialize the debugger with an execution engine and planner."""
        if stage_cache is not None and stage_cache < 2:
            raise ValueError("The stage cache needs at least two slots for comparisons")
        self._stage_cache = stage_cache
        self._recent: dict[int, None] = {}
        self._engine = Engine(
            parquet_stages=parquet_stages,
            memory_limit=memory_limit,
            threads=threads,
            spill_dir=spill_dir,
        )
        self._indexed_stage: int | None = None
        self._planner = Planner()
        self._closed = False
        self._datasets: dict[str, Path] = {}
        self._result: ExecutionResult | None = None
        self._metrics: dict[tuple[int, str], Report] = {}
        self._page_totals: dict[tuple[int, Exploration], int] = {}

    @property
    def closed(self) -> bool:
        """Whether the debugger has been closed."""
        return self._closed

    @property
    def datasets(self) -> dict[str, Path]:
        """Return a copy of the registered datasets."""
        return self._datasets.copy()

    @property
    def result(self) -> ExecutionResult | None:
        """Return the latest successful execution result."""
        return self._result

    def interrupt(self) -> None:
        """Interrupt active DuckDB work without closing the debugger."""
        self._ensure_open()
        self._engine.interrupt()

    def close(self) -> None:
        """Release resources owned by debugger."""
        if self._closed:
            return

        self._engine.close()
        self._closed = True

    def register(self, name: str, path: str | Path) -> None:
        """Register a CSV or Parquet dataset."""
        self._ensure_open()
        self._validate_dataset_name(name)

        path = Path(path).resolve()

        self._engine.register(name, path)

        self._datasets[self._normalize_dataset_name(name)] = path

    def register_extractions(self, results: Iterable[ExtractionResult]) -> None:
        """Register extracted datasets together, rolling back on any failure."""
        self._ensure_open()
        previous = self._datasets.copy()
        try:
            with self._engine.transaction():
                for result in results:
                    self.register(result.table.qualified_name, result.path)
        except BaseException:
            self._datasets = previous
            raise

    def register_directory(
        self,
        path: str | Path,
    ) -> tuple[str, ...]:
        """Register supported datasets from a directory."""
        self._ensure_open()

        directory = Path(path).resolve()

        if not directory.exists():
            raise FileNotFoundError(directory)

        if not directory.is_dir():
            raise NotADirectoryError(directory)

        files = [
            file
            for file in sorted(directory.iterdir())
            if file.is_file() and file.suffix.lower() in self._SUPPORTED_EXTENSIONS
        ]
        registered: list[str] = []
        previous = self._datasets.copy()
        try:
            with self._engine.transaction():
                for file in files:
                    self.register(file.stem, file)
                    registered.append(file.stem.lower())
        except BaseException:
            self._datasets = previous
            raise

        return tuple(registered)

    def get_stage(self, stage_id: int) -> StageResult:
        """Materialize a deferred stage once and return its metadata."""
        self._ensure_open()

        if self._result is None:
            raise NoExecutionError("No successful execution is available")

        for result in self._result.stages:
            if result.stage.id == stage_id:
                if stage_id in self._recent:
                    self._recent.pop(stage_id)
                    self._recent[stage_id] = None
                return result

        plan = self._result.plan
        if not 1 <= stage_id <= len(plan):
            raise StageNotFoundError(stage_id)

        victim = None
        if self._stage_cache and len(self._recent) >= self._stage_cache:
            victim = next(iter(self._recent))
        try:
            with self._engine.transaction():
                if victim is not None:
                    self._evict(plan[victim - 1])
                loaded = self._execute_stage(plan[stage_id - 1])
        except duckdb.Error as exc:
            raise ExecutionError(f"Failed to load stage {stage_id}: {exc}") from exc

        if victim is not None:
            self._recent.pop(victim)
            if self._indexed_stage == victim:
                self._indexed_stage = None
            self._metrics = {
                key: report for key, report in self._metrics.items() if key[0] != victim
            }
            self._page_totals = {
                key: count
                for key, count in self._page_totals.items()
                if key[0] != victim
            }
        self._recent[stage_id] = None
        stages = [item for item in self._result.stages if item.stage.id != victim]
        stages.append(loaded)
        stages.sort(key=lambda item: item.stage.id)
        self._result = replace(self._result, stages=tuple(stages))
        return loaded

    def _evict(self, stage: Stage) -> None:
        """Drop a cached stage table and any associated page-order index."""
        if self._indexed_stage == stage.id:
            self._engine.drop("_replay_page_order")
        self._engine.drop(stage.output_table)

    def diagnostics(self, stage_id: int, *, columns: bool = False) -> Report:
        """Cache local diagnostic reports for the current successful execution."""
        return self.metric_report(stage_id, "columns" if columns else "combined")

    def metric_report(self, stage_id: int, mode: str) -> Report:
        """Compute and cache only the requested report."""
        current = self.get_stage(stage_id)
        key = (stage_id, mode)
        if key in self._metrics:
            return self._metrics[key]
        try:
            report = self._calculate_report(current, mode)
        except (duckdb.Error, ValueError, OverflowError) as exc:
            raise InspectionError(f"Unable to inspect stage {stage_id}: {exc}") from exc
        self._metrics[key] = report
        return report

    def _calculate_report(self, current: StageResult, mode: str) -> Report:
        """Compute the requested diagnostic report for a materialized stage."""
        stage_id = current.stage.id
        if mode == "profile":
            return operator_profile(self._engine, current)
        if mode == "size":
            return output_size(self._engine, current)
        if mode == "combined":
            return self.metric_report(stage_id, "details") + self.metric_report(
                stage_id, "size"
            )
        inspect = {"columns": profiles, "details": details}.get(mode)
        if inspect is None:
            raise ValueError(f"Unknown report: {mode}")
        previous = (
            None
            if current.stage.starts_branch or stage_id == 1
            else self.get_stage(stage_id - 1)
        )
        return inspect(self._engine, current, previous)

    def schema(
        self,
        stage_id: int,
    ) -> tuple[tuple[str, str], ...]:
        """Retrieve column names and types for a stage."""
        result = self.get_stage(stage_id)

        try:
            return tuple(self._engine.schema(result.stage.output_table))

        except duckdb.Error as exc:
            raise InspectionError(
                f"Failed to retrieve schema for stage {stage_id}: {exc}"
            ) from exc

    def preview(
        self,
        stage_id: int,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[tuple[Any, ...], ...]:
        """Retrieve a subset of rows from a stage."""
        result = self.get_stage(stage_id)

        try:
            if (
                limit > 0
                and 0 <= offset < result.row_count
                and (offset >= 10_000 or self._indexed_stage == stage_id)
                and result.stage.operation != Operation.ORDER
                and not self._engine.is_parquet(result.stage.output_table)
                and all(c.lower() != "rowid" for c in result.columns)
            ):
                return self._indexed_preview(result, limit, offset)
            return tuple(
                self._engine.preview(
                    result.stage.output_table,
                    limit=limit,
                    offset=offset,
                    ordered=result.stage.operation == Operation.ORDER,
                )
            )

        except duckdb.Error as exc:
            raise InspectionError(f"Failed to preview stage {stage_id}: {exc}") from exc

    def _indexed_preview(
        self, result: StageResult, limit: int, offset: int
    ) -> tuple[tuple[Any, ...], ...]:
        """Keep one sorted row-id list for deep paging over immutable stages."""
        table = result.stage.output_table
        if self._indexed_stage != result.stage.id:
            if self._indexed_stage is not None:
                self._engine.drop("_replay_page_order")
                self._indexed_stage = None
            keys = ", ".join(
                '"' + c.replace('"', '""') + '" ASC NULLS LAST' for c in result.columns
            )
            self._engine.execute(
                f'CREATE TEMP TABLE _replay_page_order AS SELECT rowid AS pos FROM "{table}" ORDER BY {keys}'
            )
            self._indexed_stage = result.stage.id
        return tuple(
            self._engine.execute(
                f"""SELECT s.* FROM "{table}" s
                JOIN _replay_page_order p ON s.rowid = p.pos
                WHERE p.rowid >= ? AND p.rowid < ? ORDER BY p.rowid""",
                [offset, offset + limit],
            ).fetchall()
        )

    def page(
        self,
        stage_id: int,
        *,
        page: int = 1,
        page_size: int = 100,
        view: Exploration = DEFAULT_VIEW,
    ) -> DataPage:
        """Retrieve a page of rows from a materialized stage."""
        result = self.get_stage(stage_id)

        if page < 1:
            raise ValueError("Page must be positive")

        if page_size < 1:
            raise ValueError("Page size must be positive")

        try:
            return self._page(result, page, page_size, view)
        except duckdb.Error as exc:
            raise InspectionError(f"Unable to explore stage {stage_id}: {exc}") from exc

    def _page(
        self, result: StageResult, page: int, page_size: int, view: Exploration
    ) -> DataPage:
        """Build a page of rows from a stage using the given exploration view."""
        total = result.row_count
        if view.filtered:
            cache_key = (result.stage.id, view)
            cached_total = self._page_totals.get(cache_key)
            if cached_total is None:
                source, parameters = view.source(result)
                cached_total = int(
                    self._engine.execute(
                        f"SELECT count(*) {source}", parameters
                    ).fetchall()[0][0]
                )
                self._page_totals[cache_key] = cached_total
            total = cached_total
        total_pages = (total + page_size - 1) // page_size
        if page > max(1, total_pages):
            raise ValueError(f"Page {page} is out of range")

        offset = (page - 1) * page_size
        if view == DEFAULT_VIEW:
            rows = self.preview(result.stage.id, limit=page_size, offset=offset)
        else:
            sql, parameters = view.query(result)
            rows = tuple(
                self._engine.execute(
                    sql + " LIMIT ? OFFSET ?", [*parameters, page_size, offset]
                ).fetchall()
            )

        return DataPage(
            stage_id=result.stage.id,
            columns=result.columns if view == DEFAULT_VIEW else view.columns(result),
            rows=rows,
            page=page,
            page_size=page_size,
            total_rows=total,
        )

    def column_stats(self, stage_id: int, column: str, view: Exploration) -> str:
        """Compute summary statistics and a value distribution for a column."""
        stage = self.get_stage(stage_id)
        if column not in stage.columns:
            raise ValueError(f"Unknown column: {column}")
        try:
            return self._column_stats(stage, column, view)
        except duckdb.Error as exc:
            raise InspectionError(
                f"Failed to compute statistics for column {column!r} in stage {stage_id}: {exc}"
            ) from exc

    def _column_stats(self, stage: StageResult, column: str, view: Exploration) -> str:
        """Compute formatted summary statistics and distribution for a validated column."""
        stage_id = stage.stage.id
        key = _quote(column)
        source, params = view.source(stage)
        count, distinct, nulls, low, high = self._engine.execute(
            f"SELECT count(*), count(DISTINCT {key}), count(*) - count({key}), "
            f"min({key}), max({key}) {source}",
            params,
        ).fetchall()[0]
        lines = [
            "Quick statistics",
            f"Distinct: {distinct:,}    Nulls: {nulls:,}",
            f"Min: {low}    Max: {high}" if count > nulls else "No non-null values",
            f"Rows: {count:,}",
            "\nValue distribution",
        ]
        dtype = next((t for name, t in self.schema(stage_id) if name == column), "")
        dtype_upper = dtype.upper()
        numeric = dtype_upper in self._NUMERIC_TYPES or dtype_upper.startswith(
            "DECIMAL"
        )
        lo = hi = span = math.nan
        if (
            numeric
            and count > nulls
            and low is not None
            and high is not None
            and low != high
        ):
            try:
                lo, hi = float(low), float(high)
                span = hi - lo
            except (TypeError, ValueError, OverflowError):
                lo = hi = span = math.nan
        if count == 0:
            lines.append("No matching rows")
        elif (
            math.isfinite(lo) and math.isfinite(hi) and math.isfinite(span) and span > 0
        ):
            clause = " WHERE " if " WHERE " not in source else " AND "
            buckets = self._engine.execute(
                f"""
                SELECT bucket, count(*) FROM (
                    SELECT LEAST(9, GREATEST(0, CAST(floor(
                        (try_cast({key} AS DOUBLE) - ?) * 10 / ?
                    ) AS INTEGER))) AS bucket
                    {source}{clause}{key} IS NOT NULL
                    AND isfinite(try_cast({key} AS DOUBLE))
                ) GROUP BY 1 ORDER BY 1
                """,
                [lo, span, *params],
            ).fetchall()
            items = [
                (
                    f"{lo + span * bucket / 10:g} – {lo + span * (bucket + 1) / 10:g}",
                    n,
                )
                for bucket, n in buckets
                if bucket is not None
            ]
            self._append_bars(lines, items)
        else:
            top = self._engine.execute(
                f"SELECT {key}, count(*) {source} GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 12",
                params,
            ).fetchall()
            items = [("NULL" if value is None else value, n) for value, n in top]
            self._append_bars(lines, items)
        return "\n".join(lines)

    @staticmethod
    def _append_bars(lines: list[str], items: list[tuple[Any, int]]) -> None:
        """Append formatted bar-chart rows for labeled counts."""
        largest = max((n for _, n in items), default=1)
        for label, n in items:
            bar = "█" * max(1, round(20 * n / largest))
            lines.append(f"{bar:20} {n:>8,}   {label}")

    def export_csv(self, stage_id: int, view: Exploration, path: Path) -> None:
        """Export an exploration view of a stage to a new CSV file."""
        stage = self.get_stage(stage_id)
        sql, params = view.query(stage)
        with path.open("x", encoding="utf-8"):
            pass
        try:
            self._engine._connection.sql(sql, params=params).write_csv(
                str(path), header=True
            )
        except BaseException as exc:
            path.unlink(missing_ok=True)
            if isinstance(exc, duckdb.Error):
                raise InspectionError(
                    f"Failed to export stage {stage_id}: {exc}"
                ) from exc
            raise

    def run(
        self,
        sql: str,
        *,
        verify: bool = True,
        dialect: str = "duckdb",
        lazy: bool = False,
    ) -> ExecutionResult:
        """In lazy mode, defer intermediate stages until inspection."""
        self._ensure_open()

        lazy = lazy or self._stage_cache is not None
        original_sql = sql
        sql = self._planner.translate(sql, dialect=dialect)
        stages, references = self._planner.plan_script(sql)
        self._validate_sources(sql)

        try:
            with self._engine.transaction():
                self._clear_execution()

                # Statement outputs back later volatile reads and verification.
                results = tuple(
                    self._execute_stage(stage)
                    for stage in stages
                    if not lazy or stage.id == 1 or stage.id in references
                )

                equivalent = (
                    self._verify_script(references, results) if verify else None
                )

                result = ExecutionResult(
                    original_sql=original_sql,
                    stages=results,
                    equivalent=equivalent,
                    planned_stages=stages if lazy else (),
                )
        except duckdb.Error as exc:
            raise ExecutionError(f"Pipeline execution failed: {exc}") from exc

        self._result = result
        self._indexed_stage = None
        self._recent.clear()
        self._metrics.clear()
        self._page_totals.clear()

        return result

    def __enter__(self) -> Self:
        """Enter the debugger context manager."""
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the debugger when exiting the context manager."""
        self.close()

    def _ensure_open(self) -> None:
        """Raise an error if the debugger has already been closed."""
        if self._closed:
            raise DebuggerClosedError("Debugger is closed")

    def _validate_dataset_name(self, name: str) -> None:
        """Ensure a dataset name is not reserved or already registered."""
        normalized = self._normalize_dataset_name(name)

        if self._is_reserved_name(normalized):
            raise ReservedDatasetNameError(f"Dataset name is reserved: {name!r}")

        if normalized in self._datasets:
            raise DuplicateDatasetError(f"Dataset is already registered: {name!r}")

    def _execute_stage(self, stage: Stage) -> StageResult:
        """Materialize a transformation stage and collect its metadata."""
        self._ensure_open()

        try:
            start = perf_counter()

            self._engine.materialize(
                stage.output_table,
                stage.execution_sql or stage.sql,
            )

            execution_time_ms = (perf_counter() - start) * 1000

            row_count = self._engine.count(stage.output_table)

            columns = tuple(self._engine.columns(stage.output_table))

        except duckdb.Error as exc:
            raise StageExecutionError(
                stage,
                str(exc),
            ) from exc

        return StageResult(
            stage=stage,
            row_count=row_count,
            columns=columns,
            execution_time_ms=execution_time_ms,
        )

    def _verify_script(
        self, references: dict[int, str], results: tuple[StageResult, ...]
    ) -> bool:
        """Check every statement and keep the final reference for inspection."""
        equivalent = True
        outputs = {item.stage.id: item for item in results}
        for stage_id, reference in references.items():
            if not self._verify_equivalence(reference, outputs[stage_id]):
                equivalent = False
            if stage_id != results[-1].stage.id:
                self._engine.drop(self._REFERENCE_TABLE)
        return equivalent

    def _verify_equivalence(self, sql: str, final_stage: StageResult) -> bool:
        """Compare the final stage against the original SQL."""
        self._ensure_open()

        try:
            self._engine.materialize(
                self._REFERENCE_TABLE,
                sql,
            )

            return self._engine.equivalent(
                final_stage.stage.output_table,
                self._REFERENCE_TABLE,
            )

        except duckdb.Error as exc:
            raise VerificationError(f"Result verification failed: {exc}") from exc

    def _clear_execution(self) -> None:
        """Remove tables belonging to the previous execution."""
        if self._result is None:
            return

        if self._indexed_stage is not None:
            self._engine.drop("_replay_page_order")
        for result in self._result.stages:
            self._engine.drop(
                result.stage.output_table,
                if_exists=True,
            )

        self._engine.drop(self._REFERENCE_TABLE, if_exists=True)

    def _validate_sources(self, sql: str) -> None:
        """Ensure SQL references only registered datasets."""
        for name in self._planner.sources(sql):
            if self._is_reserved_name(name):
                raise InternalTableReferenceError(name)

            if self._normalize_dataset_name(name) not in self._datasets:
                raise UnregisteredDatasetError(name)

    @staticmethod
    def _normalize_dataset_name(name: str) -> str:
        """Normalize DuckDB dataset names so main.<table> matches <table>."""
        return name.lower().removeprefix("main.")

    @classmethod
    def _is_reserved_name(cls, name: str) -> bool:
        """Determine whether a name belongs to Replay internals."""
        normalized = cls._normalize_dataset_name(name)

        return (
            normalized in cls._RESERVED_NAMES
            or cls._RESERVED_PATTERN.fullmatch(normalized) is not None
        )

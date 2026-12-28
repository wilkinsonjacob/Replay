"""Headless, token-bounded JSON API for LLM and automated SQL debugging workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from replay.debugger import Debugger
from replay.exceptions import (
    DebuggerClosedError,
    DuplicateDatasetError,
    ExecutionError,
    InspectionError,
    InvalidSQLError,
    NoExecutionError,
    ReplayError,
    StageExecutionError,
    StageNotFoundError,
    UnregisteredDatasetError,
    UnsupportedSQLError,
    VerificationError,
)
from replay.metrics import Report, _right_equality_keys
from replay.models import Operation, StageResult

_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
_READ_ONLY_ROOTS = (exp.Select, exp.Union, exp.Values, exp.Subquery)
_FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Copy,
    exp.Set,
    exp.Use,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
)


def _quote(name: str) -> str:
    """Quote a SQL identifier safely for DuckDB."""
    return '"' + name.replace('"', '""') + '"'


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text to at most max_chars characters."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def serialize_value(
    value: object, *, max_cell_chars: int = 200
) -> str | int | float | bool | None:
    """Convert a DuckDB cell value into a strict RFC-8259 JSON-safe value."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, str):
        return _truncate_text(value, max_cell_chars)
    if isinstance(value, (datetime, date, time)):
        return _truncate_text(value.isoformat(), max_cell_chars)
    if isinstance(value, Decimal):
        return _truncate_text(str(value), max_cell_chars)
    if isinstance(value, bytes):
        return _truncate_text(value.hex(), max_cell_chars)
    return _truncate_text(str(value), max_cell_chars)


def _report_items(report: Report) -> list[dict[str, str]]:
    """Convert a diagnostic report tuple into JSON-serializable entries."""
    return [{"label": label, "value": value} for label, value in report]


def _schema_diff(
    current: tuple[tuple[str, str], ...],
    previous: tuple[tuple[str, str], ...] | None,
) -> dict[str, Any]:
    """Compute column additions, removals, and type changes vs the previous stage."""
    if previous is None:
        return {"added": [], "removed": [], "type_changed": []}
    prev_map = {name: dtype for name, dtype in previous}
    curr_map = {name: dtype for name, dtype in current}
    added = [
        {"name": name, "type": dtype} for name, dtype in current if name not in prev_map
    ]
    removed = [
        {"name": name, "type": dtype}
        for name, dtype in previous
        if name not in curr_map
    ]
    type_changed = [
        {"name": name, "from": prev_map[name], "to": dtype}
        for name, dtype in current
        if name in prev_map and prev_map[name] != dtype
    ]
    return {"added": added, "removed": removed, "type_changed": type_changed}


def _previous_stage(debugger: Debugger, current: StageResult) -> StageResult | None:
    """Return the preceding stage in the same branch if one exists."""
    stage_id = current.stage.id
    if stage_id <= 1 or current.stage.starts_branch:
        return None
    return debugger.get_stage(stage_id - 1)


def _stage_summary(
    stage_result: StageResult,
    previous: StageResult | None,
    schema_delta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact JSON summary for one materialized stage."""
    stage = stage_result.stage
    rows_in = previous.row_count if previous is not None else None
    delta = (
        stage_result.row_count - previous.row_count if previous is not None else None
    )
    payload: dict[str, Any] = {
        "id": stage.id,
        "operation": stage.operation.value,
        "name": stage.name,
        "scope": stage.scope,
        "cte_name": stage.cte_name,
        "rows_in": rows_in,
        "rows_out": stage_result.row_count,
        "row_delta": delta,
        "column_count": len(stage_result.columns),
        "execution_time_ms": round(stage_result.execution_time_ms, 3),
    }
    if schema_delta is not None:
        payload["columns_added"] = len(schema_delta["added"])
        payload["columns_removed"] = len(schema_delta["removed"])
        payload["columns_type_changed"] = len(schema_delta["type_changed"])
    return payload


def _parse_metric_int(value: str | None) -> int | None:
    """Parse a comma-formatted integer string from a metric report."""
    if value is None:
        return None
    try:
        return int(value.replace(",", ""))
    except ValueError:
        return None


_LARGE_FILTER_DROP_RATIO = 0.1
_SLOWEST_STAGE_SHARE = 0.5


def stage_anomaly_summary(
    stages: tuple[StageResult, ...],
) -> dict[int, tuple[str, str, str]]:
    """Compute zero-query (badge, severity, summary) annotations for loaded stages."""
    loaded_by_id = {item.stage.id: item for item in stages}
    total_ms = sum(item.execution_time_ms for item in stages)
    slowest_id = (
        max(stages, key=lambda item: item.execution_time_ms).stage.id
        if len(stages) >= 3 and total_ms >= 1.0
        else None
    )
    badges: dict[int, tuple[str, str, str]] = {}
    for item in stages:
        stage = item.stage
        prev = (
            loaded_by_id.get(stage.id - 1)
            if stage.id > 1 and not stage.starts_branch
            else None
        )
        if prev is not None:
            if prev.row_count > 0 and item.row_count == 0:
                badges[stage.id] = (
                    "!",
                    "high",
                    f"Dropped all rows ({prev.row_count:,} -> 0)",
                )
                continue
            if (
                stage.operation == Operation.JOIN
                and prev.row_count > 0
                and item.row_count > prev.row_count
            ):
                ratio = item.row_count / prev.row_count
                severity = (
                    "high"
                    if ratio >= 1.5 or item.row_count - prev.row_count >= 10
                    else "medium"
                )
                badges[stage.id] = (
                    "×",
                    severity,
                    f"Join fanout ({ratio:.2f}x)",
                )
                continue
            if (
                stage.operation
                in (Operation.FILTER, Operation.HAVING, Operation.QUALIFY)
                and prev.row_count > 0
                and item.row_count / prev.row_count <= _LARGE_FILTER_DROP_RATIO
            ):
                pct = (prev.row_count - item.row_count) / prev.row_count * 100
                badges[stage.id] = (
                    "!",
                    "medium",
                    f"Removed {pct:.1f}% of rows",
                )
                continue
        if (
            stage.id == slowest_id
            and total_ms > 0
            and item.execution_time_ms / total_ms >= _SLOWEST_STAGE_SHARE
        ):
            share = item.execution_time_ms / total_ms * 100
            badges[stage.id] = (
                "*",
                "low",
                f"Slowest stage ({share:.0f}% of time)",
            )
    return badges


def _detect_anomalies(
    debugger: Debugger,
    *,
    max_anomalies: int = 15,
) -> list[dict[str, Any]]:
    """Rank high-signal pipeline anomalies so an LLM can jump straight to the bug."""
    result = debugger.result
    if result is None:
        return []
    anomalies: list[dict[str, Any]] = []
    if result.equivalent is False:
        anomalies.append(
            {
                "severity": "high",
                "kind": "equivalence_mismatch",
                "stage_id": result.stages[-1].stage.id if result.stages else None,
                "summary": "Stage pipeline final output does not match independent full-query execution",
                "suggested_call": "inspect_stage(tab='metrics') on the final stage or diff_executions()",
            }
        )

    loaded_by_id = {item.stage.id: item for item in result.stages}
    schema_cache: dict[int, tuple[tuple[str, str], ...]] = {}

    def get_schema(stage_id: int) -> tuple[tuple[str, str], ...]:
        if stage_id not in schema_cache:
            schema_cache[stage_id] = debugger.schema(stage_id)
        return schema_cache[stage_id]

    for item in result.stages:
        stage = item.stage
        stage_id = stage.id
        prev = None
        if stage_id > 1 and not stage.starts_branch:
            prev = loaded_by_id.get(stage_id - 1)
        if prev is None:
            continue

        if prev.row_count > 0 and item.row_count == 0:
            suggested = (
                f"anomalies --stage {stage_id} --kind removed_rows"
                if stage.operation == Operation.FILTER
                else (
                    f"anomalies --stage {stage_id} --kind unmatched_left"
                    if stage.operation == Operation.JOIN
                    else f"stage {stage_id} --tab metrics"
                )
            )
            anomalies.append(
                {
                    "severity": "high",
                    "kind": "empty_result",
                    "stage_id": stage_id,
                    "summary": f"{stage.operation.value.upper()} dropped all rows ({prev.row_count:,} -> 0)",
                    "suggested_call": suggested,
                }
            )
        elif stage.operation == Operation.JOIN:
            details_map = dict(debugger.metric_report(stage_id, "details"))
            matched = _parse_metric_int(details_map.get("Matched left"))
            unmatched = _parse_metric_int(details_map.get("Unmatched left"))
            fanout = _parse_metric_int(details_map.get("Fanout rows")) or 0
            dup_keys = _parse_metric_int(details_map.get("Duplicate right keys"))
            if fanout > 0 and prev.row_count > 0:
                ratio = item.row_count / prev.row_count
                anomalies.append(
                    {
                        "severity": "high"
                        if ratio >= 1.5 or fanout >= 10
                        else "medium",
                        "kind": "join_fanout",
                        "stage_id": stage_id,
                        "summary": (
                            f"JOIN multiplied rows ({prev.row_count:,} -> {item.row_count:,}, "
                            f"+{fanout:,} fanout rows"
                            + (
                                f", {dup_keys:,} duplicate right keys"
                                if dup_keys is not None
                                else ""
                            )
                            + ")"
                        ),
                        "suggested_call": f"anomalies --stage {stage_id} --kind fanout",
                    }
                )
            if matched is not None and unmatched is not None and prev.row_count > 0:
                rate = matched / prev.row_count
                if rate < 0.5 and unmatched > 0:
                    anomalies.append(
                        {
                            "severity": "medium",
                            "kind": "join_low_match",
                            "stage_id": stage_id,
                            "summary": (
                                f"JOIN matched only {matched:,}/{prev.row_count:,} left rows "
                                f"({rate * 100:.1f}%)"
                            ),
                            "suggested_call": f"anomalies --stage {stage_id} --kind unmatched_left",
                        }
                    )
        elif (
            stage.operation in (Operation.FILTER, Operation.HAVING, Operation.QUALIFY)
            and prev.row_count > 0
            and item.row_count / prev.row_count <= 0.1
        ):
            removed = prev.row_count - item.row_count
            pct = removed / prev.row_count * 100
            anomalies.append(
                {
                    "severity": "medium",
                    "kind": "large_filter_drop",
                    "stage_id": stage_id,
                    "summary": (
                        f"{stage.operation.value.upper()} removed {removed:,}/{prev.row_count:,} "
                        f"rows ({pct:.1f}%)"
                    ),
                    "suggested_call": (
                        f"anomalies --stage {stage_id} --kind removed_rows"
                        if stage.operation == Operation.FILTER
                        else f"stage {stage_id} --tab sql"
                    ),
                }
            )

        delta = _schema_diff(get_schema(stage_id), get_schema(prev.stage.id))
        if delta["type_changed"]:
            names = ", ".join(c["name"] for c in delta["type_changed"][:5])
            anomalies.append(
                {
                    "severity": "medium",
                    "kind": "column_type_changed",
                    "stage_id": stage_id,
                    "summary": f"Column type changed: {names}",
                    "suggested_call": f"stage {stage_id} --tab schema",
                }
            )
        if delta["removed"] and stage.operation not in (
            Operation.PROJECT,
            Operation.AGGREGATE,
        ):
            names = ", ".join(c["name"] for c in delta["removed"][:5])
            anomalies.append(
                {
                    "severity": "low",
                    "kind": "columns_dropped",
                    "stage_id": stage_id,
                    "summary": f"Dropped {len(delta['removed'])} column(s): {names}",
                    "suggested_call": f"stage {stage_id} --tab schema",
                }
            )

    anomalies.sort(
        key=lambda item: (_SEVERITY_ORDER[item["severity"]], item["stage_id"] or 0)
    )
    return anomalies[: max(0, max_anomalies)]


def inspect_execution(
    debugger: Debugger,
    *,
    include_stages: bool = True,
    max_anomalies: int = 15,
) -> dict[str, Any]:
    """Return a compact pipeline overview and ranked anomalies for the active execution."""
    result = debugger.result
    if result is None:
        raise NoExecutionError("No successful execution is available")
    loaded_by_id = {item.stage.id: item for item in result.stages}
    stages_payload: list[dict[str, Any]] = []
    if include_stages:
        for stage in result.plan:
            item = loaded_by_id.get(stage.id)
            if item is None:
                stages_payload.append(
                    {
                        "id": stage.id,
                        "operation": stage.operation.value,
                        "name": stage.name,
                        "scope": stage.scope,
                        "cte_name": stage.cte_name,
                        "loaded": False,
                    }
                )
                continue
            prev = (
                loaded_by_id.get(stage.id - 1)
                if stage.id > 1 and not stage.starts_branch
                else None
            )
            entry = _stage_summary(item, prev)
            entry["loaded"] = True
            stages_payload.append(entry)

    final_item = result.stages[-1] if result.stages else None
    final_payload = (
        {
            "id": final_item.stage.id,
            "rows": final_item.row_count,
            "columns": len(final_item.columns),
            "column_names": list(final_item.columns),
        }
        if final_item is not None
        else None
    )
    return {
        "ok": True,
        "equivalent": result.equivalent,
        "stage_count": len(result.plan),
        "loaded_stage_count": len(result.stages),
        "datasets": list(debugger.datasets),
        "final_stage": final_payload,
        "anomalies": _detect_anomalies(debugger, max_anomalies=max_anomalies),
        "stages": stages_payload,
    }


def _rows_payload(
    columns: list[str] | tuple[str, ...],
    rows: list[tuple[Any, ...]] | tuple[tuple[Any, ...], ...],
    *,
    total_rows: int | None,
    offset: int = 0,
    truncated: bool = False,
    max_cell_chars: int = 200,
) -> dict[str, Any]:
    """Serialize tabular query rows with explicit truncation metadata."""
    return {
        "columns": list(columns),
        "rows": [
            [serialize_value(val, max_cell_chars=max_cell_chars) for val in row]
            for row in rows
        ],
        "offset": offset,
        "returned_rows": len(rows),
        "total_rows": total_rows,
        "truncated": truncated,
    }


def inspect_stage(
    debugger: Debugger,
    stage_id: int,
    *,
    tab: str = "metrics",
    limit: int = 20,
    offset: int = 0,
    columns: tuple[str, ...] = (),
    max_cell_chars: int = 200,
) -> dict[str, Any]:
    """Inspect a single stage with token-bounded output tailored for LLMs."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if offset < 0:
        raise ValueError("offset cannot be negative")
    current = debugger.get_stage(stage_id)
    previous = _previous_stage(debugger, current)
    curr_schema = debugger.schema(stage_id)
    prev_schema = debugger.schema(previous.stage.id) if previous else None
    schema_delta = _schema_diff(curr_schema, prev_schema)
    payload: dict[str, Any] = {
        "ok": True,
        "tab": tab,
        "stage": _stage_summary(current, previous, schema_delta),
    }

    if tab == "summary":
        payload["schema_diff"] = schema_delta
        return payload
    if tab == "metrics":
        payload["metrics"] = _report_items(debugger.metric_report(stage_id, "combined"))
        return payload
    if tab == "columns":
        payload["columns"] = _report_items(debugger.metric_report(stage_id, "columns"))
        return payload
    if tab == "profile":
        payload["profile"] = _report_items(debugger.metric_report(stage_id, "profile"))
        return payload
    if tab == "sql":
        payload["sql"] = current.stage.sql
        payload["previous_sql"] = previous.stage.sql if previous else None
        return payload
    if tab == "schema":
        payload["schema"] = [
            {"name": name, "type": dtype} for name, dtype in curr_schema
        ]
        payload["schema_diff"] = schema_delta
        return payload
    if tab == "data":
        selected = columns or current.columns
        missing = [name for name in selected if name not in current.columns]
        if missing:
            raise ValueError(
                f"Unknown column(s): {', '.join(missing)}. "
                f"Available: {', '.join(current.columns)}"
            )
        if columns:
            quoted_cols = ", ".join(_quote(name) for name in selected)
            table = _quote(current.stage.output_table)
            rows = debugger._engine.execute(
                f"SELECT {quoted_cols} FROM {table} LIMIT ? OFFSET ?",
                [limit, offset],
            ).fetchall()
        else:
            rows = list(debugger.preview(stage_id, limit=limit, offset=offset))
        truncated = offset + len(rows) < current.row_count
        payload["data"] = _rows_payload(
            selected,
            rows,
            total_rows=current.row_count,
            offset=offset,
            truncated=truncated,
            max_cell_chars=max_cell_chars,
        )
        return payload
    raise ValueError(
        f"Unknown tab: {tab!r}. Expected one of: summary, metrics, columns, profile, sql, schema, data"
    )


def _anomaly_sql(
    parsed: exp.Select, stage_id: int, operation: Operation, kind: str
) -> str:
    """Build the diagnostic DuckDB query for a stage anomaly drill-down."""
    if kind == "unmatched_left":
        if operation != Operation.JOIN or not parsed.args.get("joins"):
            raise ValueError(f"Stage {stage_id} is {operation.value}, not a JOIN stage")
        anti = parsed.copy()
        last = anti.args["joins"][-1]
        last.set("side", None)
        last.set("kind", "ANTI")
        return anti.sql(dialect="duckdb")
    if kind == "fanout":
        if operation != Operation.JOIN or not parsed.args.get("joins"):
            raise ValueError(f"Stage {stage_id} is {operation.value}, not a JOIN stage")
        join = parsed.args["joins"][-1]
        table = join.this
        alias = table.alias_or_name
        keys = _right_equality_keys(join.args["on"], alias)
        if not keys:
            raise InspectionError(
                f"Stage {stage_id} fanout drill-down requires qualified equality keys in the ON clause"
            )
        right = exp.select("*").from_(table.copy())
        if parsed.ctes:
            right.set("with_", parsed.args["with_"].copy())
        right_sql = right.sql(dialect="duckdb")
        key_list = ", ".join(keys)
        nonnull = " AND ".join(f"{k} IS NOT NULL" for k in keys)
        return (
            f"SELECT {key_list}, count(*) AS duplicate_count "
            f"FROM ({right_sql}) WHERE {nonnull} "
            f"GROUP BY {key_list} HAVING count(*) > 1 "
            f"ORDER BY duplicate_count DESC"
        )
    if kind == "removed_rows":
        if operation != Operation.FILTER or not parsed.args.get("where"):
            raise ValueError(
                f"Stage {stage_id} is {operation.value}, not a FILTER stage"
            )
        where_expr = parsed.args["where"].this
        removed = parsed.copy()
        # SQL WHERE drops both FALSE and NULL (UNKNOWN) rows.
        removed.set(
            "where",
            exp.Where(
                this=exp.or_(
                    exp.Not(this=exp.Paren(this=where_expr.copy())),
                    exp.Is(
                        this=exp.Paren(this=where_expr.copy()), expression=exp.Null()
                    ),
                )
            ),
        )
        return removed.sql(dialect="duckdb")
    raise ValueError(
        f"Unknown anomaly kind: {kind!r}. Expected: unmatched_left, fanout, removed_rows"
    )


def inspect_anomalies(
    debugger: Debugger,
    stage_id: int,
    *,
    kind: str,
    limit: int = 20,
    max_cell_chars: int = 200,
) -> dict[str, Any]:
    """Return actual culprit rows behind a stage's join fanout, unmatched left, or filter drop."""
    if limit < 1:
        raise ValueError("limit must be positive")
    current = debugger.get_stage(stage_id)
    stage = current.stage
    sql_source = stage.execution_sql or stage.sql
    try:
        parsed = sqlglot.parse_one(sql_source, read="duckdb")
    except SqlglotError as exc:
        raise InspectionError(f"Unable to parse stage {stage_id} SQL: {exc}") from exc
    if not isinstance(parsed, exp.Select):
        raise InspectionError(
            f"Stage {stage_id} ({stage.operation.value}) does not support row drill-down"
        )

    query_sql = _anomaly_sql(parsed, stage_id, stage.operation, kind)
    engine = debugger._engine
    try:
        total = int(
            engine.execute(f"SELECT count(*) FROM ({query_sql})").fetchall()[0][0]
        )
        cursor = engine.execute(f"SELECT * FROM ({query_sql}) LIMIT ?", [limit])
        cols = [desc[0] for desc in (cursor.description or ())]
        rows = cursor.fetchall()
    except duckdb.Error as exc:
        raise InspectionError(
            f"Failed to inspect {kind} rows for stage {stage_id}: {exc}"
        ) from exc

    return {
        "ok": True,
        "stage_id": stage_id,
        "kind": kind,
        "data": _rows_payload(
            cols,
            rows,
            total_rows=total,
            offset=0,
            truncated=len(rows) < total,
            max_cell_chars=max_cell_chars,
        ),
    }


def _rewrite_stage_query(
    sql: str,
    stage_table: str,
    prev_table: str | None,
) -> str:
    """Validate read-only SQL and bind `stage` (and `prev`) to materialized stage tables."""
    try:
        parsed_list = [
            node for node in sqlglot.parse(sql, read="duckdb") if node is not None
        ]
    except SqlglotError as exc:
        raise InvalidSQLError(f"Invalid SQL: {exc}") from exc
    if len(parsed_list) != 1:
        raise InvalidSQLError("Expected exactly one read-only SQL statement")
    tree = parsed_list[0]
    if not isinstance(tree, _READ_ONLY_ROOTS):
        raise UnsupportedSQLError(
            "Only read-only SELECT, WITH, UNION, or VALUES queries are allowed"
        )
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsupportedSQLError(
                f"Mutating SQL expression is not allowed: {node.key}"
            )
    cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE) if cte.alias}
    replacements = {"stage": stage_table}
    if prev_table is not None:
        replacements["prev"] = prev_table
    for table in tree.find_all(exp.Table):
        if table.db or table.catalog:
            continue
        key = table.name.lower()
        if key in cte_names or key not in replacements:
            continue
        target = replacements[key]
        if not table.alias:
            table.set("alias", exp.TableAlias(this=exp.to_identifier(table.name)))
        table.set("this", exp.to_identifier(target, quoted=True))
    return tree.sql(dialect="duckdb")


def query_stage(
    debugger: Debugger,
    stage_id: int,
    sql: str,
    *,
    limit: int = 50,
    max_cell_chars: int = 200,
) -> dict[str, Any]:
    """Run a safe read-only SQL query against a stage (referenced as `stage` and `prev`)."""
    if limit < 1:
        raise ValueError("limit must be positive")
    current = debugger.get_stage(stage_id)
    previous = _previous_stage(debugger, current)
    rewritten = _rewrite_stage_query(
        sql,
        current.stage.output_table,
        previous.stage.output_table if previous else None,
    )
    try:
        cursor = debugger._engine.execute(
            f"SELECT * FROM ({rewritten}) AS __replay_agent_query LIMIT ?",
            [limit + 1],
        )
        cols = [desc[0] for desc in (cursor.description or ())]
        fetched = cursor.fetchall()
    except duckdb.Error as exc:
        raise InspectionError(f"Query failed on stage {stage_id}: {exc}") from exc
    truncated = len(fetched) > limit
    rows = fetched[:limit]
    return {
        "ok": True,
        "stage_id": stage_id,
        "has_prev": previous is not None,
        "data": _rows_payload(
            cols,
            rows,
            total_rows=None,
            offset=0,
            truncated=truncated,
            max_cell_chars=max_cell_chars,
        ),
    }


@dataclass(frozen=True, slots=True)
class _RunSnapshot:
    """Compact snapshot of one execution for SQL diffing."""

    final_table: str
    final_rows: int
    final_schema: tuple[tuple[str, str], ...]
    total_time_ms: float
    stages: tuple[dict[str, Any], ...]


def _capture_run(
    debugger: Debugger, sql: str, *, dialect: str, table_name: str
) -> _RunSnapshot:
    """Execute SQL and capture compact stage metadata plus final output details."""
    result = debugger.run(sql, verify=False, dialect=dialect)
    final = result.stages[-1]
    debugger._engine.execute(
        f"CREATE OR REPLACE TEMP TABLE {_quote(table_name)} AS "
        f"SELECT * FROM {_quote(final.stage.output_table)}"
    )
    loaded_by_id = {item.stage.id: item for item in result.stages}
    stages = tuple(
        _stage_summary(
            item,
            loaded_by_id.get(item.stage.id - 1)
            if item.stage.id > 1 and not item.stage.starts_branch
            else None,
        )
        for item in result.stages
    )
    total_ms = sum(item.execution_time_ms for item in result.stages)
    return _RunSnapshot(
        final_table=table_name,
        final_rows=final.row_count,
        final_schema=debugger.schema(final.stage.id),
        total_time_ms=round(total_ms, 3),
        stages=stages,
    )


def diff_with_debugger(
    debugger: Debugger,
    left_sql: str,
    right_sql: str,
    *,
    dialect: str = "duckdb",
    sample_limit: int = 5,
    max_cell_chars: int = 200,
) -> dict[str, Any]:
    """Compare two SQL queries using an already-populated Debugger session."""
    if sample_limit < 1:
        raise ValueError("sample_limit must be positive")
    left = _capture_run(
        debugger, left_sql, dialect=dialect, table_name="__replay_diff_left"
    )
    try:
        right = _capture_run(
            debugger, right_sql, dialect=dialect, table_name="__replay_diff_right"
        )
        equivalent = debugger._engine.equivalent(left.final_table, right.final_table)
        schema_delta = _schema_diff(right.final_schema, left.final_schema)
        only_left: dict[str, Any] | None = None
        only_right: dict[str, Any] | None = None
        if not equivalent and not any(schema_delta.values()):
            l_tbl, r_tbl = _quote(left.final_table), _quote(right.final_table)
            lc = debugger._engine.execute(
                f"SELECT * FROM {l_tbl} EXCEPT ALL SELECT * FROM {r_tbl} LIMIT ?",
                [sample_limit],
            )
            l_cols = [d[0] for d in (lc.description or ())]
            l_rows = lc.fetchall()
            only_left = _rows_payload(
                l_cols,
                l_rows,
                total_rows=None,
                truncated=len(l_rows) == sample_limit,
                max_cell_chars=max_cell_chars,
            )
            rc = debugger._engine.execute(
                f"SELECT * FROM {r_tbl} EXCEPT ALL SELECT * FROM {l_tbl} LIMIT ?",
                [sample_limit],
            )
            r_cols = [d[0] for d in (rc.description or ())]
            r_rows = rc.fetchall()
            only_right = _rows_payload(
                r_cols,
                r_rows,
                total_rows=None,
                truncated=len(r_rows) == sample_limit,
                max_cell_chars=max_cell_chars,
            )
    finally:
        debugger._engine.drop(left.final_table, if_exists=True)
        if "right" in locals():
            debugger._engine.drop(right.final_table, if_exists=True)

    first_divergence: int | None = None
    for idx in range(max(len(left.stages), len(right.stages))):
        l_stage = left.stages[idx] if idx < len(left.stages) else None
        r_stage = right.stages[idx] if idx < len(right.stages) else None
        if l_stage is None or r_stage is None:
            first_divergence = idx + 1
            break
        if (
            l_stage["operation"] != r_stage["operation"]
            or l_stage["rows_out"] != r_stage["rows_out"]
            or l_stage["column_count"] != r_stage["column_count"]
        ):
            first_divergence = idx + 1
            break

    return {
        "ok": True,
        "outputs_equivalent": equivalent,
        "row_delta": right.final_rows - left.final_rows,
        "left": {
            "stage_count": len(left.stages),
            "final_rows": left.final_rows,
            "final_columns": len(left.final_schema),
            "total_execution_time_ms": left.total_time_ms,
        },
        "right": {
            "stage_count": len(right.stages),
            "final_rows": right.final_rows,
            "final_columns": len(right.final_schema),
            "total_execution_time_ms": right.total_time_ms,
        },
        "schema_diff": schema_delta,
        "first_divergence_stage_id": first_divergence,
        "sample_only_in_left": only_left,
        "sample_only_in_right": only_right,
    }


def diff_executions(
    left_sql: str,
    right_sql: str,
    *,
    data: Path | None = None,
    snapshot: Path | None = None,
    dialect: str = "duckdb",
    sample_limit: int = 5,
    max_cell_chars: int = 200,
) -> dict[str, Any]:
    """Compare two SQL queries on the same local dataset directory or snapshot."""
    if sample_limit < 1:
        raise ValueError("sample_limit must be positive")
    if (data is None) == (snapshot is None):
        raise ValueError("Provide exactly one of --data or --snapshot")
    from replay.snapshots import load_snapshot

    with Debugger() as debugger:
        if snapshot is not None:
            debugger.register_extractions(load_snapshot(snapshot))
        else:
            assert data is not None
            datasets = debugger.register_directory(data)
            if not datasets:
                raise ValueError("No CSV or Parquet datasets found")
        return diff_with_debugger(
            debugger,
            left_sql,
            right_sql,
            dialect=dialect,
            sample_limit=sample_limit,
            max_cell_chars=max_cell_chars,
        )


_ERROR_CODES: list[tuple[type[BaseException], str, str]] = [
    (
        StageNotFoundError,
        "stage_not_found",
        "Use `replay inspect --json` to list valid stage IDs.",
    ),
    (
        UnregisteredDatasetError,
        "unregistered_dataset",
        "Ensure the referenced CSV/Parquet file exists in --data or --snapshot.",
    ),
    (
        InvalidSQLError,
        "invalid_sql",
        "Fix the SQL syntax error and re-run.",
    ),
    (
        UnsupportedSQLError,
        "unsupported_sql",
        "Rewrite using supported SQL constructs (INNER/LEFT JOIN with ON, CTEs, SELECT/WITH).",
    ),
    (
        StageExecutionError,
        "stage_execution_error",
        "Inspect the failing stage's SQL and input column names/types.",
    ),
    (
        ExecutionError,
        "execution_error",
        "Check query syntax, column types, and dataset availability.",
    ),
    (
        InspectionError,
        "inspection_error",
        "Check that the stage and column names are valid for the requested operation.",
    ),
    (
        VerificationError,
        "verification_error",
        "Re-run with --no-verify to inspect individual stages.",
    ),
    (
        NoExecutionError,
        "no_execution",
        "Run `debugger.run(sql)` before inspecting stages.",
    ),
    (
        DuplicateDatasetError,
        "duplicate_dataset",
        "Remove duplicate dataset names (e.g. both foo.csv and foo.parquet).",
    ),
    (
        DebuggerClosedError,
        "debugger_closed",
        "Open a new Debugger session before running commands.",
    ),
    (
        ReplayError,
        "replay_error",
        "Inspect the error message and adjust the query or flags.",
    ),
    (
        FileNotFoundError,
        "file_not_found",
        "Verify the provided file or directory path exists.",
    ),
    (
        ValueError,
        "invalid_argument",
        "Check command arguments and option values.",
    ),
]


def error_payload(
    exc: BaseException,
    *,
    debugger: Debugger | None = None,
) -> dict[str, Any]:
    """Build a structured, self-correcting error response for LLMs."""
    code = "unexpected_error"
    hint = "Inspect the error message and retry."
    for exc_type, mapped_code, mapped_hint in _ERROR_CODES:
        if isinstance(exc, exc_type):
            code = mapped_code
            hint = mapped_hint
            break
    details: dict[str, Any] = {
        "code": code,
        "message": str(exc),
        "hint": hint,
    }
    if debugger is not None:
        if isinstance(exc, StageNotFoundError) and debugger._result is not None:
            details["available_stages"] = [s.id for s in debugger._result.plan]
        if isinstance(exc, UnregisteredDatasetError):
            details["available_datasets"] = list(debugger.datasets)
    return {"ok": False, "error": details}


def _null_count(debugger: Debugger, table: str, column: str) -> int:
    """Count NULL values for a single column in a materialized stage table."""
    sql = (
        f"SELECT count(*) FILTER (WHERE {_quote(column)} IS NULL) FROM {_quote(table)}"
    )
    row = debugger._engine.execute(sql).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def trace_column(
    debugger: Debugger,
    column: str,
    *,
    include_nulls: bool = True,
) -> dict[str, Any]:
    """Trace where a column is introduced, retyped, dropped, or spikes in NULLs."""
    target = column.strip()
    if not target:
        raise ValueError("Column name must not be empty.")
    result = debugger.result
    if result is None:
        raise InspectionError("No SQL execution is loaded.")

    target_lower = target.lower()
    entries: list[dict[str, Any]] = []
    introduced_at: int | None = None
    dropped_at: int | None = None
    type_changes: list[dict[str, Any]] = []
    null_spikes: list[dict[str, Any]] = []
    found = False
    prev_state: dict[int, tuple[str | None, int | None, float | None]] = {}

    for stage_result in result.stages:
        stage = stage_result.stage
        schema = debugger.schema(stage.id)
        match = next(
            ((name, dtype) for name, dtype in schema if name.lower() == target_lower),
            None,
        )
        previous = _previous_stage(debugger, stage_result)
        prev_type, prev_nulls, prev_rate = (
            prev_state.get(previous.stage.id, (None, None, None))
            if previous is not None
            else (None, None, None)
        )
        if match is None:
            prev_state[stage.id] = (None, None, None)
            if prev_type is not None:
                if dropped_at is None:
                    dropped_at = stage.id
                entries.append(
                    {
                        "stage_id": stage.id,
                        "name": stage.name,
                        "operation": stage.operation.value,
                        "present": False,
                        "column_name": None,
                        "type": None,
                        "event": "dropped",
                        "row_count": stage_result.row_count,
                        "null_count": None,
                        "null_rate": None,
                        "null_delta": None,
                        "null_spike": False,
                    }
                )
            continue

        found = True
        col_name, col_type = match
        null_count: int | None = None
        null_rate: float | None = None
        null_delta: int | None = None
        null_spike = False
        if include_nulls:
            null_count = _null_count(debugger, stage.output_table, col_name)
            null_rate = (
                round(null_count / stage_result.row_count, 4)
                if stage_result.row_count > 0
                else 0.0
            )
            if prev_nulls is not None and prev_rate is not None:
                null_delta = null_count - prev_nulls
                if null_delta > 0 and (
                    prev_rate == 0.0 or null_rate - prev_rate >= 0.2
                ):
                    null_spike = True
                    null_spikes.append(
                        {
                            "stage_id": stage.id,
                            "from_nulls": prev_nulls,
                            "to_nulls": null_count,
                            "from_rate": prev_rate,
                            "to_rate": null_rate,
                        }
                    )

        if prev_type is None:
            event = "introduced"
            if introduced_at is None:
                introduced_at = stage.id
        elif prev_type != col_type:
            event = "type_changed"
            type_changes.append(
                {
                    "stage_id": stage.id,
                    "from": prev_type,
                    "to": col_type,
                }
            )
        else:
            event = "unchanged"

        prev_state[stage.id] = (col_type, null_count, null_rate)
        entries.append(
            {
                "stage_id": stage.id,
                "name": stage.name,
                "operation": stage.operation.value,
                "present": True,
                "column_name": col_name,
                "type": col_type,
                "event": event,
                "row_count": stage_result.row_count,
                "null_count": null_count,
                "null_rate": null_rate,
                "null_delta": null_delta,
                "null_spike": null_spike,
            }
        )

    return {
        "ok": True,
        "column": target,
        "found": found,
        "introduced_at_stage_id": introduced_at,
        "dropped_at_stage_id": dropped_at,
        "type_changes": type_changes,
        "null_spikes": null_spikes,
        "stages": entries,
    }


_ANOMALY_DRILL_MAP = {
    "join_fanout": "fanout",
    "join_low_match": "unmatched_left",
    "large_filter_drop": "removed_rows",
}


def _render_report_markdown(
    overview: dict[str, Any],
    culprit_samples: list[dict[str, Any]],
    *,
    include_sql: bool,
    sql: str,
) -> str:
    """Format a structured Replay report payload into concise Markdown."""
    final = overview["final_stage"]
    stages = overview.get("stages", [])
    total_time_ms = sum(
        float(stage["execution_time_ms"])
        for stage in stages
        if stage.get("loaded", True) and stage.get("execution_time_ms") is not None
    )
    final_text = (
        f"{final['rows']:,} ({final['columns']} columns)" if final is not None else "—"
    )
    lines = [
        "# Replay Diagnostic Report",
        "",
        f"- **Equivalent:** {'Yes' if overview['equivalent'] else 'No'}",
        f"- **Stages:** {overview['stage_count']}",
        f"- **Final rows:** {final_text}",
        f"- **Total stage time:** {total_time_ms:.2f} ms",
        "",
        "## Pipeline Stages",
        "",
        "| Stage | Operation | Name | Rows | Delta | Time (ms) |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for stage in stages:
        if not stage.get("loaded", True):
            lines.append(
                f"| {stage['id']} | `{stage['operation']}` | {stage['name']} "
                "| — | — | — |"
            )
            continue
        delta = stage["row_delta"]
        delta_text = f"{delta:+,}" if delta is not None else "—"
        lines.append(
            f"| {stage['id']} | `{stage['operation']}` | {stage['name']} "
            f"| {stage['rows_out']:,} | {delta_text} "
            f"| {stage['execution_time_ms']:.2f} |"
        )
    anomalies = overview.get("anomalies", [])
    lines.extend(["", "## Anomalies", ""])
    if not anomalies:
        lines.append("No anomalies detected.")
    else:
        for item in anomalies:
            stage_id = item.get("stage_id")
            prefix = f"Stage {stage_id}: " if stage_id is not None else ""
            lines.append(
                f"- **[{item['severity']}] {prefix}{item['kind']}** — {item['summary']}"
            )
    if culprit_samples:
        lines.extend(["", "## Culprit Row Samples", ""])
        for sample in culprit_samples:
            data = sample["sample"]
            lines.append(
                f"### Stage {sample['stage_id']} · `{sample['kind']}` "
                f"({data['returned_rows']} of {data['total_rows']} rows)"
            )
            cols = data["columns"]
            if cols and data["rows"]:
                lines.append("")
                lines.append("| " + " | ".join(cols) + " |")
                lines.append("| " + " | ".join("---" for _ in cols) + " |")
                for row in data["rows"]:
                    cells = ["NULL" if v is None else str(v) for v in row]
                    lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    if include_sql and sql.strip():
        lines.extend(["", "## SQL", "", "```sql", sql.strip(), "```"])
    return "\n".join(lines).rstrip() + "\n"


def build_report(
    debugger: Debugger,
    *,
    anomaly_limit: int = 10,
    row_limit: int = 5,
    max_cell_chars: int = 120,
    include_sql: bool = True,
) -> dict[str, Any]:
    """Generate a compact diagnostic report (JSON + Markdown) for an execution."""
    result = debugger.result
    if result is None:
        raise InspectionError("No SQL execution is loaded.")
    overview = inspect_execution(debugger, include_stages=True)
    culprit_samples: list[dict[str, Any]] = []
    for item in overview["anomalies"][:anomaly_limit]:
        drill_kind = _ANOMALY_DRILL_MAP.get(str(item.get("kind", "")))
        stage_id = item.get("stage_id")
        if drill_kind is None or not isinstance(stage_id, int):
            continue
        try:
            drill = inspect_anomalies(
                debugger,
                stage_id,
                kind=drill_kind,
                limit=row_limit,
                max_cell_chars=max_cell_chars,
            )
        except ReplayError:
            continue
        culprit_samples.append(
            {
                "stage_id": stage_id,
                "kind": drill_kind,
                "sample": drill["data"],
            }
        )
    markdown = _render_report_markdown(
        overview,
        culprit_samples,
        include_sql=include_sql,
        sql=result.original_sql,
    )
    return {
        "ok": True,
        "overview": overview,
        "culprit_samples": culprit_samples,
        "markdown": markdown,
    }

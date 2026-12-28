"""Optional MCP server exposing warm Replay sessions to LLM clients."""

import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from mcp.server import MCPServer

from replay.agent import (
    build_report,
    diff_executions,
    error_payload,
    inspect_anomalies,
    inspect_execution,
    inspect_stage,
    query_stage,
    trace_column,
)
from replay.debugger import Debugger
from replay.exceptions import ReplayError
from replay.snapshots import load_snapshot

_SERVER_INSTRUCTIONS = (
    "Replay decomposes SQL queries into inspectable DuckDB stages. "
    "Workflow: call open_session once to load data and run SQL, inspect the ranked "
    "anomalies list, drill into culprit rows with inspect_anomalies or inspect_stage, "
    "run follow-up read-only SQL with query_stage (referencing `stage` and `prev`), "
    "verify fixes with diff_sql, and call close_session when finished."
)


class SessionNotFoundError(ValueError):
    """Raised when an MCP tool references an unknown or closed session ID."""


@dataclass(slots=True)
class _SessionEntry:
    """Active warm Debugger session held by the MCP server."""

    session_id: str
    debugger: Debugger
    dialect: str
    source: str
    lock: threading.Lock


class SessionStore:
    """Manage warm in-memory Replay Debugger sessions for MCP tool calls."""

    def __init__(self, *, max_sessions: int = 8) -> None:
        """Initialize a bounded session store."""
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self._max_sessions = max_sessions
        self._sessions: dict[str, _SessionEntry] = {}
        self._lock = threading.Lock()

    def open_session(
        self,
        *,
        sql: str | None = None,
        sql_file: str | None = None,
        data: str | None = None,
        snapshot: str | None = None,
        dialect: str = "duckdb",
        verify: bool = True,
        lazy: bool = True,
        stage_cache: int | None = None,
        parquet_stages: bool = False,
        memory_limit: str | None = None,
        threads: int | None = None,
        include_stages: bool = True,
        max_anomalies: int = 15,
    ) -> dict[str, Any]:
        """Open a warm Debugger session, run SQL once, and return the overview."""
        query = _resolve_sql(sql=sql, sql_file=sql_file)
        data_path, snapshot_path, source_label = _resolve_source(
            data=data, snapshot=snapshot
        )
        with self._lock:
            if len(self._sessions) >= self._max_sessions:
                active = ", ".join(sorted(self._sessions))
                raise ValueError(
                    f"Maximum active sessions ({self._max_sessions}) reached. "
                    f"Close one first: {active}"
                )
        debugger = Debugger(
            memory_limit=memory_limit,
            threads=threads,
            parquet_stages=parquet_stages,
            stage_cache=stage_cache,
        )
        try:
            overview = _load_session(
                debugger,
                query=query,
                data_path=data_path,
                snapshot_path=snapshot_path,
                dialect=dialect,
                verify=verify,
                lazy=lazy,
                include_stages=include_stages,
                max_anomalies=max_anomalies,
            )
        except BaseException:
            debugger.close()
            raise

        session_id = uuid4().hex[:12]
        entry = _SessionEntry(
            session_id=session_id,
            debugger=debugger,
            dialect=dialect,
            source=source_label,
            lock=threading.Lock(),
        )
        with self._lock:
            self._sessions[session_id] = entry
        return {"session_id": session_id, **overview}

    def list_sessions(self) -> dict[str, Any]:
        """Return compact summaries for all open sessions."""
        with self._lock:
            entries = list(self._sessions.values())
        items: list[dict[str, Any]] = []
        for entry in entries:
            with entry.lock:
                result = entry.debugger.result
                items.append(
                    {
                        "session_id": entry.session_id,
                        "source": entry.source,
                        "dialect": entry.dialect,
                        "stage_count": len(result.plan) if result else 0,
                        "loaded_stage_count": len(result.stages) if result else 0,
                        "equivalent": result.equivalent if result else None,
                        "datasets": list(entry.debugger.datasets),
                    }
                )
        return {"ok": True, "session_count": len(items), "sessions": items}

    def get_pipeline(
        self,
        session_id: str,
        *,
        include_stages: bool = True,
        max_anomalies: int = 15,
    ) -> dict[str, Any]:
        """Return overview and ranked anomalies for an existing session."""
        entry = self._get(session_id)
        with entry.lock:
            try:
                return {
                    "session_id": session_id,
                    **inspect_execution(
                        entry.debugger,
                        include_stages=include_stages,
                        max_anomalies=max_anomalies,
                    ),
                }
            except (ReplayError, OSError, ValueError) as exc:
                return error_payload(exc, debugger=entry.debugger)

    def inspect_stage(
        self,
        session_id: str,
        stage_id: int,
        *,
        tab: str = "metrics",
        limit: int = 20,
        offset: int = 0,
        columns: list[str] | None = None,
        max_cell_chars: int = 200,
    ) -> dict[str, Any]:
        """Inspect one stage on a warm session without re-executing the pipeline."""
        entry = self._get(session_id)
        with entry.lock:
            try:
                return {
                    "session_id": session_id,
                    **inspect_stage(
                        entry.debugger,
                        stage_id,
                        tab=tab,
                        limit=limit,
                        offset=offset,
                        columns=tuple(columns or ()),
                        max_cell_chars=max_cell_chars,
                    ),
                }
            except (ReplayError, OSError, ValueError) as exc:
                return error_payload(exc, debugger=entry.debugger)

    def inspect_anomalies(
        self,
        session_id: str,
        stage_id: int,
        *,
        kind: str,
        limit: int = 20,
        max_cell_chars: int = 200,
    ) -> dict[str, Any]:
        """Return culprit rows for a stage anomaly on a warm session."""
        entry = self._get(session_id)
        with entry.lock:
            try:
                return {
                    "session_id": session_id,
                    **inspect_anomalies(
                        entry.debugger,
                        stage_id,
                        kind=kind,
                        limit=limit,
                        max_cell_chars=max_cell_chars,
                    ),
                }
            except (ReplayError, OSError, ValueError) as exc:
                return error_payload(exc, debugger=entry.debugger)

    def query_stage(
        self,
        session_id: str,
        stage_id: int,
        sql: str,
        *,
        limit: int = 50,
        max_cell_chars: int = 200,
    ) -> dict[str, Any]:
        """Run a read-only DuckDB query against a warm stage (`stage` and `prev`)."""
        entry = self._get(session_id)
        with entry.lock:
            try:
                return {
                    "session_id": session_id,
                    **query_stage(
                        entry.debugger,
                        stage_id,
                        sql,
                        limit=limit,
                        max_cell_chars=max_cell_chars,
                    ),
                }
            except (ReplayError, OSError, ValueError) as exc:
                return error_payload(exc, debugger=entry.debugger)

    def trace_column(
        self,
        session_id: str,
        column: str,
        *,
        include_nulls: bool = True,
    ) -> dict[str, Any]:
        """Trace a column's schema and NULL-rate lineage across stages."""
        entry = self._get(session_id)
        with entry.lock:
            try:
                return {
                    "session_id": session_id,
                    **trace_column(
                        entry.debugger,
                        column,
                        include_nulls=include_nulls,
                    ),
                }
            except (ReplayError, OSError, ValueError) as exc:
                return error_payload(exc, debugger=entry.debugger)

    def build_report(
        self,
        session_id: str,
        *,
        anomaly_limit: int = 10,
        row_limit: int = 5,
        max_cell_chars: int = 120,
        include_sql: bool = True,
    ) -> dict[str, Any]:
        """Build a concise JSON + Markdown diagnostic report for a session."""
        entry = self._get(session_id)
        with entry.lock:
            try:
                return {
                    "session_id": session_id,
                    **build_report(
                        entry.debugger,
                        anomaly_limit=anomaly_limit,
                        row_limit=row_limit,
                        max_cell_chars=max_cell_chars,
                        include_sql=include_sql,
                    ),
                }
            except (ReplayError, OSError, ValueError) as exc:
                return error_payload(exc, debugger=entry.debugger)

    def close_session(self, session_id: str) -> dict[str, Any]:
        """Close a session and release its DuckDB connection and temp files."""
        with self._lock:
            entry = self._sessions.pop(session_id, None)
        if entry is None:
            return {
                "ok": False,
                "error": {
                    "code": "session_not_found",
                    "message": f"Unknown session: {session_id}",
                    "hint": "Call list_sessions to see open session IDs.",
                },
            }
        with entry.lock:
            entry.debugger.close()
        return {"ok": True, "session_id": session_id, "closed": True}

    def close_all(self) -> None:
        """Close all open sessions during server shutdown."""
        with self._lock:
            entries = list(self._sessions.values())
            self._sessions.clear()
        for entry in entries:
            with entry.lock:
                entry.debugger.close()

    def _get(self, session_id: str) -> _SessionEntry:
        """Look up an active session entry or raise SessionNotFoundError."""
        with self._lock:
            entry = self._sessions.get(session_id)
        if entry is None:
            raise SessionNotFoundError(
                f"Unknown session: {session_id}. Call open_session or list_sessions."
            )
        return entry


def _resolve_sql(*, sql: str | None, sql_file: str | None) -> str:
    """Resolve SQL text from either an inline string or a file path."""
    if (sql is None) == (sql_file is None):
        raise ValueError("Provide exactly one of sql or sql_file")
    if sql_file is not None:
        text = Path(sql_file).read_text(encoding="utf-8")
    else:
        assert sql is not None
        text = sql
    if not text.strip():
        raise ValueError("SQL cannot be empty")
    return text


def _resolve_source(
    *, data: str | None, snapshot: str | None
) -> tuple[Path | None, Path | None, str]:
    """Resolve a dataset source from either a local directory or a snapshot path."""
    if (data is None) == (snapshot is None):
        raise ValueError("Provide exactly one of data or snapshot")
    if snapshot is not None:
        path = Path(snapshot).resolve()
        return None, path, f"snapshot:{path}"
    assert data is not None
    path = Path(data).resolve()
    return path, None, f"data:{path}"


def _session_error(exc: BaseException) -> dict[str, Any]:
    """Format session-lookup and validation errors consistently for MCP clients."""
    if isinstance(exc, SessionNotFoundError):
        return {
            "ok": False,
            "error": {
                "code": "session_not_found",
                "message": str(exc),
                "hint": "Call open_session to start a session or list_sessions to check active IDs.",
            },
        }
    return error_payload(exc)


def _load_session(
    debugger: Debugger,
    *,
    query: str,
    data_path: Path | None,
    snapshot_path: Path | None,
    dialect: str,
    verify: bool,
    lazy: bool,
    include_stages: bool,
    max_anomalies: int,
) -> dict[str, Any]:
    """Register datasets, run SQL once, and return the initial overview."""
    if snapshot_path is not None:
        debugger.register_extractions(load_snapshot(snapshot_path))
    else:
        assert data_path is not None
        if not debugger.register_directory(data_path):
            raise ValueError("No CSV or Parquet datasets found")
    debugger.run(query, lazy=lazy, verify=verify, dialect=dialect)
    return inspect_execution(
        debugger,
        include_stages=include_stages,
        max_anomalies=max_anomalies,
    )


def create_server(*, max_sessions: int = 8) -> "MCPServer[SessionStore]":
    """Create the Replay MCPServer instance (requires optional `mcp` extra)."""
    try:
        from mcp.server import MCPServer
        from mcp.server.mcpserver import Context
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise ImportError(
            "MCP server requires the optional `mcp` extra. "
            "Install with: uv sync --extra mcp (or pip install 'replay[mcp]')."
        ) from exc

    store = SessionStore(max_sessions=max_sessions)
    read_only = ToolAnnotations(read_only_hint=True, idempotent_hint=True)

    @asynccontextmanager
    async def lifespan(
        _server: MCPServer[SessionStore],
    ) -> AsyncGenerator[SessionStore, None]:
        try:
            yield store
        finally:
            store.close_all()

    server = MCPServer(
        "Replay",
        instructions=_SERVER_INSTRUCTIONS,
        lifespan=lifespan,
    )

    @server.tool(
        description=(
            "Open a warm Replay DuckDB session, load local CSV/Parquet data or a snapshot, "
            "execute SQL once, and return the pipeline overview with ranked anomalies."
        ),
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, open_world_hint=False
        ),
    )
    def open_session(
        ctx: Context[SessionStore],
        sql: str | None = None,
        sql_file: str | None = None,
        data: str | None = None,
        snapshot: str | None = None,
        dialect: str = "duckdb",
        verify: bool = True,
        lazy: bool = True,
        stage_cache: int | None = None,
        parquet_stages: bool = False,
        memory_limit: str | None = None,
        threads: int | None = None,
        include_stages: bool = True,
        max_anomalies: int = 15,
    ) -> dict[str, Any]:
        active = ctx.request_context.lifespan_context
        try:
            return active.open_session(
                sql=sql,
                sql_file=sql_file,
                data=data,
                snapshot=snapshot,
                dialect=dialect,
                verify=verify,
                lazy=lazy,
                stage_cache=stage_cache,
                parquet_stages=parquet_stages,
                memory_limit=memory_limit,
                threads=threads,
                include_stages=include_stages,
                max_anomalies=max_anomalies,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        description="List currently open Replay sessions.",
        annotations=read_only,
    )
    def list_sessions(ctx: Context[SessionStore]) -> dict[str, Any]:
        return ctx.request_context.lifespan_context.list_sessions()

    @server.tool(
        description="Return the pipeline overview and ranked anomalies for an open session.",
        annotations=read_only,
    )
    def get_pipeline(
        ctx: Context[SessionStore],
        session_id: str,
        include_stages: bool = True,
        max_anomalies: int = 15,
    ) -> dict[str, Any]:
        try:
            return ctx.request_context.lifespan_context.get_pipeline(
                session_id,
                include_stages=include_stages,
                max_anomalies=max_anomalies,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        name="inspect_stage",
        description=(
            "Inspect one stage in an open session without re-executing the pipeline. "
            "tab: summary, metrics, columns, profile, sql, schema, or data."
        ),
        annotations=read_only,
    )
    def inspect_stage_tool(
        ctx: Context[SessionStore],
        session_id: str,
        stage_id: int,
        tab: str = "metrics",
        limit: int = 20,
        offset: int = 0,
        columns: list[str] | None = None,
        max_cell_chars: int = 200,
    ) -> dict[str, Any]:
        try:
            return ctx.request_context.lifespan_context.inspect_stage(
                session_id,
                stage_id,
                tab=tab,
                limit=limit,
                offset=offset,
                columns=columns,
                max_cell_chars=max_cell_chars,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        name="inspect_anomalies",
        description=(
            "Fetch actual culprit rows behind a stage anomaly in an open session. "
            "kind: unmatched_left, fanout, or removed_rows."
        ),
        annotations=read_only,
    )
    def inspect_anomalies_tool(
        ctx: Context[SessionStore],
        session_id: str,
        stage_id: int,
        kind: str,
        limit: int = 20,
        max_cell_chars: int = 200,
    ) -> dict[str, Any]:
        try:
            return ctx.request_context.lifespan_context.inspect_anomalies(
                session_id,
                stage_id,
                kind=kind,
                limit=limit,
                max_cell_chars=max_cell_chars,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        name="query_stage",
        description=(
            "Run a single read-only DuckDB query against a materialized stage in an open session. "
            "Reference the target stage as `stage` and the previous stage as `prev`."
        ),
        annotations=read_only,
    )
    def query_stage_tool(
        ctx: Context[SessionStore],
        session_id: str,
        stage_id: int,
        sql: str,
        limit: int = 50,
        max_cell_chars: int = 200,
    ) -> dict[str, Any]:
        try:
            return ctx.request_context.lifespan_context.query_stage(
                session_id,
                stage_id,
                sql,
                limit=limit,
                max_cell_chars=max_cell_chars,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        name="diff_sql",
        description=(
            "Compare two SQL queries (baseline vs candidate) on the same local data "
            "directory or snapshot and report equivalence, row deltas, and first divergence."
        ),
        annotations=read_only,
    )
    def diff_sql_tool(
        left_sql: str | None = None,
        right_sql: str | None = None,
        left_sql_file: str | None = None,
        right_sql_file: str | None = None,
        data: str | None = None,
        snapshot: str | None = None,
        dialect: str = "duckdb",
        sample_limit: int = 5,
        max_cell_chars: int = 200,
    ) -> dict[str, Any]:
        try:
            left = _resolve_sql(sql=left_sql, sql_file=left_sql_file)
            right = _resolve_sql(sql=right_sql, sql_file=right_sql_file)
            data_path, snapshot_path, _ = _resolve_source(data=data, snapshot=snapshot)
            return diff_executions(
                left,
                right,
                data=data_path,
                snapshot=snapshot_path,
                dialect=dialect,
                sample_limit=sample_limit,
                max_cell_chars=max_cell_chars,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        name="trace_column",
        description=(
            "Trace where a column is introduced, retyped, dropped, or spikes in NULLs "
            "across all stages in an open session."
        ),
        annotations=read_only,
    )
    def trace_column_tool(
        ctx: Context[SessionStore],
        session_id: str,
        column: str,
        include_nulls: bool = True,
    ) -> dict[str, Any]:
        try:
            return ctx.request_context.lifespan_context.trace_column(
                session_id,
                column,
                include_nulls=include_nulls,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        name="export_report",
        description=(
            "Generate a concise diagnostic report (structured JSON + Markdown) with "
            "stage metrics, ranked anomalies, culprit row samples, and optional SQL."
        ),
        annotations=read_only,
    )
    def export_report_tool(
        ctx: Context[SessionStore],
        session_id: str,
        anomaly_limit: int = 10,
        row_limit: int = 5,
        max_cell_chars: int = 120,
        include_sql: bool = True,
    ) -> dict[str, Any]:
        try:
            return ctx.request_context.lifespan_context.build_report(
                session_id,
                anomaly_limit=anomaly_limit,
                row_limit=row_limit,
                max_cell_chars=max_cell_chars,
                include_sql=include_sql,
            )
        except (ReplayError, OSError, ValueError) as exc:
            return _session_error(exc)

    @server.tool(
        name="close_session",
        description="Close an open Replay session and release its DuckDB resources.",
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True
        ),
    )
    def close_session(
        ctx: Context[SessionStore],
        session_id: str,
    ) -> dict[str, Any]:
        return ctx.request_context.lifespan_context.close_session(session_id)

    return server


def run_mcp_server(
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
    max_sessions: int = 8,
) -> None:
    """Start the Replay MCP server on stdio or streamable-http transport."""
    if transport not in ("stdio", "streamable-http"):
        raise ValueError(
            f"Unsupported transport: {transport!r}. Expected 'stdio' or 'streamable-http'."
        )
    server = create_server(max_sessions=max_sessions)
    if transport == "stdio":
        server.run()
    else:
        server.run(transport="streamable-http", host=host, port=port)

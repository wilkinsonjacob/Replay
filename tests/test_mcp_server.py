"""Tests for Replay's optional warm-session MCP server."""

from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import pytest
from typer.testing import CliRunner

from replay.cli import app
from replay.mcp_server import SessionNotFoundError, SessionStore, create_server

runner = CliRunner()


@pytest.fixture
def sample_data(tmp_path: Path) -> Path:
    """Create small CSV datasets exhibiting join fanout and unmatched rows."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "orders.csv").write_text(
        "order_id,customer_id,amount\n1,10,100\n2,20,200\n3,99,50\n",
        encoding="utf-8",
    )
    (data / "customers.csv").write_text(
        "customer_id,name\n10,Alice\n10,Alice Dup\n20,Bob\n",
        encoding="utf-8",
    )
    return data


def test_session_store_warm_lifecycle(sample_data: Path) -> None:
    sql = (
        "SELECT o.order_id, c.name, o.amount "
        "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.amount >= 100"
    )
    store = SessionStore(max_sessions=1)
    try:
        opened = store.open_session(sql=sql, data=str(sample_data), lazy=True)
        sid = opened["session_id"]
        assert opened["ok"] is True
        assert opened["stage_count"] == 4
        assert opened["loaded_stage_count"] == 2

        listed = store.list_sessions()
        assert listed["session_count"] == 1
        assert listed["sessions"][0]["session_id"] == sid

        with pytest.raises(ValueError, match="Maximum active sessions"):
            store.open_session(sql=sql, data=str(sample_data))

        stage = store.inspect_stage(sid, 2, tab="metrics")
        assert stage["ok"] is True
        assert stage["stage"]["id"] == 2

        pipeline = store.get_pipeline(sid)
        assert pipeline["loaded_stage_count"] == 3

        fanout = store.inspect_anomalies(sid, 2, kind="fanout")
        assert fanout["data"]["rows"] == [[10, 2]]

        queried = store.query_stage(sid, 3, "SELECT COUNT(*) AS n FROM stage")
        assert queried["data"]["rows"] == [[3]]

        closed = store.close_session(sid)
        assert closed == {"ok": True, "session_id": sid, "closed": True}

        missing = store.close_session(sid)
        assert missing["ok"] is False
        assert missing["error"]["code"] == "session_not_found"

        with pytest.raises(SessionNotFoundError):
            store.get_pipeline(sid)
    finally:
        store.close_all()


def test_session_store_cleans_up_on_open_failure(sample_data: Path) -> None:
    store = SessionStore()
    with pytest.raises(ValueError, match="No CSV or Parquet"):
        empty = sample_data.parent / "empty"
        empty.mkdir()
        store.open_session(sql="SELECT * FROM orders", data=str(empty))
    assert store.list_sessions()["session_count"] == 0


def test_create_server_registers_all_tools() -> None:
    pytest.importorskip("mcp")
    server = create_server(max_sessions=4)
    tools = {tool.name for tool in server._tool_manager.list_tools()}
    assert tools == {
        "open_session",
        "list_sessions",
        "get_pipeline",
        "inspect_stage",
        "inspect_anomalies",
        "query_stage",
        "diff_sql",
        "trace_column",
        "export_report",
        "close_session",
    }


def test_create_server_friendly_error_when_mcp_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def block_mcp(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> ModuleType:
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("blocked")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", block_mcp)
    with pytest.raises(ImportError, match="replay\\[mcp\\]"):
        create_server()


def test_cli_mcp_rejects_invalid_transport() -> None:
    result = runner.invoke(app, ["mcp", "--transport", "bogus"])
    assert result.exit_code == 1
    assert "Unsupported transport" in result.output

"""Tests for Replay's headless LLM/agent JSON API and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from replay.agent import (
    diff_executions,
    error_payload,
    inspect_anomalies,
    inspect_execution,
    inspect_stage,
    query_stage,
    serialize_value,
)
from replay.cli import app
from replay.debugger import Debugger
from replay.exceptions import (
    InspectionError,
    InvalidSQLError,
    StageNotFoundError,
    UnregisteredDatasetError,
    UnsupportedSQLError,
)

runner = CliRunner()


@pytest.fixture
def sample_data(tmp_path: Path) -> Path:
    """Create small CSV datasets exhibiting fanout, unmatched left, and NULL filter drops."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "orders.csv").write_text(
        "order_id,customer_id,amount\n1,10,100\n2,20,200\n3,30,\n4,99,50\n",
        encoding="utf-8",
    )
    (data / "customers.csv").write_text(
        "customer_id,name\n10,Alice\n10,Alice Dup\n20,Bob\n",
        encoding="utf-8",
    )
    return data


def test_serialize_value_rfc8259_and_truncation() -> None:
    assert serialize_value(None) is None
    assert serialize_value(True) is True
    assert serialize_value(42) == 42
    assert serialize_value(float("nan")) == "nan"
    assert serialize_value(float("inf")) == "inf"
    assert serialize_value("abcdefghij", max_cell_chars=6) == "abc..."
    assert serialize_value(b"\x0a\x0b") == "0a0b"


def test_inspect_execution_detects_fanout_and_low_match(sample_data: Path) -> None:
    sql = (
        "SELECT o.order_id, c.name, o.amount "
        "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.amount > 150"
    )
    with Debugger() as debugger:
        debugger.register_directory(sample_data)
        debugger.run(sql)
        payload = inspect_execution(debugger)

    assert payload["ok"] is True
    assert payload["equivalent"] is True
    assert payload["stage_count"] == len(payload["stages"])
    kinds = {item["kind"] for item in payload["anomalies"]}
    assert "join_fanout" in kinds


def test_inspect_stage_tabs_and_column_filtering(sample_data: Path) -> None:
    sql = "SELECT order_id, amount FROM orders WHERE amount >= 100"
    with Debugger() as debugger:
        debugger.register_directory(sample_data)
        debugger.run(sql)

        data_payload = inspect_stage(
            debugger, 2, tab="data", columns=("order_id",), limit=1
        )
        assert data_payload["data"]["columns"] == ["order_id"]
        assert data_payload["data"]["returned_rows"] == 1
        assert data_payload["data"]["truncated"] is True

        schema_payload = inspect_stage(debugger, 2, tab="schema")
        assert [c["name"] for c in schema_payload["schema"]] == [
            "order_id",
            "customer_id",
            "amount",
        ]

        sql_payload = inspect_stage(debugger, 2, tab="sql")
        assert "amount >= 100" in sql_payload["sql"]

        with pytest.raises(ValueError, match="Unknown column"):
            inspect_stage(debugger, 2, tab="data", columns=("missing",))

        with pytest.raises(ValueError, match="Unknown tab"):
            inspect_stage(debugger, 2, tab="bogus")


def test_inspect_anomalies_drill_downs(sample_data: Path) -> None:
    sql = (
        "SELECT o.order_id, c.name, o.amount "
        "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.amount >= 100"
    )
    with Debugger() as debugger:
        debugger.register_directory(sample_data)
        debugger.run(sql)

        unmatched = inspect_anomalies(debugger, 2, kind="unmatched_left")
        assert unmatched["data"]["total_rows"] == 2
        unmatched_ids = {row[0] for row in unmatched["data"]["rows"]}
        assert unmatched_ids == {3, 4}

        fanout = inspect_anomalies(debugger, 2, kind="fanout")
        assert fanout["data"]["total_rows"] == 1
        assert fanout["data"]["rows"] == [[10, 2]]

        removed = inspect_anomalies(debugger, 3, kind="removed_rows")
        # Row 3 (NULL amount) and row 4 (amount 50) must both appear.
        assert removed["data"]["total_rows"] == 2
        assert {row[0] for row in removed["data"]["rows"]} == {3, 4}

        with pytest.raises(ValueError, match="not a FILTER"):
            inspect_anomalies(debugger, 2, kind="removed_rows")

        debugger.run(
            "SELECT o.order_id, c.name FROM orders o "
            "JOIN customers c ON o.customer_id < c.customer_id"
        )
        with pytest.raises(InspectionError, match="qualified equality keys"):
            inspect_anomalies(debugger, 2, kind="fanout")


def test_query_stage_read_only_and_prev_access(sample_data: Path) -> None:
    sql = "SELECT order_id, amount FROM orders WHERE amount >= 100"
    with Debugger() as debugger:
        debugger.register_directory(sample_data)
        debugger.run(sql)

        res = query_stage(
            debugger,
            2,
            "SELECT (SELECT COUNT(*) FROM prev) AS before_n, COUNT(*) AS after_n FROM stage",
        )
        assert res["has_prev"] is True
        assert res["data"]["rows"] == [[4, 2]]

        # Local CTE named `stage` must shadow the stage table cleanly.
        shadow = query_stage(
            debugger,
            2,
            "WITH stage AS (SELECT 99 AS x) SELECT x FROM stage",
        )
        assert shadow["data"]["rows"] == [[99]]

        with pytest.raises(UnsupportedSQLError):
            query_stage(debugger, 2, "DELETE FROM stage")

        with pytest.raises(InvalidSQLError):
            query_stage(debugger, 2, "SELECT * FROM stage; SELECT 1")

        with pytest.raises(UnsupportedSQLError):
            query_stage(debugger, 2, "CREATE TABLE evil AS SELECT 1")


def test_diff_executions_highlights_divergence_and_samples(sample_data: Path) -> None:
    left = "SELECT order_id, amount FROM orders WHERE amount >= 100"
    right = "SELECT order_id, amount FROM orders WHERE amount > 100"
    diff = diff_executions(left, right, data=sample_data)

    assert diff["ok"] is True
    assert diff["outputs_equivalent"] is False
    assert diff["row_delta"] == -1
    assert diff["first_divergence_stage_id"] == 2
    assert diff["sample_only_in_left"]["rows"] == [[1, 100]]
    assert diff["sample_only_in_right"]["rows"] == []

    same = diff_executions(left, left, data=sample_data)
    assert same["outputs_equivalent"] is True
    assert same["first_divergence_stage_id"] is None


def test_error_payload_includes_context(sample_data: Path) -> None:
    with Debugger() as debugger:
        debugger.register_directory(sample_data)
        debugger.run("SELECT * FROM orders")

        stage_err = error_payload(StageNotFoundError(99), debugger=debugger)
        assert stage_err["ok"] is False
        assert stage_err["error"]["code"] == "stage_not_found"
        assert stage_err["error"]["available_stages"] == [1]

        ds_err = error_payload(UnregisteredDatasetError("missing"), debugger=debugger)
        assert ds_err["error"]["code"] == "unregistered_dataset"
        assert set(ds_err["error"]["available_datasets"]) == {"customers", "orders"}


def test_cli_agent_commands_json(tmp_path: Path, sample_data: Path) -> None:
    sql_path = tmp_path / "query.sql"
    sql_path.write_text(
        "SELECT o.order_id, c.name, o.amount "
        "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.amount >= 100",
        encoding="utf-8",
    )
    alt_path = tmp_path / "alt.sql"
    alt_path.write_text(
        "SELECT o.order_id, c.name, o.amount "
        "FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.amount > 100",
        encoding="utf-8",
    )

    inspect_res = runner.invoke(
        app, ["inspect", str(sql_path), "--data", str(sample_data), "--json"]
    )
    assert inspect_res.exit_code == 0, inspect_res.output
    inspect_json = json.loads(inspect_res.output)
    assert inspect_json["ok"] is True
    assert any(a["kind"] == "join_fanout" for a in inspect_json["anomalies"])

    stage_res = runner.invoke(
        app,
        [
            "stage",
            str(sql_path),
            "2",
            "--data",
            str(sample_data),
            "--tab",
            "metrics",
            "--json",
        ],
    )
    assert stage_res.exit_code == 0, stage_res.output
    assert json.loads(stage_res.output)["ok"] is True

    anom_res = runner.invoke(
        app,
        [
            "anomalies",
            str(sql_path),
            "2",
            "--data",
            str(sample_data),
            "--kind",
            "fanout",
            "--json",
        ],
    )
    assert anom_res.exit_code == 0, anom_res.output
    assert json.loads(anom_res.output)["data"]["rows"] == [[10, 2]]

    query_res = runner.invoke(
        app,
        [
            "query",
            str(sql_path),
            "3",
            "--data",
            str(sample_data),
            "--sql",
            "SELECT COUNT(*) AS n FROM stage",
            "--json",
        ],
    )
    assert query_res.exit_code == 0, query_res.output
    assert json.loads(query_res.output)["data"]["rows"] == [[3]]

    diff_res = runner.invoke(
        app,
        [
            "diff",
            str(sql_path),
            str(alt_path),
            "--data",
            str(sample_data),
            "--json",
        ],
    )
    assert diff_res.exit_code == 0, diff_res.output
    diff_json = json.loads(diff_res.output)
    assert diff_json["outputs_equivalent"] is False
    assert diff_json["first_divergence_stage_id"] == 3

    err_res = runner.invoke(
        app,
        [
            "stage",
            str(sql_path),
            "999",
            "--data",
            str(sample_data),
            "--json",
        ],
    )
    assert err_res.exit_code == 1
    err_json = json.loads(err_res.output)
    assert err_json["ok"] is False
    assert err_json["error"]["code"] == "stage_not_found"
    assert err_json["error"]["available_stages"]

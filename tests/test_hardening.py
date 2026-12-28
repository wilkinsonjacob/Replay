"""Regression tests for medium-severity bug fixes and hardening."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pytest

from replay.connectors.exceptions import ConnectorConfigurationError, ExtractionError
from replay.connectors.parquet import _arrow_type
from replay.connectors.predicates import validate_predicate
from replay.debugger import Debugger
from replay.engine import Engine
from replay.exceptions import (
    DebuggerClosedError,
    DebuggerError,
    DuplicateDatasetError,
)
from replay.exploration import Exploration, Filter


def test_debugger_closed_error_is_debugger_error() -> None:
    assert issubclass(DebuggerClosedError, DebuggerError)


def test_register_directory_rolls_back_on_duplicate(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("x\n2\n", encoding="utf-8")
    (tmp_path / "b.parquet").write_bytes(b"not parquet")
    with Debugger() as d:
        with pytest.raises(DuplicateDatasetError):
            d.register_directory(tmp_path)
        assert d.datasets == {}


def test_main_schema_dataset_normalization(tmp_path: Path) -> None:
    orders = tmp_path / "orders.csv"
    orders.write_text("id\n1\n2\n", encoding="utf-8")
    with Debugger() as d:
        d.register("orders", orders)
        with pytest.raises(DuplicateDatasetError):
            d.register("main.orders", orders)
        res = d.run("SELECT * FROM main.orders")
        assert res.stages[-1].row_count == 2


def test_unsigned_integers_render_numeric_histogram() -> None:
    with Debugger() as d:
        d._engine.execute(
            "CREATE TABLE u AS SELECT i::UTINYINT AS x FROM range(20) t(i)"
        )
        d._datasets["u"] = Path("u.parquet")
        d.run("SELECT * FROM u")
        stats = d.column_stats(1, "x", Exploration())
        assert " – " in stats


def test_filter_contains_accepts_non_string_and_dedups_pinned(tmp_path: Path) -> None:
    data = tmp_path / "nums.csv"
    data.write_text("id,val\n1,10\n2,20\n3,105\n", encoding="utf-8")
    with Debugger() as d:
        d.register("nums", data)
        res = d.run("SELECT * FROM nums")
        page = d.page(1, view=Exploration(filters=(Filter("val", "contains", 10),)))
        assert page.total_rows == 2
        dup = Exploration(pinned=("id", "id"))
        assert dup.columns(res.stages[0]) == ("id", "val")


def test_engine_close_cleans_spill_even_if_stage_dir_raises() -> None:
    from unittest.mock import Mock

    engine = Engine(parquet_stages=True)
    assert engine._stage_dir is not None
    spill = Mock()
    engine._spill = spill
    with (
        patch.object(engine._stage_dir, "cleanup", side_effect=OSError("locked")),
        pytest.raises(OSError, match="locked"),
    ):
        engine.close()
    spill.cleanup.assert_called_once()


def test_parquet_precision_whitespace_and_bool_rejected() -> None:
    with pytest.raises(ExtractionError, match="Unsupported precision"):
        _arrow_type(pa, ("ts",), "TIMESTAMP ( 9 )")
    with pytest.raises(ExtractionError, match="Unsupported precision"):
        _arrow_type(pa, ("tm",), "TIME( 7 )")
    with pytest.raises(ExtractionError, match="Invalid decimal"):
        _arrow_type(pa, ("d", 0, 0, 0, True, False), "DECIMAL")


def test_validate_predicate_hardening() -> None:
    with pytest.raises(ConnectorConfigurationError, match="NUL"):
        validate_predicate("a = 'foo\x00bar'")
    with pytest.raises(ConnectorConfigurationError, match="empty"):
        validate_predicate("a IN ()")
    with pytest.raises(ConnectorConfigurationError, match="unqualified"):
        validate_predicate("other.a = 1")

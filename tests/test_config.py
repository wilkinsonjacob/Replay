from datetime import date
from pathlib import Path

import pytest

from replay.config import TableSettings, load_config
from replay.connectors import (
    ConnectorConfigurationError,
    ExtractionLimits,
    TableReference,
)


def test_without_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(environ={})
    assert config.limits == ExtractionLimits()
    connection = config.teradata_config()
    assert connection.service == "teradata"
    assert connection.host is None
    with pytest.raises(ConnectorConfigurationError, match="REPLAY_HOST"):
        connection.connection_parameters()
    table = TableReference("flights")
    with pytest.raises(ConnectorConfigurationError):
        config.request(table)
    assert config.request(table, TableSettings(predicate="id > 0")).is_filtered
    with pytest.raises(ConnectorConfigurationError):
        load_config(tmp_path / "missing.toml")


def test_precedence_and_table_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "replay.toml").write_text(
        """
[connection]
host = "original"
[limits]
batch_size = 10
[window]
since = 2026-01-01
until = "2026-01-03"
[tables."ops.flights"]
date_column = "day"
predicate = "id > 0"
[tables.airports]
full_table = true
""",
        encoding="utf8",
    )
    config = load_config(
        environ={"REPLAY_HOST": "second", "REPLAY_BATCH_SIZE": "20"},
        overrides={"host": "third"},
    )
    assert config.connection["host"] == "third"
    request = config.request(TableReference("Flights", "ops"))
    assert request.limits.batch_size == 20
    assert request.date_window and request.date_window.until == date(2026, 1, 3)
    assert request.predicate == "id > 0"
    assert config.request(TableReference("airports")).full_table


@pytest.mark.parametrize(
    "content",
    [
        "[bad",
        "[connection]\npassword='secret'",
        "[limits]\nbatch_size=false",
        "[window]\nsince=2026-01-01",
        "[tables.t]\nfull_table='false'",
        "[tables.t]\nfull_table=true\npredicate='id>0'",
    ],
)
def test_invalid_configuration(tmp_path: Path, content: str) -> None:
    path = tmp_path / "custom.toml"
    path.write_text(content, encoding="utf8")
    with pytest.raises(ConnectorConfigurationError):
        load_config(path, environ={})

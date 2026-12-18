"""Optional extraction settings. Loading configuration never retrieves credentials."""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path

from replay.connectors import ConnectorConfigurationError as ConfigError
from replay.connectors import (
    DateWindow,
    ExtractionLimits,
    ExtractionRequest,
    TableReference,
    TeradataConfig,
)
from replay.connectors.predicates import validate_predicate


@dataclass(frozen=True)
class TableSettings:
    date_column: str | None = None
    predicate: str | None = None
    full_table: bool = False


@dataclass(frozen=True)
class ReplayConfig:
    connection: Mapping[str, str]
    limits: ExtractionLimits
    window: DateWindow | None
    tables: Mapping[str, TableSettings]

    def teradata_config(self) -> TeradataConfig:
        """Build a TeradataConfig from the connection settings."""
        if "secret_name" in self.connection:
            return TeradataConfig.from_secret(
                host=self.connection.get("host"),
                secret_name=self.connection["secret_name"],
                database=self.connection.get("database"),
                service=self.connection.get("service", "teradata"),
                logmech=self.connection.get("logmech", "LDAP"),
            )
        return TeradataConfig(
            host=self.connection.get("host"),
            service=self.connection.get("service", "teradata"),
            database=self.connection.get("database"),
            logmech=self.connection.get("logmech", "LDAP"),
        )

    def request(
        self, table: TableReference, settings: TableSettings | None = None
    ) -> ExtractionRequest:
        """Build an ExtractionRequest for a table using configured or explicit settings."""
        rule = settings or self.tables.get(table.qualified_name.lower())
        if rule is None:
            raise ConfigError(f"Missing extraction rule for {table.qualified_name}")
        try:
            return ExtractionRequest(
                table,
                date_column=rule.date_column,
                date_window=self.window if rule.date_column else None,
                predicate=rule.predicate,
                full_table=rule.full_table,
                limits=self.limits,
            )
        except ValueError as exc:
            raise ConfigError(f"{table.qualified_name}: {exc}") from exc


def _section(
    value: object, name: str, allowed: set[str] | None = None
) -> dict[str, object]:
    """Validate a config mapping and its allowed keys."""
    if not isinstance(value, dict):
        raise ConfigError(f"Expected a table for {name}")
    if allowed is not None and (unknown := set(value) - allowed):
        raise ConfigError(f"Unknown setting in {name}: {sorted(unknown)[0]}")
    return {_text(key, "setting name"): item for key, item in value.items()}


def _text(value: object, name: str) -> str:
    """Validate that a value is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} requires a nonempty string")
    return value


def _day(value: object) -> date:
    """Parse a date or ISO YYYY-MM-DD string."""
    if type(value) is date:
        return value
    try:
        return date.fromisoformat(_text(value, "date"))
    except ValueError:
        raise ConfigError("Expected a date in YYYY-MM-DD format") from None


def _parse_tables(raw_tables: object) -> dict[str, TableSettings]:
    """Parse and validate the [tables] configuration section."""
    tables: dict[str, TableSettings] = {}
    for name, raw in _section(raw_tables, "tables").items():
        if not name.strip() or name.lower() in tables:
            raise ConfigError(f"Invalid or duplicate table: {name}")
        rule = _section(raw, name, {"date_column", "predicate", "full_table"})
        full = rule.get("full_table", False)
        if not isinstance(full, bool):
            raise ConfigError(f"{name}.full_table requires a boolean")
        column = (
            _text(rule["date_column"], "date_column") if "date_column" in rule else None
        )
        predicate = (
            _text(rule["predicate"], "predicate") if "predicate" in rule else None
        )
        if predicate:
            validate_predicate(predicate)
        if full == bool(column or predicate):
            raise ConfigError(f"{name} requires either filters or full_table=true")
        tables[name.lower()] = TableSettings(column, predicate, full)
    return tables


def load_config(
    path: Path | None = None,
    *,
    overrides: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ReplayConfig:
    """Resolve explicit values over REPLAY_* variables, TOML and defaults."""
    source = path if path is not None else Path("replay.toml")
    try:
        with source.open("rb") as stream:
            data = tomllib.load(stream)
    except FileNotFoundError:
        if path is not None:
            raise ConfigError(f"Configuration file not found: {source}") from None
        data = {}
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read {source}: {exc}") from exc

    _section(data, "root", {"connection", "limits", "window", "tables"})
    connection_keys = {"host", "secret_name", "service", "database", "logmech"}
    limit_keys = {f.name for f in fields(ExtractionLimits)}
    groups = {
        "connection": connection_keys,
        "limits": limit_keys,
        "window": {"since", "until"},
    }
    values: dict[str, object] = {}
    env = os.environ if environ is None else environ
    for group, keys in groups.items():
        values.update(_section(data.get(group, {}), group, keys))
        for key in keys:
            variable = f"REPLAY_{key.upper()}"
            if variable in env:
                values[key] = env[variable]
    values.update(
        _section(dict(overrides or {}), "overrides", set().union(*groups.values()))
    )
    connection = {k: _text(values[k], k) for k in connection_keys if k in values}
    numbers: dict[str, int] = {}
    for key in limit_keys & values.keys():
        value = values[key]
        if isinstance(value, str) and value.isdecimal():
            value = int(value)
        if type(value) is not int:
            raise ConfigError(f"{key} requires an integer")
        numbers[key] = value
    window = None
    if ("since" in values) != ("until" in values):
        raise ConfigError("Provide both since and until")
    try:
        limits = ExtractionLimits(**numbers)
        if "since" in values:
            window = DateWindow(_day(values["since"]), _day(values["until"]))
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    tables = _parse_tables(data.get("tables", {}))
    return ReplayConfig(connection, limits, window, tables)

from dataclasses import FrozenInstanceError, replace
from datetime import date
from pathlib import Path
from typing import cast

import pytest

from replay.connectors.models import (
    DateWindow,
    ExtractionLimits,
    ExtractionRequest,
    ExtractionResult,
    TableReference,
)


@pytest.fixture
def table() -> TableReference:
    return TableReference(
        name="flights",
        schema="operations",
    )


@pytest.fixture
def window() -> DateWindow:
    return DateWindow(
        since=date(2026, 12, 1),
        until=date(2026, 12, 14),
    )


def test_table_reference() -> None:
    table = TableReference(name="flights")
    assert table.name == "flights"
    assert table.schema is None
    assert table.qualified_name == "flights"


def test_qualified_table_reference(
    table: TableReference,
) -> None:
    assert table.qualified_name == "operations.flights"


@pytest.mark.parametrize("name", ["", " ", "\t"])
def test_empty_table_name(name: str) -> None:
    with pytest.raises(ValueError):
        TableReference(name=name)


@pytest.mark.parametrize("schema", ["", " ", "\t"])
def test_empty_schema_name(schema: str) -> None:
    with pytest.raises(ValueError):
        TableReference(name="flights", schema=schema)


def test_table_reference_equality() -> None:
    first = TableReference("flights", "operations")
    second = TableReference("flights", "operations")
    assert first == second


def test_table_reference_hashable(
    table: TableReference,
) -> None:
    assert len({table, table}) == 1


def test_table_reference_immutable(
    table: TableReference,
) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(table, "name", "airports")  # ruff: ignore[setattr-with-constant]


def test_date_window(window: DateWindow) -> None:
    assert window.days == 14


def test_single_day_window() -> None:
    day = date(2026, 12, 14)
    window = DateWindow(since=day, until=day)
    assert window.days == 1


def test_invalid_date_window() -> None:
    with pytest.raises(ValueError):
        DateWindow(
            since=date(2026, 12, 14),
            until=date(2026, 12, 1),
        )


def test_date_window_crosses_month() -> None:
    window = DateWindow(
        since=date(2026, 11, 29),
        until=date(2026, 12, 2),
    )
    assert window.days == 4


def test_date_window_leap_year() -> None:
    window = DateWindow(
        since=date(2024, 2, 28),
        until=date(2024, 3, 1),
    )
    assert window.days == 3


def test_date_window_crosses_year() -> None:
    window = DateWindow(
        since=date(2026, 12, 31),
        until=date(2027, 1, 2),
    )
    assert window.days == 3


def test_default_extraction_limits() -> None:
    limits = ExtractionLimits()
    assert limits.batch_size == 10_000
    assert limits.max_rows_per_table == 1_000_000
    assert limits.max_total_rows == 5_000_000
    assert limits.max_total_bytes == 2_000_000_000
    assert limits.max_concurrent_tables == 1
    assert limits.timeout_seconds == 300


def test_custom_extraction_limits() -> None:
    limits = ExtractionLimits(
        batch_size=500,
        max_rows_per_table=10_000,
        max_total_rows=50_000,
        max_total_bytes=100_000_000,
        max_concurrent_tables=3,
        timeout_seconds=60,
    )
    assert limits.batch_size == 500
    assert limits.max_rows_per_table == 10_000
    assert limits.max_total_rows == 50_000
    assert limits.max_total_bytes == 100_000_000
    assert limits.max_concurrent_tables == 3
    assert limits.timeout_seconds == 60


@pytest.mark.parametrize(
    "field",
    [
        "batch_size",
        "max_rows_per_table",
        "max_total_rows",
        "max_total_bytes",
        "max_concurrent_tables",
        "timeout_seconds",
    ],
)
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_extraction_limits(
    field: str,
    value: int,
) -> None:
    with pytest.raises(ValueError, match=field):
        replace(
            ExtractionLimits(),
            **{field: value},
        )


def test_date_filtered_request(
    table: TableReference,
    window: DateWindow,
) -> None:
    request = ExtractionRequest(
        table=table,
        date_column="flight_date",
        date_window=window,
    )
    assert request.table == table
    assert request.date_column == "flight_date"
    assert request.date_window == window
    assert request.is_filtered
    assert not request.full_table


def test_predicate_filtered_request(
    table: TableReference,
) -> None:
    request = ExtractionRequest(
        table=table,
        predicate="origin = 'ATL'",
    )
    assert request.is_filtered
    assert request.predicate == "origin = 'ATL'"


def test_combined_filters(
    table: TableReference,
    window: DateWindow,
) -> None:
    request = ExtractionRequest(
        table=table,
        date_column="flight_date",
        date_window=window,
        predicate="origin = 'ATL'",
    )
    assert request.is_filtered
    assert request.date_window == window
    assert request.predicate is not None


def test_full_table_request(
    table: TableReference,
) -> None:
    request = ExtractionRequest(
        table=table,
        full_table=True,
    )
    assert request.full_table
    assert not request.is_filtered


def test_unfiltered_request_rejected(
    table: TableReference,
) -> None:
    with pytest.raises(ValueError, match="requires a filter"):
        ExtractionRequest(table=table)


def test_missing_date_column(
    table: TableReference,
    window: DateWindow,
) -> None:
    with pytest.raises(ValueError):
        ExtractionRequest(
            table=table,
            date_window=window,
        )


def test_missing_date_window(
    table: TableReference,
) -> None:
    with pytest.raises(ValueError):
        ExtractionRequest(
            table=table,
            date_column="flight_date",
        )


@pytest.mark.parametrize("column", ["", " ", "\t"])
def test_empty_date_column(
    table: TableReference,
    window: DateWindow,
    column: str,
) -> None:
    with pytest.raises(ValueError):
        ExtractionRequest(
            table=table,
            date_column=column,
            date_window=window,
        )


@pytest.mark.parametrize("predicate", ["", " ", "\t"])
def test_empty_predicate(
    table: TableReference,
    predicate: str,
) -> None:
    with pytest.raises(ValueError):
        ExtractionRequest(
            table=table,
            predicate=predicate,
        )


def test_full_table_with_predicate(
    table: TableReference,
) -> None:
    with pytest.raises(ValueError):
        ExtractionRequest(
            table=table,
            full_table=True,
            predicate="origin = 'ATL'",
        )


def test_full_table_with_date_window(
    table: TableReference,
    window: DateWindow,
) -> None:
    with pytest.raises(ValueError):
        ExtractionRequest(
            table=table,
            full_table=True,
            date_column="flight_date",
            date_window=window,
        )


def test_request_custom_limits(
    table: TableReference,
) -> None:
    limits = ExtractionLimits(batch_size=100)
    request = ExtractionRequest(
        table=table,
        full_table=True,
        limits=limits,
    )
    assert request.limits == limits


def test_request_default_limits(
    table: TableReference,
) -> None:
    request = ExtractionRequest(
        table=table,
        full_table=True,
    )
    assert request.limits == ExtractionLimits()


def test_extraction_result(
    table: TableReference,
    tmp_path: Path,
) -> None:
    result = ExtractionResult(
        table=table,
        path=tmp_path / "flights.parquet",
        row_count=100,
        columns=("flight_id", "origin"),
        size_bytes=4096,
        elapsed_seconds=1.5,
    )
    assert result.table == table
    assert result.row_count == 100
    assert result.columns == ("flight_id", "origin")
    assert result.size_bytes == 4096
    assert result.elapsed_seconds == 1.5
    assert result.path.suffix == ".parquet"


def test_empty_extraction_result(
    table: TableReference,
    tmp_path: Path,
) -> None:
    result = ExtractionResult(
        table=table,
        path=tmp_path / "flights.parquet",
        row_count=0,
        columns=("flight_id",),
        size_bytes=0,
        elapsed_seconds=0,
    )
    assert result.row_count == 0


@pytest.mark.parametrize(
    "field",
    ["row_count", "size_bytes", "elapsed_seconds"],
)
def test_negative_extraction_result(
    table: TableReference,
    tmp_path: Path,
    field: str,
) -> None:
    result = ExtractionResult(
        table=table,
        path=tmp_path / "flights.parquet",
        row_count=100,
        columns=("flight_id",),
        size_bytes=4096,
        elapsed_seconds=1.0,
    )
    with pytest.raises(ValueError):
        replace(result, **{field: -1})


@pytest.mark.parametrize(
    "name",
    [
        "batch_size",
        "max_rows_per_table",
        "max_total_rows",
        "max_total_bytes",
        "max_concurrent_tables",
        "timeout_seconds",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5, float("nan")])
def test_limits_must_be_positive_integers(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        ExtractionLimits(**{name: cast(int, value)})


@pytest.mark.parametrize("value", ["false", 1, None])
def test_full_table_requires_explicit_boolean_permission(value: object) -> None:
    with pytest.raises(ValueError, match="boolean"):
        ExtractionRequest(TableReference("t"), full_table=cast(bool, value))

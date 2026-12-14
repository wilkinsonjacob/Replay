import pytest

from replay.connectors.exceptions import (
    ConnectionError,
    ConnectorClosedError,
    ConnectorError,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
    ExtractionTimeoutError,
    TableNotFoundError,
)
from replay.connectors.models import TableReference
from replay.exceptions import ReplayError


@pytest.mark.parametrize(
    "error_type",
    [
        ConnectorError,
        ConnectionError,
        ConnectorClosedError,
        ExtractionError,
        ExtractionLimitError,
        ExtractionCancelledError,
        ExtractionTimeoutError,
        TableNotFoundError,
    ],
)
def test_replay_error_hierarchy(
    error_type: type[Exception],
) -> None:
    assert issubclass(error_type, ReplayError)


@pytest.mark.parametrize(
    "error_type",
    [
        ExtractionLimitError,
        ExtractionCancelledError,
        ExtractionTimeoutError,
    ],
)
def test_extraction_error_hierarchy(
    error_type: type[Exception],
) -> None:
    assert issubclass(error_type, ExtractionError)


def test_extraction_limit_error() -> None:
    error = ExtractionLimitError(
        limit="max_rows_per_table",
        maximum=1000,
        actual=1001,
    )
    assert error.limit == "max_rows_per_table"
    assert error.maximum == 1000
    assert error.actual == 1001
    assert "1,001 > 1,000" in str(error)


def test_table_not_found_error() -> None:
    table = TableReference("flights", "operations")
    error = TableNotFoundError(table)
    assert error.table == table
    assert "operations.flights" in str(error)


def test_unqualified_table_not_found_error() -> None:
    table = TableReference("flights")
    error = TableNotFoundError(table)
    assert error.table == table
    assert "flights" in str(error)


def test_connector_error_caught_as_replay_error() -> None:
    with pytest.raises(ReplayError):
        raise ConnectionError("Connection failed")


def test_extraction_cancelled_error() -> None:
    error = ExtractionCancelledError("Cancelled")
    assert str(error) == "Cancelled"

from datetime import date

import pytest

from replay.connectors.exceptions import (
    ConnectorConfigurationError,
)
from replay.connectors.models import (
    DateWindow,
    ExtractionRequest,
    TableReference,
)
from replay.connectors.predicates import build_extraction_query, validate_predicate


@pytest.mark.parametrize("condition", ["1 = 1", "id > 0 OR (1 = 1)", "TRUE"])
def test_reject_constant_filters(condition: str) -> None:
    with pytest.raises(ConnectorConfigurationError):
        validate_predicate(condition)


def test_extraction_query() -> None:
    request = ExtractionRequest(
        TableReference('flight"s', "ops"),
        date_column="day",
        date_window=DateWindow(date(2026, 1, 1), date(2026, 1, 2)),
        predicate="id > 2",
    )
    result = build_extraction_query(request)
    assert (
        result.sql
        == 'SELECT * FROM "ops"."flight""s" WHERE "day" >= ? AND "day" < ? AND (id > 2)'
    )
    assert result.parameters == (date(2026, 1, 1), date(2026, 1, 3))
    for value in ("id > 1; DELETE FROM t", "id IN (SELECT id FROM t)", "random() > 0"):
        with pytest.raises(ConnectorConfigurationError):
            validate_predicate(value)

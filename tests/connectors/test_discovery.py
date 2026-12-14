import pytest

from replay.connectors.discovery import discover_sources
from replay.connectors.models import (
    TableReference,
)
from replay.exceptions import UnsupportedSQLError


def test_discovery_and_restrictions() -> None:
    assert discover_sources(
        "select * from ops.flights f join ref.airports a on f.id=a.id join ops.flights g on g.id=f.id"
    ) == (TableReference("flights", "ops"), TableReference("airports", "ref"))
    assert discover_sources("select * from flights", default_schema="ops") == (
        TableReference("flights", "ops"),
    )
    with pytest.raises(UnsupportedSQLError):
        discover_sources("with recursive x as (select * from x) select * from x")


def test_cte_sources() -> None:
    sql = """WITH x AS (SELECT * FROM flights),
        y AS (SELECT * FROM X JOIN ref.x r ON X.id = r.id)
        SELECT * FROM y"""
    assert discover_sources(sql, default_schema="ops") == (
        TableReference("flights", "ops"),
        TableReference("x", "ref"),
    )


def test_script_discovery() -> None:
    sql = """
       CREATE VOLATILE TABLE v AS (SELECT * FROM ops.flights) WITH DATA ON COMMIT PRESERVE ROWS;
       WITH RECURSIVE path(id) AS (
           SELECT id FROM v UNION ALL
           SELECT r.id FROM ref.routes r JOIN path p ON r.parent=p.id
       )
       SELECT * FROM path WHERE id IN (SELECT id FROM ref.v)
       UNION SELECT id FROM ops.flights
    """
    assert discover_sources(sql) == (
        TableReference("flights", "ops"),
        TableReference("routes", "ref"),
        TableReference("v", "ref"),
    )

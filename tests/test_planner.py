from collections.abc import Iterator

import pytest
from sqlglot import exp

from replay.engine import Engine
from replay.exceptions import (
    InvalidSQLError,
    UnsupportedSQLError,
)
from replay.models import Operation, Stage
from replay.planner import Planner

# ── Parsing ──────────────────────────────────────────


def test_parse_select() -> None:
    planner = Planner()
    result = planner.parse("SELECT * FROM flights")
    assert isinstance(result, exp.Select)


def test_parse_table() -> None:
    planner = Planner()
    result = planner.parse("SELECT * FROM flights")
    table = result.find(exp.Table)
    assert table is not None
    assert table.name == "flights"


def test_parse_where() -> None:
    planner = Planner()
    result = planner.parse("SELECT * FROM flights WHERE passengers > 150")
    assert result.args.get("where") is not None


def test_parse_join() -> None:
    planner = Planner()
    result = planner.parse("""
       SELECT *
       FROM flights f
       LEFT JOIN airports a
           ON f.origin = a.airport_code
   """)
    joins = list(result.find_all(exp.Join))
    assert len(joins) == 1


@pytest.mark.parametrize("sql", ["", " ", "\n\t"])
def test_parse_empty_sql(sql: str) -> None:
    planner = Planner()
    with pytest.raises(InvalidSQLError):
        planner.parse(sql)


def test_parse_invalid_sql() -> None:
    planner = Planner()
    with pytest.raises(InvalidSQLError):
        planner.parse("SELECT * FROM (")


def test_parse_multiple_statements() -> None:
    planner = Planner()
    with pytest.raises(UnsupportedSQLError):
        planner.parse("SELECT 1; SELECT 2;")


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO flights VALUES (1)",
        "DELETE FROM flights",
        "UPDATE flights SET passengers = 0",
        "CREATE TABLE flights (id INTEGER)",
        "DROP TABLE flights",
    ],
)
def test_parse_unsupported_statement(sql: str) -> None:
    planner = Planner()
    with pytest.raises(UnsupportedSQLError):
        planner.parse(sql)


def test_parse_trailing_semicolon() -> None:
    planner = Planner()
    result = planner.parse("SELECT * FROM flights;")
    assert isinstance(result, exp.Select)


# ── SCAN stages ──────────────────────────────────────


def test_plan_scan() -> None:
    stages = Planner().plan("SELECT * FROM flights")
    assert len(stages) == 1
    stage = stages[0]
    assert stage.id == 1
    assert stage.operation == Operation.SCAN
    assert stage.name == "Scan flights"
    assert stage.sql == "SELECT * FROM flights"
    assert stage.output_table == "stage_01"


def test_plan_scan_with_alias() -> None:
    stages = Planner().plan("SELECT * FROM flights AS f")
    assert stages[0].sql == "SELECT * FROM flights AS f"


def test_plan_scan_quoted_table() -> None:
    stages = Planner().plan('SELECT * FROM "flights"')
    assert stages[0].sql == 'SELECT * FROM "flights"'


def test_plan_scan_trailing_semicolon() -> None:
    stages = Planner().plan("SELECT * FROM flights;")
    assert stages[0].sql == "SELECT * FROM flights"


# ── Source validation ────────────────────────────────


def test_plan_missing_from() -> None:
    with pytest.raises(
        UnsupportedSQLError,
        match="FROM clause",
    ):
        Planner().plan("SELECT 42")


def test_plan_subquery_source() -> None:
    sql = "SELECT * FROM (SELECT * FROM flights) AS f"
    assert Planner().plan(sql)[-1].sql == sql
    assert Planner().sources(sql) == ("flights",)


def test_plan_table_function() -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan("SELECT * FROM range(10)")


def test_teradata_sources_and_plan() -> None:
    sql = "SELECT SUBSTR(f.origin, 1, 2) AS code FROM ops.flights f JOIN ref.airports a ON f.origin = a.code"
    planner = Planner()
    assert planner.sources(sql, dialect="teradata") == ("ops.flights", "ref.airports")
    assert "SUBSTRING(f.origin" in planner.plan(sql, dialect="teradata")[-1].sql


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM t",
        "SELECT * FROM t; DROP TABLE u",
        "SELECT TOP 2 * FROM t",
        "SELECT ZEROIFNULL(a,b) FROM t",
        "SELECT unknown_func(a) FROM t",
        "SELECT a (FORMAT '999') FROM t",
        "SELECT a / b FROM t",
        "SELECT ADD_MONTHS(d,1) FROM t",
    ],
)
def test_unsupported_teradata(sql: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(sql, dialect="teradata")


def test_plan_qualified_table() -> None:
    sql = "SELECT * FROM operations.flights"
    assert Planner().sources(sql) == ("operations.flights",)
    assert "operations.flights" in Planner().plan(sql)[0].sql


# ── Unsupported features ─────────────────────────────


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM flights LIMIT 10",
    ],
)
def test_plan_unsupported_features(sql: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(sql)


def test_plan_inner_join() -> None:
    stages = Planner().plan("""
        SELECT *
        FROM flights AS f
        INNER JOIN airports AS a
            ON f.origin = a.airport_code
    """)

    assert len(stages) == 2
    assert stages[0].operation == Operation.SCAN
    assert stages[1].operation == Operation.JOIN
    assert stages[1].id == 2
    assert stages[1].name == "Join airports"
    assert stages[1].output_table == "stage_02"
    assert stages[1].sql == (
        "SELECT * FROM flights AS f "
        "INNER JOIN airports AS a "
        "ON f.origin = a.airport_code"
    )


def test_plan_left_join() -> None:
    stages = Planner().plan("""
        SELECT *
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
    """)

    assert len(stages) == 2
    assert stages[1].operation == Operation.JOIN
    assert stages[1].sql == (
        "SELECT * FROM flights AS f "
        "LEFT JOIN airports AS a "
        "ON f.origin = a.airport_code"
    )


def test_plan_implicit_inner_join() -> None:
    stages = Planner().plan("""
        SELECT *
        FROM flights
        JOIN airports
            ON flights.origin = airports.airport_code
    """)

    assert len(stages) == 2
    assert stages[1].operation == Operation.JOIN


def test_plan_left_outer_join() -> None:
    stages = Planner().plan("""
        SELECT *
        FROM flights
        LEFT OUTER JOIN airports
            ON flights.origin = airports.airport_code
    """)

    assert len(stages) == 2
    assert stages[1].operation == Operation.JOIN


def test_plan_multiple_joins() -> None:
    stages = Planner().plan("""
        SELECT *
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        INNER JOIN regions AS r
            ON a.region = r.name
    """)

    assert len(stages) == 3
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.JOIN,
    ]
    assert [stage.id for stage in stages] == [1, 2, 3]
    assert [stage.output_table for stage in stages] == [
        "stage_01",
        "stage_02",
        "stage_03",
    ]
    assert stages[1].name == "Join airports"
    assert stages[2].name == "Join regions"
    assert "JOIN regions" not in stages[1].sql
    assert "JOIN airports" in stages[2].sql
    assert "JOIN regions" in stages[2].sql


@pytest.mark.parametrize(
    "join",
    [
        "RIGHT JOIN airports ON TRUE",
        "FULL JOIN airports ON TRUE",
        "FULL OUTER JOIN airports ON TRUE",
        "CROSS JOIN airports",
        "NATURAL JOIN airports",
        "JOIN airports USING (origin)",
        "SEMI JOIN airports ON TRUE",
        "ANTI JOIN airports ON TRUE",
        "ASOF JOIN airports ON TRUE",
    ],
)
def test_plan_unsupported_join(join: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(f"SELECT * FROM flights {join}")


def test_plan_join_without_condition() -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan("SELECT * FROM flights JOIN airports")


def test_plan_join_subquery() -> None:
    sql = "SELECT * FROM flights JOIN (SELECT * FROM airports) AS a ON TRUE"
    assert Planner().plan(sql)[-1].operation == Operation.JOIN
    assert Planner().sources(sql) == ("flights", "airports")


def test_plan_join_table_function() -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan("""
            SELECT *
            FROM flights
            JOIN range(10) AS r
                ON TRUE
        """)


def test_plan_join_qualified_table() -> None:
    sql = """
            SELECT *
            FROM flights
            JOIN operations.airports
                ON TRUE
        """
    assert Planner().sources(sql) == ("flights", "operations.airports")
    assert "operations.airports" in Planner().plan(sql)[1].sql


def test_plan_join_preserves_aliases() -> None:
    stages = Planner().plan("""
        SELECT *
        FROM flights AS f
        JOIN airports AS a
            ON f.origin = a.airport_code
    """)

    assert stages[0].sql == "SELECT * FROM flights AS f"
    assert "airports AS a" in stages[1].sql
    assert "f.origin = a.airport_code" in stages[1].sql


def test_plan_self_join() -> None:
    stages = Planner().plan("""
        SELECT *
        FROM flights AS f1
        JOIN flights AS f2
            ON f1.origin = f2.origin
    """)

    assert len(stages) == 2
    assert stages[1].name == "Join flights"
    assert "flights AS f1" in stages[1].sql
    assert "flights AS f2" in stages[1].sql


def test_plan_join_execution() -> None:
    stages = Planner().plan("""
       SELECT *
       FROM flights AS f
       LEFT JOIN airports AS a
           ON f.origin = a.airport_code
   """)

    with Engine() as engine:
        engine.execute("""
           CREATE TABLE flights AS
           SELECT * FROM (
               VALUES
                   (1001, 'ATL', 180),
                   (1002, 'ATL', 150),
                   (1003, 'JFK', 200),
                   (1004, 'LAX', 175)
           ) AS t(flight_id, origin, passengers)
       """)

        engine.execute("""
           CREATE TABLE airports AS
           SELECT * FROM (
               VALUES
                   ('ATL', 'Southeast'),
                   ('ATL', 'South'),
                   ('JFK', 'Northeast'),
                   ('LAX', 'West')
           ) AS t(airport_code, region)
       """)

        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )

        assert engine.count("stage_01") == 4
        assert engine.count("stage_02") == 6
        assert engine.columns("stage_02") == [
            "flight_id",
            "origin",
            "passengers",
            "airport_code",
            "region",
        ]

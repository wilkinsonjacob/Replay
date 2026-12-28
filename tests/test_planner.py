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


# ── FILTER stages ────────────────────────────────────


def test_plan_filter() -> None:
    stages = Planner().plan("SELECT * FROM flights WHERE passengers > 150")
    assert len(stages) == 2
    assert stages[0].operation == Operation.SCAN
    stage = stages[1]
    assert stage.id == 2
    assert stage.operation == Operation.FILTER
    assert stage.name == "Filter rows"
    assert stage.output_table == "stage_02"
    assert stage.sql == ("SELECT * FROM flights WHERE passengers > 150")


def test_plan_filter_with_alias() -> None:
    stages = Planner().plan("""
       SELECT *
       FROM flights AS f
       WHERE f.passengers > 150
   """)
    assert stages[0].sql == "SELECT * FROM flights AS f"
    assert stages[1].sql == ("SELECT * FROM flights AS f WHERE f.passengers > 150")


def test_plan_without_filter() -> None:
    stages = Planner().plan("SELECT * FROM flights")
    assert len(stages) == 1
    assert stages[0].operation == Operation.SCAN


@pytest.mark.parametrize(
    "condition",
    [
        "passengers > 150",
        "passengers >= 150",
        "passengers < 200",
        "passengers <= 200",
        "passengers = 180",
        "passengers <> 180",
        "passengers > 150 AND origin = 'ATL'",
        "passengers > 150 OR origin = 'ATL'",
        "NOT (passengers > 150)",
        "passengers BETWEEN 150 AND 200",
        "origin IN ('ATL', 'JFK')",
        "origin NOT IN ('ATL', 'JFK')",
        "origin LIKE 'A%'",
        "origin IS NULL",
        "origin IS NOT NULL",
        "(passengers > 150 OR origin = 'ATL') AND passengers < 200",
    ],
)
def test_plan_filter_predicates(condition: str) -> None:
    planner = Planner()
    sql = f"SELECT * FROM flights WHERE {condition}"
    stages = planner.plan(sql)
    assert len(stages) == 2
    assert stages[1].operation == Operation.FILTER
    assert planner.parse(stages[1].sql) == planner.parse(sql)


def test_plan_filter_after_join() -> None:
    stages = Planner().plan("""
       SELECT *
       FROM flights AS f
       LEFT JOIN airports AS a
           ON f.origin = a.airport_code
       WHERE f.passengers > 150
   """)
    assert len(stages) == 3
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.FILTER,
    ]
    assert stages[2].id == 3
    assert stages[2].output_table == "stage_03"
    assert "WHERE" not in stages[1].sql
    assert "LEFT JOIN airports AS a" in stages[2].sql
    assert "WHERE f.passengers > 150" in stages[2].sql


def test_plan_filter_after_multiple_joins() -> None:
    stages = Planner().plan("""
       SELECT *
       FROM flights AS f
       JOIN airports AS a
           ON f.origin = a.airport_code
       JOIN regions AS r
           ON a.region = r.name
       WHERE f.passengers > 150
   """)
    assert len(stages) == 4
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.JOIN,
        Operation.FILTER,
    ]
    assert stages[3].id == 4
    assert stages[3].output_table == "stage_04"
    assert "JOIN airports" in stages[3].sql
    assert "JOIN regions" in stages[3].sql
    assert "WHERE f.passengers > 150" in stages[3].sql


@pytest.mark.parametrize(
    "condition",
    [
        "passengers > AVG(passengers)",
        "ROW_NUMBER() OVER (ORDER BY passengers) = 1",
    ],
)
def test_plan_unsupported_filter(condition: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(f"SELECT * FROM flights WHERE {condition}")


def test_plan_filter_execution() -> None:
    stages = Planner().plan("SELECT * FROM flights WHERE passengers > 150")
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
        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )
        assert engine.count("stage_01") == 4
        assert engine.count("stage_02") == 3
        assert sorted(engine.preview("stage_02")) == [
            (1001, "ATL", 180),
            (1003, "JFK", 200),
            (1004, "LAX", 175),
        ]


def test_plan_filter_removes_all_rows() -> None:
    stages = Planner().plan("SELECT * FROM flights WHERE passengers > 1000")
    with Engine() as engine:
        engine.execute("""
           CREATE TABLE flights AS
           SELECT * FROM (
               VALUES
                   (1001, 180),
                   (1002, 150)
           ) AS t(flight_id, passengers)
       """)
        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )
        assert engine.count("stage_01") == 2
        assert engine.count("stage_02") == 0
        assert engine.preview("stage_02") == []
        assert engine.columns("stage_02") == [
            "flight_id",
            "passengers",
        ]


# ── AGGREGATE stages ────────────────────────────────


def test_plan_aggregate() -> None:
    stages = Planner().plan("""
        SELECT origin, SUM(passengers) AS total
        FROM flights
        GROUP BY origin
    """)

    assert len(stages) == 2
    assert stages[0].operation == Operation.SCAN

    stage = stages[1]

    assert stage.id == 2
    assert stage.operation == Operation.AGGREGATE
    assert stage.name == "Aggregate rows"
    assert stage.output_table == "stage_02"
    assert stage.sql == (
        "SELECT origin, SUM(passengers) AS total FROM flights GROUP BY origin"
    )


def test_plan_global_aggregate() -> None:
    stages = Planner().plan("SELECT COUNT(*) FROM flights")

    assert len(stages) == 2
    assert stages[1].operation == Operation.AGGREGATE
    assert stages[1].sql == "SELECT COUNT(*) FROM flights"


def test_plan_group_without_aggregate() -> None:
    stages = Planner().plan("SELECT origin FROM flights GROUP BY origin")

    assert len(stages) == 2
    assert stages[1].operation == Operation.AGGREGATE


def test_plan_multiple_group_columns() -> None:
    stages = Planner().plan("""
        SELECT origin, destination, COUNT(*) AS flights
        FROM flights
        GROUP BY origin, destination
    """)

    assert len(stages) == 2
    assert stages[1].operation == Operation.AGGREGATE
    assert "GROUP BY origin, destination" in stages[1].sql


@pytest.mark.parametrize(
    "expression",
    [
        "COUNT(*)",
        "COUNT(passengers)",
        "SUM(passengers)",
        "AVG(passengers)",
        "MIN(passengers)",
        "MAX(passengers)",
        "SUM(passengers) AS total",
        "AVG(passengers) AS average",
        "SUM(passengers) + COUNT(*)",
    ],
)
def test_plan_aggregate_functions(expression: str) -> None:
    planner = Planner()
    sql = f"SELECT {expression} FROM flights"
    stages = planner.plan(sql)

    assert len(stages) == 2
    assert stages[1].operation == Operation.AGGREGATE
    assert planner.parse(stages[1].sql) == planner.parse(sql)


def test_plan_multiple_aggregates() -> None:
    stages = Planner().plan("""
        SELECT
            origin,
            COUNT(*) AS flights,
            SUM(passengers) AS total,
            AVG(passengers) AS average,
            MIN(passengers) AS minimum,
            MAX(passengers) AS maximum
        FROM flights
        GROUP BY origin
    """)

    assert len(stages) == 2
    assert stages[1].operation == Operation.AGGREGATE


def test_plan_aggregate_after_filter() -> None:
    stages = Planner().plan("""
        SELECT origin, SUM(passengers) AS total
        FROM flights
        WHERE passengers > 150
        GROUP BY origin
    """)

    assert len(stages) == 3
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.FILTER,
        Operation.AGGREGATE,
    ]

    assert "GROUP BY" not in stages[1].sql
    assert "WHERE passengers > 150" in stages[2].sql
    assert "GROUP BY origin" in stages[2].sql


def test_plan_aggregate_after_join() -> None:
    stages = Planner().plan("""
        SELECT f.origin, SUM(f.passengers) AS total
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        GROUP BY f.origin
    """)

    assert len(stages) == 3
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.AGGREGATE,
    ]
    assert "LEFT JOIN airports AS a" in stages[2].sql
    assert "GROUP BY f.origin" in stages[2].sql


def test_plan_aggregate_after_join_and_filter() -> None:
    stages = Planner().plan("""
        SELECT f.origin, SUM(f.passengers) AS total
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
        GROUP BY f.origin
    """)

    assert len(stages) == 4
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.FILTER,
        Operation.AGGREGATE,
    ]
    assert [stage.id for stage in stages] == [1, 2, 3, 4]
    assert stages[3].output_table == "stage_04"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT MEDIAN(passengers) FROM flights",
        "SELECT STDDEV(passengers) FROM flights",
        "SELECT ARRAY_AGG(origin) FROM flights",
        """
        SELECT origin, COUNT(*)
        FROM flights
        GROUP BY ROLLUP(origin)
        """,
        """
        SELECT origin, COUNT(*)
        FROM flights
        GROUP BY CUBE(origin)
        """,
        """
        SELECT origin, COUNT(*)
        FROM flights
        GROUP BY GROUPING SETS ((origin), ())
        """,
        """
        SELECT COUNT(*) FILTER (WHERE passengers > 150)
        FROM flights
        """,
    ],
)
def test_plan_unsupported_aggregation(sql: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(sql)


def test_plan_aggregate_execution() -> None:
    stages = Planner().plan("""
        SELECT
            origin,
            SUM(passengers) AS total,
            COUNT(*) AS flights
        FROM flights
        GROUP BY origin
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

        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )

        assert engine.count("stage_01") == 4
        assert engine.count("stage_02") == 3
        assert engine.columns("stage_02") == [
            "origin",
            "total",
            "flights",
        ]
        assert sorted(engine.preview("stage_02")) == [
            ("ATL", 330, 2),
            ("JFK", 200, 1),
            ("LAX", 175, 1),
        ]


def test_plan_global_aggregate_execution() -> None:
    stages = Planner().plan("""
        SELECT
            COUNT(*) AS flights,
            SUM(passengers) AS total
        FROM flights
    """)

    with Engine() as engine:
        engine.execute("""
            CREATE TABLE flights AS
            SELECT * FROM (
                VALUES (180), (150), (200), (175)
            ) AS t(passengers)
        """)

        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )

        assert engine.count("stage_01") == 4
        assert engine.count("stage_02") == 1
        assert engine.preview("stage_02") == [
            (4, 705),
        ]


def test_plan_aggregate_empty_input() -> None:
    stages = Planner().plan("""
        SELECT
            COUNT(*) AS flights,
            SUM(passengers) AS total
        FROM flights
        WHERE passengers > 1000
    """)

    with Engine() as engine:
        engine.execute("""
            CREATE TABLE flights AS
            SELECT * FROM (
                VALUES (180), (150)
            ) AS t(passengers)
        """)

        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )

        assert engine.count("stage_01") == 2
        assert engine.count("stage_02") == 0
        assert engine.count("stage_03") == 1
        assert engine.preview("stage_03") == [
            (0, None),
        ]


# ── PROJECT stages ───────────────────────────────────


def test_plan_project() -> None:
    stages = Planner().plan("SELECT origin FROM flights")

    assert len(stages) == 2
    assert stages[0].operation == Operation.SCAN

    stage = stages[1]

    assert stage.id == 2
    assert stage.operation == Operation.PROJECT
    assert stage.name == "Project columns"
    assert stage.output_table == "stage_02"
    assert stage.sql == "SELECT origin FROM flights"


def test_plan_project_multiple_columns() -> None:
    stages = Planner().plan("SELECT flight_id, origin, passengers FROM flights")

    assert len(stages) == 2
    assert stages[1].operation == Operation.PROJECT
    assert stages[1].sql == ("SELECT flight_id, origin, passengers FROM flights")


def test_plan_project_column_alias() -> None:
    stages = Planner().plan("SELECT origin AS airport FROM flights")

    assert len(stages) == 2
    assert stages[1].sql == ("SELECT origin AS airport FROM flights")


def test_plan_project_qualified_column() -> None:
    stages = Planner().plan("SELECT f.origin FROM flights AS f")

    assert len(stages) == 2
    assert stages[1].operation == Operation.PROJECT
    assert stages[1].sql == ("SELECT f.origin FROM flights AS f")


def test_plan_project_qualified_wildcard() -> None:
    stages = Planner().plan("SELECT f.* FROM flights AS f")

    assert len(stages) == 2
    assert stages[1].operation == Operation.PROJECT


@pytest.mark.parametrize(
    "expression",
    [
        "passengers * 2",
        "passengers + 10",
        "passengers - 10",
        "passengers / 2",
        "passengers * 2 AS adjusted",
        "UPPER(origin)",
        "LOWER(origin)",
        "LENGTH(origin)",
        "COALESCE(passengers, 0)",
        "CAST(passengers AS VARCHAR)",
        "42 AS constant",
        "'ATL' AS airport",
        "NULL AS missing",
        "CASE WHEN passengers > 150 THEN 1 ELSE 0 END",
    ],
)
def test_plan_project_expressions(expression: str) -> None:
    planner = Planner()
    sql = f"SELECT {expression} FROM flights"
    stages = planner.plan(sql)

    assert len(stages) == 2
    assert stages[1].operation == Operation.PROJECT
    assert planner.parse(stages[1].sql) == planner.parse(sql)


def test_plan_project_after_filter() -> None:
    stages = Planner().plan("""
        SELECT origin
        FROM flights
        WHERE passengers > 150
    """)

    assert len(stages) == 3
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.FILTER,
        Operation.PROJECT,
    ]
    assert stages[2].sql == ("SELECT origin FROM flights WHERE passengers > 150")


def test_plan_project_after_join() -> None:
    stages = Planner().plan("""
        SELECT f.origin, a.region
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
    """)

    assert len(stages) == 3
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.PROJECT,
    ]
    assert "SELECT f.origin, a.region" in stages[2].sql
    assert "LEFT JOIN airports AS a" in stages[2].sql


def test_plan_project_after_join_and_filter() -> None:
    stages = Planner().plan("""
        SELECT f.origin, a.region
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
    """)

    assert len(stages) == 4
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.FILTER,
        Operation.PROJECT,
    ]
    assert [stage.id for stage in stages] == [1, 2, 3, 4]
    assert stages[3].output_table == "stage_04"


def test_plan_no_project_for_wildcard() -> None:
    stages = Planner().plan("SELECT * FROM flights")

    assert len(stages) == 1
    assert stages[0].operation == Operation.SCAN


def test_plan_no_project_after_aggregate() -> None:
    stages = Planner().plan("""
        SELECT origin, SUM(passengers) AS total
        FROM flights
        GROUP BY origin
    """)

    assert len(stages) == 2
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.AGGREGATE,
    ]


def test_plan_no_project_after_global_aggregate() -> None:
    stages = Planner().plan("SELECT COUNT(*) FROM flights")

    assert len(stages) == 2
    assert stages[1].operation == Operation.AGGREGATE


@pytest.mark.parametrize(
    "sql",
    [
        """
        SELECT UNNEST([1, 2, 3])
        FROM flights
        """,
        """
        SELECT * EXCLUDE (passengers)
        FROM flights
        """,
        """
        SELECT * REPLACE (0 AS passengers)
        FROM flights
        """,
    ],
)
def test_plan_unsupported_projection(sql: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(sql)


def test_plan_project_execution() -> None:
    stages = Planner().plan("""
        SELECT
            flight_id,
            passengers * 2 AS adjusted
        FROM flights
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

        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )

        assert engine.count("stage_01") == 4
        assert engine.count("stage_02") == 4
        assert engine.columns("stage_01") == [
            "flight_id",
            "origin",
            "passengers",
        ]
        assert engine.columns("stage_02") == [
            "flight_id",
            "adjusted",
        ]
        assert sorted(engine.preview("stage_02")) == [
            (1001, 360),
            (1002, 300),
            (1003, 400),
            (1004, 350),
        ]


def test_plan_project_after_filter_execution() -> None:
    stages = Planner().plan("""
        SELECT origin, passengers * 2 AS adjusted
        FROM flights
        WHERE passengers > 150
    """)

    with Engine() as engine:
        engine.execute("""
            CREATE TABLE flights AS
            SELECT * FROM (
                VALUES
                    ('ATL', 180),
                    ('ATL', 150),
                    ('JFK', 200),
                    ('LAX', 175)
            ) AS t(origin, passengers)
        """)

        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )

        assert engine.count("stage_01") == 4
        assert engine.count("stage_02") == 3
        assert engine.count("stage_03") == 3
        assert engine.columns("stage_03") == [
            "origin",
            "adjusted",
        ]
        assert sorted(engine.preview("stage_03")) == [
            ("ATL", 360),
            ("JFK", 400),
            ("LAX", 350),
        ]


def test_plan_project_empty_input() -> None:
    stages = Planner().plan("""
        SELECT passengers * 2 AS adjusted
        FROM flights
        WHERE passengers > 1000
    """)

    with Engine() as engine:
        engine.execute("""
            CREATE TABLE flights AS
            SELECT * FROM (
                VALUES (180), (150)
            ) AS t(passengers)
        """)

        for stage in stages:
            engine.materialize(
                stage.output_table,
                stage.sql,
            )

        assert engine.count("stage_01") == 2
        assert engine.count("stage_02") == 0
        assert engine.count("stage_03") == 0
        assert engine.columns("stage_03") == [
            "adjusted",
        ]
        assert engine.preview("stage_03") == []


# ── Comprehensive validation ────────────────────────


def test_parse_unterminated_string() -> None:
    with pytest.raises(InvalidSQLError):
        Planner().parse("SELECT 'unterminated FROM flights")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM flights LIMIT 10",
        "SELECT * FROM flights OFFSET 5",
        "SELECT * FROM flights LIMIT 10 OFFSET 5",
    ],
)
def test_plan_unsupported_structure(sql: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(sql)


@pytest.mark.parametrize(
    "expression",
    [
        "RANDOM()",
        "UUID()",
        "NOW()",
        "CURRENT_TIMESTAMP",
        "CURRENT_DATE",
        "CURRENT_TIME",
        "NEXTVAL('sequence')",
    ],
)
def test_plan_nondeterministic_function(
    expression: str,
) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(f"SELECT {expression} FROM flights")


@pytest.mark.parametrize(
    "sql",
    [
        """
        SELECT *
        FROM flights
        WHERE RANDOM() > 0.5
        """,
        """
        SELECT *
        FROM flights
        JOIN airports
            ON RANDOM() > 0.5
        """,
        """
        SELECT SUM(RANDOM())
        FROM flights
        """,
        """
        SELECT RANDOM(), COUNT(*)
        FROM flights
        GROUP BY RANDOM()
        """,
        """
        SELECT passengers + RANDOM()
        FROM flights
        """,
        """
        SELECT unknown_function(passengers)
        FROM flights
        """,
    ],
)
def test_plan_unsupported_function_locations(
    sql: str,
) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(sql)


@pytest.mark.parametrize(
    "expression",
    [
        "UPPER(origin)",
        "LOWER(origin)",
        "LENGTH(origin)",
        "TRIM(origin)",
        "SUBSTRING(origin, 1, 2)",
        "CONCAT(origin, ' Airport')",
        "REPLACE(origin, 'A', 'B')",
        "ABS(passengers)",
        "ROUND(passengers, 0)",
        "CEIL(passengers)",
        "FLOOR(passengers)",
        "SQRT(passengers)",
        "POWER(passengers, 2)",
        "COALESCE(passengers, 0)",
        "NULLIF(passengers, 0)",
        "CAST(passengers AS VARCHAR)",
        "TRY_CAST(origin AS INTEGER)",
        "CASE WHEN passengers > 150 THEN 1 ELSE 0 END",
    ],
)
def test_plan_supported_function(
    expression: str,
) -> None:
    stages = Planner().plan(f"SELECT {expression} FROM flights")

    assert len(stages) == 2
    assert stages[1].operation == Operation.PROJECT


def test_plan_nested_supported_functions() -> None:
    stages = Planner().plan("""
        SELECT UPPER(TRIM(origin)) AS airport
        FROM flights
    """)

    assert len(stages) == 2
    assert stages[1].operation == Operation.PROJECT


def test_plan_nested_unsupported_function() -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan("""
            SELECT ABS(RANDOM())
            FROM flights
        """)


def test_plan_aggregate_wildcard_modifier() -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan("""
            SELECT * EXCLUDE (passengers), COUNT(*)
            FROM flights
            GROUP BY origin
        """)


def test_plan_aggregate_with_unnest() -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan("""
            SELECT UNNEST([1, 2, 3]), COUNT(*)
            FROM flights
        """)


@pytest.fixture
def flight_engine() -> Iterator[Engine]:
    with Engine() as engine:
        engine.execute("""
            CREATE TABLE flights AS
            SELECT * FROM (
                VALUES
                    (1001, 'ATL', 180),
                    (1002, 'ATL', 150),
                    (1003, 'JFK', 200),
                    (1004, 'LAX', 175),
                    (1005, 'ORD', NULL),
                    (1006, 'MIA', 120)
            ) AS t(flight_id, origin, passengers)
        """)

        engine.execute("""
            CREATE TABLE airports AS
            SELECT * FROM (
                VALUES
                    ('ATL', 'Southeast'),
                    ('ATL', 'South'),
                    ('JFK', 'Northeast'),
                    ('LAX', 'West'),
                    ('ORD', 'Midwest')
            ) AS t(airport_code, region)
        """)

        yield engine


def _execute_plan(
    engine: Engine,
    sql: str,
) -> tuple[Stage, ...]:
    stages = Planner().plan(sql)
    for stage in stages:
        engine.materialize(
            stage.output_table,
            stage.sql,
        )

    return stages


def test_complete_aggregate_pipeline(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT
            f.origin,
            SUM(f.passengers) AS total,
            COUNT(*) AS flights
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
        GROUP BY f.origin
        """,
    )

    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.FILTER,
        Operation.AGGREGATE,
    ]
    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 8, 4, 3]
    assert flight_engine.columns("stage_04") == [
        "origin",
        "total",
        "flights",
    ]
    assert sorted(flight_engine.preview("stage_04")) == [
        ("ATL", 360, 2),
        ("JFK", 200, 1),
        ("LAX", 175, 1),
    ]


def test_complete_projection_pipeline(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT
            f.flight_id,
            f.origin,
            a.region,
            f.passengers * 2 AS adjusted
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
        """,
    )

    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.JOIN,
        Operation.FILTER,
        Operation.PROJECT,
    ]
    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 8, 4, 4]
    assert flight_engine.columns("stage_04") == [
        "flight_id",
        "origin",
        "region",
        "adjusted",
    ]
    assert sorted(flight_engine.preview("stage_04")) == [
        (1001, "ATL", "South", 360),
        (1001, "ATL", "Southeast", 360),
        (1003, "JFK", "Northeast", 400),
        (1004, "LAX", "West", 350),
    ]


def test_pipeline_duplicate_join_keys(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT *
        FROM flights AS f
        INNER JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.origin = 'ATL'
        """,
    )

    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 7, 4]
    assert flight_engine.count("stage_03") == 4


def test_pipeline_inner_join_unmatched(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT f.origin
        FROM flights AS f
        INNER JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.origin = 'MIA'
        """,
    )

    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 7, 0, 0]
    assert flight_engine.preview("stage_04") == []


def test_pipeline_left_join_unmatched(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT f.origin, a.region
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.origin = 'MIA'
        """,
    )

    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 8, 1, 1]
    assert flight_engine.preview("stage_04") == [
        ("MIA", None),
    ]


def test_pipeline_null_filter(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT origin, passengers
        FROM flights
        WHERE passengers IS NULL
        """,
    )

    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 1, 1]
    assert flight_engine.preview("stage_03") == [
        ("ORD", None),
    ]


def test_pipeline_null_comparison(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT *
        FROM flights
        WHERE passengers > 0
        """,
    )

    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 5]


def test_pipeline_null_aggregation(
    flight_engine: Engine,
) -> None:
    _execute_plan(
        flight_engine,
        """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(passengers) AS non_null_rows,
            SUM(passengers) AS total
        FROM flights
        """,
    )

    assert flight_engine.preview("stage_02") == [
        (6, 5, 825),
    ]


def test_pipeline_null_replacement(
    flight_engine: Engine,
) -> None:
    _execute_plan(
        flight_engine,
        """
        SELECT
            origin,
            COALESCE(passengers, 0) AS passengers
        FROM flights
        WHERE passengers IS NULL
        """,
    )

    assert flight_engine.preview("stage_03") == [
        ("ORD", 0),
    ]


def test_pipeline_empty_grouped_aggregation(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT origin, COUNT(*) AS flights
        FROM flights
        WHERE passengers > 1000
        GROUP BY origin
        """,
    )

    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 0, 0]
    assert flight_engine.columns("stage_03") == [
        "origin",
        "flights",
    ]
    assert flight_engine.preview("stage_03") == []


def test_pipeline_empty_global_aggregation(
    flight_engine: Engine,
) -> None:
    stages = _execute_plan(
        flight_engine,
        """
        SELECT
            COUNT(*) AS flights,
            SUM(passengers) AS total
        FROM flights
        WHERE passengers > 1000
        """,
    )

    assert [flight_engine.count(stage.output_table) for stage in stages] == [6, 0, 1]
    assert flight_engine.preview("stage_03") == [
        (0, None),
    ]


def test_pipeline_sequential_stage_ids() -> None:
    stages = Planner().plan("""
        SELECT f.origin, a.region
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
    """)

    assert [stage.id for stage in stages] == [1, 2, 3, 4]
    assert [stage.output_table for stage in stages] == [
        "stage_01",
        "stage_02",
        "stage_03",
        "stage_04",
    ]


def test_pipeline_repeatable_planning() -> None:
    planner = Planner()
    sql = """
        SELECT f.origin, SUM(f.passengers) AS total
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
        GROUP BY f.origin
    """

    first = planner.plan(sql)
    second = planner.plan(sql)

    assert first == second


def test_pipeline_planner_reuse() -> None:
    planner = Planner()
    first = planner.plan("""
        SELECT origin
        FROM flights
        WHERE passengers > 150
    """)

    second = planner.plan("""
        SELECT *
        FROM airports
    """)

    assert len(first) == 3
    assert len(second) == 1
    assert second[0].id == 1
    assert second[0].output_table == "stage_01"
    assert second[0].operation == Operation.SCAN
    assert second[0].sql == "SELECT * FROM airports"


def test_pipeline_intermediate_sql_preserved() -> None:
    stages = Planner().plan("""
        SELECT origin
        FROM flights
        WHERE passengers > 150
    """)

    assert stages[0].sql == ("SELECT * FROM flights")
    assert stages[1].sql == ("SELECT * FROM flights WHERE passengers > 150")
    assert stages[2].sql == ("SELECT origin FROM flights WHERE passengers > 150")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM flights",
        "SELECT origin FROM flights",
        "SELECT * FROM flights WHERE passengers > 150",
        """
        SELECT f.origin, a.region
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        """,
        """
        SELECT origin, SUM(passengers) AS total
        FROM flights
        GROUP BY origin
        """,
        """
        SELECT f.origin, SUM(f.passengers) AS total
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
        GROUP BY f.origin
        """,
    ],
)
def test_pipeline_final_ast_matches_original(
    sql: str,
) -> None:
    planner = Planner()
    stages = planner.plan(sql)

    assert planner.parse(stages[-1].sql) == planner.parse(sql)


# ── Execution equivalence ────────────────────────────


@pytest.mark.parametrize(
    "sql",
    [
        # SCAN
        "SELECT * FROM flights",
        # PROJECT
        "SELECT origin, passengers FROM flights",
        # FILTER
        """
        SELECT *
        FROM flights
        WHERE passengers > 150
        """,
        # INNER JOIN
        """
        SELECT *
        FROM flights AS f
        INNER JOIN airports AS a
            ON f.origin = a.airport_code
        """,
        # LEFT JOIN
        """
        SELECT *
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        """,
        # Grouped aggregation
        """
        SELECT origin, SUM(passengers) AS total
        FROM flights
        GROUP BY origin
        """,
        # Global aggregation
        """
        SELECT
            COUNT(*) AS flights,
            SUM(passengers) AS total
        FROM flights
        """,
        # Complete projection pipeline
        """
        SELECT
            f.origin,
            a.region,
            f.passengers * 2 AS adjusted
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
        """,
        # Complete aggregation pipeline
        """
        SELECT
            f.origin,
            SUM(f.passengers) AS total,
            COUNT(*) AS flights
        FROM flights AS f
        LEFT JOIN airports AS a
            ON f.origin = a.airport_code
        WHERE f.passengers > 150
        GROUP BY f.origin
        """,
        # NULL handling
        """
        SELECT
            origin,
            COALESCE(passengers, 0) AS passengers
        FROM flights
        """,
        # Empty projection
        """
        SELECT origin
        FROM flights
        WHERE passengers > 1000
        """,
        # Empty grouped aggregation
        """
        SELECT origin, COUNT(*) AS flights
        FROM flights
        WHERE passengers > 1000
        GROUP BY origin
        """,
        # Empty global aggregation
        """
        SELECT
            COUNT(*) AS flights,
            SUM(passengers) AS total
        FROM flights
        WHERE passengers > 1000
        """,
        # Duplicate rows
        """
        SELECT origin
        FROM flights
        """,
    ],
)
def test_pipeline_execution_equivalence(
    flight_engine: Engine,
    sql: str,
) -> None:
    stages = _execute_plan(
        flight_engine,
        sql,
    )

    flight_engine.materialize(
        "expected_result",
        sql,
    )

    assert flight_engine.equivalent(
        "expected_result",
        stages[-1].output_table,
    )


def test_pipeline_detects_incorrect_result(
    flight_engine: Engine,
) -> None:
    sql = """
        SELECT origin, passengers
        FROM flights
        WHERE passengers > 150
    """

    stages = _execute_plan(
        flight_engine,
        sql,
    )
    flight_engine.materialize(
        "expected_result",
        sql,
    )
    final_table = stages[-1].output_table

    assert flight_engine.equivalent(
        "expected_result",
        final_table,
    )

    flight_engine.execute(f"""
        UPDATE "{final_table}"
        SET passengers = passengers + 1
    """)

    assert not flight_engine.equivalent(
        "expected_result",
        final_table,
    )


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT * FROM flights",
            ("flights",),
        ),
        (
            "SELECT * FROM FLIGHTS",
            ("flights",),
        ),
        (
            'SELECT * FROM "Flights"',
            ("flights",),
        ),
        (
            "SELECT * FROM flights AS f",
            ("flights",),
        ),
        (
            """
           SELECT *
           FROM flights AS f
           INNER JOIN airports AS a
               ON f.origin = a.airport_code
           """,
            ("flights", "airports"),
        ),
        (
            """
           SELECT *
           FROM flights AS f
           LEFT JOIN airports AS a
               ON f.origin = a.airport_code
           """,
            ("flights", "airports"),
        ),
        (
            """
           SELECT *
           FROM flights AS f
           JOIN airports AS a
               ON f.origin = a.airport_code
           JOIN regions AS r
               ON a.region = r.name
           """,
            ("flights", "airports", "regions"),
        ),
        (
            """
           SELECT *
           FROM flights AS f1
           JOIN flights AS f2
               ON f1.origin = f2.origin
           """,
            ("flights",),
        ),
        (
            """
           SELECT *
           FROM flights AS f
           JOIN FLIGHTS AS f2
               ON f.origin = f2.origin
           """,
            ("flights",),
        ),
        (
            """
           SELECT origin, COUNT(*)
           FROM flights
           WHERE passengers > 100
           GROUP BY origin
           """,
            ("flights",),
        ),
        (
            """
           SELECT 'airports' AS label
           FROM flights
           """,
            ("flights",),
        ),
        (
            """
           -- SELECT * FROM airports
           SELECT * FROM flights
           """,
            ("flights",),
        ),
    ],
)
def test_planner_sources(
    sql: str,
    expected: tuple[str, ...],
) -> None:
    assert Planner().sources(sql) == expected


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "SELECT * FROM catalog.database.flights",
        "SELECT * FROM (SELECT * FROM read_csv('data.csv')) AS f",
        "SELECT * FROM flights LIMIT 10",
        "DELETE FROM flights",
        "SELECT * FROM flights CROSS JOIN airports",
    ],
)
def test_planner_sources_unsupported_sql(
    sql: str,
) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().sources(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "SELECT * FROM (",
    ],
)
def test_planner_sources_invalid_sql(
    sql: str,
) -> None:
    with pytest.raises(InvalidSQLError):
        Planner().sources(sql)


def test_planner_sources_repeatable() -> None:
    planner = Planner()
    sql = """
       SELECT *
       FROM flights AS f
       JOIN airports AS a
           ON f.origin = a.airport_code
   """
    expected = ("flights", "airports")
    for _ in range(5):
        assert planner.sources(sql) == expected


def test_planner_sources_independent_queries() -> None:
    planner = Planner()
    assert planner.sources("SELECT * FROM flights") == ("flights",)
    assert planner.sources("SELECT * FROM airports") == ("airports",)


@pytest.mark.parametrize(
    "body",
    [
        "x AS (SELECT * FROM x)",
        "x AS (SELECT * FROM y), y AS (SELECT * FROM flights)",
        "x AS (SELECT * FROM flights), X AS (SELECT * FROM flights)",
        "x AS (SELECT * FROM flights LIMIT 2)",
        "x AS (WITH y AS (SELECT * FROM flights LIMIT 1) SELECT * FROM y)",
        "x AS (SELECT * FROM flights UNION SELECT * FROM read_csv('file.csv'))",
    ],
)
def test_invalid_cte(body: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(f"WITH {body} SELECT * FROM x")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT DISTINCT * FROM flights",
        "SELECT * FROM flights ORDER BY origin",
        "SELECT DISTINCT origin FROM flights",
        "SELECT COUNT(DISTINCT origin) FROM flights",
        "SELECT SUM(passengers) OVER () FROM flights",
        "SELECT * FROM flights WHERE passengers > (SELECT AVG(passengers) FROM flights)",
        "SELECT * FROM flights WHERE origin IN (SELECT airport_code FROM airports)",
        "SELECT * FROM flights WHERE EXISTS (SELECT 1 FROM airports)",
        "SELECT origin, COUNT(*) FROM flights GROUP BY origin HAVING COUNT(*) > 1",
        "SELECT (SELECT 1) FROM flights",
        "SELECT ROW_NUMBER() OVER () FROM flights",
        "SELECT RANK() OVER (ORDER BY passengers) FROM flights",
        "WITH RECURSIVE source AS ( SELECT * FROM flights ) SELECT * FROM source",
        "SELECT * FROM flights QUALIFY ROW_NUMBER() OVER () = 1",
        "SELECT * FROM flights UNION ALL SELECT * FROM flights",
    ],
)
def test_extended_select_plans(sql: str) -> None:
    planner = Planner()
    assert planner.parse(planner.plan(sql)[-1].sql) == planner.parse(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM flights; DELETE FROM flights",
        "CREATE TABLE v AS SELECT * FROM flights; SELECT * FROM v",
        "SELECT * FROM flights UNION ALL SELECT * FROM read_csv('other.csv')",
        "SELECT * FROM flights WHERE EXISTS (SELECT random() FROM flights)",
        "SELECT * FROM flights; COPY flights TO 'other.csv'",
        "CREATE VOLATILE TABLE v AS (SELECT * FROM flights) WITH NO DATA ON COMMIT PRESERVE ROWS",
    ],
)
def test_unsupported_scripts(sql: str) -> None:
    with pytest.raises(UnsupportedSQLError):
        Planner().plan(sql, dialect="teradata")


def test_nested_cte_stages_preserve_outer_scope() -> None:
    sql = """
        WITH base AS (SELECT * FROM flights),
        totals AS (
            WITH busy AS (SELECT * FROM base WHERE passengers > 100)
            SELECT origin, SUM(passengers) AS pax FROM busy GROUP BY origin
        )
        SELECT * FROM totals
    """
    stages = Planner().plan(sql)
    assert [stage.operation for stage in stages] == [
        Operation.SCAN,
        Operation.SCAN,
        Operation.FILTER,
        Operation.SCAN,
        Operation.AGGREGATE,
        Operation.SCAN,
    ]
    assert stages[2].scope == "CTE: totals / busy"
    assert stages[2].cte_name == "busy"
    assert stages[4].scope == "CTE: totals"
    assert Planner().sources(sql) == ("flights",)
    with Engine() as engine:
        engine.execute(
            "CREATE TABLE flights AS SELECT 'ATL' AS origin, 125 AS passengers"
        )
        for stage in stages:
            engine.materialize(stage.output_table, stage.sql)
        assert engine.preview(stages[-1].output_table) == [("ATL", 125)]


def test_chained_recursive_ctes_preserve_recursive_flag_on_seed() -> None:
    sql = """
        WITH RECURSIVE
        a AS (
            SELECT id FROM t
            UNION ALL
            SELECT a.id + 1 FROM a WHERE a.id < 3
        ),
        b AS (
            SELECT id FROM a
            UNION ALL
            SELECT b.id + 1 FROM b WHERE b.id < 4
        )
        SELECT * FROM b
    """
    stages = Planner().plan(sql)
    with Engine() as engine:
        engine.execute("CREATE TABLE t AS SELECT 1 AS id")
        for stage in stages:
            engine.materialize(stage.output_table, stage.sql)
        rows = sorted(r[0] for r in engine.preview(stages[-1].output_table))
        assert rows == [1, 2, 2, 3, 3, 3, 4, 4, 4]

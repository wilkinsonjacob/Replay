from pathlib import Path

import duckdb
import pytest

from replay.engine import Engine


def test_resource_limits_and_spill_cleanup(tmp_path: Path) -> None:
    with Engine(memory_limit="256MiB", threads=2, spill_dir=tmp_path) as engine:
        settings = engine.execute(
            "SELECT current_setting('threads'), current_setting('memory_limit'), "
            "current_setting('temp_directory')"
        ).fetchone()
        assert settings is not None
        assert settings[:2] == (2, "256.0 MiB")
        spill = Path(settings[2])
        assert spill.parent == tmp_path
        assert spill.is_dir()
    assert not spill.exists()


@pytest.fixture
def csv_file(tmp_path: Path) -> Path:
    path = tmp_path / "flights.csv"
    path.write_text(
        "flight_id,origin,passengers\n1001,ATL,180\n1002,JFK,200\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def parquet_file(tmp_path: Path) -> Path:
    path = tmp_path / "flights.parquet"
    with duckdb.connect(":memory:") as connection:
        connection.execute("""
           CREATE TABLE flights AS
           SELECT *
           FROM (
               VALUES
                   (1001, 'ATL', 180),
                   (1002, 'JFK', 200)
           ) AS t(flight_id, origin, passengers)
       """)
        connection.table("flights").write_parquet(str(path))
    return path


def test_execute() -> None:
    with Engine() as engine:
        result = engine.execute("SELECT 42").fetchall()
        assert result == [(42,)]


def test_execute_with_parameters() -> None:
    with Engine() as engine:
        result = engine.execute("SELECT ? + ?", [10, 20]).fetchall()
        assert result == [(30,)]


def test_connection_isolation() -> None:
    with Engine() as first, Engine() as second:
        first.execute("CREATE TABLE flights (id INTEGER)")
        with pytest.raises(duckdb.CatalogException):
            second.execute("SELECT * FROM flights")


def test_connection_closed() -> None:
    with Engine() as engine:
        engine.execute("SELECT 42")
    with pytest.raises(duckdb.ConnectionException):
        engine.execute("SELECT 42")


def test_register_csv(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        result = engine.execute("SELECT * FROM flights ORDER BY flight_id").fetchall()
        assert result == [
            (1001, "ATL", 180),
            (1002, "JFK", 200),
        ]


def test_register_parquet(parquet_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", parquet_file)
        result = engine.execute("SELECT * FROM flights ORDER BY flight_id").fetchall()
        assert result == [
            (1001, "ATL", 180),
            (1002, "JFK", 200),
        ]


def test_register_string_path(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", str(csv_file))
        assert engine.execute("SELECT COUNT(*) FROM flights").fetchone() == (2,)


def test_register_missing_file(tmp_path: Path) -> None:
    with Engine() as engine, pytest.raises(FileNotFoundError):
        engine.register("flights", tmp_path / "missing.csv")


def test_register_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "flights.json"
    path.write_text("[]", encoding="utf-8")
    with Engine() as engine, pytest.raises(ValueError, match="Unsupported file format"):
        engine.register("flights", path)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "invalid name",
        "123flights",
        "flights-table",
        "catalog.schema.flights",
        'flights"; DROP TABLE flights; --',
    ],
)
def test_register_invalid_name(
    csv_file: Path,
    name: str,
) -> None:
    with Engine() as engine, pytest.raises(ValueError, match="Invalid table name"):
        engine.register(name, csv_file)


def test_register_duplicate_table(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        with pytest.raises(duckdb.CatalogException):
            engine.register("flights", csv_file)


def test_register_materializes_data(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        csv_file.unlink()
        result = engine.execute("SELECT COUNT(*) FROM flights").fetchone()
        assert result == (2,)

    def test_materialize(csv_file: Path) -> None:
        with Engine() as engine:
            engine.register("flights", csv_file)

            engine.materialize(
                "stage_01",
                "SELECT * FROM flights",
            )

            result = engine.execute(
                "SELECT * FROM stage_01 ORDER BY flight_id"
            ).fetchall()

            assert result == [
                (1001, "ATL", 180),
                (1002, "JFK", 200),
            ]


def test_materialize_filter(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)

        engine.materialize(
            "stage_01",
            "SELECT * FROM flights WHERE passengers > 180",
        )

        result = engine.execute("SELECT * FROM stage_01").fetchall()

        assert result == [(1002, "JFK", 200)]


def test_materialize_chained(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)

        engine.materialize(
            "stage_01",
            "SELECT * FROM flights",
        )

        engine.materialize(
            "stage_02",
            "SELECT origin FROM stage_01",
        )

        result = engine.execute("SELECT * FROM stage_02 ORDER BY origin").fetchall()
        assert result == [("ATL",), ("JFK",)]


def test_materialize_duplicate_table() -> None:
    with Engine() as engine:
        engine.materialize("stage_01", "SELECT 1")

        with pytest.raises(duckdb.CatalogException):
            engine.materialize("stage_01", "SELECT 2")


def test_materialize_invalid_name() -> None:
    with Engine() as engine, pytest.raises(ValueError, match="Invalid table name"):
        engine.materialize("invalid name", "SELECT 1")


def test_materialize_invalid_sql() -> None:
    with Engine() as engine, pytest.raises(duckdb.ParserException):
        engine.materialize("stage_01", "SELECT FROM")


def test_count(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        assert engine.count("flights") == 2


def test_count_empty_table() -> None:
    with Engine() as engine:
        engine.execute("CREATE TABLE flights (id INTEGER)")
        assert engine.count("flights") == 0


def test_count_materialized_table(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        engine.materialize(
            "stage_01",
            "SELECT * FROM flights WHERE passengers > 180",
        )
        assert engine.count("stage_01") == 1


def test_count_missing_table() -> None:
    with Engine() as engine, pytest.raises(duckdb.CatalogException):
        engine.count("missing")


def test_count_invalid_name() -> None:
    with Engine() as engine, pytest.raises(ValueError, match="Invalid table name"):
        engine.count("invalid name")


def test_columns(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        assert engine.columns("flights") == [
            "flight_id",
            "origin",
            "passengers",
        ]


def test_columns_materialized_table(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        engine.materialize(
            "stage_01",
            """
           SELECT origin, COUNT(*) AS flights
           FROM flights
           GROUP BY origin
           """,
        )
        assert engine.columns("stage_01") == [
            "origin",
            "flights",
        ]


def test_columns_empty_table() -> None:
    with Engine() as engine:
        engine.execute("""
           CREATE TABLE flights (
               id INTEGER,
               origin VARCHAR
           )
       """)
        assert engine.columns("flights") == ["id", "origin"]


def test_columns_missing_table() -> None:
    with Engine() as engine, pytest.raises(duckdb.CatalogException):
        engine.columns("missing")


def test_columns_invalid_name() -> None:
    with Engine() as engine, pytest.raises(ValueError, match="Invalid table name"):
        engine.columns("invalid name")


def test_preview(csv_file: Path) -> None:
    with Engine() as engine:
        engine.register("flights", csv_file)
        result = engine.preview("flights")
        assert sorted(result) == [
            (1001, "ATL", 180),
            (1002, "JFK", 200),
        ]


def test_preview_limit() -> None:
    with Engine() as engine:
        engine.materialize(
            "stage_01",
            "SELECT * FROM range(10)",
        )
        assert len(engine.preview("stage_01", limit=3)) == 3


def test_preview_offset() -> None:
    with Engine() as engine:
        engine.materialize(
            "stage_01",
            "SELECT * FROM range(10)",
        )
        result = engine.preview(
            "stage_01",
            limit=100,
            offset=7,
        )
        assert len(result) == 3


def test_preview_offset_out_of_range() -> None:
    with Engine() as engine:
        engine.materialize("stage_01", "SELECT 1")
        assert engine.preview("stage_01", offset=10) == []


def test_preview_empty_table() -> None:
    with Engine() as engine:
        engine.execute("CREATE TABLE flights (id INTEGER)")
        assert engine.preview("flights") == []


@pytest.mark.parametrize("limit", [0, -1, -100])
def test_preview_invalid_limit(limit: int) -> None:
    with Engine() as engine, pytest.raises(ValueError, match="Limit must be positive"):
        engine.preview("flights", limit=limit)


@pytest.mark.parametrize("offset", [-1, -100])
def test_preview_invalid_offset(offset: int) -> None:
    with (
        Engine() as engine,
        pytest.raises(ValueError, match="Offset cannot be negative"),
    ):
        engine.preview("flights", offset=offset)


def test_preview_invalid_name() -> None:
    with Engine() as engine, pytest.raises(ValueError, match="Invalid table name"):
        engine.preview("invalid name")


def test_preview_missing_table() -> None:
    with Engine() as engine, pytest.raises(duckdb.CatalogException):
        engine.preview("missing")


# ── Schema inspection ────────────────────────────────


def test_schema() -> None:

    with Engine() as engine:
        engine.execute("""

            CREATE TABLE flights (

                flight_id INTEGER,

                origin VARCHAR,

                passengers INTEGER

            )

        """)

        assert engine.schema("flights") == [
            ("flight_id", "INTEGER"),
            ("origin", "VARCHAR"),
            ("passengers", "INTEGER"),
        ]


def test_schema_multiple_types() -> None:

    with Engine() as engine:
        engine.execute("""

            CREATE TABLE example (

                id BIGINT,

                name VARCHAR,

                active BOOLEAN,

                amount DECIMAL(10, 2),

                created DATE

            )

        """)

        assert engine.schema("example") == [
            ("id", "BIGINT"),
            ("name", "VARCHAR"),
            ("active", "BOOLEAN"),
            ("amount", "DECIMAL(10,2)"),
            ("created", "DATE"),
        ]


def test_schema_empty_table() -> None:

    with Engine() as engine:
        engine.execute("""

            CREATE TABLE example (

                id INTEGER

            )

        """)

        assert engine.count("example") == 0

        assert engine.schema("example") == [
            ("id", "INTEGER"),
        ]


def test_schema_materialized_table() -> None:

    with Engine() as engine:
        engine.materialize(
            "example",
            "SELECT 1 AS id, 'ATL' AS origin",
        )

        assert engine.schema("example") == [
            ("id", "INTEGER"),
            ("origin", "VARCHAR"),
        ]


def test_schema_invalid_identifier() -> None:
    with Engine() as engine, pytest.raises(ValueError):
        engine.schema("invalid table")


# ── Table equivalence ────────────────────────────────


def test_equivalent_identical_tables() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            "SELECT 1 AS id",
        )

        engine.materialize(
            "actual",
            "SELECT 1 AS id",
        )

        assert engine.equivalent("expected", "actual")


def test_equivalent_same_table() -> None:

    with Engine() as engine:
        engine.materialize(
            "example",
            "SELECT 1 AS id",
        )

        assert engine.equivalent("example", "example")


def test_equivalent_different_values() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            "SELECT 1 AS id",
        )

        engine.materialize(
            "actual",
            "SELECT 2 AS id",
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_different_row_counts() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            "SELECT * FROM (VALUES (1), (2)) AS t(id)",
        )

        engine.materialize(
            "actual",
            "SELECT 1 AS id",
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_different_row_order() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            """

            SELECT *

            FROM (VALUES (1), (2), (3)) AS t(id)

            """,
        )

        engine.materialize(
            "actual",
            """

            SELECT *

            FROM (VALUES (3), (1), (2)) AS t(id)

            """,
        )

        assert engine.equivalent("expected", "actual")


def test_equivalent_identical_duplicates() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            """

            SELECT *

            FROM (VALUES (1), (1), (2)) AS t(id)

            """,
        )

        engine.materialize(
            "actual",
            """

            SELECT *

            FROM (VALUES (2), (1), (1)) AS t(id)

            """,
        )

        assert engine.equivalent("expected", "actual")


def test_equivalent_different_duplicates() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            """

            SELECT *

            FROM (VALUES (1), (1), (2)) AS t(id)

            """,
        )

        engine.materialize(
            "actual",
            """

            SELECT *

            FROM (VALUES (1), (2), (2)) AS t(id)

            """,
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_null_values() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            """

            SELECT *

            FROM (VALUES (1), (NULL)) AS t(id)

            """,
        )

        engine.materialize(
            "actual",
            """

            SELECT *

            FROM (VALUES (NULL), (1)) AS t(id)

            """,
        )

        assert engine.equivalent("expected", "actual")


def test_equivalent_different_null_values() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            """

            SELECT *

            FROM (VALUES (1), (NULL)) AS t(id)

            """,
        )

        engine.materialize(
            "actual",
            """

            SELECT *

            FROM (VALUES (1), (2)) AS t(id)

            """,
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_different_column_names() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            "SELECT 1 AS id",
        )

        engine.materialize(
            "actual",
            "SELECT 1 AS flight_id",
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_different_column_types() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            "SELECT CAST(1 AS INTEGER) AS id",
        )

        engine.materialize(
            "actual",
            "SELECT CAST(1 AS BIGINT) AS id",
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_different_column_order() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            "SELECT 1 AS id, 'ATL' AS origin",
        )

        engine.materialize(
            "actual",
            "SELECT 'ATL' AS origin, 1 AS id",
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_different_column_counts() -> None:

    with Engine() as engine:
        engine.materialize(
            "expected",
            "SELECT 1 AS id",
        )

        engine.materialize(
            "actual",
            "SELECT 1 AS id, 'ATL' AS origin",
        )

        assert not engine.equivalent("expected", "actual")


def test_equivalent_empty_tables() -> None:

    with Engine() as engine:
        engine.execute("""

            CREATE TABLE expected (id INTEGER)

        """)

        engine.execute("""

            CREATE TABLE actual (id INTEGER)

        """)

        assert engine.equivalent("expected", "actual")


def test_equivalent_empty_tables_different_schema() -> None:

    with Engine() as engine:
        engine.execute("""

            CREATE TABLE expected (id INTEGER)

        """)

        engine.execute("""

            CREATE TABLE actual (id VARCHAR)

        """)

        assert not engine.equivalent("expected", "actual")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("invalid table", "actual"),
        ("expected", "invalid table"),
    ],
)
def test_equivalent_invalid_identifier(
    left: str,
    right: str,
) -> None:

    with Engine() as engine, pytest.raises(ValueError):
        engine.equivalent(left, right)


def test_engine_transaction_commit() -> None:
    with Engine() as engine:
        with engine.transaction():
            engine.materialize(
                "example",
                "SELECT 1 AS value",
            )

        assert engine.preview("example") == [(1,)]


def test_engine_transaction_rollback() -> None:
    with Engine() as engine:
        with pytest.raises(RuntimeError), engine.transaction():
            engine.materialize(
                "example",
                "SELECT 1 AS value",
            )

            raise RuntimeError("Execution failed")

        with pytest.raises(duckdb.CatalogException):
            engine.count("example")


def test_engine_transaction_rollback_multiple_tables() -> None:
    with Engine() as engine:
        with pytest.raises(RuntimeError), engine.transaction():
            engine.materialize(
                "first",
                "SELECT 1 AS value",
            )

            engine.materialize(
                "second",
                "SELECT 2 AS value",
            )

            raise RuntimeError("Execution failed")

        for name in ("first", "second"):
            with pytest.raises(duckdb.CatalogException):
                engine.count(name)


def test_engine_transaction_restores_dropped_table() -> None:
    with Engine() as engine:
        engine.materialize(
            "example",
            "SELECT 1 AS value",
        )

        with pytest.raises(RuntimeError), engine.transaction():
            engine.drop("example")

            raise RuntimeError("Execution failed")

        assert engine.preview("example") == [(1,)]


def test_engine_transaction_restores_replaced_table() -> None:
    with Engine() as engine:
        engine.materialize(
            "example",
            "SELECT 1 AS value",
        )

        with pytest.raises(RuntimeError), engine.transaction():
            engine.drop("example")

            engine.materialize(
                "example",
                "SELECT 2 AS value",
            )

            raise RuntimeError("Execution failed")

        assert engine.preview("example") == [(1,)]


def test_engine_transaction_database_error() -> None:
    with Engine() as engine:
        with pytest.raises(duckdb.CatalogException), engine.transaction():
            engine.materialize(
                "example",
                "SELECT 1 AS value",
            )

            engine.execute("SELECT * FROM missing_table")

        with pytest.raises(duckdb.CatalogException):
            engine.count("example")


def test_engine_transaction_reuse_after_failure() -> None:
    with Engine() as engine:
        with pytest.raises(RuntimeError), engine.transaction():
            raise RuntimeError("Execution failed")

        with engine.transaction():
            engine.materialize(
                "example",
                "SELECT 1 AS value",
            )

        assert engine.count("example") == 1


def test_engine_transaction_keyboard_interrupt() -> None:
    with Engine() as engine:
        with pytest.raises(KeyboardInterrupt), engine.transaction():
            engine.materialize(
                "example",
                "SELECT 1 AS value",
            )

            raise KeyboardInterrupt

        with pytest.raises(duckdb.CatalogException):
            engine.count("example")


def test_engine_drop_table() -> None:
    with Engine() as engine:
        engine.materialize(
            "example",
            "SELECT 1 AS value",
        )

        engine.drop("example")

        with pytest.raises(duckdb.CatalogException):
            engine.count("example")


def test_engine_drop_missing_table() -> None:
    with Engine() as engine, pytest.raises(duckdb.CatalogException):
        engine.drop("missing_table")


def test_engine_drop_missing_table_if_exists() -> None:
    with Engine() as engine:
        engine.drop(
            "missing_table",
            if_exists=True,
        )


def test_engine_drop_existing_table_if_exists() -> None:
    with Engine() as engine:
        engine.materialize(
            "example",
            "SELECT 1 AS value",
        )

        engine.drop(
            "example",
            if_exists=True,
        )

        with pytest.raises(duckdb.CatalogException):
            engine.count("example")


def test_engine_drop_invalid_identifier() -> None:
    with Engine() as engine, pytest.raises(ValueError):
        engine.drop("invalid table")


def test_engine_drop_preserves_other_tables() -> None:
    with Engine() as engine:
        engine.materialize(
            "first",
            "SELECT 1 AS value",
        )

        engine.materialize(
            "second",
            "SELECT 2 AS value",
        )

        engine.drop("first")

        assert engine.preview("second") == [(2,)]


def test_engine_preview_deterministic_order() -> None:
    with Engine() as engine:
        engine.materialize(
            "numbers",
            """
           SELECT *
           FROM (VALUES (5), (2), (4), (1), (3))
           AS t(value)
           """,
        )
        assert engine.preview("numbers") == [
            (1,),
            (2,),
            (3,),
            (4,),
            (5,),
        ]


def test_engine_preview_multiple_column_order() -> None:
    with Engine() as engine:
        engine.materialize(
            "flights",
            """
           SELECT *
           FROM (
               VALUES
                   ('JFK', 200),
                   ('ATL', 180),
                   ('ATL', 150),
                   ('LAX', 175)
           ) AS t(origin, passengers)
           """,
        )
        assert engine.preview("flights") == [
            ("ATL", 150),
            ("ATL", 180),
            ("JFK", 200),
            ("LAX", 175),
        ]


def test_engine_preview_nulls_last() -> None:
    with Engine() as engine:
        engine.materialize(
            "numbers",
            """
           SELECT *
           FROM (VALUES (NULL), (3), (1), (NULL), (2))
           AS t(value)
           """,
        )
        assert engine.preview("numbers") == [
            (1,),
            (2,),
            (3,),
            (None,),
            (None,),
        ]


def test_engine_preview_preserves_duplicates() -> None:
    with Engine() as engine:
        engine.materialize(
            "numbers",
            """
           SELECT *
           FROM (VALUES (3), (1), (2), (1), (2))
           AS t(value)
           """,
        )
        assert engine.preview("numbers") == [
            (1,),
            (1,),
            (2,),
            (2,),
            (3,),
        ]


def test_engine_preview_ordered_pagination() -> None:
    with Engine() as engine:
        engine.materialize(
            "numbers",
            """
           SELECT *
           FROM (VALUES (5), (2), (4), (1), (3))
           AS t(value)
           """,
        )
        assert engine.preview("numbers", limit=2, offset=0) == [(1,), (2,)]
        assert engine.preview("numbers", limit=2, offset=2) == [(3,), (4,)]
        assert engine.preview("numbers", limit=2, offset=4) == [(5,)]


def test_engine_preview_repeatable() -> None:
    with Engine() as engine:
        engine.materialize(
            "numbers",
            """
           SELECT *
           FROM (VALUES (5), (2), (4), (1), (3))
           AS t(value)
           """,
        )
        expected = engine.preview("numbers", limit=2, offset=1)
        for _ in range(5):
            assert engine.preview("numbers", limit=2, offset=1) == expected

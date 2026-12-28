"""On-demand diagnostics over the local DuckDB execution."""

from typing import Any

import sqlglot
from sqlglot import exp

from replay.engine import Engine
from replay.models import Operation, StageResult

Report = tuple[tuple[str, str], ...]

_OPERATOR_NAMES = {
    "SEQ_SCAN": "Sequential scan",
    "READ_PARQUET": "Read Parquet",
    "CTE": "Build CTE",
    "CTE_SCAN": "Read CTE",
    "PROJECTION": "Select columns",
    "HASH_GROUP_BY": "Group rows",
    "PERFECT_HASH_GROUP_BY": "Group rows",
    "ORDER_BY": "Sort",
    "WINDOW": "Window function",
}

_OPERATOR_DETAIL_KEYS = {
    "Table",
    "Join Type",
    "Conditions",
    "Filters",
    "Groups",
    "Aggregates",
    "Order By",
    "Projections",
}

_NUMERIC_TYPES = (
    "INT",
    "UINT",
    "BIGINT",
    "SMALLINT",
    "TINYINT",
    "HUGEINT",
    "UBIGINT",
    "USMALLINT",
    "UTINYINT",
    "UHUGEINT",
    "DOUBLE",
    "FLOAT",
    "DECIMAL",
)


def percent(value: float, total: float) -> str:
    """Format a ratio as a percentage string, or N/A when total is zero."""
    return f"{value / total:.2%}" if total else "N/A"


def _quote(name: str) -> str:
    """Quote a SQL identifier with double quotes."""
    return '"' + name.replace('"', '""') + '"'


def _row(engine: Engine, sql: str) -> tuple[Any, ...]:
    """Execute a SQL query expected to return a single row."""
    (result,) = engine.execute(sql).fetchall()
    return result


def _sql(query: exp.Expr) -> str:
    """Render a sqlglot expression as DuckDB SQL."""
    return query.sql(dialect="duckdb")


def _filters(engine: Engine, query: exp.Select, rows: int) -> Report:
    """Measure row counts after each conjunctive WHERE condition."""
    where = query.args["where"].this
    terms = list(where.flatten()) if isinstance(where, exp.And) else [where]
    report = [("", "Filters in written order"), ("Starting rows", f"{rows:,}")]
    query.set("where", None)
    query.set(
        "expressions",
        [
            exp.Filter(
                this=exp.Count(this=exp.Star()),
                expression=exp.Where(this=exp.and_(*terms[:i])),
            )
            for i in range(1, len(terms) + 1)
        ],
    )
    counts = _row(engine, _sql(query))
    for i, (term, remaining_raw) in enumerate(zip(terms, counts, strict=True), 1):
        remaining = int(remaining_raw)
        report.extend(
            [
                (f"Condition {i}", _sql(term)),
                ("Removed", f"{rows - remaining:,}"),
                ("Remaining", f"{remaining:,}"),
            ]
        )
        rows = remaining
    return tuple(report)


def _groups(engine: Engine, query: exp.Select, rows: int) -> Report:
    """Summarize group size distribution for an aggregate stage."""
    # Preserve SELECT aliases and positional GROUP BY expressions.
    names = {r[0].lower() for r in engine.execute(f"DESCRIBE {_sql(query)}").fetchall()}
    marker = "__replay_group_size"
    while marker in names:
        marker += "_"
    query.append("expressions", exp.alias_(exp.Count(this=exp.Star()), marker))
    data = _row(
        engine,
        f"""
        SELECT count(*), min({marker}), avg({marker}), max({marker}), count(*) FILTER (WHERE {marker}=1),
               count(*) FILTER (WHERE {marker} BETWEEN 2 AND 10), count(*) FILTER (WHERE {marker} BETWEEN 11 AND 100), count(*) FILTER (WHERE {marker}>100)
        FROM ({_sql(query)}) AS sizes
    """,
    )
    count, low, mean, high, single, small, medium, large = data
    return (
        ("", "Group sizes"),
        ("Groups", f"{count:,}"),
        ("Smallest", f"{low:,}" if count else "N/A"),
        ("Mean", f"{mean:,.2f}" if count else "N/A"),
        ("Largest", f"{high:,}" if count else "N/A"),
        ("Reduction", percent(rows - count, rows)),
        ("1 row", f"{single:,}"),
        ("2-10 rows", f"{small:,}"),
        ("11-100 rows", f"{medium:,}"),
        ("101+ rows", f"{large:,}"),
    )


def _right_equality_keys(condition: exp.Expr, alias: str) -> list[str]:
    """Return quoted right-side key columns when condition is all qualified equalities."""
    terms = list(condition.flatten()) if isinstance(condition, exp.And) else [condition]
    keys: list[str] = []
    for term in terms:
        if not isinstance(term, exp.EQ):
            return []
        sides = (term.this, term.expression)
        if not all(isinstance(c, exp.Column) for c in sides):
            return []
        candidates = [
            c
            for c in sides
            if isinstance(c, exp.Column) and c.table.lower() == alias.lower()
        ]
        if len(candidates) != 1:
            return []
        keys.append(_quote(candidates[0].name))
    return keys


def _join(engine: Engine, query: exp.Select, left: int, output: int) -> Report:
    """Compute match rates, fanout, key duplicates, and cardinality for a join."""
    join = query.args["joins"][-1]
    table = join.this
    alias = table.alias_or_name
    is_left = bool(join.side)
    right = exp.select("*").from_(table.copy())
    if query.ctes:
        right.set("with_", query.args["with_"].copy())
    source = _sql(right)
    right_count = int(_row(engine, f"SELECT count(*) FROM ({source})")[0])
    if left == 0 or right_count == 0:
        matched = 0
    else:
        # A semi join counts each input row once, even for duplicate or composite keys.
        semi = query.copy()
        last = semi.args["joins"][-1]
        last.set("side", None)
        last.set("kind", "SEMI")
        matched = int(_row(engine, f"SELECT count(*) FROM ({_sql(semi)})")[0])
    missed = left - matched
    pairs = output - (missed if is_left else 0)
    report = [
        ("", "Join diagnostics"),
        ("Join type", "LEFT" if is_left else "INNER"),
        ("Predicate", _sql(join.args["on"])),
        ("Left rows", f"{left:,}"),
        ("Right rows", f"{right_count:,}"),
        ("Matched left", f"{matched:,}"),
        ("Unmatched left", f"{missed:,}"),
        ("Match rate", percent(matched, left)),
        ("Fanout rows", f"{pairs - matched:,}"),
    ]
    # Group the physical right-side keys only for direct equality predicates.
    keys = _right_equality_keys(join.args["on"], alias)
    if keys:
        if right_count == 0:
            duplicates = 0
        else:
            nonnull = " AND ".join(f"{k} IS NOT NULL" for k in keys)
            duplicates = _row(
                engine,
                f"SELECT count(*) FROM (SELECT 1 FROM ({source}) WHERE {nonnull} GROUP BY {', '.join(keys)} HAVING count(*)>1)",
            )[0]
        report.append(("Duplicate right keys", f"{duplicates:,}"))
    else:
        report.append(
            ("Duplicate right keys", "N/A (requires qualified equality keys)")
        )
    # Count distinct physical right rows participating in the join.
    if pairs:
        marker = "__replay_match_id"
        names = {r[0].lower() for r in engine.execute(f"DESCRIBE {source}").fetchall()}
        while marker in names:
            marker += "_"
        used_aliases = {
            t.alias_or_name.lower()
            for t in query.find_all(exp.Table)
            if t.alias_or_name
        }
        right_alias = "__replay_right"
        while right_alias in used_aliases:
            right_alias += "_"
        numbered = exp.select("*", f"row_number() over () AS {marker}").from_(
            table.copy()
        )
        join.set(
            "this", numbered.subquery(alias=exp.to_identifier(right_alias, quoted=True))
        )
        expected_db = (
            "" if not isinstance(table, exp.Table) or table.alias else table.db.lower()
        )
        for column in join.args["on"].find_all(exp.Column):
            if (
                column.table.lower() == alias.lower()
                and column.db.lower() == expected_db
            ):
                column.set("table", exp.to_identifier(right_alias, quoted=True))
                column.set("db", None)
        join.set("side", None)
        join.set("kind", "INNER")
        query.set("expressions", [exp.column(marker, table=right_alias, quoted=True)])
        used = int(
            _row(engine, f"SELECT count(DISTINCT {marker}) FROM ({_sql(query)})")[0]
        )
        report.append(("Matched right", f"{used:,}"))
        cardinality = (
            ("many" if pairs > used else "one")
            + "-to-"
            + ("many" if pairs > matched else "one")
        )
    else:
        cardinality = "N/A"
    report.append(("Observed cardinality", cardinality))
    return tuple(report)


def details(
    engine: Engine, current: StageResult, previous: StageResult | None
) -> Report:
    """Return operation-specific diagnostics for a stage."""
    stage = current.stage
    query = sqlglot.parse_one(stage.execution_sql or stage.sql, read="duckdb")
    if not previous or not isinstance(query, exp.Select):
        return ()
    rows = previous.row_count
    if stage.operation == Operation.FILTER:
        return _filters(engine, query, rows)
    if stage.operation == Operation.AGGREGATE:
        return _groups(engine, query, rows)
    if stage.operation == Operation.JOIN:
        return _join(engine, query, rows, current.row_count)
    return ()


def _duration(seconds: float) -> str:
    """Format a duration in seconds into human-readable units."""
    if seconds >= 1:
        return f"{seconds:,.2f} s"
    if seconds >= 0.001:
        return f"{seconds * 1000:.2f} ms"
    if seconds >= 0.000001:
        return f"{seconds * 1_000_000:.1f} µs"
    return "<1 µs" if seconds else "0 ms"


def operator_profile(engine: Engine, current: StageResult) -> Report:
    """Rank physical operators by time from a fresh execution."""
    stage = current.stage
    plan = engine.profile(stage.execution_sql or stage.sql)
    query = plan["query"]
    report: list[tuple[str, str]] = [
        ("Elapsed time", _duration(query["total_time"])),
        ("Rows scanned", f"{query['total_rows_scanned']:,}"),
        ("Spilled to disk", f"{plan['system']['total_bytes_spilled']:,} bytes"),
    ]
    queue = list(plan["operator"])
    operators = []
    while queue:
        node = queue.pop()
        queue.extend(node.get("children", ()))
        if node["type"] not in {"RESULT_COLLECTOR", "EXPLAIN_ANALYZE"}:
            operators.append(node)
    operators.sort(key=lambda op: op["timing"], reverse=True)
    if not operators:
        return (*report, ("", "No operators reported"))
    slowest = operators[0]["timing"]
    report.append(("", "OPERATORS / slowest first"))
    scale = f"{_duration(slowest)} (slowest)" if slowest else "No measurable time"
    report.append(("Full bar", scale))
    row_width = max(len(f"{node['intermediate_rows']:,}") for node in operators)
    for rank, node in enumerate(operators, 1):
        operator = node["name"].strip()
        name = _OPERATOR_NAMES.get(operator, operator.replace("_", " ").capitalize())
        seconds = node["timing"]
        # A nonzero operator gets at least one eighth of a cell.
        units = max(1, round(16 * 8 * seconds / slowest)) if seconds else 0
        blocks, fraction = divmod(units, 8)
        bar = "█" * blocks + " ▏▎▍▌▋▊▉"[fraction].strip()
        count = node["intermediate_rows"]
        rows = f"{count:>{row_width},} {'row' if count == 1 else 'rows'} out"
        report.append(
            (f"{rank}. {name}", f"{bar:─<16}  {_duration(seconds):>9} · {rows}")
        )
    report.append(("", "DUCKDB DETAILS"))
    for rank, node in enumerate(operators, 1):
        report.append(("", f"{rank}. {node['name']}"))
        for key, value in node.get("extra_info", {}).items():
            if key in _OPERATOR_DETAIL_KEYS:
                summary = (
                    ", ".join(map(str, value))
                    if isinstance(value, list)
                    else str(value)
                )
                report.append(
                    (
                        str(key),
                        summary if len(summary) <= 160 else summary[:157] + "...",
                    )
                )
    return tuple(report)


def output_size(engine: Engine, current: StageResult) -> Report:
    """Report the estimated Arrow memory size of a stage output."""
    size = engine.arrow_size(current.stage.output_table)
    return (
        ("", "Output size"),
        ("Arrow estimate", f"{size:,} bytes"),
        (
            "Bytes per row",
            f"{size / current.row_count:,.1f}" if current.row_count else "N/A",
        ),
    )


def profiles(
    engine: Engine, current: StageResult, previous: StageResult | None
) -> Report:
    """Compute per-column summary statistics for a stage output."""
    report: list[tuple[str, str]] = []
    rows = current.row_count
    table = _quote(current.stage.output_table)
    schema = engine.schema(current.stage.output_table)
    if not schema:
        return ()

    summary_chunk_size = 4
    null_chunk_size = 64
    summaries: list[tuple[Any, ...]] = []
    for start in range(0, len(schema), summary_chunk_size):
        chunk = schema[start : start + summary_chunk_size]
        expressions: list[str] = []
        widths: list[int] = []
        for name, dtype in chunk:
            col = _quote(name)
            parts = [
                f"count({col})",
                f"count(DISTINCT {col})",
                f"min({col})",
                f"max({col})",
            ]
            if dtype.startswith(_NUMERIC_TYPES):
                parts.extend([f"avg({col})", f"median({col})", f"stddev_pop({col})"])
            elif dtype == "VARCHAR":
                parts.append(f"count(*) FILTER (WHERE {col} = '')")
            expressions.extend(parts)
            widths.append(len(parts))
        row = _row(engine, f"SELECT {', '.join(expressions)} FROM {table}")
        offset = 0
        for width in widths:
            summaries.append(row[offset : offset + width])
            offset += width

    previous_nulls: dict[str, int] = {}
    if previous is not None:
        shared = list(
            dict.fromkeys(name for name, _ in schema if name in previous.columns)
        )
        previous_table = _quote(previous.stage.output_table)
        for start in range(0, len(shared), null_chunk_size):
            names = shared[start : start + null_chunk_size]
            expressions = [f"count(*) - count({_quote(name)})" for name in names]
            row = _row(engine, f"SELECT {', '.join(expressions)} FROM {previous_table}")
            for name, count in zip(names, row, strict=True):
                previous_nulls[name] = int(count)

    for (name, dtype), summary in zip(schema, summaries, strict=True):
        col = _quote(name)
        numeric = dtype.startswith(_NUMERIC_TYPES)
        valid, distinct, low, high, *stats = summary
        nulls = rows - valid
        report.extend(
            [
                ("", f"{name}  /  {dtype}"),
                ("NULLs", f"{nulls:,} ({percent(nulls, rows)})"),
                ("Distinct", f"{distinct:,}"),
                ("Unique / non-null", percent(distinct, valid)),
            ]
        )
        if previous and name in previous_nulls:
            before = previous_nulls[name]
            report.append(("NULL count change", f"{nulls - before:+,}"))
        elif previous:
            report.append(("New column NULLs", f"{nulls:,}"))
        if valid:
            report.extend([("Minimum", str(low)), ("Maximum", str(high))])
            if numeric:
                report.extend(
                    (label, f"{value:,.4g}")
                    for label, value in zip(
                        ("Mean", "Median", "Std dev (pop.)"), stats, strict=True
                    )
                )
            top = engine.execute(
                f"SELECT {col}, count(*) FROM {table} WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 3"
            ).fetchall()
            report.append(
                (
                    "Most frequent",
                    ", ".join(f"{str(value)[:48]!r} ({n:,})" for value, n in top),
                )
            )
        if dtype == "VARCHAR":
            report.append(("Empty strings", f"{stats[0]:,}"))
    return tuple(report)

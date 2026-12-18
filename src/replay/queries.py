"""Read-only script parsing, local volatile tables and scoped source discovery."""

from collections.abc import Iterator
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from replay.exceptions import InvalidSQLError, UnsupportedSQLError

Query = exp.Select | exp.Union


@dataclass(frozen=True)
class Statement:
    query: Query
    target: str | None = None


def _temporary(node: exp.Create) -> Statement:
    """Parse a CREATE VOLATILE/TEMPORARY TABLE AS SELECT statement."""
    table = node.this
    props = node.args.get("properties")
    if (
        node.kind != "TABLE"
        or not isinstance(table, exp.Table)
        or table.db
        or table.catalog
        or not isinstance(table.this, exp.Identifier)
        or not props
        or node.args.get("replace")
        or node.args.get("exists")
    ):
        raise UnsupportedSQLError(
            "Only local volatile or temporary tables AS SELECT are supported"
        )
    temporary = False
    for prop in props.expressions:
        if isinstance(prop, (exp.TemporaryProperty, exp.VolatileProperty)) or (
            isinstance(prop, exp.StabilityProperty) and prop.name.upper() == "VOLATILE"
        ):
            temporary = True
        elif (
            isinstance(prop, exp.NoPrimaryIndexProperty)
            or isinstance(prop, exp.WithDataProperty)
            and not prop.args.get("no")
            or isinstance(prop, exp.OnCommitProperty)
            and not prop.args.get("delete")
            or isinstance(prop, exp.SetProperty)
            and prop.args.get("multi")
        ):
            continue
        else:
            raise UnsupportedSQLError(f"Unsupported volatile table option: {prop.key}")
    body = node.expression
    if isinstance(body, exp.Subquery):
        body = body.this
    if not temporary or not isinstance(body, Query):
        raise UnsupportedSQLError("Expected CREATE VOLATILE TABLE AS SELECT")
    return Statement(body, table.name)


def statements(sql: str, dialect: str = "duckdb") -> list[Statement]:
    """Parse SQL text into validated SELECT, UNION, or volatile table statements."""
    try:
        nodes = sqlglot.parse(sql, read=dialect)
    except (ParseError, TokenError) as exc:
        raise InvalidSQLError(str(exc)) from exc
    result = []
    targets = set()
    for node in nodes:
        if node is None or isinstance(node, exp.Semicolon):
            continue
        if isinstance(node, exp.Create):
            item = _temporary(node)
            assert item.target is not None
            if item.target.lower() in targets:
                raise UnsupportedSQLError("Duplicate volatile table name")
            targets.add(item.target.lower())
            result.append(item)
        elif isinstance(node, Query):
            result.append(Statement(node))
        else:
            raise UnsupportedSQLError(
                "Only SELECT, UNION and volatile table queries are supported"
            )
    if not result:
        raise InvalidSQLError("SQL cannot be empty")
    return result


def with_definitions(query: Query, definitions: list[exp.CTE]) -> Query:
    """Prepend CTE definitions to a query while rejecting duplicate names."""
    if not definitions:
        return query
    copy = query.copy()
    clause = copy.args.get("with_") or exp.With(expressions=[])
    local = {cte.alias.lower() for cte in clause.expressions}
    if any(cte.alias.lower() in local for cte in definitions):
        raise UnsupportedSQLError("Duplicate CTE or volatile table name")
    clause.set("expressions", [c.copy() for c in definitions] + clause.expressions)
    copy.set("with_", clause)
    return copy


def expanded(items: list[Statement]) -> Iterator[Query]:
    """Each query is standalone. No user DDL is sent to either database."""
    definitions: list[exp.CTE] = []
    for item in items:
        yield with_definitions(item.query, definitions)
        if item.target:
            definitions.append(
                exp.CTE(
                    this=item.query.copy(),
                    alias=exp.TableAlias(
                        this=exp.to_identifier(item.target, quoted=True)
                    ),
                    materialized=True,
                )
            )


def physical_tables(
    node: exp.Expr,
    visible: frozenset[str] = frozenset(),
    pending: frozenset[str] = frozenset(),
) -> Iterator[exp.Table]:
    """Respect declaration order and scoped names, including correlated subqueries."""
    clause = node.args.get("with_")
    if clause:
        names = frozenset(c.alias.lower() for c in clause.expressions)
        if len(names) != len(clause.expressions):
            raise UnsupportedSQLError("Duplicate CTE names")
        pending = pending | names
        for cte in clause.expressions:
            if not isinstance(cte.this, Query):
                raise UnsupportedSQLError("CTE bodies must be queries")
            name = cte.alias.lower()
            recursive = clause.args.get("recursive") and isinstance(cte.this, exp.Union)
            if recursive:
                if any(
                    not t.db and t.name.lower() == name
                    for t in cte.this.left.find_all(exp.Table)
                ):
                    raise UnsupportedSQLError(
                        "A recursive seed cannot reference itself"
                    )
                yield from physical_tables(cte.this, visible | {name}, pending - {name})
            else:
                yield from physical_tables(cte.this, visible, pending)
            visible = visible | {name}
            pending = pending - {name}
    if isinstance(node, exp.Table):
        if node.catalog or not isinstance(node.this, exp.Identifier):
            raise UnsupportedSQLError("Only named source tables are supported")
        if not node.db and node.name.lower() in pending:
            raise UnsupportedSQLError(
                "Recursive or forward reference requires WITH RECURSIVE and UNION"
            )
        if node.db or node.name.lower() not in visible:
            yield node
    for child in node.iter_expressions():
        if child is not clause:
            yield from physical_tables(child, visible, pending)

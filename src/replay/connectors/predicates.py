from dataclasses import dataclass
from datetime import date, timedelta

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from replay.connectors.exceptions import (
    ConnectorConfigurationError,
)
from replay.connectors.models import (
    ExtractionRequest,
    TableReference,
)

_ALLOWED_EXPRESSIONS = frozenset(
    {
        exp.And,
        exp.Or,
        exp.Not,
        exp.Paren,
        exp.EQ,
        exp.NEQ,
        exp.GT,
        exp.GTE,
        exp.LT,
        exp.LTE,
        exp.Between,
        exp.In,
        exp.Is,
        exp.Column,
        exp.Identifier,
        exp.Literal,
        exp.Null,
        exp.Boolean,
        exp.Neg,
    }
)


@dataclass(frozen=True, slots=True)
class ExtractionQuery:
    """Hold a parameterized extraction SQL query."""

    sql: str
    parameters: tuple[date, ...] = ()


def quote_identifier(identifier: str) -> str:
    """Safely quote a SQL identifier."""
    if not identifier.strip() or "\x00" in identifier:
        raise ConnectorConfigurationError("Invalid SQL identifier")
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def qualified_identifier(table: TableReference) -> str:
    """Build a safely quoted qualified table name."""
    name = quote_identifier(table.name)
    if table.schema is None:
        return name
    schema = quote_identifier(table.schema)
    return f"{schema}.{name}"


def validate_predicate(
    predicate: str,
    *,
    dialect: str = "teradata",
) -> str:
    """Validate and normalize an extraction predicate."""
    if "\x00" in predicate:
        raise ConnectorConfigurationError(
            "Extraction predicate cannot contain NUL bytes"
        )
    try:
        expressions = sqlglot.parse(
            predicate,
            read=dialect,
        )
    except (ParseError, TokenError):
        raise ConnectorConfigurationError("Invalid extraction predicate") from None
    if len(expressions) != 1:
        raise ConnectorConfigurationError("Expected exactly one extraction predicate")
    expression = expressions[0]
    if not isinstance(expression, exp.Condition):
        raise ConnectorConfigurationError("Expected a SQL condition")
    for node in expression.walk():
        if type(node) not in _ALLOWED_EXPRESSIONS:
            raise ConnectorConfigurationError(
                f"Unsupported predicate expression: {type(node).__name__}"
            )
        if isinstance(node, exp.In) and not node.expressions:
            raise ConnectorConfigurationError("IN predicate cannot be empty")
        if isinstance(node, exp.Column) and (node.table or node.db or node.catalog):
            raise ConnectorConfigurationError(
                "Extraction predicate must use unqualified column names"
            )
    # A constant condition can bypass explicit full-table permission.
    for clause in expression.walk():
        if (
            clause is expression or isinstance(clause.parent, (exp.And, exp.Or))
        ) and clause.find(exp.Column) is None:
            raise ConnectorConfigurationError(
                "Each predicate branch must reference a column"
            )
    return expression.sql(dialect=dialect, comments=False)


def build_extraction_query(
    request: ExtractionRequest,
) -> ExtractionQuery:
    """Construct a filtered Teradata extraction query."""
    table = qualified_identifier(request.table)
    conditions: list[str] = []
    parameters: list[date] = []
    if request.date_column is not None and request.date_window is not None:
        column = quote_identifier(request.date_column)
        window = request.date_window
        try:
            upper_bound = window.until + timedelta(days=1)
        except OverflowError:
            raise ConnectorConfigurationError(
                "Date window exceeds supported date range"
            ) from None
        conditions.extend(
            [
                f"{column} >= ?",
                f"{column} < ?",
            ]
        )
        parameters.extend(
            [
                window.since,
                upper_bound,
            ]
        )
    if request.predicate is not None:
        predicate = validate_predicate(request.predicate)
        conditions.append(f"({predicate})")
    sql = f"SELECT * FROM {table}"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    return ExtractionQuery(
        sql=sql,
        parameters=tuple(parameters),
    )

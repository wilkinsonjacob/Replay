from replay.connectors.models import TableReference
from replay.planner import Planner


def discover_sources(
    sql: str,
    *,
    dialect: str = "teradata",
    default_schema: str | None = None,
) -> tuple[TableReference, ...]:
    """Discover physical tables, excluding local definitions and aliases."""
    sources: dict[tuple[str, str], TableReference] = {}
    for table in Planner().tables(sql, dialect=dialect):
        schema = table.db or default_schema
        key = ((schema or "").lower(), table.name.lower())
        sources.setdefault(key, TableReference(name=table.name, schema=schema))
    return tuple(sources.values())

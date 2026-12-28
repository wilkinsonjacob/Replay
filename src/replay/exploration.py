"""Read-only views over a materialized stage. Values are always bound parameters."""

from dataclasses import dataclass
from typing import Any

from replay.models import Operation, StageResult


def _quote(name: str) -> str:
    """Quote a SQL identifier with double quotes."""
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Filter:
    column: str
    op: str
    value: object = None
    upper: object = None

    def predicate(self, parameters: list[Any]) -> str:
        """Build a parameterized SQL predicate and append bound values."""
        key = _quote(self.column)
        if self.op in ("is null", "is not null"):
            return f"{key} {self.op}"
        parameters.append(self.value)
        if self.op in ("contains", "starts with"):
            fn = "contains" if self.op == "contains" else "starts_with"
            return f"{fn}(lower({key}::VARCHAR), lower(CAST(? AS VARCHAR)))"
        bound = f"cast_to_type(?, {key})"
        if self.op == "between":
            parameters.append(self.upper)
            return f"{key} BETWEEN {bound} AND {bound}"
        if self.op == "!=":
            return f"{key} IS DISTINCT FROM {bound}"
        if self.op not in ("=", "<", "<=", ">", ">="):
            raise ValueError(f"Unknown filter: {self.op}")
        return f"{key} {self.op} {bound}"

    def __str__(self) -> str:
        """Format the filter as a human-readable condition."""
        label = f"{self.column} {self.op}"
        if self.value is not None:
            label += f" {self.value}"
        if self.op == "between":
            label += f" and {self.upper}"
        return label


@dataclass(frozen=True)
class Exploration:
    search: str = ""
    filters: tuple[Filter, ...] = ()
    sort: str = ""
    descending: bool = False
    pinned: tuple[str, ...] = ()
    hidden: tuple[str, ...] = ()
    follow: tuple[Filter, str] | None = None
    paused: bool = False

    @property
    def filtered(self) -> bool:
        """Return whether any search, filter, or active follow is set."""
        return bool(self.search or self.filters or (self.follow and not self.paused))

    def columns(self, stage: StageResult) -> tuple[str, ...]:
        """Return visible columns with deduplicated pinned columns ordered first."""
        pinned = tuple(dict.fromkeys(self.pinned))
        columns = pinned + tuple(
            c for c in stage.columns if c not in pinned and c not in self.hidden
        )
        if not columns or not set(columns).issubset(stage.columns):
            raise ValueError("Choose at least one available column")
        return columns

    def source(self, stage: StageResult) -> tuple[str, list[Any]]:
        """Build the FROM and WHERE clauses with bound parameters."""
        params: list[Any] = []
        conditions = []
        if self.search:
            terms = [
                Filter(c, "contains", self.search).predicate(params)
                for c in stage.columns
            ]
            conditions.append("(" + " OR ".join(terms) + ")")
        filters = self.filters
        if self.follow and not self.paused:
            filters += (self.follow[0],)
        for item in filters:
            if item.column not in stage.columns:
                raise ValueError(f"Unknown column: {item.column}")
            conditions.append(item.predicate(params))
        source = f"FROM {_quote(stage.stage.output_table)}"
        if conditions:
            source += " WHERE " + " AND ".join(conditions)
        return source, params

    def query(self, stage: StageResult) -> tuple[str, list[Any]]:
        """Build the SELECT query and bound parameters for the stage."""
        source, params = self.source(stage)
        columns = ", ".join(map(_quote, self.columns(stage)))
        sql = f"SELECT {columns} {source}"
        if self.sort or stage.stage.operation != Operation.ORDER:
            # Use the remaining columns as stable tie breakers across pages.
            order = []
            if self.sort:
                if self.sort not in stage.columns:
                    raise ValueError(f"Unknown column: {self.sort}")
                direction = "DESC" if self.descending else "ASC"
                order.append(f"{_quote(self.sort)} {direction} NULLS LAST")
            order.extend(
                f"{_quote(c)} NULLS LAST" for c in stage.columns if c != self.sort
            )
            sql += " ORDER BY " + ", ".join(order)
        return sql, params


DEFAULT_VIEW = Exploration()

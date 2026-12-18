from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Operation(StrEnum):
    WINDOW = "window"
    QUALIFY = "qualify"
    DISTINCT = "distinct"
    HAVING = "having"
    ORDER = "order"
    BRANCH = "branch"
    UNION = "union"
    SEED = "seed"
    RECURSIVE = "recursive"
    SCAN = "scan"
    JOIN = "join"
    FILTER = "filter"
    AGGREGATE = "aggregate"
    PROJECT = "project"


@dataclass(frozen=True, slots=True)
class Stage:
    id: int
    operation: Operation
    name: str
    sql: str
    output_table: str
    cte_name: str | None = None
    scope: str | None = None
    execution_sql: str | None = field(default=None, repr=False)

    @property
    def starts_branch(self) -> bool:
        """Return whether this stage begins a new branch."""
        return self.operation in (
            Operation.SCAN,
            Operation.SEED,
            Operation.BRANCH,
            Operation.UNION,
        )


@dataclass(frozen=True, slots=True)
class StageResult:
    stage: Stage
    row_count: int
    columns: tuple[str, ...]
    execution_time_ms: float


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    original_sql: str
    stages: tuple[StageResult, ...]
    equivalent: bool | None
    planned_stages: tuple[Stage, ...] = field(default=(), repr=False)

    @property
    def plan(self) -> tuple[Stage, ...]:
        """Full pipeline, including stages absent from this materialization snapshot."""
        return self.planned_stages or tuple(item.stage for item in self.stages)


@dataclass(frozen=True, slots=True)
class DataPage:
    """A paginated view of a materialized stage."""

    stage_id: int
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    page: int
    page_size: int
    total_rows: int

    @property
    def total_pages(self) -> int:
        """Return the total number of pages."""
        return (self.total_rows + self.page_size - 1) // self.page_size

    @property
    def has_next(self) -> bool:
        """Return whether a following page exists."""
        return self.page < self.total_pages

    @property
    def has_previous(self) -> bool:
        """Return whether a preceding page exists."""
        return self.page > 1

    @property
    def offset(self) -> int:
        """Return the zero-based row offset for this page."""
        return (self.page - 1) * self.page_size

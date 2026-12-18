from dataclasses import dataclass, field
from datetime import date
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TableReference:
    """Indentify a table within a data source."""

    name: str
    schema: str | None = None

    def __post_init__(self) -> None:
        """Validate table and schema names."""
        if not self.name.strip():
            raise ValueError("Table name cannot be empty")

        if self.schema is not None and not self.schema.strip():
            raise ValueError("Schema name cannot be empty")

    @property
    def qualified_name(self) -> str:
        """Return the fully qualified table name."""

        if self.schema is None:
            return self.name

        return f"{self.schema}.{self.name}"


@dataclass(frozen=True, slots=True)
class DateWindow:
    """Represent an inclusive date-based extraction window."""

    since: date
    until: date

    def __post_init__(self) -> None:
        """Validate that the start date does not follow the end date."""
        if self.since > self.until:
            raise ValueError("Start date cannot be after end date")

    @property
    def days(self) -> int:
        """Return the number of included calendar days."""

        return (self.until - self.since).days + 1


@dataclass(frozen=True, slots=True)
class ExtractionLimits:
    """Define safety limits for dataset extractions."""

    batch_size: int = 10_000
    max_rows_per_table: int = 1_000_000
    max_total_rows: int = 5_000_000
    max_total_bytes: int = 2_000_000_000
    max_concurrent_tables: int = 1
    timeout_seconds: int = 300

    def __post_init__(self) -> None:
        """Validate that all limit fields are positive integers."""
        values = {
            "batch_size": self.batch_size,
            "max_rows_per_table": self.max_rows_per_table,
            "max_total_rows": self.max_total_rows,
            "max_total_bytes": self.max_total_bytes,
            "max_concurrent_tables": self.max_concurrent_tables,
            "timeout_seconds": self.timeout_seconds,
        }

        for name, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class ExtractionRequest:
    """Describe how a source table should be extracted."""

    table: TableReference
    date_column: str | None = None
    date_window: DateWindow | None = None
    predicate: str | None = None
    full_table: bool = False
    limits: ExtractionLimits = field(default_factory=ExtractionLimits)

    def __post_init__(self) -> None:
        """Validate extraction filters and full-table settings."""
        if not isinstance(self.full_table, bool):
            raise ValueError("full_table must be a boolean")

        if self.date_column is not None and not self.date_column.strip():
            raise ValueError("Date column cannot be empty")

        if self.predicate is not None and not self.predicate.strip():
            raise ValueError("Extraction predicate cannot be empty")

        if (self.date_column is None) != (self.date_window is None):
            raise ValueError("Date column and date window must be provided together")

        if self.full_table and self.is_filtered:
            raise ValueError("Full-table extraction cannot be combined with filters")

        if not self.full_table and not self.is_filtered:
            raise ValueError(
                "Extraction requires a filter or explicit full-table permission"
            )

    @property
    def is_filtered(self) -> bool:
        """Return whether extraction has explicit filters."""

        return self.date_window is not None or self.predicate is not None


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Describe a successfully extracted dataset."""

    table: TableReference
    path: Path
    row_count: int
    columns: tuple[str, ...]
    size_bytes: int
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate non-negative result metrics."""
        if self.row_count < 0:
            raise ValueError("Row count cannot be negative")

        if self.size_bytes < 0:
            raise ValueError("Size cannot be negative")

        if self.elapsed_seconds < 0:
            raise ValueError("Elapsed time cannot be negative")

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

from replay.connectors.models import TableReference


class ExtractionStatus(StrEnum):
    """Represent the current state of a table extraction."""

    PENDING = "pending"
    CONNECTING = "connecting"
    EXTRACTING = "extracting"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class ExtractionProgress:
    """Describe the current progress of a table extraction."""

    table: TableReference
    status: ExtractionStatus
    rows_fetched: int = 0
    batches_fetched: int = 0
    bytes_written: int = 0
    elapsed_seconds: float = 0.0
    total_rows: int | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        """Validate non-negative progress counters and bounds."""
        values = {
            "rows_fetched": self.rows_fetched,
            "batches_fetched": self.batches_fetched,
            "bytes_written": self.bytes_written,
            "elapsed_seconds": self.elapsed_seconds,
        }

        for name, value in values.items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative")

        if self.total_rows is not None:
            if self.total_rows < 0:
                raise ValueError("Total rows cannot be negative")

            if self.rows_fetched > self.total_rows:
                raise ValueError("Fetched rows cannot exceed total rows")

    @property
    def finished(self) -> bool:
        """Return whether extraction has reached a terminal state."""

        return self.status in {
            ExtractionStatus.COMPLETE,
            ExtractionStatus.FAILED,
            ExtractionStatus.CANCELLED,
        }

    @property
    def percentage(self) -> float | None:
        """Return completion percentage when the total is known."""

        if self.status == ExtractionStatus.COMPLETE:
            return 100.0

        if self.total_rows is None or self.total_rows == 0:
            return None

        return self.rows_fetched / self.total_rows * 100


ProgressCallback: TypeAlias = Callable[[ExtractionProgress], None]

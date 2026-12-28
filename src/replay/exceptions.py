from replay.models import Stage


class ReplayError(Exception):
    """Base exception for Replay"""


class PlannerError(ReplayError):
    """Base exception for SQL planning errors."""


class InvalidSQLError(PlannerError):
    """Raised when SQL cannot be parsed."""


class UnsupportedSQLError(PlannerError):
    """Raised when SQL contains unsupported features."""


class DebuggerError(ReplayError):
    """Base exception for debugger errors."""


class DebuggerClosedError(DebuggerError):
    """Raised when operating on a closed debugger."""


class DatasetError(DebuggerError):
    """Base exception for dataset registration errors."""


class DuplicateDatasetError(DatasetError):
    """Raised when a dataset name is already registered."""


class ReservedDatasetNameError(DatasetError):
    """Raised when a dataset uses a reserved table name."""


class ExecutionError(DebuggerError):
    """Base exception for pipeline execution errors."""


class StageExecutionError(ExecutionError):
    """Raised when a transformation stage fails."""

    def __init__(self, stage: Stage, message: str) -> None:
        """Initialize with the failing stage and error message."""
        self.stage = stage
        super().__init__(f"Stage {stage.id} ({stage.name}) failed: {message}")


class VerificationError(ExecutionError):
    """Raised when result verification cannot complete."""


class InspectionError(DebuggerError):
    """Base Exception for result inspection errors."""


class NoExecutionError(InspectionError):
    """Raised when no successful execution is available."""


class StageNotFoundError(InspectionError):
    """Raised when a requested stage does not exist."""

    def __init__(self, stage_id: int) -> None:
        """Initialize with the missing stage ID."""
        self.stage_id = stage_id
        super().__init__(f"Stage {stage_id} does not exist")


class SourceValidationError(DebuggerError):
    """Base Exception for SQL source validation errors."""


class UnregisteredDatasetError(SourceValidationError):
    """Raised when SQL references an unregistered dataset."""

    def __init__(self, name: str) -> None:
        """Initialize with the unregistered dataset name."""
        self.name = name
        super().__init__(f"Dataset is not registered: {name!r}")


class InternalTableReferenceError(SourceValidationError):
    """Raised when SQL references an internal Replay table."""

    def __init__(self, name: str) -> None:
        """Initialize with the referenced internal table name."""
        self.name = name
        super().__init__(f"Cannot reference internal Replay table: {name!r}")

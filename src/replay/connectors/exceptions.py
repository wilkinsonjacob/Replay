from replay.connectors.models import TableReference
from replay.exceptions import ReplayError


class ConnectorError(ReplayError):
    """Base exception for connector-related failures."""


class ConnectionError(ConnectorError):
    """A connection to a data source could not be established."""


class ConnectorClosedError(ConnectorError):
    """An operation was attempted on a closed connector."""


class ExtractionError(ConnectorError):
    """A dataset could not be extracted."""


class ExtractionLimitError(ExtractionError):
    """An extraction exceeded a configured safety limit."""

    def __init__(
        self,
        limit: str,
        maximum: int,
        actual: int,
    ) -> None:
        """Initialize the limit error."""
        self.limit = limit
        self.maximum = maximum
        self.actual = actual

        super().__init__(f"Extraction exceeded {limit}: {actual:,} > {maximum:,}")


class ExtractionCancelledError(ExtractionError):
    """An extraction was cancelled."""


class ExtractionTimeoutError(ExtractionError):
    """An extraction exceeded its configured timeout."""


class TableNotFoundError(ConnectorError):
    """A requested source table could not be found."""

    def __init__(self, table: TableReference) -> None:
        """Initialize the table-not-found error."""
        self.table = table

        super().__init__(f"Source table not found: {table.qualified_name}")


class ConnectorDependencyError(ConnectorError):
    """A required optional dependency is unavailable."""


class ConnectorConfigurationError(ConnectorError):
    """A connector has invalid or missing configuration."""


class CredentialError(ConnectorError):
    """Credential retrieval or validation failed."""

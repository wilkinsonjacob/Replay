from abc import ABC, abstractmethod
from pathlib import Path
from threading import Event
from types import TracebackType
from typing import Self

from replay.connectors.exceptions import ConnectorClosedError, ExtractionCancelledError
from replay.connectors.models import ExtractionRequest, ExtractionResult
from replay.connectors.progress import ProgressCallback


class Connector(ABC):
    """Base interface for Replay data source connectors."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the connector's source type."""

    @property
    @abstractmethod
    def connected(self) -> bool:
        """Return whether the connector is connected."""

    @abstractmethod
    def connect(self) -> None:
        """Establish a connection to the data source."""

    @abstractmethod
    def close(self) -> None:
        """Release resources associated with the connection."""

    @abstractmethod
    def extract(
        self,
        request: ExtractionRequest,
        destination: Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> ExtractionResult:
        """Extract a source table into a local dataset."""

    def new_worker(self) -> "Connector":
        """Return an independent, disconnected connector for concurrent work."""
        from replay.connectors.exceptions import ConnectorConfigurationError

        raise ConnectorConfigurationError(
            f"{self.name} connector does not support concurrent extraction"
        )

    def __enter__(self) -> Self:
        """Enter the connector context and connect."""
        try:
            self.connect()
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                exc.add_note(f"Connector cleanup failed: {cleanup_error}")
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exit the connector context and close."""
        try:
            self.close()
        except Exception as cleanup_error:
            if exc_value is None:
                raise

            exc_value.add_note(f"Connector cleanup failed: {cleanup_error}")

    def _ensure_connected(self) -> None:
        """Raise an exception if the connector is not connected."""

        if not self.connected:
            raise ConnectorClosedError(f"{self.name} connector is not connected")

    @staticmethod
    def _check_cancelled(
        cancel_event: Event | None,
    ) -> None:
        """Raise an exception when cancellation is requested."""

        if cancel_event is not None and cancel_event.is_set():
            raise ExtractionCancelledError("Extraction was cancelled")

import json
import os
import warnings
from contextlib import suppress
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from typing import Any, Protocol, Self, cast

from replay.connectors.base import Connector
from replay.connectors.exceptions import (
    ConnectionError,
    ConnectorConfigurationError,
    ConnectorDependencyError,
    ConnectorError,
    CredentialError,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionLimitError,
    ExtractionTimeoutError,
)
from replay.connectors.models import (
    ExtractionRequest,
    ExtractionResult,
)
from replay.connectors.parquet import arrow_modules, arrow_schema
from replay.connectors.predicates import build_extraction_query
from replay.connectors.progress import (
    ExtractionProgress,
    ExtractionStatus,
    ProgressCallback,
)


class TeradataConnection(Protocol):
    """Interface for a Teradata database connection."""

    def close(self) -> None:
        """Close the database connection."""
        ...

    def cursor(self) -> Any:  # noqa: ANN401
        """Open a new database cursor."""
        ...


class TeradataDriver(Protocol):
    """Interface for the Teradata database driver."""

    def connect(
        self,
        **kwargs: object,
    ) -> TeradataConnection:
        """Open a connection to Teradata."""
        ...


def _keyring_credentials(service: str, key: str, key2: str) -> tuple[str, str]:
    """Load Teradata username and password from the system keyring."""
    try:
        keyring = import_module("keyring")
    except (ImportError, OSError):
        raise ConnectorDependencyError("Keyring requires the teradata extra") from None
    try:
        user = keyring.get_password(service, key)
        password = keyring.get_password(service, key2)
    except Exception:
        raise CredentialError("Cannot read Teradata credentials from keyring") from None
    if (
        not isinstance(user, str)
        or not user.strip()
        or not isinstance(password, str)
        or not password
    ):
        raise CredentialError("Missing Teradata username or password in keyring")
    return user, password


def _load_credentials(
    *, secret_name: str, service: str, key: str, key2: str
) -> tuple[str, str]:
    """Load Teradata credentials from AWS Secrets Manager or the keyring."""
    try:
        client = import_module("boto3").client("secretsmanager")
        response = client.get_secret_value(SecretId=secret_name)
    except Exception:
        return _keyring_credentials(service, key, key2)
    secret_string = response.get("SecretString")
    if not isinstance(secret_string, str):
        raise CredentialError("Secret does not contain a SecretString payload")
    try:
        secret = json.loads(secret_string)
    except json.JSONDecodeError:
        raise CredentialError("SecretString is not valid JSON") from None
    if not isinstance(secret, dict) or key not in secret or key2 not in secret:
        raise CredentialError("Secret is missing required credential fields")
    user, password = secret[key], secret[key2]
    if not isinstance(user, str) or not isinstance(password, str):
        raise CredentialError("Secret fields must be strings")
    return user, password


@dataclass(frozen=True, slots=True)
class TeradataConfig:
    """Configuration for a Teradata database connection."""

    host: str | None = None
    user: str | None = None
    password: str | None = field(default=None, repr=False)

    logmech: str = "LDAP"

    database: str | None = None

    encryptdata: bool = True
    service: str = "teradata"

    def __post_init__(self) -> None:
        """Validate Teradata configuration fields."""
        if self.host is not None and not self.host.strip():
            raise ConnectorConfigurationError("Teradata host cannot be empty")

        if not self.service.strip():
            raise ConnectorConfigurationError("Keyring service cannot be empty")
        if (self.user is None) != (self.password is None):
            raise ConnectorConfigurationError("Provide both username and password")
        if self.user is not None and not self.user.strip():
            raise ConnectorConfigurationError("Teradata username cannot be empty")

        if self.password is not None and not self.password:
            raise ConnectorConfigurationError("Teradata password cannot be empty")

        if not self.logmech.strip():
            raise ConnectorConfigurationError(
                "Authentication mechanism cannot be empty"
            )

        if self.database is not None and not self.database.strip():
            raise ConnectorConfigurationError("Database name cannot be empty")

    @classmethod
    def from_secret(
        cls,
        *,
        host: str | None = None,
        secret_name: str,
        service: str = "teradata",
        username_key: str = "username",
        password_key: str = "password",
        logmech: str = "LDAP",
        database: str | None = None,
        encryptdata: bool = True,
    ) -> Self:
        """Retrieve credentials through AWS Secrets Manager or Keyring."""

        fields = {
            **({"host": host} if host is not None else {}),
            "secret_name": secret_name,
            "service": service,
            "username_key": username_key,
            "password_key": password_key,
            "logmech": logmech,
        }

        for name, value in fields.items():
            if not value.strip():
                raise ConnectorConfigurationError(f"{name} cannot be empty")

        if database is not None and not database.strip():
            raise ConnectorConfigurationError("Database name cannot be empty")

        try:
            credentials = _load_credentials(
                secret_name=secret_name,
                service=service,
                key=username_key,
                key2=password_key,
            )

        except (ConnectorDependencyError, CredentialError):
            raise
        except Exception:
            raise CredentialError("Failed to retrieve Teradata credentials") from None

        if not isinstance(credentials, tuple) or len(credentials) != 2:
            raise CredentialError("Expected a username and password")

        username, password = credentials

        if not isinstance(username, str) or not isinstance(password, str):
            raise CredentialError("Retrieved credentials must be strings")

        if not username.strip() or not password:
            raise CredentialError("Retrieved credentials cannot be empty")

        return cls(
            host=host,
            user=username,
            password=password,
            logmech=logmech,
            database=database,
            encryptdata=encryptdata,
            service=service,
        )

    def connection_parameters(self) -> dict[str, object]:
        """Build native DB-API arguments only when opening a live connection."""
        if not self.host:
            raise ConnectorConfigurationError(
                "Set --host or REPLAY_HOST for a live Teradata connection"
            )
        user, password = self.user, self.password
        if user is None:
            user, password = _keyring_credentials(self.service, "username", "password")
        parameters: dict[str, object] = {
            "host": self.host,
            "user": user,
            "password": password,
            "logmech": self.logmech.upper(),
            "encryptdata": str(self.encryptdata).lower(),
        }
        if self.database is not None:
            parameters["database"] = self.database
        return parameters


class TeradataConnector(Connector):
    """Connector for Teradata database sources."""

    def __init__(self, config: TeradataConfig) -> None:
        """Initialize the Teradata connector with its configuration."""
        self._config = config

        self._connection: TeradataConnection | None = None

    @property
    def name(self) -> str:
        """Return the connector's source type."""
        return "teradata"

    @property
    def connected(self) -> bool:
        """Return whether the connector is connected."""
        return self._connection is not None

    @property
    def config(self) -> TeradataConfig:
        """Return the connector's Teradata configuration."""
        return self._config

    def new_worker(self) -> "TeradataConnector":
        """Return an independent, disconnected connector for concurrent work."""
        return TeradataConnector(self._config)

    def connect(self) -> None:
        """Establish a Teradata database connection."""

        if self.connected:
            return

        parameters = self._config.connection_parameters()
        driver = self._load_driver()

        try:
            self._connection = driver.connect(**parameters)

        except Exception:
            raise ConnectionError("Failed to establish Teradata connection") from None

    def close(self) -> None:
        """Close the active Teradata connection."""

        connection = self._connection

        if connection is None:
            return

        try:
            connection.close()

        except Exception:
            raise ConnectionError("Failed to close Teradata connection") from None

        finally:
            self._connection = None

    def extract(
        self,
        request: ExtractionRequest,
        destination: Path,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> ExtractionResult:
        """Extract a Teradata table into a local dataset."""

        self._ensure_connected()

        started = perf_counter()
        rows = batches = size = 0
        published = False
        result: ExtractionResult | None = None

        def emit(status: ExtractionStatus, message: str | None = None) -> None:
            """Report extraction progress if a callback is registered."""
            if on_progress is not None:
                on_progress(
                    ExtractionProgress(
                        table=request.table,
                        status=status,
                        rows_fetched=rows,
                        batches_fetched=batches,
                        bytes_written=size,
                        elapsed_seconds=perf_counter() - started,
                        message=message,
                    )
                )

        def check() -> None:
            """Check for cancellation and extraction timeout."""
            self._check_cancelled(cancel_event)
            if perf_counter() - started > request.limits.timeout_seconds:
                raise ExtractionTimeoutError("Teradata extraction timed out")

        def check_size(value: int) -> None:
            """Raise an error if the output file exceeds the byte limit."""
            if value > request.limits.max_total_bytes:
                raise ExtractionLimitError(
                    "max_total_bytes", request.limits.max_total_bytes, value
                )

        def emit_failure(status: ExtractionStatus, exc: BaseException) -> None:
            """Report a terminal failure status without masking the original error."""
            try:
                emit(status, str(exc))
            except Exception:
                exc.add_note(
                    "Progress callback failed while reporting extraction failure"
                )

        try:  # ruff: ignore[too-many-statements-in-try-clause]
            check()
            pa, pq = arrow_modules()
            query = build_extraction_query(request)
            # Resolve the parent without dereferencing the final path component: a
            # dangling symlink is still an existing destination and must be rejected.
            destination = Path(destination)
            destination = destination.parent.resolve() / destination.name
            if (
                destination.suffix.lower() != ".parquet"
                or not destination.parent.is_dir()
            ):
                raise ExtractionError(
                    "Destination must be a Parquet file in an existing directory"
                )
            if os.path.lexists(destination):
                raise ExtractionError(f"Destination already exists: {destination}")
            emit(ExtractionStatus.EXTRACTING)
            check()
            cursor = self._get_connection().cursor()
            try:  # ruff: ignore[too-many-statements-in-try-clause]
                cursor.execute(query.sql, query.parameters)
                check()
                schema = arrow_schema(
                    cursor.description, getattr(cursor, "columntypename", None)
                )
                with TemporaryDirectory(
                    prefix=".replay-", dir=destination.parent
                ) as temporary:
                    path = Path(temporary) / "dataset.parquet"
                    with pq.ParquetWriter(str(path), schema) as writer:
                        while True:
                            check()
                            remaining = (
                                min(
                                    request.limits.max_rows_per_table,
                                    request.limits.max_total_rows,
                                )
                                - rows
                            )
                            batch = cursor.fetchmany(
                                min(request.limits.batch_size, remaining + 1)
                            )
                            check()
                            if not batch:
                                break
                            rows += len(batch)
                            for label in ("max_rows_per_table", "max_total_rows"):
                                maximum = getattr(request.limits, label)
                                if rows > maximum:
                                    raise ExtractionLimitError(label, maximum, rows)
                            arrays = [
                                pa.array([row[i] for row in batch], type=field.type)
                                for i, field in enumerate(schema)
                            ]
                            writer.write_table(
                                pa.Table.from_arrays(arrays, schema=schema)
                            )
                            batches += 1
                            size = path.stat().st_size
                            check_size(size)
                            emit(ExtractionStatus.EXTRACTING)
                    size = path.stat().st_size
                    check_size(size)
                    check()
                    closing_cursor = cursor
                    cursor = None
                    closing_cursor.close()
                    check()
                    result = ExtractionResult(
                        table=request.table,
                        path=destination,
                        row_count=rows,
                        columns=tuple(schema.names),
                        size_bytes=size,
                        elapsed_seconds=perf_counter() - started,
                    )
                    if os.name == "nt":
                        # Windows rename fails if the destination already exists.
                        path.rename(destination)
                    else:
                        destination.hardlink_to(path)
                    published = True
            except BaseException as exc:
                if cursor is not None:
                    try:
                        cursor.close()
                    except Exception:
                        exc.add_note("Teradata cursor cleanup failed")
                    cursor = None
                raise
            finally:
                if cursor is not None:
                    cursor.close()
        except ExtractionCancelledError as exc:
            emit_failure(ExtractionStatus.CANCELLED, exc)
            raise
        except ConnectorError as exc:
            emit_failure(ExtractionStatus.FAILED, exc)
            raise
        except Exception as exc:
            if published:
                # Publication succeeded, even if removal of the staging directory
                # failed. Preserve the result and surface the cleanup issue.
                with suppress(Exception):
                    warnings.warn(
                        "Extraction completed, but staging cleanup failed",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                # Do not expose driver or callback exception details in progress events.
                try:
                    emit(ExtractionStatus.FAILED, "Teradata extraction failed")
                except Exception:
                    exc.add_note(
                        "Progress callback failed while reporting extraction failure"
                    )
                raise ExtractionError("Teradata extraction failed") from exc

        # At this point the output has been published. A broken notification must
        # not report the completed extraction as failed or invite an unsafe retry.
        try:
            emit(ExtractionStatus.COMPLETE)
        except Exception:
            with suppress(Exception):
                warnings.warn(
                    "Extraction completed, but its progress callback failed",
                    RuntimeWarning,
                    stacklevel=2,
                )
        assert result is not None
        return result

    def _get_connection(self) -> TeradataConnection:
        """Return the active database connection."""

        self._ensure_connected()

        connection = self._connection

        if connection is None:
            raise ConnectionError("Teradata connection is unavailable")

        return connection

    @staticmethod
    def _load_driver() -> TeradataDriver:
        """Load the optional Teradata database driver."""

        try:
            module = import_module("teradatasql")
        except (ImportError, OSError):
            raise ConnectorDependencyError(
                "Cannot load teradatasql. Install Replay with the teradata extra."
            ) from None
        return cast(TeradataDriver, module)

from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from replay.connectors import (
    ConnectionError,
    ConnectorClosedError,
    ConnectorConfigurationError,
    ConnectorDependencyError,
    CredentialError,
    ExtractionCancelledError,
    ExtractionError,
    ExtractionRequest,
    TableReference,
    TeradataConfig,
    TeradataConnector,
)
from replay.connectors.exceptions import (
    ExtractionLimitError,
    ExtractionTimeoutError,
)
from replay.connectors.models import (
    ExtractionLimits,
)
from replay.connectors.parquet import arrow_schema
from replay.connectors.progress import ExtractionProgress, ExtractionStatus
from replay.exceptions import ReplayError


@pytest.fixture
def config() -> TeradataConfig:
    return TeradataConfig(
        host="teradata.example.com",
        user="test_user",
        password="test_password",
    )


@pytest.fixture
def connector(
    config: TeradataConfig,
) -> TeradataConnector:
    return TeradataConnector(config)


@pytest.fixture
def driver() -> Mock:
    return Mock()


@pytest.fixture
def credential_loader() -> Mock:
    return Mock(return_value=("test_user", "test_password"))


@pytest.fixture
def extraction_request() -> ExtractionRequest:
    return ExtractionRequest(
        table=TableReference("flights", "operations"),
        full_table=True,
    )


# Configuration tests


def test_default_config(config: TeradataConfig) -> None:
    assert config.host == "teradata.example.com"
    assert config.user == "test_user"
    assert config.password == "test_password"
    assert config.logmech == "LDAP"
    assert config.database is None
    assert config.encryptdata is True


def test_custom_config() -> None:
    config = TeradataConfig(
        host="database.example.com",
        user="analyst",
        password="secret",
        logmech="TD2",
        database="operations",
        encryptdata=False,
    )
    assert config.logmech == "TD2"
    assert config.database == "operations"
    assert config.encryptdata is False


def test_password_hidden_from_repr(
    config: TeradataConfig,
) -> None:
    assert "test_password" not in repr(config)


def test_password_hidden_from_str(
    config: TeradataConfig,
) -> None:
    assert "test_password" not in str(config)


def test_config_immutable(
    config: TeradataConfig,
) -> None:
    with pytest.raises(FrozenInstanceError):
        object.__setattr__(
            config,
            "host",
            "another.example.com",
        ) if False else setattr(
            config,
            "host",
            "another.example.com",
        )


@pytest.mark.parametrize("value", ["", " ", "\t"])
def test_invalid_host(
    config: TeradataConfig,
    value: str,
) -> None:
    with pytest.raises(ConnectorConfigurationError):
        replace(config, host=value)


@pytest.mark.parametrize("value", ["", " ", "\t"])
def test_invalid_user(
    config: TeradataConfig,
    value: str,
) -> None:
    with pytest.raises(ConnectorConfigurationError):
        replace(config, user=value)


@pytest.mark.parametrize("value", ["", " ", "\t"])
def test_invalid_logmech(
    config: TeradataConfig,
    value: str,
) -> None:
    with pytest.raises(ConnectorConfigurationError):
        replace(config, logmech=value)


@pytest.mark.parametrize("value", ["", " ", "\t"])
def test_invalid_database(
    config: TeradataConfig,
    value: str,
) -> None:
    with pytest.raises(ConnectorConfigurationError):
        replace(config, database=value)


def test_empty_password(
    config: TeradataConfig,
) -> None:
    with pytest.raises(ConnectorConfigurationError):
        replace(config, password="")


def test_password_preserves_whitespace(
    config: TeradataConfig,
) -> None:
    updated = replace(config, password=" secret ")
    assert updated.password == " secret "


def test_connection_parameters(
    config: TeradataConfig,
) -> None:
    assert config.connection_parameters() == {
        "host": "teradata.example.com",
        "user": "test_user",
        "password": "test_password",
        "logmech": "LDAP",
        "encryptdata": "true",
    }


def test_connection_parameters_with_database(
    config: TeradataConfig,
) -> None:
    updated = replace(config, database="operations")
    assert updated.connection_parameters()["database"] == "operations"


def test_connection_parameters_normalize_logmech(
    config: TeradataConfig,
) -> None:
    updated = replace(config, logmech="td2")
    assert updated.connection_parameters()["logmech"] == "TD2"


def test_connection_parameters_encryption_disabled(
    config: TeradataConfig,
) -> None:
    updated = replace(config, encryptdata=False)
    assert updated.connection_parameters()["encryptdata"] == "false"


def test_connection_parameters_independent(
    config: TeradataConfig,
) -> None:
    parameters = config.connection_parameters()
    parameters.clear()
    assert config.connection_parameters()["user"] == "test_user"


# Secret credential retrieval tests


def test_from_secret(
    credential_loader: Mock,
) -> None:
    with patch(
        "replay.connectors.teradata._load_credentials",
        new=credential_loader,
    ):
        config = TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
        )
    assert config.host == "teradata.example.com"
    assert config.user == "test_user"
    assert config.password == "test_password"
    assert config.logmech == "LDAP"
    credential_loader.assert_called_once_with(
        secret_name="my_secret",
        service="teradata",
        key="username",
        key2="password",
    )


def test_from_secret_custom_service(
    credential_loader: Mock,
) -> None:
    with patch(
        "replay.connectors.teradata._load_credentials",
        new=credential_loader,
    ):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            service="teradata_dev",
        )
    credential_loader.assert_called_once_with(
        secret_name="my_secret",
        service="teradata_dev",
        key="username",
        key2="password",
    )


def test_from_secret_custom_keys(
    credential_loader: Mock,
) -> None:
    with patch(
        "replay.connectors.teradata._load_credentials",
        new=credential_loader,
    ):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            username_key="user",
            password_key="pwd",
        )
    credential_loader.assert_called_once_with(
        secret_name="my_secret",
        service="teradata",
        key="user",
        key2="pwd",
    )


def test_from_secret_connection_options(
    credential_loader: Mock,
) -> None:
    with patch(
        "replay.connectors.teradata._load_credentials",
        new=credential_loader,
    ):
        config = TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            logmech="TD2",
            database="operations",
            encryptdata=False,
        )
    assert config.logmech == "TD2"
    assert config.database == "operations"
    assert config.encryptdata is False


@pytest.mark.parametrize(
    "value",
    ["", " ", "\t"],
)
def test_from_secret_invalid_secret_name(
    value: str,
) -> None:
    with (
        patch("replay.connectors.teradata._load_credentials") as loader,
        pytest.raises(ConnectorConfigurationError),
    ):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name=value,
        )
    loader.assert_not_called()


def test_from_secret_invalid_host() -> None:
    with (
        patch("replay.connectors.teradata._load_credentials") as loader,
        pytest.raises(ConnectorConfigurationError),
    ):
        TeradataConfig.from_secret(
            host="",
            secret_name="my_secret",
        )
    loader.assert_not_called()


def test_from_secret_invalid_service() -> None:
    with pytest.raises(ConnectorConfigurationError):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            service="",
        )


def test_from_secret_invalid_username_key() -> None:
    with pytest.raises(ConnectorConfigurationError):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            username_key="",
        )


def test_from_secret_invalid_password_key() -> None:
    with pytest.raises(ConnectorConfigurationError):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            password_key="",
        )


def test_from_secret_invalid_logmech() -> None:
    with pytest.raises(ConnectorConfigurationError):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            logmech="",
        )


def test_from_secret_invalid_database() -> None:
    with pytest.raises(ConnectorConfigurationError):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
            database="",
        )


@pytest.mark.parametrize(
    "credentials",
    [
        None,
        "username",
        (),
        ("username",),
        ("username", "password", "extra"),
        ["username", "password"],
        {"username": "user", "password": "secret"},
        (123, "password"),
        ("username", 123),
        (None, "password"),
        ("username", None),
        ("", "password"),
        (" ", "password"),
        ("username", ""),
    ],
)
def test_invalid_retrieved_credentials(
    credential_loader: Mock,
    credentials: object,
) -> None:
    credential_loader.return_value = credentials
    with (
        patch(
            "replay.connectors.teradata._load_credentials",
            new=credential_loader,
        ),
        pytest.raises(CredentialError),
    ):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
        )


def test_credential_retrieval_failure(
    credential_loader: Mock,
) -> None:
    credential_loader.side_effect = KeyError("Secret not found")
    with (
        patch(
            "replay.connectors.teradata._load_credentials",
            new=credential_loader,
        ),
        pytest.raises(
            CredentialError,
            match="Failed to retrieve",
        ),
    ):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
        )


def test_credential_error_hides_sensitive_values(
    credential_loader: Mock,
) -> None:
    credential_loader.side_effect = RuntimeError(
        "Failed with password=super_secret_password"
    )
    with (
        patch(
            "replay.connectors.teradata._load_credentials",
            new=credential_loader,
        ),
        pytest.raises(CredentialError) as exc,
    ):
        TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
        )
    assert "super_secret_password" not in str(exc.value)
    assert exc.value.__cause__ is None
    assert exc.value.__suppress_context__


def test_secret_manager_credentials() -> None:
    aws = Mock()
    aws.client.return_value.get_secret_value.return_value = {
        "SecretString": '{"login":"demo","pass":"test-password"}'
    }
    with patch(
        "replay.connectors.teradata.import_module", return_value=aws
    ) as importer:
        config = TeradataConfig.from_secret(
            host="example",
            secret_name="example",
            username_key="login",
            password_key="pass",
        )
    importer.assert_called_once_with("boto3")
    aws.client.assert_called_once_with("secretsmanager")
    aws.client.return_value.get_secret_value.assert_called_once_with(SecretId="example")
    assert (config.user, config.password) == ("demo", "test-password")


def test_secret_falls_back_to_keyring() -> None:
    aws, keyring = Mock(), Mock()
    aws.client.return_value.get_secret_value.side_effect = RuntimeError("unavailable")
    keyring.get_password.side_effect = ["demo", "password"]
    with patch("replay.connectors.teradata.import_module", side_effect=[aws, keyring]):
        config = TeradataConfig.from_secret(host="example", secret_name="example")
    assert config.user == "demo"


def test_missing_keyring() -> None:
    with (
        patch("replay.connectors.teradata.import_module", side_effect=ImportError),
        pytest.raises(ConnectorDependencyError),
    ):
        TeradataConfig(host="example").connection_parameters()


def test_direct_config_does_not_load_credential_dependencies() -> None:
    with patch("replay.connectors.teradata.import_module") as importer:
        TeradataConfig(
            host="teradata.example.com",
            user="analyst",
            password="secret",
        )
    importer.assert_not_called()


# Connector lifecycle tests


def test_connector_name(
    connector: TeradataConnector,
) -> None:
    assert connector.name == "teradata"


def test_initial_state(
    connector: TeradataConnector,
) -> None:
    assert not connector.connected


def test_connector_config(
    connector: TeradataConnector,
    config: TeradataConfig,
) -> None:
    assert connector.config is config


def test_connect(
    connector: TeradataConnector,
    config: TeradataConfig,
    driver: Mock,
) -> None:
    with patch.object(
        connector,
        "_load_driver",
        return_value=driver,
    ):
        connector.connect()
    try:
        assert connector.connected
        driver.connect.assert_called_once_with(**config.connection_parameters())
    finally:
        connector.close()


def test_connect_idempotent(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    with patch.object(
        connector,
        "_load_driver",
        return_value=driver,
    ):
        try:
            connector.connect()
            connector.connect()
            driver.connect.assert_called_once()
        finally:
            connector.close()


def test_close(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    with patch.object(
        connector,
        "_load_driver",
        return_value=driver,
    ):
        connector.connect()
    connector.close()
    assert not connector.connected
    driver.connect.return_value.close.assert_called_once()


def test_close_idempotent(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    with patch.object(
        connector,
        "_load_driver",
        return_value=driver,
    ):
        connector.connect()
    connector.close()
    connector.close()
    driver.connect.return_value.close.assert_called_once()


def test_close_without_connection(
    connector: TeradataConnector,
) -> None:
    connector.close()
    assert not connector.connected


def test_context_manager(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    with (
        patch.object(
            connector,
            "_load_driver",
            return_value=driver,
        ),
        connector as active,
    ):
        assert active is connector
        assert active.connected
    assert not connector.connected
    driver.connect.return_value.close.assert_called_once()


def test_context_manager_exception(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    with (
        patch.object(
            connector,
            "_load_driver",
            return_value=driver,
        ),
        pytest.raises(RuntimeError),
        connector,
    ):
        raise RuntimeError("Failure")
    assert not connector.connected
    driver.connect.return_value.close.assert_called_once()


def test_reconnect(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    with patch.object(
        connector,
        "_load_driver",
        return_value=driver,
    ):
        with connector:
            assert connector.connected
        with connector:
            assert connector.connected
    assert driver.connect.call_count == 2
    assert not connector.connected


def test_independent_connections(
    config: TeradataConfig,
    driver: Mock,
) -> None:
    first = TeradataConnector(config)
    second = TeradataConnector(config)
    first_connection = Mock()
    second_connection = Mock()
    driver.connect.side_effect = [
        first_connection,
        second_connection,
    ]
    with (
        patch.object(
            TeradataConnector,
            "_load_driver",
            return_value=driver,
        ),
        first,
        second,
    ):
        assert first.connected
        assert second.connected
        assert first._get_connection() is first_connection
        assert second._get_connection() is second_connection
    first_connection.close.assert_called_once()
    second_connection.close.assert_called_once()


def test_shared_credentials_retrieved_once(
    credential_loader: Mock,
    driver: Mock,
) -> None:
    with patch(
        "replay.connectors.teradata._load_credentials",
        new=credential_loader,
    ):
        config = TeradataConfig.from_secret(
            host="teradata.example.com",
            secret_name="my_secret",
        )
        driver.connect.side_effect = [Mock(), Mock()]
        with (
            patch.object(
                TeradataConnector,
                "_load_driver",
                return_value=driver,
            ),
            TeradataConnector(config),
            TeradataConnector(config),
        ):
            pass
    credential_loader.assert_called_once()
    assert driver.connect.call_count == 2


# Connection error tests


def test_connection_failure(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    driver.connect.side_effect = RuntimeError("Connection failed")
    with (
        patch.object(
            connector,
            "_load_driver",
            return_value=driver,
        ),
        pytest.raises(ConnectionError),
    ):
        connector.connect()
    assert not connector.connected


def test_connection_error_hides_credentials(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    driver.connect.side_effect = RuntimeError(
        "Authentication failed: password=test_password"
    )
    with (
        patch.object(
            connector,
            "_load_driver",
            return_value=driver,
        ),
        pytest.raises(ConnectionError) as exc,
    ):
        connector.connect()
    assert "test_password" not in str(exc.value)
    assert exc.value.__cause__ is None
    assert exc.value.__suppress_context__


def test_close_failure(
    connector: TeradataConnector,
    driver: Mock,
) -> None:
    driver.connect.return_value.close.side_effect = RuntimeError("Cleanup failed")
    with patch.object(
        connector,
        "_load_driver",
        return_value=driver,
    ):
        connector.connect()
    with pytest.raises(ConnectionError):
        connector.close()
    assert not connector.connected


def test_get_connection_without_connecting(
    connector: TeradataConnector,
) -> None:
    with pytest.raises(ConnectorClosedError):
        connector._get_connection()


def test_connection_uses_keyring_and_native_driver() -> None:
    keyring, driver = Mock(), Mock()
    keyring.get_password.side_effect = ["demo", "test-password"]
    with (
        patch(
            "replay.connectors.teradata.import_module", side_effect=[keyring, driver]
        ),
        TeradataConnector(
            TeradataConfig(host="example", database="ops", service="test-service")
        ),
    ):
        pass
    assert [call.args for call in keyring.get_password.call_args_list] == [
        ("test-service", "username"),
        ("test-service", "password"),
    ]
    driver.connect.assert_called_once_with(
        host="example",
        user="demo",
        password="test-password",
        logmech="LDAP",
        encryptdata="true",
        database="ops",
    )


def test_default_config_never_sends_partial_credentials() -> None:
    with pytest.raises(ConnectorConfigurationError):
        TeradataConfig(user="demo")
    with pytest.raises(ConnectorConfigurationError):
        TeradataConfig(password="demo")


# Optional driver tests


def test_lazy_driver_loading(
    config: TeradataConfig,
) -> None:
    with patch("replay.connectors.teradata.import_module") as importer:
        connector = TeradataConnector(config)
        assert not connector.connected
    importer.assert_not_called()


def test_load_driver(driver: Mock) -> None:
    with patch(
        "replay.connectors.teradata.import_module",
        return_value=driver,
    ) as importer:
        result = TeradataConnector._load_driver()
    assert result is driver
    importer.assert_called_once_with("teradatasql")


def test_missing_driver(
    connector: TeradataConnector,
) -> None:
    with (
        patch(
            "replay.connectors.teradata.import_module",
            side_effect=ModuleNotFoundError(name="teradatasql"),
        ),
        pytest.raises(
            ConnectorDependencyError,
            match="teradata extra",
        ),
    ):
        connector.connect()
    assert not connector.connected


def test_missing_driver_dependency(
    connector: TeradataConnector,
) -> None:
    with (
        patch(
            "replay.connectors.teradata.import_module",
            side_effect=ModuleNotFoundError(name="driver_dependency"),
        ),
        pytest.raises(ConnectorDependencyError),
    ):
        connector.connect()


@pytest.mark.parametrize(
    "error",
    [
        ImportError("Import failed"),
        OSError("Shared library unavailable"),
    ],
)
def test_driver_import_failure(
    connector: TeradataConnector,
    error: Exception,
) -> None:
    with (
        patch(
            "replay.connectors.teradata.import_module",
            side_effect=error,
        ),
        pytest.raises(ConnectorDependencyError),
    ):
        connector.connect()


# Extraction interface tests


def test_extract_without_connection(
    connector: TeradataConnector,
    extraction_request: ExtractionRequest,
    tmp_path: Path,
) -> None:
    with pytest.raises(ConnectorClosedError):
        connector.extract(
            extraction_request,
            tmp_path / "flights.parquet",
        )


def test_extract_driver_failure_closes_cursor(
    connector: TeradataConnector,
    extraction_request: ExtractionRequest,
    driver: Mock,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "flights.parquet"
    cursor = driver.connect.return_value.cursor.return_value
    cursor.execute.side_effect = RuntimeError("driver failed")
    with (
        patch.object(
            connector,
            "_load_driver",
            return_value=driver,
        ),
        connector,
        pytest.raises(ExtractionError, match="Teradata extraction failed"),
    ):
        connector.extract(
            extraction_request,
            destination,
        )
    cursor.close.assert_called_once_with()
    assert not destination.exists()


def test_extract_cancelled(
    connector: TeradataConnector,
    extraction_request: ExtractionRequest,
    driver: Mock,
    tmp_path: Path,
) -> None:
    event = Event()
    event.set()
    with (
        patch.object(
            connector,
            "_load_driver",
            return_value=driver,
        ),
        connector,
        pytest.raises(ExtractionCancelledError),
    ):
        connector.extract(
            extraction_request,
            tmp_path / "flights.parquet",
            cancel_event=event,
        )


# Exception hierarchy tests


@pytest.mark.parametrize(
    "error_type",
    [
        ConnectorDependencyError,
        ConnectorConfigurationError,
        CredentialError,
    ],
)
def test_exception_hierarchy(
    error_type: type[Exception],
) -> None:
    assert issubclass(error_type, ReplayError)


DESCRIPTION = [
    ("id", None, None, None, None, None, True),
    ("amount", None, None, None, 10, 2, True),
    ("created", None, None, None, None, None, True),
]
TYPES = ["INTEGER", "DECIMAL", "TIMESTAMP(6)"]


class Cursor:
    description = DESCRIPTION
    columntypename = TYPES

    def __init__(self, batches: list[list[tuple[object, ...]]]) -> None:
        self.batches = iter(batches)
        self.closed = False

    def execute(self, sql: str, params: tuple[object, ...]) -> None:
        self.executed = (sql, params)

    def fetchmany(self, size: int) -> list[tuple[object, ...]]:
        return next(self.batches, [])

    def close(self) -> None:
        self.closed = True


class Connection:
    def __init__(self, cursor: Cursor) -> None:
        self.result = cursor

    def cursor(self) -> Cursor:
        return self.result

    def close(self) -> None:
        pass


def batch_connector(cursor: Cursor) -> TeradataConnector:
    instance = TeradataConnector(TeradataConfig("host", "user", "password"))
    instance._connection = Connection(cursor)
    return instance


def test_batches_preserve_metadata_with_null_first_batch(tmp_path: Path) -> None:
    cursor = Cursor(
        [[(None, None, None)], [(7, Decimal("12.34"), datetime(2026, 1, 1))]]
    )
    events = []
    result = batch_connector(cursor).extract(
        ExtractionRequest(
            TableReference("t", "ops"),
            full_table=True,
            limits=ExtractionLimits(batch_size=1),
        ),
        tmp_path / "out.parquet",
        on_progress=events.append,
    )
    table = pq.read_table(result.path)
    assert result.row_count == 2 and cursor.closed
    assert table.schema.field("id").type == pa.int32()
    assert table.schema.field("amount").type == pa.decimal128(10, 2)
    assert table.column("amount").to_pylist() == [None, Decimal("12.34")]
    assert events[-1].status == "complete" and events[-1].batches_fetched == 2


def test_empty_and_unsupported_types(tmp_path: Path) -> None:
    result = batch_connector(Cursor([])).extract(
        ExtractionRequest(TableReference("t"), full_table=True),
        tmp_path / "empty.parquet",
    )
    assert pq.read_table(result.path).schema == arrow_schema(DESCRIPTION, TYPES)
    with pytest.raises(ExtractionError, match="Unsupported Teradata type"):
        arrow_schema([DESCRIPTION[0]], ["TIMESTAMP WITH TIME ZONE"])


def test_limit_and_cancellation_leave_no_output(tmp_path: Path) -> None:
    cursor = Cursor([[(1, None, None), (2, None, None)]])
    request = ExtractionRequest(
        TableReference("t"),
        full_table=True,
        limits=ExtractionLimits(max_rows_per_table=1),
    )
    with pytest.raises(ExtractionLimitError):
        batch_connector(cursor).extract(request, tmp_path / "out.parquet")
    assert cursor.closed and not list(tmp_path.iterdir())
    cancel = Event()
    cancel.set()
    with pytest.raises(ExtractionCancelledError):
        batch_connector(Cursor([])).extract(
            request, tmp_path / "out.parquet", cancel_event=cancel
        )


def test_cancel_between_batches_cleans_up(tmp_path: Path) -> None:
    cancel = Event()
    cursor = Cursor([[(1, None, None)], [(2, None, None)]])
    events = []

    def on_progress(event: ExtractionProgress) -> None:
        events.append(event)
        if event.batches_fetched == 1:
            cancel.set()

    with pytest.raises(ExtractionCancelledError):
        batch_connector(cursor).extract(
            ExtractionRequest(TableReference("t"), full_table=True),
            tmp_path / "out.parquet",
            on_progress=on_progress,
            cancel_event=cancel,
        )
    assert cursor.closed and not list(tmp_path.iterdir())
    assert events[-1].status == "cancelled"


def test_byte_limit_and_existing_destination(tmp_path: Path) -> None:
    destination = tmp_path / "out.parquet"
    request = ExtractionRequest(
        TableReference("t"), full_table=True, limits=ExtractionLimits(max_total_bytes=1)
    )
    with pytest.raises(ExtractionLimitError):
        batch_connector(Cursor([])).extract(request, destination)
    assert not destination.exists()
    destination.write_bytes(b"existing")
    with pytest.raises(ExtractionError, match="already exists"):
        batch_connector(Cursor([])).extract(request, destination)
    assert destination.read_bytes() == b"existing"


class FakeCursor:
    description = [("id", None, None, None, None, None, True)]
    columntypename = ["INTEGER"]

    def __init__(self, batches: list[list[tuple[int]]]) -> None:
        self.batches = iter(batches)
        self.closed = False
        self.fetch_sizes: list[int] = []
        self.on_fetch: Callable[[], None] = lambda: None
        self.on_close: Callable[[], None] = lambda: None

    def execute(self, sql: str, params: tuple[object, ...]) -> None:
        pass

    def fetchmany(self, size: int) -> list[tuple[int]]:
        self.fetch_sizes.append(size)
        self.on_fetch()
        return next(self.batches, [])

    def close(self) -> None:
        self.closed = True
        self.on_close()


class FakeConnection:
    def __init__(self, cursor: FakeCursor) -> None:
        self.cursor_value = cursor

    def cursor(self) -> FakeCursor:
        return self.cursor_value

    def close(self) -> None:
        pass


def safety_connector(cursor: FakeCursor) -> TeradataConnector:
    result = TeradataConnector(TeradataConfig("host", "user", "password"))
    result._connection = FakeConnection(cursor)
    return result


def request(**limits: int) -> ExtractionRequest:
    return ExtractionRequest(
        TableReference("flights", "ops"),
        full_table=True,
        limits=ExtractionLimits(**limits),
    )


def test_exact_row_limit_is_not_truncated(tmp_path: Path) -> None:
    cursor = FakeCursor([[(1,), (2,)], []])
    result = safety_connector(cursor).extract(
        request(max_rows_per_table=2, batch_size=2), tmp_path / "flights.parquet"
    )
    assert result.row_count == 2
    assert pq.read_table(result.path).column("id").to_pylist() == [1, 2]
    assert cursor.closed


def test_fetch_is_bounded_by_remaining_rows_plus_one(tmp_path: Path) -> None:
    cursor = FakeCursor([[(1,)], [(2,)], []])
    safety_connector(cursor).extract(
        request(max_rows_per_table=2, batch_size=100), tmp_path / "flights.parquet"
    )
    assert cursor.fetch_sizes == [3, 2, 1]


def test_total_row_limit_fails_without_publishing(tmp_path: Path) -> None:
    cursor = FakeCursor([[(1,)], [(2,)]])
    events: list[ExtractionProgress] = []
    with pytest.raises(ExtractionLimitError) as error:
        safety_connector(cursor).extract(
            request(max_total_rows=1),
            tmp_path / "flights.parquet",
            on_progress=events.append,
        )
    assert (error.value.limit, error.value.maximum, error.value.actual) == (
        "max_total_rows",
        1,
        2,
    )
    assert cursor.closed and not list(tmp_path.iterdir())
    assert events[-1].status == ExtractionStatus.FAILED


def test_timeout_after_fetch_discards_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr("replay.connectors.teradata.perf_counter", lambda: clock[0])
    cursor = FakeCursor([[(1,)], [(2,)]])
    count = [0]

    def advance_clock() -> None:
        count[0] += 1
        if count[0] == 2:
            clock[0] = 2.0

    cursor.on_fetch = advance_clock
    events: list[ExtractionProgress] = []
    with pytest.raises(ExtractionTimeoutError):
        safety_connector(cursor).extract(
            request(timeout_seconds=1),
            tmp_path / "flights.parquet",
            on_progress=events.append,
        )
    assert cursor.closed and not list(tmp_path.iterdir())
    assert events[-1].status == ExtractionStatus.FAILED


def test_driver_fetch_failure_after_batch_discards_partial_output(
    tmp_path: Path,
) -> None:
    cursor = FakeCursor([[(1,)]])
    count = [0]

    def fail_second_fetch() -> None:
        count[0] += 1
        if count[0] == 2:
            raise RuntimeError("fetch failed")

    cursor.on_fetch = fail_second_fetch
    with pytest.raises(ExtractionError):
        safety_connector(cursor).extract(request(), tmp_path / "flights.parquet")
    assert cursor.closed and not list(tmp_path.iterdir())


def test_destination_created_during_extraction_is_preserved(tmp_path: Path) -> None:
    destination = tmp_path / "flights.parquet"
    cursor = FakeCursor([[(1,)]])

    def concurrent_write() -> None:
        destination.write_bytes(b"concurrent writer")

    cursor.on_close = concurrent_write
    with pytest.raises(ExtractionError):
        safety_connector(cursor).extract(request(), destination)
    assert destination.read_bytes() == b"concurrent writer"
    assert list(tmp_path.iterdir()) == [destination]


def test_cleanup_error_does_not_replace_limit_failure(tmp_path: Path) -> None:
    cursor = FakeCursor([[(1,), (2,)]])

    def fail_close() -> None:
        raise RuntimeError("close failed")

    cursor.on_close = fail_close
    with pytest.raises(ExtractionLimitError):
        safety_connector(cursor).extract(
            request(max_rows_per_table=1), tmp_path / "flights.parquet"
        )
    assert not list(tmp_path.iterdir())


def test_missing_keyring_credentials() -> None:
    module = Mock()
    module.get_password.return_value = None
    with (
        patch("replay.connectors.teradata.import_module", return_value=module),
        pytest.raises(CredentialError),
    ):
        TeradataConfig(host="example").connection_parameters()


def test_from_secret_preserves_service_and_credential_errors() -> None:
    aws = Mock()
    aws.client.return_value.get_secret_value.return_value = {
        "SecretString": '{"username":"demo","password":"secret"}'
    }
    with patch("replay.connectors.teradata.import_module", return_value=aws):
        config = TeradataConfig.from_secret(
            host="example",
            secret_name="my-secret",
            service="custom-service",
        )
    assert config.service == "custom-service"

    aws.client.return_value.get_secret_value.return_value = {"SecretString": "not-json"}
    with (
        patch("replay.connectors.teradata.import_module", return_value=aws),
        pytest.raises(CredentialError, match="not valid JSON"),
    ):
        TeradataConfig.from_secret(host="example", secret_name="my-secret")

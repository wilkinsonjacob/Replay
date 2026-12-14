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

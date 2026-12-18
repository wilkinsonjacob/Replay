from pathlib import Path
from unittest.mock import patch

import pytest
from rich.text import Text
from typer.testing import CliRunner

from replay.cli import app, main
from replay.connectors import LocalFileConnector
from replay.debugger import Debugger
from replay.tui.extraction import ExtractionApp

runner = CliRunner()


@pytest.fixture
def cli_inputs(tmp_path: Path) -> tuple[Path, Path]:

    data = tmp_path / "data"

    data.mkdir()

    (data / "flights.csv").write_text(
        "flight_id,origin,passengers\n1001,ATL,180\n1002,ATL,150\n1003,JFK,200\n",
        encoding="utf-8",
    )

    sql_file = tmp_path / "query.sql"

    sql_file.write_text(
        "SELECT * FROM flights",
        encoding="utf-8",
    )

    return sql_file, data


def test_cli_help() -> None:

    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0

    assert "debug" in result.output


def test_cli_debug_help() -> None:

    result = runner.invoke(app, ["debug", "--help"])

    assert result.exit_code == 0

    help_text = Text.from_ansi(result.output).plain
    assert "--data" in help_text
    assert "--page-size" in help_text
    assert "--lazy" in help_text
    assert "--max-concurrent-tables" in help_text
    for description in (
        "replay.toml",
        "Teradata server hostname",
        "AWS Secrets Manager",
        "Default Teradata database",
        "YYYY-MM-DD",
        "First day to include",
        "Last day to include",
        "Stop if any table",
        "Stop if all tables combined",
        "combined extract files",
        "Rows to fetch",
        "Maximum tables to extract",
        "Time limit in seconds",
        "Show sources or",
    ):
        assert description in help_text


def test_cli_lazy(cli_inputs: tuple[Path, Path]) -> None:
    sql, data = cli_inputs
    sql.write_text("SELECT origin FROM flights WHERE passengers > 150 ORDER BY origin")
    with patch("replay.cli.ReplayApp") as ui:
        result = runner.invoke(app, ["debug", str(sql), "--data", str(data), "--lazy"])
    assert result.exit_code == 0
    snapshot = ui.call_args.args[0].result
    assert len(snapshot.stages) == 2 < len(snapshot.plan)
    assert snapshot.equivalent


def test_remote_plan_without_credentials(cli_inputs: tuple[Path, Path]) -> None:
    sql, _ = cli_inputs
    sql.write_text(
        "SELECT ZEROIFNULL(f.id) AS id FROM ops.flights f JOIN ref.airports a ON f.id=a.id",
        encoding="utf8",
    )
    with (
        patch("replay.cli.TeradataConnector") as connector,
        patch("replay.config.ReplayConfig.teradata_config") as credentials,
    ):
        result = runner.invoke(
            app,
            [
                "debug",
                str(sql),
                "--source",
                "teradata",
                "--dry-run",
                "--date",
                "2024-02-29",
                "--date-column",
                "ops.flights=day",
                "--predicate",
                "ops.flights=id=1",
                "--full-table",
                "ref.airports",
                "--max-rows",
                "12",
            ],
        )
    assert result.exit_code == 0, result.output
    assert "2024-02-29, 2024-03-01" in result.output
    assert "ref.airports (FULL TABLE)" in result.output
    assert "COALESCE" in result.output and "max_rows_per_table=12" in result.output
    connector.assert_not_called()
    credentials.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--full-table", "flights", "--date", "2026-01-01"],
        ["--predicate", "flights=id>0; DELETE FROM flights"],
        ["--full-table", "flights", "--lookback", "0d"],
        ["--full-table", "flights", "--table", "missing"],
    ],
)
def test_invalid_remote_plan(cli_inputs: tuple[Path, Path], args: list[str]) -> None:
    with patch("replay.config.ReplayConfig.teradata_config") as credentials:
        result = runner.invoke(
            app, ["debug", str(cli_inputs[0]), "--source", "teradata", *args]
        )
    assert result.exit_code == 1
    credentials.assert_not_called()


@pytest.mark.parametrize("interactive", [True, False])
def test_remote_debug(cli_inputs: tuple[Path, Path], interactive: bool) -> None:
    sql, data = cli_inputs
    run = ExtractionApp.run

    def headless(screen: ExtractionApp) -> bool | None:
        return run(screen, headless=True)

    with (
        patch("replay.cli._interactive", return_value=interactive),
        patch.object(
            ExtractionApp, "run", autospec=True, side_effect=headless
        ) as progress,
        patch("replay.cli.TeradataConnector", return_value=LocalFileConnector(data)),
        patch("replay.config.ReplayConfig.teradata_config"),
        patch("replay.cli.ReplayApp") as tui,
    ):
        result = runner.invoke(
            app, ["debug", str(sql), "--source", "teradata", "--full-table", "flights"]
        )
    assert result.exit_code == 0, result.output
    assert progress.call_count == int(interactive)
    tui.return_value.run.assert_called_once()
    debugger = tui.call_args.args[0]
    assert debugger.result.equivalent
    assert not debugger.datasets["flights"].exists()


def test_remote_config_preserves_date_filter(cli_inputs: tuple[Path, Path]) -> None:
    sql, _ = cli_inputs
    config = sql.with_suffix(".toml")
    config.write_text('[tables.flights]\ndate_column="flight_date"', encoding="utf8")
    result = runner.invoke(
        app,
        [
            "debug",
            str(sql),
            "--source",
            "teradata",
            "--dry-run",
            "--config",
            str(config),
            "--lookback",
            "7d",
            "--predicate",
            "flights=passengers > 10",
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"flight_date" >= ?' in result.output and "passengers > 10" in result.output


def test_qualified_rule_for_unqualified_source(cli_inputs: tuple[Path, Path]) -> None:
    result = runner.invoke(
        app,
        [
            "debug",
            str(cli_inputs[0]),
            "--source",
            "teradata",
            "--full-table",
            "operations.flights",
            "--dry-run",
        ],
    )
    assert result.exit_code == 1
    assert "operations.flights" in result.output
    assert "names from the SQL: flights" in " ".join(result.output.split())


def test_save_and_replay_offline(cli_inputs: tuple[Path, Path]) -> None:
    sql, data = cli_inputs
    path = data.parent / "saved"
    remote = [
        "debug",
        str(sql),
        "--source",
        "teradata",
        "--full-table",
        "flights",
        "--save-snapshot",
        str(path),
    ]
    with (
        patch("replay.cli.TeradataConnector", return_value=LocalFileConnector(data)),
        patch("replay.config.ReplayConfig.teradata_config"),
        patch("replay.cli.ReplayApp"),
    ):
        assert runner.invoke(app, [*remote, "--dry-run"]).exit_code == 0
        assert not path.exists()
        result = runner.invoke(app, remote)
        assert result.exit_code == 0, result.output
    moved = path.rename(data.parent / "moved")
    (data / "flights.csv").unlink()
    sql.write_text("SELECT ZEROIFNULL(passengers) AS n FROM flights", encoding="utf8")
    offline = ["debug", str(sql), "--snapshot", str(moved)]
    with (
        patch("replay.cli.load_config") as config,
        patch("replay.cli.TeradataConnector") as connector,
        patch("replay.cli.ReplayApp") as tui,
    ):
        preview = runner.invoke(app, [*offline, "--dry-run"])
        assert "flights: 3 rows" in preview.output
        tui.assert_not_called()
        result = runner.invoke(app, offline)
        assert result.exit_code == 0, result.output
        assert tui.call_args.args[0].result.equivalent
        sql.write_text("SELECT * FROM missing", encoding="utf8")
        assert "Missing snapshot tables" in runner.invoke(app, offline).output
        config.assert_not_called()
        connector.assert_not_called()


def test_cli_version() -> None:

    with patch("replay.cli.version", return_value="0.1.0"):
        result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0

    assert "Replay 0.1.0" in result.output


def test_cli_short_version() -> None:

    with patch("replay.cli.version", return_value="0.1.0"):
        result = runner.invoke(app, ["-V"])

    assert result.exit_code == 0

    assert "Replay 0.1.0" in result.output


def test_cli_unknown_command() -> None:

    result = runner.invoke(app, ["unknown"])

    assert result.exit_code == 2


def test_cli_missing_arguments() -> None:

    result = runner.invoke(app, ["debug"])

    assert result.exit_code == 2


def test_cli_missing_data_option(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, _ = cli_inputs

    result = runner.invoke(
        app,
        ["debug", str(sql_file)],
    )

    assert result.exit_code == 2


def test_cli_missing_sql_file(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    result = runner.invoke(
        app,
        [
            "debug",
            str(sql_file.parent / "missing.sql"),
            "--data",
            str(data),
        ],
    )

    assert result.exit_code == 2


def test_cli_missing_data_directory(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    result = runner.invoke(
        app,
        [
            "debug",
            str(sql_file),
            "--data",
            str(data / "missing"),
        ],
    )

    assert result.exit_code == 2


def test_cli_sql_argument_is_directory(
    cli_inputs: tuple[Path, Path],
) -> None:

    _, data = cli_inputs

    result = runner.invoke(
        app,
        ["debug", str(data), "--data", str(data)],
    )

    assert result.exit_code == 2


def test_cli_data_argument_is_file(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    result = runner.invoke(
        app,
        [
            "debug",
            str(sql_file),
            "--data",
            str(data / "flights.csv"),
        ],
    )

    assert result.exit_code == 2


@pytest.mark.parametrize("page_size", ["0", "-1", "-100", "abc"])
def test_cli_invalid_page_size(
    cli_inputs: tuple[Path, Path],
    page_size: str,
) -> None:

    sql_file, data = cli_inputs

    result = runner.invoke(
        app,
        [
            "debug",
            str(sql_file),
            "--data",
            str(data),
            "--page-size",
            page_size,
        ],
    )

    assert result.exit_code == 2


@pytest.mark.parametrize("sql", ["", " ", "\n\t"])
def test_cli_empty_sql(
    cli_inputs: tuple[Path, Path],
    sql: str,
) -> None:

    sql_file, data = cli_inputs

    sql_file.write_text(sql, encoding="utf-8")

    result = runner.invoke(
        app,
        ["debug", str(sql_file), "--data", str(data)],
    )

    assert result.exit_code == 1

    assert "SQL file is empty" in result.output


def test_cli_empty_data_directory(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    (data / "flights.csv").unlink()

    result = runner.invoke(
        app,
        ["debug", str(sql_file), "--data", str(data)],
    )

    assert result.exit_code == 1

    assert "No CSV or Parquet datasets found" in result.output


def test_cli_invalid_sql(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    sql_file.write_text(
        "SELECT FROM",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["debug", str(sql_file), "--data", str(data)],
    )

    assert result.exit_code == 1

    assert "Error:" in result.output


def test_cli_unsupported_sql(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    sql_file.write_text(
        "DELETE FROM flights",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["debug", str(sql_file), "--data", str(data)],
    )

    assert result.exit_code == 1


def test_cli_unregistered_dataset(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    sql_file.write_text(
        "SELECT * FROM missing_table",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["debug", str(sql_file), "--data", str(data)],
    )

    assert result.exit_code == 1

    assert "missing_table" in result.output


def test_cli_successful_execution(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp") as tui:
        result = runner.invoke(
            app,
            ["debug", str(sql_file), "--data", str(data)],
        )

        assert result.exit_code == 0, result.output

        tui.assert_called_once()

        tui.return_value.run.assert_called_once_with()


def test_cli_default_page_size(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp") as tui:
        result = runner.invoke(
            app,
            ["debug", str(sql_file), "--data", str(data)],
        )

        assert result.exit_code == 0

        assert tui.call_args.kwargs["page_size"] is None


def test_cli_custom_page_size(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp") as tui:
        result = runner.invoke(
            app,
            [
                "debug",
                str(sql_file),
                "--data",
                str(data),
                "--page-size",
                "25",
            ],
        )

        assert result.exit_code == 0

        assert tui.call_args.kwargs["page_size"] == 25


def test_cli_short_data_option(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp"):
        result = runner.invoke(
            app,
            ["debug", str(sql_file), "-d", str(data)],
        )

    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], True),
        (["--verify"], True),
        (["--no-verify"], None),
    ],
)
def test_cli_verification(
    cli_inputs: tuple[Path, Path],
    options: list[str],
    expected: bool | None,
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp") as tui:
        result = runner.invoke(
            app,
            [
                "debug",
                str(sql_file),
                "--data",
                str(data),
                *options,
            ],
        )

        assert result.exit_code == 0

        debugger = tui.call_args.args[0]

        assert isinstance(debugger, Debugger)

        assert debugger.result is not None

        assert debugger.result.equivalent is expected


def test_cli_passes_executed_debugger(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp") as tui:
        result = runner.invoke(
            app,
            ["debug", str(sql_file), "--data", str(data)],
        )

        assert result.exit_code == 0

        debugger = tui.call_args.args[0]

        assert isinstance(debugger, Debugger)

        assert debugger.result is not None

        assert len(debugger.result.stages) == 1

        assert debugger.result.stages[0].row_count == 3


def test_cli_closes_debugger(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp") as tui:
        result = runner.invoke(
            app,
            ["debug", str(sql_file), "--data", str(data)],
        )

        assert result.exit_code == 0

        debugger = tui.call_args.args[0]

        assert debugger.closed


def test_cli_closes_debugger_after_tui_failure(
    cli_inputs: tuple[Path, Path],
) -> None:

    sql_file, data = cli_inputs

    with patch("replay.cli.ReplayApp") as tui:
        tui.return_value.run.side_effect = RuntimeError("Unexpected TUI failure")

        result = runner.invoke(
            app,
            ["debug", str(sql_file), "--data", str(data)],
        )

        assert result.exit_code == 1

        assert isinstance(result.exception, RuntimeError)

        debugger = tui.call_args.args[0]

        assert debugger.closed


def test_cli_main() -> None:

    with patch("replay.cli.app") as mock_app:
        main()

    mock_app.assert_called_once_with()

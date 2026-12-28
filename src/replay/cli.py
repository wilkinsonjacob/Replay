import re
import sys
from datetime import date as calendar_date
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from rich.console import Console

from replay.config import TableSettings, load_config
from replay.connectors import ExtractionManager, TeradataConnector
from replay.connectors.discovery import discover_sources
from replay.connectors.predicates import build_extraction_query
from replay.debugger import Debugger
from replay.exceptions import ReplayError
from replay.planner import Planner
from replay.snapshots import check_destination, load_snapshot, save_snapshot
from replay.tui import ReplayApp
from replay.tui.extraction import ExtractionApp, Preparation

app = typer.Typer(
    name="replay",
    help="An interactive SQL pipeline debugger.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

stderr = Console(stderr=True)


def _interactive() -> bool:
    """Return whether stdin and stdout are both interactive TTYs."""
    return bool(sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty())


def version_callback(value: bool) -> None:
    """Print the installed package version and exit when requested."""
    if value:
        typer.echo(f"Replay {version('replay')}")
        raise typer.Exit()


@app.callback()
def root(
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=version_callback,
            is_eager=True,
            help="Display the installed version.",
        ),
    ] = False,
) -> None:
    """Inspect and debug SQL transformations locally."""


def _parse_assignments(items: list[str]) -> dict[str, str]:
    """Parse unique TABLE=VALUE CLI option entries into a lowercase-keyed dict."""
    result: dict[str, str] = {}
    for item in items:
        key, _, value = item.partition("=")
        key = key.strip().lower()
        if not key or not value.strip() or key in result:
            raise ValueError("Expected a unique TABLE=VALUE per option")
        result[key] = value.strip()
    return result


def _rules(
    columns: list[str], predicates: list[str], full: list[str]
) -> dict[str, TableSettings]:
    """Combine CLI table-level date, predicate, and full-table options."""
    dates = _parse_assignments(columns)
    filters = _parse_assignments(predicates)
    whole = {name.lower() for name in full}
    return {
        key: TableSettings(dates.get(key), filters.get(key), key in whole)
        for key in dates.keys() | filters.keys() | whole
    }


@app.command()
def debug(
    sql_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
            help="Path to the SQL file to debug.",
        ),
    ],
    data: Annotated[
        Path | None,
        typer.Option(
            "--data",
            "-d",
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            resolve_path=True,
            rich_help_panel="Input and snapshots",
            help="Read local CSV and Parquet files. File names without extensions become table names.",
        ),
    ] = None,
    source: Annotated[
        str,
        typer.Option(
            metavar="local|teradata",
            rich_help_panel="Input and snapshots",
            help="Choose local files or extract tables from Teradata.",
        ),
    ] = "local",
    config: Annotated[
        Path | None,
        typer.Option(
            rich_help_panel="Teradata connection",
            help="Read Teradata settings from a TOML file. Replay looks for replay.toml in the current directory by default.",
        ),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="Teradata connection", help="Teradata server hostname."
        ),
    ] = None,
    secret_name: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="Teradata connection",
            help="AWS Secrets Manager secret name for Teradata credentials.",
        ),
    ] = None,
    database: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="Teradata connection",
            help="Default Teradata database for unqualified table names.",
        ),
    ] = None,
    date: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="Teradata filters", help="Extract one day (YYYY-MM-DD)."
        ),
    ] = None,
    since: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="Teradata filters",
            help="First day to include (YYYY-MM-DD). Pair with --until.",
        ),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="Teradata filters",
            help="Last day to include (YYYY-MM-DD). Pair with --since.",
        ),
    ] = None,
    lookback: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="Teradata filters",
            help="Include today and prior days. For example, 7d covers seven calendar days.",
        ),
    ] = None,
    date_column: Annotated[
        list[str] | None,
        typer.Option(
            rich_help_panel="Teradata filters",
            help="Apply the date window to TABLE=COLUMN. Repeat for each dated table.",
        ),
    ] = None,
    predicate: Annotated[
        list[str] | None,
        typer.Option(
            rich_help_panel="Teradata filters",
            help="Filter rows with TABLE=CONDITION. Quote the whole argument and repeat per table.",
        ),
    ] = None,
    full_table: Annotated[
        list[str] | None,
        typer.Option(
            rich_help_panel="Teradata filters",
            help="Extract TABLE without filtering. Repeat for each unfiltered table.",
        ),
    ] = None,
    table: Annotated[
        list[str] | None,
        typer.Option(
            rich_help_panel="Teradata filters",
            help="Check the SQL source list. If used, repeat for every source table.",
        ),
    ] = None,
    max_rows: Annotated[
        int | None,
        typer.Option(
            rich_help_panel="Teradata extraction limits",
            help="Stop if any table exceeds this row count.",
        ),
    ] = None,
    max_total_rows: Annotated[
        int | None,
        typer.Option(
            rich_help_panel="Teradata extraction limits",
            help="Stop if all tables combined exceed this row count.",
        ),
    ] = None,
    max_total_bytes: Annotated[
        int | None,
        typer.Option(
            rich_help_panel="Teradata extraction limits",
            help="Stop if combined extract files exceed this many bytes.",
        ),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option(
            rich_help_panel="Teradata extraction limits",
            help="Rows to fetch per Teradata batch.",
        ),
    ] = None,
    max_concurrent_tables: Annotated[
        int | None,
        typer.Option(
            rich_help_panel="Teradata extraction limits",
            help="Maximum tables to extract at once.",
        ),
    ] = None,
    timeout_seconds: Annotated[
        int | None,
        typer.Option(
            rich_help_panel="Teradata extraction limits",
            help="Time limit in seconds for each table extraction.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            rich_help_panel="Debugger",
            help="Show sources or extraction SQL and exit without connecting to Teradata or opening the debugger.",
        ),
    ] = False,
    save_to: Annotated[
        Path | None,
        typer.Option(
            "--save-snapshot",
            rich_help_panel="Input and snapshots",
            help="Save a Teradata extraction to a new snapshot directory.",
        ),
    ] = None,
    snapshot: Annotated[
        Path | None,
        typer.Option(
            rich_help_panel="Input and snapshots",
            help="Open a saved Teradata snapshot offline. Omit --data and --source teradata.",
        ),
    ] = None,
    memory_limit: Annotated[
        str | None,
        typer.Option(
            rich_help_panel="DuckDB resources",
            help="DuckDB buffer memory limit, e.g. 512MB.",
        ),
    ] = None,
    threads: Annotated[
        int | None,
        typer.Option(
            min=1,
            rich_help_panel="DuckDB resources",
            help="Maximum DuckDB worker threads.",
        ),
    ] = None,
    spill_dir: Annotated[
        Path | None,
        typer.Option(
            rich_help_panel="DuckDB resources",
            help="Parent directory for DuckDB spill files and temporary Parquet stages.",
        ),
    ] = None,
    page_size: Annotated[
        int | None,
        typer.Option(
            "--page-size",
            min=1,
            rich_help_panel="Debugger",
            help="Rows per page for this run (defaults to saved settings or 100).",
        ),
    ] = None,
    parquet_stages: Annotated[
        bool,
        typer.Option(
            "--parquet-stages",
            rich_help_panel="Debugger",
            help="Store compatible stage outputs in temporary Parquet files.",
        ),
    ] = False,
    stage_cache: Annotated[
        int | None,
        typer.Option(
            min=2,
            rich_help_panel="Debugger",
            help="Keep this many intermediate stages. Enables lazy loading. Statement outputs stay loaded.",
        ),
    ] = None,
    lazy: Annotated[
        bool,
        typer.Option(
            "--lazy",
            rich_help_panel="Debugger",
            help="Load intermediate stages on first inspection.",
        ),
    ] = False,
    verify: Annotated[
        bool,
        typer.Option(
            "--verify/--no-verify",
            rich_help_panel="Debugger",
            help="Compare each statement output with its original query.",
        ),
    ] = True,
) -> None:
    """Run a SQL file and inspect its stages.

    Choose --data DIR, --snapshot DIR, or --source teradata.

    For Teradata, give each table a filter or use --full-table TABLE.
    Choose one date window with --date, --lookback, or --since and --until.
    Map it to tables with --date-column TABLE=COLUMN.
    """

    options: dict[str, object] = dict(
        host=host,
        secret_name=secret_name,
        database=database,
        max_rows_per_table=max_rows,
        max_total_rows=max_total_rows,
        max_total_bytes=max_total_bytes,
        batch_size=batch_size,
        max_concurrent_tables=max_concurrent_tables,
        timeout_seconds=timeout_seconds,
        since=since,
        until=until,
    )
    overrides = {k: v for k, v in options.items() if v is not None}
    if source not in ("local", "teradata"):
        raise typer.BadParameter("Expected --source local or teradata")
    if snapshot is not None and (data is not None or source != "local"):
        raise typer.BadParameter("Use --snapshot without --source teradata or --data")
    if save_to is not None and source != "teradata":
        raise typer.BadParameter("--save-snapshot requires --source teradata")
    if source == "local" and data is None and snapshot is None:
        raise typer.BadParameter("Local debugging requires --data")
    if source == "teradata" and data is not None:
        raise typer.BadParameter("Cannot combine --data and --source teradata")
    if source == "local" and (
        overrides
        or any(
            x is not None
            for x in (config, date, lookback, date_column, predicate, full_table, table)
        )
    ):
        raise typer.BadParameter("Extraction options require --source teradata")

    def remote(sql: str, debugger: Debugger) -> None:
        """Extract Teradata sources, execute stages, and launch the debugger."""
        if (
            sum(
                (
                    date is not None,
                    lookback is not None,
                    since is not None or until is not None,
                )
            )
            > 1
        ):
            raise ValueError("Choose --date, --lookback or --since/--until")
        if date is not None:
            overrides.update(since=date, until=date)
        if lookback is not None:
            if not re.fullmatch(r"[1-9][0-9]*d", lookback):
                raise ValueError("Expected --lookback like 7d")
            today = calendar_date.today()
            days = int(lookback[:-1])
            if days > today.toordinal():
                raise ValueError("Lookback exceeds supported date range")
            overrides.update(since=today - timedelta(days=days - 1), until=today)
        settings = load_config(config, overrides=overrides)
        planner = Planner()
        translated = planner.translate(sql)
        planner.plan(translated)
        sources = discover_sources(sql)
        for item in sources:
            for part in (item.name, item.schema):
                if part is not None and not re.fullmatch(
                    r"[a-zA-Z_][a-zA-Z0-9_]*", part
                ):
                    raise ValueError(f"Unsupported debugger identifier: {part}")
        names = {s.qualified_name.lower() for s in sources}
        if table and {t.lower() for t in table} != names:
            raise ValueError("--table must match all query sources")
        rules = _rules(date_column or [], predicate or [], full_table or [])
        if unknown := rules.keys() - names:
            raise ValueError(
                f"Unknown table in extraction options: {', '.join(sorted(unknown))}. "
                f"Use the names from the SQL: {', '.join(sorted(names))}."
            )
        for key, rule in rules.items():
            base = settings.tables.get(key)
            if base and not rule.full_table:
                rules[key] = TableSettings(
                    date_column=rule.date_column or base.date_column,
                    predicate=rule.predicate or base.predicate,
                )
        requests = [
            settings.request(s, rules.get(s.qualified_name.lower())) for s in sources
        ]
        if any(x is not None for x in (date, since, until, lookback)) and not any(
            r.date_column for r in requests
        ):
            raise ValueError("Date filtering requires --date-column TABLE=COLUMN")
        queries = [build_extraction_query(r) for r in requests]
        if save_to is not None:
            check_destination(save_to)
        if dry_run:
            if save_to is not None:
                typer.echo(f"Snapshot destination: {save_to}")
            typer.echo(f"Teradata dry run | {settings.limits}")
            for request, query in zip(requests, queries, strict=True):
                typer.echo(
                    f"{request.table.qualified_name} ({'FULL TABLE' if request.full_table else 'filtered'})"
                )
                typer.echo(query.sql)
                if query.parameters:
                    typer.echo(", ".join(map(str, query.parameters)))
            typer.echo(f"DuckDB: {translated}")
            return
        state = Preparation(sources)

        with TemporaryDirectory(prefix="replay-", dir=spill_dir) as directory:

            def prepare() -> None:
                """Extract remote tables, run SQL stages, and optionally save a snapshot."""
                state.check()
                with TeradataConnector(settings.teradata_config()) as connector:
                    state.phase("Extracting source tables")
                    results = ExtractionManager(connector, settings.limits).extract(
                        requests,
                        Path(directory),
                        on_progress=state.update,
                        cancel_event=state.cancel,
                    )
                state.phase("Registering local datasets")
                debugger.register_extractions(results)
                state.phase("Executing transformation stages")
                debugger.run(sql, lazy=lazy, verify=verify, dialect="teradata")
                state.check()
                if save_to is not None:
                    state.phase("Saving snapshot")
                    save_snapshot(save_to, results, state.check)

            if _interactive():
                ExtractionApp(state, prepare).prepare()
            else:
                prepare()
            if save_to is not None:
                typer.echo(f"Saved snapshot: {save_to}")
            ReplayApp(debugger, page_size=page_size).run()

    def run_debugger() -> None:
        """Validate inputs, prepare datasets, and run the interactive debugger."""
        sql = sql_file.read_text(encoding="utf-8")

        if not sql.strip():
            raise ValueError("SQL file is empty")

        with Debugger(
            memory_limit=memory_limit,
            threads=threads,
            spill_dir=spill_dir,
            parquet_stages=parquet_stages,
            stage_cache=stage_cache,
        ) as debugger:
            if snapshot is not None:
                planner = Planner()
                translated = planner.translate(sql)
                planner.plan(translated)
                tables = load_snapshot(snapshot)
                available = {r.table.qualified_name.lower() for r in tables}
                missing = set(planner.sources(translated)) - available
                if missing:
                    raise ValueError(
                        f"Missing snapshot tables: {', '.join(sorted(missing))}"
                    )
                if dry_run:
                    for result in tables:
                        typer.echo(
                            f"{result.table.qualified_name}: {result.row_count:,} rows, {result.size_bytes:,} bytes"
                        )
                    typer.echo(f"DuckDB: {translated}")
                    return
                debugger.register_extractions(tables)
                debugger.run(sql, lazy=lazy, verify=verify, dialect="teradata")
                ReplayApp(debugger, page_size=page_size).run()
                return
            if data is None:
                remote(sql, debugger)
                return
            if dry_run:
                for name in Planner().sources(sql):
                    typer.echo(f"Local source: {name} in {data}")
                return
            datasets = debugger.register_directory(data)

            if not datasets:
                raise ValueError("No CSV or Parquet datasets found")

            debugger.run(sql, lazy=lazy, verify=verify)

            ReplayApp(
                debugger,
                page_size=page_size,
            ).run()

    try:
        run_debugger()
    except (ReplayError, OSError, ValueError) as exc:
        stderr.print(
            "Error:",
            str(exc),
            style="bold red",
            markup=False,
        )
        raise typer.Exit(code=1) from exc


def main() -> None:
    """Entry point for the replay CLI."""
    app()


if __name__ == "__main__":
    main()

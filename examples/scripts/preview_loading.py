"""Offline preview. Run with uv run examples/scripts/preview_loading.py."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import duckdb

from replay.connectors import (
    ExtractionCancelledError,
    ExtractionProgress,
    ExtractionStatus,
    TableReference,
)
from replay.connectors.discovery import discover_sources
from replay.debugger import Debugger
from replay.tui import ReplayApp
from replay.tui.extraction import ExtractionApp, Preparation

EXAMPLES = Path(__file__).resolve().parents[1] / "network"


def copy_table(
    table: TableReference,
    directory: Path,
    state: Preparation,
    source_dir: Path = EXAMPLES / "data",
) -> None:
    """Copy generated CSVs in paced batches. Each record occupies one line."""
    source = source_dir / f"{table.name}.csv"
    target = directory / source.name
    started = monotonic()
    with source.open("rb") as stream, target.open("xb") as output:
        output.write(next(stream))
        start = stream.tell()
        total = sum(1 for _ in stream)
        stream.seek(start)
        batch_size = max(1000, (total + 19) // 20)
        batches = rows = 0
        while rows < total:
            if state.cancel.wait(0.15):
                state.check()
            batch = list(islice(stream, batch_size))
            if not batch:
                raise ValueError(f"Unexpected end of {source}")
            output.writelines(batch)
            output.flush()
            rows += len(batch)
            batches += 1
            state.update(
                ExtractionProgress(
                    table,
                    ExtractionStatus.COMPLETE
                    if rows == total
                    else ExtractionStatus.EXTRACTING,
                    rows_fetched=rows,
                    batches_fetched=batches,
                    bytes_written=output.tell(),
                    elapsed_seconds=monotonic() - started,
                    total_rows=total,
                )
            )


def generate_complex_data(directory: Path, state: Preparation) -> None:
    """Build wide station and aircraft histories and three related fact tables."""
    directory.mkdir(exist_ok=True)
    with duckdb.connect() as db:
        db.execute((EXAMPLES / "complex_data.sql").read_text(encoding="utf-8"))
        for name in (
            "station_days",
            "fleet_checks",
            "departures",
            "fare_revisions",
            "recovery_items",
        ):
            state.check()
            db.execute(
                f"COPY {name} TO ? (FORMAT CSV, HEADER)",
                [str(directory / f"{name}.csv")],
            )


def main(
    *,
    example: str = "query",
    lazy: bool = False,
    memory_limit: str | None = None,
    threads: int | None = None,
    spill_dir: Path | None = None,
) -> None:
    sql = (EXAMPLES / f"{example}.sql").read_text(encoding="utf-8")
    tables = discover_sources(sql)
    state = Preparation(tables)
    state.phase("Offline demo · Opening example data")
    with (
        TemporaryDirectory(prefix="replay-demo-") as temp,
        Debugger(
            memory_limit=memory_limit, threads=threads, spill_dir=spill_dir
        ) as debugger,
    ):
        directory = Path(temp) / "extract"
        directory.mkdir()

        def prepare() -> None:
            source_dir = EXAMPLES / "data"
            if example == "complex":
                state.phase("Offline demo · Generating five airline datasets")
                source_dir = Path(temp) / "sources"
                generate_complex_data(source_dir, state)
            state.phase("Offline demo · Extracting source tables")
            for table in tables:
                state.check()
                copy_table(table, directory, state, source_dir)
            state.phase("Registering local datasets")
            debugger.register_directory(directory)
            state.cancel.wait(0.5)
            state.phase("Executing transformation stages")
            debugger.run(sql, lazy=lazy, dialect="teradata")
            state.cancel.wait(0.5)
            state.check()

        try:
            ExtractionApp(state, prepare).prepare()
        except ExtractionCancelledError:
            return
        ReplayApp(debugger).run()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example",
        choices=("query", "cte", "advanced", "recursive", "complex"),
        default="query",
    )
    parser.add_argument(
        "--memory-limit", help="Debugger buffer memory limit, e.g. 512MB."
    )
    parser.add_argument("--threads", type=int, help="Maximum debugger worker threads.")
    parser.add_argument(
        "--spill-dir", type=Path, help="Parent directory for debugger spill files."
    )
    parser.add_argument(
        "--lazy",
        action="store_true",
        help="Load intermediate stages on first inspection.",
    )
    args = parser.parse_args()
    try:
        main(
            example=args.example,
            lazy=args.lazy,
            memory_limit=args.memory_limit,
            threads=args.threads,
            spill_dir=args.spill_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))

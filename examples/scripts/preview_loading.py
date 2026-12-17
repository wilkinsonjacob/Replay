"""Offline preview. Run with uv run examples/scripts/preview_loading.py."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import duckdb
import pyarrow.parquet as pq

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


def copy_parquet(
    table: TableReference, directory: Path, state: Preparation, source_dir: Path
) -> None:
    """Stream the generated Parquet or existing network CSV into a Parquet extract."""
    started = monotonic()
    target = directory / f"{table.name}.parquet"
    source = source_dir / target.name
    with duckdb.connect() as db:
        data = (
            db.read_parquet(str(source))
            if source.is_file()
            else db.read_csv(str(source.with_suffix(".csv")))
        )
        total = len(data)
        reader = data.to_arrow_reader(max(1000, (total + 19) // 20))
        rows = batches = 0

        def report(status: ExtractionStatus) -> None:
            state.update(
                ExtractionProgress(
                    table,
                    status,
                    rows_fetched=rows,
                    batches_fetched=batches,
                    bytes_written=target.stat().st_size,
                    elapsed_seconds=monotonic() - started,
                    total_rows=total,
                )
            )

        with pq.ParquetWriter(str(target), reader.schema) as writer:
            for batch in reader:
                if state.cancel.wait(0.15):
                    state.check()
                writer.write_batch(batch)
                rows += batch.num_rows
                batches += 1
                if rows < total:
                    report(ExtractionStatus.EXTRACTING)
        report(ExtractionStatus.COMPLETE)


def generate_complex_data(
    directory: Path, state: Preparation, *, parquet: bool = False
) -> None:
    """Build wide station and aircraft histories and three related fact tables."""
    directory.mkdir(exist_ok=True)
    suffix, options = ("parquet", "PARQUET") if parquet else ("csv", "CSV, HEADER")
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
                f"COPY {name} TO ? (FORMAT {options})",
                [str(directory / f"{name}.{suffix}")],
            )


def main(
    *,
    example: str = "query",
    parquet: bool = False,
    parquet_stages: bool = False,
    stage_cache: int | None = None,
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
            memory_limit=memory_limit,
            threads=threads,
            spill_dir=spill_dir,
            parquet_stages=parquet_stages,
            stage_cache=stage_cache,
        ) as debugger,
    ):
        directory = Path(temp) / "extract"
        directory.mkdir()

        def prepare() -> None:
            source_dir = EXAMPLES / "data"
            if example == "complex":
                state.phase("Offline demo · Generating five airline datasets")
                source_dir = Path(temp) / "sources"
                generate_complex_data(source_dir, state, parquet=parquet)
            label = "Parquet" if parquet else "CSV"
            state.phase(f"Offline demo · Extracting source tables as {label}")
            extract = copy_parquet if parquet else copy_table
            for table in tables:
                state.check()
                extract(table, directory, state, source_dir)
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
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument(
        "--csv",
        dest="parquet",
        action="store_false",
        help="Use CSV extracts (default).",
    )
    formats.add_argument("--parquet", action="store_true", help="Use Parquet extracts.")
    parser.set_defaults(parquet=False)
    parser.add_argument(
        "--stage-cache",
        type=int,
        help="Limit cached intermediate stages (min 2). Enables lazy loading.",
    )
    parser.add_argument(
        "--parquet-stages",
        action="store_true",
        help="Use temporary Parquet stage outputs.",
    )
    args = parser.parse_args()
    try:
        main(
            example=args.example,
            parquet=args.parquet,
            parquet_stages=args.parquet_stages,
            stage_cache=args.stage_cache,
            lazy=args.lazy,
            memory_limit=args.memory_limit,
            threads=args.threads,
            spill_dir=args.spill_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))

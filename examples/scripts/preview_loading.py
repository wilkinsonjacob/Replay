"""Offline preview. Run with uv run examples/scripts/preview_loading.py."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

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


def copy_table(table: TableReference, directory: Path, state: Preparation) -> None:
    """Copy generated CSVs in paced batches. Each record occupies one line."""
    source = EXAMPLES / "data" / f"{table.name}.csv"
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


def main(*, example: str = "query") -> None:
    sql = (EXAMPLES / f"{example}.sql").read_text(encoding="utf-8")
    tables = discover_sources(sql)
    state = Preparation(tables)
    state.phase("Offline demo · Opening example data")
    with TemporaryDirectory(prefix="replay-demo-") as temp, Debugger() as debugger:
        directory = Path(temp)

        def prepare() -> None:
            state.phase("Offline demo · Extracting source tables")
            for table in tables:
                state.check()
                copy_table(table, directory, state)
            state.phase("Registering local datasets")
            debugger.register_directory(directory)
            state.cancel.wait(0.5)
            state.phase("Executing transformation stages")
            debugger.run(sql, dialect="teradata")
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
        "--example", choices=("query", "cte", "advanced", "recursive"), default="query"
    )
    main(example=parser.parse_args().example)

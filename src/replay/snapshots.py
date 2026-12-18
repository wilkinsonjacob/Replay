"""Portable snapshots of extracted tables, without SQL or credentials."""

import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from replay.connectors import ExtractionResult, TableReference

_IDENTIFIER_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _valid_identifier(value: object) -> bool:
    """Return whether value is a valid unquoted SQL identifier."""
    return isinstance(value, str) and bool(_IDENTIFIER_RE.fullmatch(value))


def check_destination(path: Path) -> None:
    """Ensure the snapshot destination does not exist and its parent is a directory."""
    if os.path.lexists(path):
        raise ValueError(f"Snapshot destination already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError(f"Missing snapshot parent directory: {path.parent}")


def save_snapshot(
    path: Path, results: tuple[ExtractionResult, ...], check: Callable[[], None]
) -> None:
    """Stage beside the destination and publish only after the last check."""
    check_destination(path)
    if not results:
        raise ValueError("Cannot save an empty snapshot")
    with TemporaryDirectory(dir=path.parent, prefix=".replay-save-") as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir(mode=0o700)
        tables = []
        for index, result in enumerate(results, 1):
            target = stage / f"{index:04d}.parquet"
            digest = hashlib.sha256()
            with result.path.open("rb") as source, target.open("xb") as output:
                while chunk := source.read(1024 * 1024):
                    check()
                    digest.update(chunk)
                    output.write(chunk)
            if target.stat().st_size != result.size_bytes:
                raise ValueError("Extraction changed while saving snapshot")
            tables.append(
                {
                    "name": result.table.name,
                    "schema": result.table.schema,
                    "rows": result.row_count,
                    "bytes": result.size_bytes,
                    "columns": result.columns,
                    "sha256": digest.hexdigest(),
                }
            )
        manifest = {
            "version": 1,
            "created": datetime.now(UTC).isoformat(),
            "tables": tables,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf8"
        )
        check()
        check_destination(path)
        stage.rename(path)


def load_snapshot(path: Path) -> tuple[ExtractionResult, ...]:
    """Validate all files before registering any of them with DuckDB."""
    manifest = path / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"Missing snapshot manifest: {manifest}")
    data = json.loads(manifest.read_text(encoding="utf8"))
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] != 1
    ):
        raise ValueError("Unsupported snapshot version")
    tables = data.get("tables")
    if not isinstance(tables, list) or not tables:
        raise ValueError("Missing snapshot tables")
    results = []
    seen: set[str] = set()
    for index, entry in enumerate(tables, 1):
        if not isinstance(entry, dict):
            raise ValueError("Invalid snapshot table")
        name, schema = entry.get("name"), entry.get("schema")
        columns = entry.get("columns")
        rows, size = entry.get("rows"), entry.get("bytes")
        if (
            not _valid_identifier(name)
            or (schema is not None and not _valid_identifier(schema))
            or not isinstance(columns, list)
            or not all(isinstance(c, str) for c in columns)
            or type(rows) is not int
            or type(size) is not int
        ):
            raise ValueError("Invalid snapshot table metadata")
        table = TableReference(name, schema)
        key = table.qualified_name.lower()
        if key in seen:
            raise ValueError(f"Duplicate snapshot table: {key}")
        seen.add(key)
        file = path / f"{index:04d}.parquet"
        if file.is_symlink() or not file.is_file() or file.stat().st_size != size:
            raise ValueError(f"Missing or damaged snapshot file for {key}")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry.get("sha256"):
                raise ValueError(f"Snapshot checksum mismatch for {key}")
        results.append(ExtractionResult(table, file, rows, tuple(columns), size, 0))
    with duckdb.connect(":memory:") as db:
        for result in results:
            try:
                dataset = db.read_parquet(str(result.path))
                count = dataset.aggregate("count(*)").fetchall()[0]
            except duckdb.Error as exc:
                raise ValueError(
                    f"Invalid Parquet for {result.table.qualified_name}"
                ) from exc
            if count != (result.row_count,) or tuple(dataset.columns) != result.columns:
                raise ValueError(
                    f"Snapshot metadata mismatch for {result.table.qualified_name}"
                )
    return tuple(results)

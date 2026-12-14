import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from replay.connectors import ExtractionCancelledError, ExtractionResult, TableReference
from replay.snapshots import load_snapshot, save_snapshot


def test_snapshot_roundtrip_and_corruption(tmp_path: Path) -> None:
    path = tmp_path / "snapshot"
    results = []
    for schema, value in (("ops", 1), ("ref", 2)):
        file = tmp_path / f"{schema}.parquet"
        pq.write_table(pa.table({"id": [value]}), file)
        results.append(
            ExtractionResult(
                TableReference("t", schema), file, 1, ("id",), file.stat().st_size, 0
            )
        )
    save_snapshot(path, tuple(results), lambda: None)
    with pytest.raises(ValueError, match="already exists"):
        save_snapshot(path, tuple(results), lambda: None)
    loaded = load_snapshot(path)
    assert [r.table for r in loaded] == [r.table for r in results]
    assert [pq.read_table(r.path)["id"][0].as_py() for r in loaded] == [1, 2]
    loaded[0].path.write_bytes(bytes(loaded[0].size_bytes))
    with pytest.raises(ValueError, match="checksum"):
        load_snapshot(path)
    loaded[0].path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        load_snapshot(path)


@pytest.mark.parametrize(("field", "value"), [("rows", 999), ("columns", ["wrong"])])
def test_manifest_must_match_parquet(tmp_path: Path, field: str, value: object) -> None:
    file = tmp_path / "table.parquet"
    pq.write_table(pa.table({"id": [1]}), file)
    result = ExtractionResult(
        TableReference("t"), file, 1, ("id",), file.stat().st_size, 0
    )
    path = tmp_path / "saved"
    save_snapshot(path, (result,), lambda: None)
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_text())
    data["tables"][0][field] = value
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="metadata mismatch"):
        load_snapshot(path)


def test_snapshot_cancel_before_publish(tmp_path: Path) -> None:
    file = tmp_path / "source.parquet"
    file.write_bytes(b"data")
    result = ExtractionResult(TableReference("t"), file, 1, ("id",), 4, 0)

    def cancel() -> None:
        raise ExtractionCancelledError("cancelled")

    with pytest.raises(ExtractionCancelledError):
        save_snapshot(tmp_path / "snapshot", (result,), cancel)
    assert list(tmp_path.iterdir()) == [file]

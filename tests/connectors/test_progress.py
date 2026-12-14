from dataclasses import replace

import pytest

from replay.connectors.models import TableReference
from replay.connectors.progress import (
    ExtractionProgress,
    ExtractionStatus,
)


@pytest.fixture
def table() -> TableReference:
    return TableReference("flights", "operations")


def test_default_progress(
    table: TableReference,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.PENDING,
    )
    assert progress.rows_fetched == 0
    assert progress.batches_fetched == 0
    assert progress.bytes_written == 0
    assert progress.elapsed_seconds == 0
    assert progress.total_rows is None
    assert progress.message is None


def test_extraction_progress(
    table: TableReference,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.EXTRACTING,
        rows_fetched=20_000,
        batches_fetched=2,
        bytes_written=8192,
        elapsed_seconds=2.5,
        total_rows=100_000,
    )
    assert progress.rows_fetched == 20_000
    assert progress.batches_fetched == 2
    assert progress.bytes_written == 8192
    assert progress.elapsed_seconds == 2.5
    assert progress.percentage == 20.0


@pytest.mark.parametrize(
    "status",
    [
        ExtractionStatus.COMPLETE,
        ExtractionStatus.FAILED,
        ExtractionStatus.CANCELLED,
    ],
)
def test_finished_progress(
    table: TableReference,
    status: ExtractionStatus,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=status,
    )
    assert progress.finished


@pytest.mark.parametrize(
    "status",
    [
        ExtractionStatus.PENDING,
        ExtractionStatus.CONNECTING,
        ExtractionStatus.EXTRACTING,
    ],
)
def test_unfinished_progress(
    table: TableReference,
    status: ExtractionStatus,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=status,
    )
    assert not progress.finished


@pytest.mark.parametrize(
    ("rows", "total", "expected"),
    [
        (0, 100, 0.0),
        (25, 100, 25.0),
        (50, 100, 50.0),
        (75, 100, 75.0),
        (100, 100, 100.0),
        (1, 4, 25.0),
    ],
)
def test_progress_percentage(
    table: TableReference,
    rows: int,
    total: int,
    expected: float,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.EXTRACTING,
        rows_fetched=rows,
        total_rows=total,
    )
    assert progress.percentage == expected


def test_unknown_total(
    table: TableReference,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.EXTRACTING,
        rows_fetched=100,
    )
    assert progress.percentage is None


def test_zero_total(
    table: TableReference,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.EXTRACTING,
        total_rows=0,
    )
    assert progress.percentage is None


@pytest.mark.parametrize("total", [None, 0, 100])
def test_completed_percentage(
    table: TableReference,
    total: int | None,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.COMPLETE,
        rows_fetched=total or 0,
        total_rows=total,
    )
    assert progress.percentage == 100.0


@pytest.mark.parametrize(
    "field",
    [
        "rows_fetched",
        "batches_fetched",
        "bytes_written",
        "elapsed_seconds",
        "total_rows",
    ],
)
def test_negative_progress_values(
    table: TableReference,
    field: str,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.EXTRACTING,
    )
    with pytest.raises(ValueError):
        replace(progress, **{field: -1})


def test_rows_exceed_total(
    table: TableReference,
) -> None:
    with pytest.raises(ValueError):
        ExtractionProgress(
            table=table,
            status=ExtractionStatus.EXTRACTING,
            rows_fetched=101,
            total_rows=100,
        )


def test_progress_message(
    table: TableReference,
) -> None:
    progress = ExtractionProgress(
        table=table,
        status=ExtractionStatus.FAILED,
        message="Connection lost",
    )
    assert progress.message == "Connection lost"


def test_status_string_values() -> None:
    assert ExtractionStatus.PENDING == "pending"
    assert ExtractionStatus.CONNECTING == "connecting"
    assert ExtractionStatus.EXTRACTING == "extracting"
    assert ExtractionStatus.COMPLETE == "complete"
    assert ExtractionStatus.FAILED == "failed"
    assert ExtractionStatus.CANCELLED == "cancelled"

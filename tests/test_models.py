from dataclasses import FrozenInstanceError

import pytest

from replay.models import DataPage, ExecutionResult, Operation, Stage, StageResult


@pytest.fixture
def stage() -> Stage:
    return Stage(
        id=1,
        operation=Operation.SCAN,
        name="Scan flights",
        sql="SELECT * FROM flights",
        output_table="stage_01",
    )


@pytest.fixture
def stage_result(stage: Stage) -> StageResult:
    return StageResult(
        stage=stage,
        row_count=4,
        columns=("flight_id", "origin", "passengers"),
        execution_time_ms=1.25,
    )


def test_operation_values() -> None:
    assert Operation.SCAN.value == "scan"
    assert Operation.JOIN.value == "join"
    assert Operation.FILTER.value == "filter"
    assert Operation.AGGREGATE.value == "aggregate"
    assert Operation.PROJECT.value == "project"


def test_stage(stage: Stage) -> None:
    assert stage.id == 1
    assert stage.operation == Operation.SCAN
    assert stage.name == "Scan flights"
    assert stage.sql == "SELECT * FROM flights"
    assert stage.output_table == "stage_01"


def test_stage_result(stage_result: StageResult) -> None:
    assert stage_result.stage.id == 1
    assert stage_result.row_count == 4
    assert stage_result.columns == (
        "flight_id",
        "origin",
        "passengers",
    )
    assert stage_result.execution_time_ms == 1.25


def test_execution_result(
    stage_result: StageResult,
) -> None:
    result = ExecutionResult(
        original_sql="SELECT * FROM flights",
        stages=(stage_result,),
        equivalent=True,
    )
    assert result.original_sql == "SELECT * FROM flights"
    assert len(result.stages) == 1
    assert result.stages[0] == stage_result
    assert result.equivalent is True


def test_stage_immutable(stage: Stage) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(stage, "id", 2)  # ruff: ignore[setattr-with-constant]


def test_stage_result_immutable(
    stage_result: StageResult,
) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(stage_result, "row_count", 10)  # ruff: ignore[setattr-with-constant]


def test_execution_result_immutable(
    stage_result: StageResult,
) -> None:
    result = ExecutionResult(
        original_sql="SELECT * FROM flights",
        stages=(stage_result,),
        equivalent=True,
    )
    with pytest.raises(FrozenInstanceError):
        setattr(result, "equivalent", False)  # ruff: ignore[setattr-with-constant]


def test_execution_result_unverified() -> None:
    result = ExecutionResult(
        original_sql="SELECT * FROM flights",
        stages=(),
        equivalent=None,
    )

    assert result.equivalent is None


def test_data_page_fields() -> None:

    page = DataPage(
        stage_id=1,
        columns=("origin",),
        rows=(("ATL",), ("JFK",)),
        page=1,
        page_size=2,
        total_rows=5,
    )

    assert page.stage_id == 1

    assert page.columns == ("origin",)

    assert page.rows == (("ATL",), ("JFK",))

    assert page.page == 1

    assert page.page_size == 2

    assert page.total_rows == 5


@pytest.mark.parametrize(
    ("total_rows", "page_size", "expected"),
    [
        (0, 10, 0),
        (1, 10, 1),
        (10, 10, 1),
        (11, 10, 2),
        (100, 10, 10),
        (101, 10, 11),
    ],
)
def test_data_page_total_pages(
    total_rows: int,
    page_size: int,
    expected: int,
) -> None:

    page = DataPage(
        stage_id=1,
        columns=("value",),
        rows=(),
        page=1,
        page_size=page_size,
        total_rows=total_rows,
    )

    assert page.total_pages == expected


@pytest.mark.parametrize(
    ("number", "has_previous", "has_next"),
    [
        (1, False, True),
        (2, True, True),
        (3, True, False),
    ],
)
def test_data_page_navigation(
    number: int,
    has_previous: bool,
    has_next: bool,
) -> None:

    page = DataPage(
        stage_id=1,
        columns=("value",),
        rows=(),
        page=number,
        page_size=10,
        total_rows=25,
    )

    assert page.has_previous is has_previous

    assert page.has_next is has_next


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        (1, 0),
        (2, 10),
        (3, 20),
    ],
)
def test_data_page_offset(
    number: int,
    expected: int,
) -> None:

    page = DataPage(
        stage_id=1,
        columns=("value",),
        rows=(),
        page=number,
        page_size=10,
        total_rows=30,
    )

    assert page.offset == expected


def test_data_page_immutable() -> None:

    page = DataPage(
        stage_id=1,
        columns=(),
        rows=(),
        page=1,
        page_size=10,
        total_rows=0,
    )

    with pytest.raises(FrozenInstanceError):
        page.page = 2  # ty: ignore[invalid-assignment]

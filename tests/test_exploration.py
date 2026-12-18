from dataclasses import replace
from pathlib import Path

import pytest

from replay.debugger import Debugger
from replay.exceptions import InspectionError
from replay.exploration import Exploration, Filter


@pytest.mark.parametrize("parquet", [False, True])
def test_explore_materialized_rows(tmp_path: Path, parquet: bool) -> None:
    source = tmp_path / "items.csv"
    source.write_text(
        "id,city,qty,day\n1,NY,20,2026-04-01\n2,Boston,10,2026-04-02\n"
        "3,NY,100,2026-04-02\n4,ny,,2026-04-03\n5,100%,20,2026-05-01\n"
    )
    with Debugger(parquet_stages=parquet) as db:
        db.register("items", source)
        result = db.run(
            'SELECT id, city AS "a""b", qty, day FROM items ORDER BY id DESC'
        )
        stage = len(result.plan)
        original = db.page(stage)
        city = 'a"b'
        view = Exploration(
            search="Ny", sort="qty", descending=True, pinned=("qty",), hidden=("day",)
        )
        page = db.page(stage, view=view, page_size=1)
        assert page.columns == ("qty", "id", city)
        assert page.total_rows == 3 and page.rows == ((100, 3, "NY"),)
        assert db.page(stage, view=view, page_size=1, page=3).rows == ((None, 4, "ny"),)
        assert db.page(stage, view=Exploration(search="%")).total_rows == 1
        assert db.page(stage, view=Exploration(search="' OR 1=1 --")).total_rows == 0
        assert db.page(stage, view=Exploration(search="ny")).rows[0][0] == 4
        filtered = replace(
            view,
            filters=(
                Filter("qty", "between", "10", "100"),
                Filter("day", ">=", "2026-04-02"),
            ),
        )
        assert db.page(stage, view=filtered).rows == ((100, 3, "NY"),)
        assert (
            db.page(
                stage, view=replace(view, filters=(Filter("qty", "is null"),))
            ).total_rows
            == 1
        )
        assert (
            db.page(
                stage, view=replace(view, filters=(Filter(city, "=", "NY"),))
            ).total_rows
            == 2
        )
        assert (
            db.page(
                stage, view=replace(view, filters=(Filter("qty", "!=", 20),))
            ).total_rows
            == 2
        )
        assert (
            db.page(
                stage, view=replace(view, filters=(Filter(city, "starts with", "n"),))
            ).total_rows
            == 3
        )
        assert (
            db.page(
                stage, view=replace(view, filters=(Filter(city, "contains", "y"),))
            ).total_rows
            == 3
        )
        with pytest.raises(InspectionError):
            db.page(stage, view=replace(view, filters=(Filter("qty", "=", "oops"),)))
        with pytest.raises(ValueError):
            db.page(stage, view=Exploration(sort="bad column"))
        with pytest.raises(ValueError):
            db.page(stage, view=Exploration(filters=(Filter("id", "bad op"),)))
        assert db.page(stage) == original
        assert db.result is result and result.equivalent


def test_stats_and_export_use_matching_rows(tmp_path: Path) -> None:
    source = tmp_path / "items.csv"
    source.write_text("id,city,qty\n1,NY,20\n2,Boston,10\n3,NY,100\n4,NY,\n")
    with Debugger() as db:
        db.register("items", source)
        db.run("SELECT * FROM items")
        view = Exploration(filters=(Filter("city", "=", "NY"),), hidden=("city",))
        stats = db.column_stats(1, "qty", view)
        assert "Quick statistics" in stats and "Value distribution" in stats
        assert "Distinct: 2" in stats and "Nulls: 1" in stats
        assert "Min: 20" in stats and "Max: 100" in stats
        assert "–" in stats  # numeric bucket range
        assert "NY" in db.column_stats(1, "city", view)
        output = tmp_path / "view.csv"
        db.export_csv(1, view, output)
        assert output.read_text() == "id,qty\n1,20\n3,100\n4,\n"
        with pytest.raises(FileExistsError):
            db.export_csv(1, view, source)
        assert "Boston" in source.read_text()

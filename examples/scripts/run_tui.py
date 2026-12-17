"""Run Replay's TUI with a small, self-contained flight pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

from replay.debugger import Debugger
from replay.tui.app import ReplayApp

SQL = """
SELECT
    a.region,
    COUNT(*) AS flights,
    SUM(f.passengers) AS total_passengers
FROM flights AS f
JOIN airports AS a
    ON f.origin = a.airport_code
WHERE f.passengers > 150
GROUP BY a.region
"""


def main() -> None:
    with TemporaryDirectory(prefix="replay-demo-") as directory:
        root = Path(directory)
        (root / "flights.csv").write_text(
            "flight_id,origin,destination,passengers\n"
            "1,ATL,JFK,180\n"
            "2,ATL,LAX,220\n"
            "3,JFK,ATL,120\n"
            "4,JFK,LAX,190\n"
            "5,LAX,ATL,210\n"
            "6,LAX,JFK,95\n"
            "7,ATL,ORD,175\n"
            "8,ORD,ATL,165\n"
            "9,ORD,JFK,140\n"
            "10,BOS,ATL,155\n",
            encoding="utf-8",
        )
        (root / "airports.csv").write_text(
            "airport_code,region\n"
            "ATL,Southeast\n"
            "JFK,Northeast\n"
            "LAX,West\n"
            "ORD,Midwest\n"
            "BOS,Northeast\n",
            encoding="utf-8",
        )

        with Debugger() as debugger:
            debugger.register_directory(root)
            debugger.run(SQL)
            ReplayApp(debugger, page_size=20).run()


if __name__ == "__main__":
    main()

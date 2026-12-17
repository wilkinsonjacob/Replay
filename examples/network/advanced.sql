-- Compare the busiest routes in two months. All work runs in local DuckDB.
CREATE VOLATILE TABLE route_month AS (
    SELECT cal.month_start, f.route_id,
           COUNT(*) AS flights_flown,
           SUM(f.passengers) AS travelers
    FROM flights AS f
    JOIN service_days AS cal ON f.flight_date = cal.service_date
    WHERE f.cancelled = 0
      AND f.route_id IN (SELECT route_id FROM routes WHERE miles >= 400)
    GROUP BY cal.month_start, f.route_id
    HAVING COUNT(*) >= 100
) WITH DATA ON COMMIT PRESERVE ROWS;

WITH ranked AS (
    SELECT m.month_start, r.origin, r.destination, m.travelers,
           ROW_NUMBER() OVER (
               PARTITION BY m.month_start, r.origin
               ORDER BY m.travelers DESC, r.destination
           ) AS market_rank
    FROM route_month AS m
    JOIN routes AS r ON m.route_id = r.route_id
    QUALIFY market_rank <= 2
)
SELECT DISTINCT origin, destination, month_start, travelers, market_rank
FROM (
    SELECT * FROM ranked WHERE month_start = DATE '2026-02-01'
    UNION ALL
    SELECT * FROM ranked WHERE month_start = DATE '2026-03-01'
) AS finalists
ORDER BY month_start DESC, origin, market_rank;

WITH completed AS (
    SELECT flight_id, route_id, passengers, arrival_delay
    FROM flights
    WHERE cancelled = 0
), route_stats AS (
    SELECT route_id, COUNT(*) AS flights_flown, SUM(passengers) AS passengers,
           ROUND(AVG(arrival_delay), 1) AS mean_delay
    FROM completed
    GROUP BY route_id
)
SELECT r.origin, r.destination, s.flights_flown, s.passengers, s.mean_delay
FROM route_stats AS s
JOIN routes AS r ON s.route_id = r.route_id
WHERE s.mean_delay > 10

-- Find destinations reachable from ATL in up to three flights.
WITH RECURSIVE connections (destination, legs) AS (
    SELECT destination, 1
    FROM routes
    WHERE origin = 'ATL' AND miles < 900
    UNION ALL
    SELECT r.destination, c.legs + 1
    FROM connections AS c
    JOIN routes AS r ON c.destination = r.origin
    WHERE c.legs < 3 AND r.miles < 900 AND r.destination <> 'ATL'
)
SELECT destination, MIN(legs) AS fewest_flights
FROM connections
GROUP BY destination
ORDER BY fewest_flights, destination;

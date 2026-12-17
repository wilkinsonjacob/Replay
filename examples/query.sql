SELECT
    a.region,
    a.airport_type,
    COUNT(*) AS flight_count,
    COUNT(f.arrival_delay) AS reported_arrivals,
    SUM(f.passengers) AS total_passengers,
    SUM(f.capacity) AS total_capacity,
    AVG(f.departure_delay) AS avg_departure_delay,
    AVG(f.arrival_delay) AS avg_arrival_delay,
    MIN(f.arrival_delay) AS min_arrival_delay,
    MAX(f.arrival_delay) AS max_arrival_delay
FROM flights AS f
LEFT JOIN airports AS a
    ON f.origin = a.airport_code
WHERE f.cancelled = 0
    AND f.departure_delay >= 15
    AND f.passengers >= 100
GROUP BY a.region, a.airport_type;

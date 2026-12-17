-- Compare operating performance and ticket sales by market and weather.
-- Only settled flights on monitored routes enter the report.
SELECT
    cal.month_start,
    dep.hub_name AS departure_hub,
    arr.region AS destination_region,
    op.carrier_name,
    ac.fleet_family,
    rt.distance_band,
    COALESCE(wx.conditions, 'Unreported') AS weather_group,
    COUNT(*) AS scheduled_flights,
    SUM(f.cancelled) AS cancellations,
    SUM(CASE WHEN f.arrival_delay >= 15 THEN 1 ELSE 0 END) AS late_arrivals,
    SUM(CASE WHEN f.departure_delay >= 15 AND f.arrival_delay < 15
             THEN 1 ELSE 0 END) AS recovered_flights,
    ROUND(AVG(f.arrival_delay), 1) AS mean_arrival_delay,
    MAX(f.arrival_delay) AS worst_arrival_delay,
    SUM(f.passengers) AS passengers,
    SUM(f.passengers * rt.miles) AS passenger_miles,
    SUM((1 - f.cancelled) * ac.seats * rt.miles) AS available_seat_miles,
    SUM(s.ticket_usd + s.ancillary_usd - s.refund_usd) AS net_revenue_usd,
    SUM(COALESCE(ir.meals_usd, 0) + COALESCE(ir.hotel_usd, 0)) AS recovery_cost_usd
FROM flights AS f
JOIN routes AS rt ON f.route_id = rt.route_id
JOIN airports AS dep ON rt.origin = dep.airport_code
JOIN airports AS arr ON rt.destination = arr.airport_code
JOIN aircraft AS ac ON f.aircraft_id = ac.aircraft_id
JOIN operators AS op ON ac.carrier_id = op.carrier_id
JOIN service_days AS cal ON f.flight_date = cal.service_date
JOIN settlements AS s ON f.flight_id = s.flight_id
LEFT JOIN weather AS wx
    ON rt.origin = wx.station AND f.flight_date = wx.observed_date
LEFT JOIN incidents AS ir ON f.flight_id = ir.flight_id
WHERE f.flight_date >= DATE '2026-02-01'
  AND f.flight_date < DATE '2026-04-01'
  AND rt.miles >= 400
  AND (f.cancelled = 1 OR f.passengers >= 60)
GROUP BY cal.month_start, dep.hub_name, arr.region, op.carrier_name,
         ac.fleet_family, rt.distance_band, COALESCE(wx.conditions, 'Unreported')

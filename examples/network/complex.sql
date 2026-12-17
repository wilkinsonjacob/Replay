-- Which flight banks cost the most to recover, and is the trend improving?
-- Phase 1: narrow two wide operational feeds before joining them to departures.
CREATE VOLATILE TABLE operating_legs AS (
    WITH station_risk AS (
        WITH signals AS (
            SELECT station, service_date, region,
                   h08_wind_kt + h08_rain_mm + h08_queue_min + h08_taxi_min AS am_pressure,
                   h18_wind_kt + h18_rain_mm + h18_queue_min + h18_taxi_min AS pm_pressure,
                   h08_free_gates, h18_free_gates
            FROM station_days
            WHERE service_date >= DATE '2026-01-01'
        )
        SELECT station, service_date, region,
               CASE WHEN am_pressure >= 100 OR h08_free_gates < 3 THEN 1 ELSE 0 END AS am_risk,
               CASE WHEN pm_pressure >= 100 OR h18_free_gates < 3 THEN 1 ELSE 0 END AS pm_risk
        FROM signals
    ),
    fleet_risk AS (
        WITH checks AS (
            SELECT aircraft_id, week_no, fleet, seats,
                   d01_fault + d02_fault + d03_fault + d04_fault +
                   d05_fault + d06_fault + d07_fault AS recent_faults,
                   d01_cycles + d02_cycles + d03_cycles AS recent_cycles,
                   d01_vibration - d28_vibration AS vibration_change,
                   d01_oil_temp - d28_oil_temp AS heat_change
            FROM fleet_checks
            WHERE seats > 0
        )
        SELECT aircraft_id, week_no, fleet, seats,
               CASE WHEN recent_faults > 0 OR vibration_change >= 12
                      OR (recent_cycles > 15 AND heat_change >= 15)
                    THEN 1 ELSE 0 END AS maintenance_risk
        FROM checks
    ),
    scored AS (
        SELECT d.flight_id, d.service_date, d.week_no, d.origin, s.region, d.bank,
               a.fleet, a.seats, a.maintenance_risk, d.cancelled, d.delay_min,
               CASE WHEN d.bank = 'AM' THEN s.am_risk ELSE s.pm_risk END AS station_risk_flag
        FROM departures AS d
        JOIN station_risk AS s ON d.origin = s.station AND d.service_date = s.service_date
        JOIN fleet_risk AS a ON d.aircraft_id = a.aircraft_id AND d.week_no = a.week_no
        WHERE d.service_date < DATE '2026-03-26'
          AND (d.cancelled = 1 OR d.delay_min IS NOT NULL)
    )
    SELECT flight_id, week_no, origin, region, bank, fleet, seats, cancelled, delay_min,
           CASE WHEN station_risk_flag = 1 AND maintenance_risk = 1 THEN 'Combined'
                WHEN station_risk_flag = 1 THEN 'Station'
                WHEN maintenance_risk = 1 THEN 'Aircraft'
                ELSE 'Normal' END AS exposure
    FROM scored
) WITH DATA ON COMMIT PRESERVE ROWS;

-- Phase 2: resolve corrected fares and collapse itemized claims before joining.
CREATE VOLATILE TABLE financial_legs AS (
    WITH revenue AS (
        WITH latest AS (
            SELECT flight_id, cabin, gross_usd, refund_usd,
                   ROW_NUMBER() OVER (
                       PARTITION BY flight_id, cabin ORDER BY revision DESC
                   ) AS version_rank
            FROM fare_revisions
            QUALIFY version_rank = 1
        )
        SELECT flight_id, SUM(gross_usd - refund_usd) AS ticket_net,
               SUM(refund_usd) AS refunds
        FROM latest
        GROUP BY flight_id
        HAVING COUNT(DISTINCT cabin) = 3
    ),
    expenses AS (
        WITH approved AS (
            SELECT flight_id, category, amount_usd
            FROM recovery_items
            WHERE claim_status = 'Paid' AND amount_usd > 0
        )
        SELECT flight_id, SUM(amount_usd) AS paid_usd,
               SUM(CASE WHEN category = 'Hotel' THEN amount_usd ELSE 0 END) AS hotel_usd,
               COUNT(*) AS claim_count
        FROM approved
        GROUP BY flight_id
    )
    SELECT o.week_no, o.origin, o.region, o.bank, o.fleet, o.exposure,
           o.seats, o.cancelled, o.delay_min, r.ticket_net, r.refunds,
           COALESCE(e.paid_usd, 0) AS recovery_usd,
           COALESCE(e.hotel_usd, 0) AS hotel_usd,
           COALESCE(e.claim_count, 0) AS paid_items
    FROM operating_legs AS o
    JOIN revenue AS r ON o.flight_id = r.flight_id
    LEFT JOIN expenses AS e ON o.flight_id = e.flight_id
) WITH DATA ON COMMIT PRESERVE ROWS;

-- Phase 3: compare both banks with their prior week and regional peers.
WITH trends AS (
    WITH weekly AS (
        SELECT week_no, region, origin, bank, COUNT(*) AS flights_flown_or_cancelled,
               COUNT(DISTINCT fleet) AS fleet_types,
               SUM(seats) AS scheduled_seats, SUM(cancelled) AS cancellations,
               SUM(CASE WHEN delay_min >= 45 THEN 1 ELSE 0 END) AS major_delays,
               SUM(CASE WHEN exposure = 'Combined' THEN 1 ELSE 0 END) AS compound_risks,
               ROUND(AVG(delay_min), 1) AS mean_delay,
               SUM(ticket_net) AS net_sales, SUM(refunds) AS refund_usd,
               SUM(recovery_usd) AS paid_usd, SUM(hotel_usd) AS lodging_usd,
               SUM(paid_items) AS claims
        FROM financial_legs
        GROUP BY week_no, region, origin, bank
        HAVING COUNT(*) >= 100
    ),
    history AS (
        SELECT w.*,
               LAG(paid_usd) OVER (PARTITION BY origin, bank ORDER BY week_no) AS prior_cost,
               AVG(paid_usd) OVER (
                   PARTITION BY origin, bank ORDER BY week_no
                   ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
               ) AS moving_cost,
               AVG(paid_usd) OVER (PARTITION BY region, week_no, bank) AS peer_cost
        FROM weekly AS w
    )
    SELECT h.*, paid_usd - prior_cost AS cost_change,
           ROUND(paid_usd - peer_cost, 2) AS above_peer_usd,
           CASE WHEN paid_usd > prior_cost AND paid_usd > moving_cost THEN 'Rising'
                WHEN paid_usd < prior_cost AND paid_usd < moving_cost THEN 'Falling'
                ELSE 'Mixed' END AS direction
    FROM history AS h
    WHERE prior_cost IS NOT NULL
),
shortlist AS (
    SELECT t.*, ROW_NUMBER() OVER (
        PARTITION BY week_no, region, bank ORDER BY paid_usd DESC, origin
    ) AS regional_rank
    FROM trends AS t
    QUALIFY regional_rank <= 2
),
exceptions_by_bank AS (
    SELECT * FROM shortlist WHERE bank = 'AM' AND above_peer_usd > 0
    UNION ALL
    SELECT * FROM shortlist WHERE bank = 'PM' AND above_peer_usd > 0
)
SELECT week_no, region, origin, bank, direction, regional_rank, paid_usd,
       cost_change, above_peer_usd, ROUND(moving_cost, 2) AS trailing_cost,
       cancellations, major_delays, mean_delay, compound_risks, claims, lodging_usd,
       refund_usd, net_sales, net_sales - paid_usd AS sales_after_recovery,
       flights_flown_or_cancelled, scheduled_seats, fleet_types
FROM exceptions_by_bank
WHERE week_no >= 4
ORDER BY week_no DESC, paid_usd DESC, origin, bank;

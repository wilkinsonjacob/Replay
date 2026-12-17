-- Synthetic data only. One station record holds 24 hourly operating snapshots.
CREATE TABLE station_days AS
PIVOT (
    SELECT station, region, DATE '2026-01-01' + d::INT AS service_date,
           'h' || lpad(h::VARCHAR, 2, '0') AS hour_key,
           (hash(station,d,h,1) % 48)::INT AS wind_kt,
           (hash(station,d,h,2) % 11)::INT AS rain_mm,
           (hash(station,d,h,3) % 60)::INT AS queue_min,
           (hash(station,d,h,4) % 35)::INT AS taxi_min,
           (hash(station,d,h,5) % 20)::INT AS free_gates
    FROM (VALUES ('ATL','South'),('JFK','East'),('BOS','East'),('MIA','South'),
                 ('SEA','West'),('LAX','West'),('DTW','Central'),('MSP','Central'),
                 ('SLC','West'),('ORD','Central'),('DFW','South'),('PHL','East')) s(station, region)
    CROSS JOIN range(90) days(d) CROSS JOIN range(24) hours(h)
) ON hour_key USING max(wind_kt) AS wind_kt, max(rain_mm) AS rain_mm,
    max(queue_min) AS queue_min, max(taxi_min) AS taxi_min, max(free_gates) AS free_gates
ORDER BY service_date, station;

-- Each weekly inspection includes four measurements for each of 28 preceding days.
CREATE TABLE fleet_checks AS
PIVOT (
    SELECT a AS aircraft_id, w AS week_no,
           ['A220','B737','A321','E175'][1+a%4] AS fleet,
           [130,172,192,76][1+a%4] AS seats,
           'd' || lpad(k::VARCHAR, 2, '0') AS age_key,
           (hash(a,w*7-k,1)%8)::INT AS cycles,
           (hash(a,w*7-k,2)%19)::INT AS vibration,
           (hash(a,w*7-k,3)%39)::INT + 65 AS oil_temp,
           (hash(a,w*7-k,4)%31=0)::INT AS fault
    FROM range(240) aircraft(a) CROSS JOIN range(13) weeks(w) CROSS JOIN range(1,29) history(k)
) ON age_key USING max(cycles) AS cycles, max(vibration) AS vibration,
    max(oil_temp) AS oil_temp, max(fault) AS fault
ORDER BY week_no, aircraft_id;

CREATE TABLE departures AS
WITH schedule AS (
    SELECT row_number() OVER (ORDER BY service_date, station, slot) AS flight_id,
           service_date, station AS origin, slot,
           (service_date - DATE '2026-01-01') // 7 AS week_no,
           hash(flight_id,11)%240 AS aircraft_id,
           CASE WHEN slot < 20 THEN 'AM' ELSE 'PM' END AS bank,
           CASE WHEN slot < 20 THEN h08_wind_kt ELSE h18_wind_kt END AS wind
    FROM station_days CROSS JOIN range(40) slots(slot)
)
SELECT flight_id, service_date, origin, aircraft_id, week_no, bank,
       (hash(flight_id,12)%100 < IF(wind >= 42,9,2))::INT AS cancelled,
       CASE WHEN cancelled=0 THEN (hash(flight_id,13)%45)::INT - 12
           + IF(wind>=36,40,0) + IF(hash(flight_id,14)%14=0,65,0) END AS delay_min
FROM schedule ORDER BY flight_id;

-- Cabin-level revenue feeds receive corrections. Some flights are still unposted.
CREATE TABLE fare_revisions AS
SELECT flight_id, cabin, revision,
       (base_fare + (hash(flight_id,cabin,revision)%3000)::INT) AS gross_usd,
       IF(cancelled=1,gross_usd,(hash(flight_id,cabin,revision,5)%400)::INT) AS refund_usd
FROM departures CROSS JOIN (VALUES ('Economy',9500),('Business',4100),('Premium',2400)) c(cabin,base_fare)
CROSS JOIN range(1,3) versions(revision)
WHERE flight_id%37<>0 AND (revision=1 OR hash(flight_id,cabin)%5=0)
ORDER BY flight_id, cabin, revision;

-- One disrupted flight may generate multiple expenses, including pending claims.
CREATE TABLE recovery_items AS
SELECT flight_id, category, cost + (hash(flight_id,category)%300)::INT AS amount_usd,
       IF(hash(flight_id,category,1)%7=0,'Pending','Paid') AS claim_status
FROM departures CROSS JOIN (VALUES ('Meals',250,45),('Hotel',1250,90),('Transport',400,60)) c(category,cost,threshold)
WHERE cancelled=1 OR delay_min>=threshold
ORDER BY flight_id, category;

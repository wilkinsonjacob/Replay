"""Build a deterministic synthetic airline network from local DuckDB expressions."""

from pathlib import Path

import duckdb

DATA = Path(__file__).resolve().parents[1] / "network" / "data"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.execute("""
        CREATE TABLE airports AS SELECT * FROM (VALUES
          ('ATL','Atlanta','South'), ('DTW','Detroit','Midwest'),
          ('SEA','Seattle','West'), ('JFK','New York','Northeast'),
          ('MSP','Minneapolis','Midwest'), ('LAX','Los Angeles','West'),
          ('BOS','Boston','Northeast'), ('SLC','Salt Lake City','West'),
          ('MIA','Miami','South'), ('ORD','Chicago','Midwest'),
          ('DEN','Denver','West'), ('DFW','Dallas','South')
        ) a(airport_code,hub_name,region);
        CREATE TABLE operators AS SELECT * FROM (VALUES
          (0,'Meridian Air'),(1,'Juniper Express'),(2,'Northstar')
        ) o(carrier_id,carrier_name);
        CREATE TABLE aircraft AS SELECT i AS aircraft_id, i%3 AS carrier_id,
          ['E175','A220','B737','A321'][1+i%4] AS fleet_family,
          [76,130,172,192][1+i%4] AS seats FROM range(480) t(i);
        CREATE TABLE service_days AS SELECT d::DATE AS service_date,
          date_trunc('month',d)::DATE AS month_start
          FROM generate_series(DATE '2026-01-01', DATE '2026-03-31', INTERVAL 1 DAY) t(d);
        CREATE TABLE routes AS
          SELECT row_number() OVER (ORDER BY origin,destination) AS route_id, *,
            CASE WHEN miles < 750 THEN 'Short' WHEN miles < 1500 THEN 'Medium'
                 ELSE 'Long' END AS distance_band
          FROM (SELECT a.airport_code AS origin,b.airport_code AS destination,
            200 + hash(least(origin,destination),greatest(origin,destination))%2600 AS miles
            FROM airports a CROSS JOIN airports b WHERE a.airport_code <> b.airport_code);
        CREATE TABLE weather AS
          SELECT airport_code AS station, service_date AS observed_date,
            CASE WHEN h < 5 THEN 'Storm' WHEN h < 12 THEN 'Fog'
                 WHEN h < 30 THEN 'Rain' ELSE 'Clear' END AS conditions
          FROM (SELECT *, hash(airport_code,service_date)%100 AS h
                FROM airports CROSS JOIN service_days) WHERE h <> 99;
        CREATE TABLE schedule AS SELECT i AS flight_id,
          DATE '2026-01-01' + ((i-1)//2000)::INT AS flight_date,
          1 + hash(i,1)%132 AS route_id, hash(i,2)%480 AS aircraft_id
          FROM range(1,180001) t(i);
        CREATE TABLE flights AS
          SELECT f.*, (hash(flight_id,3)%100 < CASE WHEN conditions='Storm' THEN 12 ELSE 2 END)::INT AS cancelled,
            CASE WHEN cancelled=1 THEN 0 ELSE seats*(55+(hash(flight_id,4)%46)::INT)//100 END AS passengers,
            CASE WHEN cancelled=0 THEN (hash(flight_id,5)%31)::INT - 10
              + CASE conditions WHEN 'Storm' THEN 65 WHEN 'Fog' THEN 25 WHEN 'Rain' THEN 10 ELSE 0 END
              + CASE WHEN hash(flight_id,6)%20=0 THEN 90 ELSE 0 END END AS departure_delay,
            departure_delay + (hash(flight_id,7)%25)::INT - 15 AS arrival_delay
          FROM schedule f JOIN aircraft USING(aircraft_id) JOIN routes USING(route_id)
          LEFT JOIN weather ON station=origin AND observed_date=flight_date;
        CREATE TABLE settlements AS SELECT flight_id,
          (passengers + cancelled*100)*(75+(hash(flight_id,8)%320)::INT) AS ticket_usd,
          passengers*(hash(flight_id,9)%42)::INT AS ancillary_usd,
          cancelled*ticket_usd AS refund_usd
          FROM flights WHERE hash(flight_id,10)%100 >= 4;
        CREATE TABLE incidents AS SELECT flight_id,
          15*greatest(passengers,100) AS meals_usd,
          CASE WHEN cancelled=1 THEN 7500 ELSE 0 END AS hotel_usd
          FROM flights WHERE cancelled=1 OR arrival_delay >= 90;
        """)
        for name in (
            "flights",
            "airports",
            "routes",
            "operators",
            "aircraft",
            "service_days",
            "weather",
            "settlements",
            "incidents",
        ):
            path = DATA / f"{name}.csv"
            db.execute(
                f"COPY (SELECT * FROM {name} ORDER BY ALL) TO ? (HEADER, FORMAT CSV)",
                [str(path)],
            )


if __name__ == "__main__":
    main()

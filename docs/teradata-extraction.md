# Teradata extraction

## Preview a query without connecting

For the bundled query joining flights and airports, run this
command from the project directory. No configuration file is required.

```powershell
uv run replay debug examples/query.sql --source teradata --lookback 7d --date-column flights=flight_date --full-table airports --dry-run
```

The preview shows the limits, extraction SQL, bound dates and translated
DuckDB query. To execute with the system keyring, use
`uv run --extra teradata replay debug` with the same arguments and remove
`--dry-run`. Set the host with `--host`
or `REPLAY_HOST`. The default keyring service is `teradata` with keys
`username` and `password`. Set `--secret-name` or `REPLAY_SECRET_NAME` to
try Secrets Manager first with keyring fallback. Temporary
Parquet files are removed after the debugger closes or the run fails.

In an interactive terminal, Replay shows a preparation screen after validating
the plan. Each table reports its status, rows, batches, bytes and elapsed time.
Press Esc to cancel. Replay waits for active database calls and cleanup before
returning to the shell. On failure, read the error and press Esc to close.
After registration and execution succeed, the debugger opens automatically.
Dry runs, local files and redirected input or output skip the progress screen.

- Use `--date YYYY-MM-DD`, inclusive `--since` and `--until`, or a lookback
  including today. Repeat `--date-column TABLE=COLUMN` for dated tables.
- Match table names exactly as qualified in the SQL. Use
  `--predicate "flights=passengers > 10"` to filter rows.
  CLI filters override matching settings and preserve other configured filters.
  Explicit `--full-table TABLE` replaces the configured rule for that table.
- Source discovery is automatic. Repeat `--table` to require an exact match
  with the sources in the query. Every source needs an extraction rule.
- Control limits with `--max-rows` (per table), `--max-total-rows`,
  `--max-total-bytes`, `--batch-size`, `--timeout-seconds` and
  `--max-concurrent-tables`. Use `--config PATH` for a custom TOML file.
- Local debugging still uses `replay debug query.sql --data ./data`.
  Adding `--dry-run` lists SQL sources without loading the files.

## Save and reuse a snapshot

Add `--save-snapshot PATH` to keep the extracted source tables after a
successful run. Choose a new directory under an existing parent.

```bash
uv run --extra teradata replay debug examples/query.sql --source teradata --lookback 7d --date-column flights=flight_date --full-table airports --save-snapshot ./week1
uv run replay debug examples/query.sql --snapshot ./week1 --dry-run
uv run replay debug examples/query.sql --snapshot ./week1
```

Offline replay reads the saved data and translates the supplied Teradata SQL
without loading connection settings or contacting Teradata. You can edit the
query, but only rows and tables captured during extraction are available.
The dry run checks file sizes and SHA-256 checksums and lists the tables.
Move the entire directory together. The manifest records table names, columns,
counts, sizes, checksums and the creation time. It omits SQL and credentials.
Saving creates a second copy of the data while temporary files are in use.

## Verify a Teradata connection

The default integration suite uses a simulated driver. To exercise a live
connection, point `REPLAY_LIVE_TEST_CONFIG` at a TOML file with connection
settings and exactly one filtered table. Choose a small, known sample returning
1–100 rows. The test rejects full-table rules and limits the Parquet file to
5 MB. These limits do not cap database scan costs. Each predicate branch must
reference a column. A column reference alone does not guarantee selectivity.

From Git Bash, run the following command with your own configuration path.

```bash
REPLAY_LIVE_TEST_CONFIG=./live.toml uv run --extra teradata pytest tests/test_integration.py::test_live_teradata -q
```

The test exercises credential loading, extraction, type conversion and local
registration. It verifies the stages against DuckDB's result on the extract.

## Optional settings

The Python API works without a file. For example, use an explicit predicate
and supply connection settings through REPLAY_HOST and REPLAY_SECRET_NAME.

```python
from replay.config import TableSettings, load_config
from replay.connectors import TableReference

settings = load_config(overrides={"batch_size": 5000})
request = settings.request(
    TableReference("flights", "operations"), TableSettings(predicate="id > 100")
)
```

`load_config()` reads `replay.toml` in the working directory if present.
An explicitly supplied path must exist. Explicit overrides take priority over
environment variables, then TOML, then defaults. Connection, limit and window
keys use uppercase environment names prefixed with `REPLAY_`. A supplied
TableSettings replaces the entire rule for that table. Missing rules never
authorize a full extraction. Loading settings does not access credentials.
With a secret name, `settings.teradata_config()` resolves credentials.
Otherwise Replay reads the system keyring when each connection opens.

```toml
[connection]
host = "your-host"
secret_name = "your-secret"

[limits]
max_concurrent_tables = 2

[window]
since = 2026-12-01
until = 2026-12-14

[tables."operations.flights"]
date_column = "flight_date"

[tables."reference.airports"]
full_table = true
```

Use `settings.request(table)` for each discovered table and pass
`settings.limits` to the extraction manager.

## Extracting tables

Install the optional Teradata dependencies with `uv sync --extra teradata`.
Replay connects through `teradatasql`. Set the host explicitly for live runs.
Store the username and password in the system keyring or in a JSON secret with
`username` and `password` fields in AWS Secrets Manager.
Use `TeradataConfig.from_secret` to load credentials and a connector to extract
one table at a time:

```python
from datetime import date
from pathlib import Path

from replay.connectors import DateWindow, ExtractionRequest, TableReference
from replay.connectors.teradata import TeradataConfig, TeradataConnector

config = TeradataConfig.from_secret(host="your-host", secret_name="your-secret")
request = ExtractionRequest(
    table=TableReference("flights", "operations"),
    date_column="flight_date",
    date_window=DateWindow(date(2026, 12, 1), date(2026, 12, 14)),
)
with TeradataConnector(config) as connector:
    result = connector.extract(request, Path("flights.parquet"))
```

The end date includes the full day. Set `full_table=True` explicitly for an
unfiltered table. `discover_sources(sql)` in `replay.connectors.discovery`
returns source references for supported simple SELECT statements. Extracted
files can be registered with `Debugger.register("operations.flights", path)`.
The existing debugger accepts simple schema and table identifiers.

For a query that references multiple tables, discover the tables, configure a
filter (or explicit full-table permission) for each one, and extract them as a
single run:

```python
from replay.connectors import ExtractionLimits, ExtractionManager
from replay.connectors.discovery import discover_sources
from replay.debugger import Debugger

sql = "SELECT ZEROIFNULL(f.passengers) AS passengers FROM operations.flights f"
tables = discover_sources(sql)
requests = [ExtractionRequest(table=table, full_table=True) for table in tables]
limits = ExtractionLimits(max_total_rows=1_000_000, max_total_bytes=1_000_000_000)
with TeradataConnector(config) as connector:
    results = ExtractionManager(connector, limits).extract(requests, Path("snapshots"))

with Debugger() as debugger:
    debugger.register_extractions(results)
    execution = debugger.run(sql, dialect="teradata")
```

## SQL translation

DuckDB remains the default. Pass `dialect="teradata"` to `Debugger.run`,
`Planner.plan` or `Planner.sources`. Use `Planner().translate(sql)` to inspect
the generated DuckDB SQL. Replay retains the original SQL in the execution
result. Verification compares staged results with the translated query in
DuckDB. It does not execute the original query on Teradata.

Supported examples include `ZEROIFNULL`, `NULLIFZERO`, `OREPLACE`, `SUBSTR`,
`MOD`, numeric casts such as `id (INTEGER)`, and adding integer days to a DATE.
The planner's SELECT restrictions still apply. Replay rejects FORMAT phrases,
ADD_MONTHS and division because their semantics may differ across engines.

## Run limits and cleanup

`snapshots` must already exist. The manager creates a separate run directory
and leaves successful Parquet files there for the caller to retain or remove.
If extraction fails, it cleans up files from that run and leaves other files
untouched. Manage the connector's connection with its context manager. The
manager runs sequentially by default. Set `max_concurrent_tables` in the run
limits to allow concurrent extractions; each worker opens and closes its own
connection. Progress callbacks may be called from worker threads and are
serialized by the manager. CLI integration is a later milestone. If source
discovery uses a default schema for an
unqualified SQL table, qualify that name in the SQL before running it in the
debugger; registration does not change DuckDB's schema search path.

Extraction rejects unsupported types such as time zones, PERIOD and INTERVAL.
Cancellation and timeout checks run between driver calls; they cannot interrupt
a blocked query or fetch. Each request retains its individual limits, and the
manager also enforces shared row and byte limits across the run.
During concurrent extraction, the manager checks aggregate progress as workers
report it and checks final results before returning. Workers already fetching or
writing can temporarily exceed the shared limits before cancellation reaches
them; any over-limit run fails and its outputs are removed. Cancellation and
timeouts cannot interrupt a blocked driver call. Custom connectors must implement
`new_worker()` to provide a fresh, independent connector for concurrent runs.
For the per-table row cap, batch size and per-table timeout, the manager uses
the stricter value from the run limits and the individual request. A table's
completion progress event indicates that its extraction finished; the run can
still fail later and remove that table's output.
All limits must be positive integers. A row limit violation fails the extraction
without publishing a partial result. The byte limit checks the Parquet file as
batches are written and after it is closed, so temporary disk usage may briefly
exceed the limit. A database driver may buffer additional data internally.

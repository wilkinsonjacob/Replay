# Using Replay with LLMs and AI Agents

Replay provides a headless, token-bounded JSON CLI and Python API (`replay.agent`) so AI coding agents can debug multi-stage SQL queries without launching the interactive terminal UI.

## Recommended Agent Workflow

1. **Overview & Anomaly Triage**
   ```sh
   replay inspect query.sql --data data/ --json
   ```
   Returns `equivalent`, `final_stage`, `stages`, and a severity-ranked `anomalies` list with `suggested_call` hints (`join_fanout`, `join_low_match`, `empty_result`, `large_filter_drop`, `column_type_changed`, `columns_dropped`, `equivalence_mismatch`). Use `--no-stages` on very large pipelines to keep payloads compact.

2. **Drill Into Culprit Rows**
   ```sh
   replay anomalies query.sql 3 --data data/ --kind fanout --limit 20 --json
   replay anomalies query.sql 3 --data data/ --kind unmatched_left --limit 20 --json
   replay anomalies query.sql 4 --data data/ --kind removed_rows --limit 20 --json
   ```
   - `unmatched_left`: left rows rejected by a `JOIN` (`LEFT ANTI JOIN`).
   - `fanout`: duplicate right-side join keys (`GROUP BY ... HAVING count(*) > 1`).
   - `removed_rows`: rows dropped by a `WHERE` filter (handles both `FALSE` and `NULL`/UNKNOWN).

3. **Inspect a Single Stage**
   ```sh
   replay stage query.sql 3 --data data/ --tab metrics --json
   replay stage query.sql 3 --data data/ --tab data --column id --column total --limit 10 --json
   replay stage query.sql 3 --data data/ --tab sql --json
   replay stage query.sql 3 --data data/ --tab schema --json
   replay stage query.sql 3 --data data/ --tab profile --json
   ```
   Valid `--tab` values: `summary`, `metrics`, `columns`, `profile`, `sql`, `schema`, `data`.

4. **Run Ad-Hoc Read-Only Queries on a Stage**
   ```sh
   replay query query.sql 3 --data data/ --sql "SELECT status, COUNT(*) AS n FROM stage GROUP BY 1" --json
   ```
   References `stage` (the target stage) and optionally `prev` (the preceding stage in the same branch). Only single read-only queries (`SELECT`, `WITH`, `UNION`, `VALUES`) are permitted.

5. **Trace Column Lineage & NULL Spikes**
   ```sh
   replay lineage query.sql customer_tier --data data/ --json
   ```
   Reports where the column was `introduced`, `type_changed`, or `dropped`, plus per-stage NULL counts, rates, and `[SPIKE]` markers.

6. **Export a Shareable Diagnostic Report**
   ```sh
   replay report query.sql --data data/ --output report.md
   replay report query.sql --data data/ --json
   ```
   Generates a compact Markdown (and structured JSON) report containing the stage table, severity-ranked anomalies, culprit row samples, and original SQL (omit with `--no-sql`).

7. **Compare a Candidate Fix Against the Baseline**
   ```sh
   replay diff before.sql after.sql --data data/ --json
   ```
   Reports `outputs_equivalent`, `row_delta`, `schema_diff`, `first_divergence_stage_id`, and sample rows exclusive to each side (`sample_only_in_left`, `sample_only_in_right`).

## Error Contract & Token Controls

- All commands accept `--data` or `--snapshot` (exactly one) and `--dialect duckdb|teradata`.
- With `--json`, output is strict RFC-8259 JSON (`NaN`/`Infinity` are serialized as strings). Failures exit with status `1` and emit:
  ```json
  {
    "ok": false,
    "error": {
      "code": "stage_not_found",
      "message": "Stage 99 does not exist",
      "hint": "Use `replay inspect --json` to list valid stage IDs.",
      "available_stages": [1, 2, 3]
    }
  }
  ```
- Row responses always include `offset`, `returned_rows`, `total_rows`, and `truncated`. Tune payload size with `--limit`, `--offset`, `--column`, and `--max-cell-chars`.

## Optional Warm-Session MCP Server (`replay[mcp]`)

When an AI client makes multiple follow-up calls against large datasets, install the optional `mcp` extra so Replay keeps a warm DuckDB session open instead of re-executing the SQL on every command:

```sh
uv sync --extra mcp
# or
pip install 'replay[mcp]'
```

Run over stdio (default) or streamable HTTP:

```sh
uv run replay mcp
uv run replay mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

Example MCP client config (`stdio`):

```json
{
  "mcpServers": {
    "replay": {
      "command": "uv",
      "args": ["run", "replay", "mcp"]
    }
  }
}
```

Exposed tools: `open_session`, `list_sessions`, `get_pipeline`, `inspect_stage`, `inspect_anomalies`, `query_stage`, `trace_column`, `export_report`, `diff_sql`, and `close_session`. All sessions are closed automatically when the server shuts down.

## Python API (`replay.agent`)

The CLI commands and MCP server are thin wrappers over `inspect_execution`, `inspect_stage`, `inspect_anomalies`, `query_stage`, `trace_column`, `build_report`, `diff_executions`, and `error_payload`, which can also be mounted directly inside an automated eval harness.

# Replay

Replay breaks a SQL query into stages you can inspect in a terminal. Run a query against local CSV or Parquet files and see where a join multiplied rows, a filter removed records, or an aggregation changed the result.

## Run the offline demo

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.

```sh
uv run replay debug examples/query.sql --data examples/data
```

Use the up and down arrows in the pipeline to move between stages. The stage heading shows the input and output row counts when they differ. Each new branch starts its own comparison.

| Key | What to inspect |
| --- | --- |
| **1** | Browse rows with **p** and **n** for previous and next page |
| **2** | See the SQL with added or modified lines highlighted |
| **3** | Check performance, join matches, filters, groups and column profiles |
| **4** | See which columns appeared, disappeared or changed type |

Press **/** to search stages, including folded groups, or **g** to jump by number. Use **Home** and **End** in the pipeline to reach the first and last stages. **Enter** focuses the inspector.

The footer follows keyboard focus. In the pipeline, **←** and **→** fold or expand one group; **z** and **x** collapse or expand all groups. Row counts use K, M and B for thousands, millions and billions. Arrows show growth or reduction from the previous stage in the same branch. Anomaly badges flag join fanout, low match rates, large filter drops, empty results and schema shifts right in the stage list and folded group headers.

Under **Metrics**, use the culprit-row drill-down buttons (**Show unmatched left**, **Show duplicate keys**, **Show removed rows**) to inspect the exact rows behind a join or filter anomaly.

Press **e** to open the **Edit & Fork** SQL scratchpad. Toggle SQL syntax highlighting with **Ctrl+L** (saved automatically; works without `textual[syntax]` via Pygments), format SQL with **F2**, cycle through tried forks with **Prev**/**Next**, and save to a `.sql` file with **Ctrl+S**. **Run & Compare** shows a unified SQL diff, row/schema deltas, and sample changed rows before you choose **Keep baseline** or **Adopt fork**.

Use **[** and **]** to step between stages without leaving the inspector. Returning to a stage restores its tab, page, cursor and scroll position for this execution. **Esc** closes a dialog, cancels a load or returns to the pipeline. Press **f** to toggle the sidebar, **s** to focus the pipeline, **?** for help or **q** to quit.

Press **,** to open Settings. Choose rows per page, sidebar width (25–44 columns or blank for automatic), theme, startup tab, and default SQL syntax highlighting. **Save** writes your defaults to `settings.json` in Replay's per-user configuration directory for the next launch. **Esc** cancels. `--page-size` overrides the saved page size for one run without changing it.

## Explore larger queries

For a self-contained 50-stage investigation of airline recovery costs, run

```sh
uv run examples/scripts/preview_loading.py --example complex
```

Use `--csv` (the default) or `--parquet` with any preview. The complex example generates its source files in the selected format. Other examples read the existing network CSVs and write temporary extracts in the selected format. The preview includes simulated download delays, so total runtime includes more than file I/O.

```sh
uv run examples/scripts/preview_loading.py --example complex --lazy --parquet
uv run examples/scripts/preview_loading.py --example complex --lazy --csv
```

This preview generates five temporary tables on each run. Inspect the hourly station readings at stage 1 (123 columns) and aircraft histories at stage 6 (116 columns). Stage 20 keeps the latest fare revision per cabin. Stages 30 and 31 join revenue and expenses. Stage 37 compares each flight bank with its prior week, rolling average and regional peers.

For the other previews, generate the synthetic airline network once. The loading screen copies local data in batches before opening the debugger.

```sh
uv run examples/scripts/generate_network.py
uv run examples/scripts/preview_loading.py --example advanced
```

The other examples are `query`, `cte` and `recursive`. To skip the loading screen, use `uv run replay debug examples/network/advanced.sql --data examples/network/data`.

## Working with large datasets

Add `--lazy` to load intermediate stages on demand.

```sh
uv run examples/scripts/preview_loading.py --example complex --lazy
uv run replay debug examples/query.sql --data examples/data --lazy
```

Replay runs the first stage and each statement's final stage up front. Verification stays enabled unless you pass `--no-verify` to `replay debug`. Selecting a stage marked **On demand** runs it and loads the preceding stage when needed for comparison. Lazy stage queries run in the background. You can switch tabs or select another stage while waiting. Replay shows the latest selection when ready. Press **Esc** to cancel background work and stay on the last displayed stage.

By default results stay cached until the next successful run or close. Use `--stage-cache 4` to enable lazy loading and retain just the four most recently used intermediate stages. The first stage and statement outputs stay available outside this limit. The minimum is two for comparisons. Revisiting an evicted stage runs it again. Timings cover loaded stages only. Omit both `--lazy` and `--stage-cache` to see every row count and timing immediately.

In Python, use `debugger.run(sql, lazy=True)`. Each result is an immutable snapshot. Read `debugger.result.plan` for the complete plan and `debugger.result.stages` for currently loaded results. Call `debugger.get_stage(id)` to load an individual stage.

```sh
uv run replay debug examples/query.sql --data examples/data --memory-limit 512MB --threads 4 --spill-dir .tmp
```

All three options are optional. The memory limit applies to DuckDB's buffer manager. Total process memory can be higher. Choose a spill directory on a drive with room for intermediate results. Replay removes its session subdirectory on close.

Replay reuses completed volatile tables across statements. Verification still runs the expanded SQL independently. For unordered stages, browsing past the first 10,000 rows builds a sorted list of row positions. The first deep page pays the sorting cost. Later pages reuse the list, which takes about 8 MB per million rows before overhead. Replay keeps one such list at a time.

Use `--parquet-stages` to write compatible stage and verification outputs to temporary Parquet files. This works independently of the preview's `--parquet` input format. Files live under `--spill-dir` or the system temporary directory and are removed on eviction, replacement or close. Unsupported column types use DuckDB tables. Parquet stages skip the row-position cache. Source registration and sorting still require DuckDB resources.

```sh
uv run examples/scripts/preview_loading.py --example complex --parquet --parquet-stages --stage-cache 4 --memory-limit 512MB --threads 4
```

Under **Metrics**, choose **Size** for an Arrow size estimate or **Columns** for column statistics. Join, filter and group reports run separately. Reports run in the background when requested and stay cached with their stage.

Choose **Metrics → Profile** to inspect a rerun of the selected stage query with DuckDB's `EXPLAIN ANALYZE`. Operators appear slowest first with their times and output rows. A full bar represents the slowest operator, not the elapsed query time. Parallel operator times can overlap. The profile excludes writing the stage output, so it can differ from the original stage timing. Scroll down for DuckDB details by rank. Results are cached until eviction or a new run.

## How it works

Replay uses SQLGlot to plan supported SQL and DuckDB to materialize each stage locally. It checks each statement against its complete query by default. Stage timings include earlier operations in the same query. Recursive queries have a 60-second guard per materialization.

[Teradata extraction](docs/teradata-extraction.md) supports dry runs and local snapshots. For live extraction, install the `teradata` extra and set `REPLAY_HOST`. The offline demos do not require credentials.

## Use with LLMs and scripts

Replay also ships headless, token-bounded JSON commands (`inspect`, `stage`, `anomalies`, `query`, `lineage`, `report`, and `diff`) for AI agents and automation:

```sh
uv run replay inspect examples/query.sql --data examples/data --json
```

See [LLM and agent usage](docs/llm-usage.md) for the recommended workflow, culprit-row drill-downs, read-only stage querying, structured error contracts, and the optional warm-session MCP server (`uv sync --extra mcp` → `uv run replay mcp`).

## Development

```sh
uv run pytest
uv run ruff format .
uv run ruff check .
uv run ty check .
```

Use [Commitizen](https://commitizen-tools.github.io/commitizen/) for Conventional Commits. Stage the files for a single change and run `uvx --from commitizen cz commit`.

# Replay

Replay breaks a SQL query into stages you can inspect in a terminal. Run a query against local CSV or Parquet files and see where a join multiplied rows, a filter removed records, or an aggregation changed the result.

## Run the offline demo

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.

```sh
uv run replay debug examples/query.sql --data examples/data
```

Use the arrow keys to select a stage. Press **1** for data, **2** for SQL changes, **3** for metrics and **4** for the schema. Press **?** for more shortcuts or **q** to quit.

## Explore larger queries

Generate the synthetic airline network once, then launch a preview. The loading screen copies local data in batches before opening the debugger.

```sh
uv run examples/scripts/generate_network.py
uv run examples/scripts/preview_loading.py --example advanced
```

The other examples are `query`, `cte` and `recursive`. To skip the loading screen, use `uv run replay debug examples/network/advanced.sql --data examples/network/data`.

## How it works

Replay uses SQLGlot to plan supported SQL and DuckDB to materialize each stage locally. It checks each statement against its complete query by default. Stage timings include earlier operations in the same query. Recursive queries have a 60-second guard per materialization.

[Teradata extraction](docs/teradata-extraction.md) supports dry runs and local snapshots. For live extraction, install the `teradata` extra and set `REPLAY_HOST`. The offline demos do not require credentials.

## Development

```sh
uv run pytest
uv run ruff format .
uv run ruff check .
uv run ty check .
```

Use [Commitizen](https://commitizen-tools.github.io/commitizen/) for Conventional Commits. Stage the files for a single change and run `uvx --from commitizen cz commit`.

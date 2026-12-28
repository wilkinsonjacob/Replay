from collections.abc import Iterator

from sqlglot import exp
from sqlglot.errors import ErrorLevel, UnsupportedError

from replay.exceptions import UnsupportedSQLError
from replay.models import Operation, Stage
from replay.queries import (
    Query,
    Statement,
    expanded,
    physical_tables,
    statements,
    with_definitions,
)


class Planner:
    """Translates, validates, and decomposes SQL scripts into replay stages."""

    _SUPPORTED_FUNCTIONS = (
        exp.Exists,
        exp.RowNumber,
        exp.Rank,
        exp.DenseRank,
        exp.Lag,
        exp.Lead,
        exp.FirstValue,
        exp.LastValue,
        exp.NthValue,
        exp.Ntile,
        exp.CumeDist,
        exp.PercentRank,
        # Aggregation
        exp.Count,
        exp.Sum,
        exp.Avg,
        exp.Min,
        exp.Max,
        # Logical operations
        exp.And,
        exp.Or,
        # String operations
        exp.Upper,
        exp.Lower,
        exp.Length,
        exp.Trim,
        exp.Substring,
        exp.Concat,
        exp.Replace,
        # Numeric operations
        exp.Abs,
        exp.Round,
        exp.Ceil,
        exp.Floor,
        exp.Sqrt,
        exp.Pow,
        # Conditional expressions
        exp.Case,
        exp.If,
        exp.Coalesce,
        exp.Nullif,
        # Type conversion
        exp.Cast,
        exp.TryCast,
    )

    _UNSUPPORTED_EXPRESSIONS = (
        exp.Intersect,
        exp.Except,
        exp.Unnest,
        exp.Explode,
        exp.Rollup,
        exp.Cube,
        exp.GroupingSets,
        exp.Filter,
        exp.DDL,
        exp.DML,
        exp.Command,
        exp.Into,
        exp.Limit,
        exp.Offset,
        exp.Values,
    )

    _SUPPORTED_SELECT_CLAUSES = frozenset(
        {
            "expressions",
            "from_",
            "joins",
            "where",
            "group",
            "having",
            "windows",
            "qualify",
            "distinct",
            "order",
            "with_",
        }
    )

    def parse(self, sql: str, *, dialect: str = "duckdb") -> Query:
        """Parse a single SQL query into a SQLGlot AST."""
        items = statements(self.translate(sql, dialect=dialect))
        if len(items) != 1 or items[0].target:
            raise UnsupportedSQLError(
                "Expected a single query. Use plan() for scripts."
            )
        return items[0].query

    def translate(self, sql: str, *, dialect: str = "teradata") -> str:
        """Translate supported SQL dialects into validated DuckDB SQL."""
        if dialect.lower() == "duckdb":
            return sql
        if dialect.lower() != "teradata":
            raise UnsupportedSQLError(f"Unsupported SQL dialect: {dialect}")
        items = statements(sql, "teradata")
        output = []
        for item in items:
            query = item.query
            self._validate(query, translating=True)
            text = self._translate_query(query)
            if item.target:
                name = exp.to_identifier(item.target, quoted=True).sql(dialect="duckdb")
                text = f"CREATE TEMPORARY TABLE {name} AS {text}"
            output.append(text)
        translated = ";\n".join(output)
        self._script(translated)
        return translated

    def _translate_query(self, query: Query) -> str:
        """Rewrite Teradata-specific functions and render DuckDB SQL."""
        if query.find(exp.FormatPhrase, exp.AddMonths, exp.Div):
            raise UnsupportedSQLError(
                "Teradata FORMAT phrases, ADD_MONTHS and division require "
                "type-specific semantics and are unsupported"
            )
        # Rewrite innermost calls first to preserve nested expressions.
        for call in reversed(list(query.find_all(exp.Anonymous))):
            args = call.expressions
            name = call.name.upper()
            if name == "ZEROIFNULL" and len(args) == 1:
                call.replace(
                    exp.Coalesce(this=args[0], expressions=[exp.Literal.number(0)])
                )
            elif name == "NULLIFZERO" and len(args) == 1:
                call.replace(exp.Nullif(this=args[0], expression=exp.Literal.number(0)))
            elif name == "OREPLACE" and len(args) in (2, 3):
                replacement = args[2] if len(args) == 3 else exp.Literal.string("")
                call.replace(
                    exp.Replace(
                        this=args[0], expression=args[1], replacement=replacement
                    )
                )
            else:
                raise UnsupportedSQLError(
                    f"Unsupported Teradata function or arguments: {name}"
                )
        try:
            translated = query.sql(dialect="duckdb", unsupported_level=ErrorLevel.RAISE)
        except UnsupportedError as exc:
            raise UnsupportedSQLError(str(exc)) from exc

        return translated

    def _validate(self, query: Query, *, translating: bool = False) -> None:
        """Ensure a parsed query uses only supported SQL constructs."""
        if isinstance(query, exp.Select) and not query.args.get("from_"):
            raise UnsupportedSQLError("SELECT statements must have a FROM clause")
        for node in query.walk():
            if isinstance(node, self._UNSUPPORTED_EXPRESSIONS):
                raise UnsupportedSQLError(f"Unsupported SQL expression: {node.key}")
            if isinstance(node, exp.Select):
                for key, value in node.args.items():
                    if value and key not in self._SUPPORTED_SELECT_CLAUSES:
                        raise UnsupportedSQLError(f"Unsupported SELECT clause: {key}")
                source = node.args.get("from_")
                if source and not isinstance(source.this, (exp.Table, exp.Subquery)):
                    raise UnsupportedSQLError("Expected a table or derived query")
            elif isinstance(node, exp.Join):
                if (
                    not isinstance(node.this, (exp.Table, exp.Subquery))
                    or node.method
                    or node.args.get("using")
                    or (node.side, node.kind)
                    not in {("", ""), ("", "INNER"), ("LEFT", ""), ("LEFT", "OUTER")}
                    or not node.args.get("on")
                ):
                    raise UnsupportedSQLError(
                        "Only INNER and LEFT joins with ON are supported"
                    )
            elif isinstance(node, exp.Table):
                if (
                    node.catalog
                    or not isinstance(node.this, exp.Identifier)
                    or any(
                        v
                        for k, v in node.args.items()
                        if k not in {"this", "db", "alias"}
                    )
                ):
                    raise UnsupportedSQLError("Only named source tables are supported")
            elif isinstance(node, exp.Where):
                for expr in node.walk(prune=lambda e: isinstance(e, exp.Query)):
                    if isinstance(expr, (exp.Window, exp.AggFunc)):
                        raise UnsupportedSQLError(
                            "Window and aggregate functions cannot be used directly in WHERE"
                        )
            elif isinstance(node, exp.Group):
                if (
                    node.args.get("all")
                    or node.args.get("totals")
                    or node.find(exp.Window, exp.AggFunc)
                ):
                    raise UnsupportedSQLError("Unsupported GROUP BY expression")
            elif isinstance(node, exp.Star):
                if any(node.args.values()):
                    raise UnsupportedSQLError("Wildcard modifiers are not supported")
            elif isinstance(node, exp.Func) and not isinstance(
                node, self._SUPPORTED_FUNCTIONS
            ):
                if translating and isinstance(node, exp.Anonymous):
                    continue
                raise UnsupportedSQLError(
                    f"Unsupported SQL function: {node.sql_name()}"
                )

    def _script(self, sql: str) -> list[Statement]:
        """Parse, validate, and expand a DuckDB SQL script."""
        items = statements(sql)
        for item in items:
            self._validate(item.query)
        # Check scopes even when callers only request a plan.
        for query in expanded(items):
            list(physical_tables(query))
        return items

    def tables(self, sql: str, *, dialect: str = "duckdb") -> Iterator[exp.Table]:
        """Yield physical source table AST nodes referenced by the SQL."""
        items = self._script(self.translate(sql, dialect=dialect))
        for query in expanded(items):
            yield from physical_tables(query)

    def sources(self, sql: str, *, dialect: str = "duckdb") -> tuple[str, ...]:
        """Return deduplicated lowercase source table names referenced by the SQL."""
        names = (
            ".".join(part.lower() for part in (t.db, t.name) if part)
            for t in self.tables(sql, dialect=dialect)
        )
        return tuple(dict.fromkeys(names))

    def plan(self, sql: str, *, dialect: str = "duckdb") -> tuple[Stage, ...]:
        """Decompose a SQL script into ordered transformation stages."""
        stages, _ = self.plan_script(sql, dialect=dialect)
        return stages

    def plan_script(
        self, sql: str, *, dialect: str = "duckdb"
    ) -> tuple[tuple[Stage, ...], dict[int, str]]:
        """Return stages and the independent reference query for each statement end."""
        items = self._script(self.translate(sql, dialect=dialect))
        stages: list[Stage] = []
        references: dict[int, str] = {}
        volatile_outputs: dict[str, str] = {}
        for index, (item, query) in enumerate(
            zip(items, expanded(items), strict=True), 1
        ):
            scope = (
                f"Volatile: {item.target}"
                if item.target
                else (f"Statement {index}" if len(items) > 1 else None)
            )
            inherited = len(query.ctes) - len(item.query.ctes)
            # Only definitions synthesized for earlier statements can be reused.
            # SQLGlot carries their metadata into nested stage queries.
            for definition in query.ctes[:inherited]:
                definition.meta["replay_output"] = volatile_outputs[definition.alias]
            self._plan_query(query, stages, scope, inherited)
            references[len(stages)] = query.sql(dialect="duckdb")
            if item.target:
                volatile_outputs[item.target] = stages[-1].output_table
        return tuple(stages), references

    def _plan_query(
        self,
        query: Query,
        stages: list[Stage],
        scope: str | None,
        inherited: int,
        owner: str | None = None,
    ) -> None:
        """Plan CTEs and body stages for a single query."""
        clause = query.args.get("with_")
        for i, cte in enumerate(query.ctes):
            assert isinstance(clause, exp.With)
            if i < inherited:
                continue
            label = f"{scope} / {cte.alias}" if scope else f"CTE: {cte.alias}"
            if clause.args.get("recursive") and isinstance(cte.this, exp.Union):
                seed = with_definitions(cte.this.left, query.ctes[:i])
                if seed.ctes:
                    seed.args["with_"].set("recursive", True)
                self._emit(
                    stages, seed, Operation.SEED, "Recursive seed", label, cte.alias
                )
                body = exp.select("*").from_(cte.args["alias"].this.copy())
                prefix = clause.copy()
                prefix.set("expressions", [c.copy() for c in query.ctes[: i + 1]])
                body.set("with_", prefix)
                self._emit(
                    stages,
                    body,
                    Operation.RECURSIVE,
                    "Recursive result",
                    label,
                    cte.alias,
                )
            else:
                block = with_definitions(cte.this, query.ctes[:i])
                if clause.args.get("recursive") and block.ctes:
                    block.args["with_"].set("recursive", True)
                if cte.this.ctes:
                    # Show inner definitions once, retaining earlier outer CTEs in scope.
                    self._plan_query(block, stages, label, i, cte.alias)
                else:
                    self._body(block, stages, label, cte.alias)
        self._body(query, stages, scope, owner)

    @staticmethod
    def _emit(
        stages: list[Stage],
        query: exp.Expr,
        operation: Operation,
        name: str,
        scope: str | None,
        cte: str | None,
    ) -> None:
        """Append a planned stage, rewriting volatile CTE references if needed."""
        number = len(stages) + 1
        execution_sql = None
        clause = query.args.get("with_")
        if clause and any(c.meta.get("replay_output") for c in clause.expressions):
            local = query.copy()
            for definition in local.args["with_"].expressions:
                if output := definition.meta.get("replay_output"):
                    definition.set("this", exp.select("*").from_(f"temp.main.{output}"))
                    definition.set("materialized", False)
            execution_sql = local.sql(dialect="duckdb")
        stages.append(
            Stage(
                number,
                operation,
                f"{cte} | {name}" if cte else name,
                query.sql(dialect="duckdb"),
                f"stage_{number:02d}",
                cte,
                scope,
                execution_sql,
            )
        )

    def _body(
        self, query: Query, stages: list[Stage], scope: str | None, cte: str | None
    ) -> None:
        """Decompose a query body into clause-by-clause stages."""

        def emit(sql: exp.Expr, op: Operation, name: str) -> None:
            """Emit a stage for the current query."""
            self._emit(stages, sql, op, name, scope, cte)

        order = query.args.get("order")
        if isinstance(query, exp.Union):
            for i, branch in enumerate(query.flatten(unnest=False), 1):
                if not isinstance(branch, (exp.Select, exp.Union, exp.Subquery)):
                    continue
                part = branch.copy()
                if query.ctes:
                    part = exp.select("*").from_(part.subquery("_branch"))
                    part.set("with_", query.args["with_"].copy())
                emit(part, Operation.BRANCH, f"Union input {i}")
            combined = query.copy()
            combined.set("order", None)
            emit(
                combined,
                Operation.UNION,
                "Union" if query.args.get("distinct") else "Union all",
            )
            if order:
                emit(query, Operation.ORDER, "Order rows")
            return
        source = query.args.get("from_")
        if not source:
            emit(query, Operation.PROJECT, "Select constants")
            return
        if isinstance(source.this, exp.Subquery) and isinstance(
            source.this.this, Query
        ):
            derived = source.this
            inner = derived.this.copy()
            if query.ctes and not inner.ctes:
                inner.set("with_", query.args["with_"].copy())
            if not query.ctes or not derived.this.ctes:
                label = f"Subquery: {derived.alias or 'source'}"
                if scope:
                    label = f"{scope} / {label}"
                self._body(inner, stages, label, None)
        current = exp.select("*")
        if query.ctes:
            current.set("with_", query.args["with_"].copy())
        current.set("from_", source.copy())
        emit(
            current,
            Operation.SCAN,
            f"Scan {source.this.alias_or_name if isinstance(source.this, exp.Subquery) else source.this.name}",
        )
        for join in query.args.get("joins") or []:
            current.append("joins", join.copy())
            emit(
                current,
                Operation.JOIN,
                f"Join {join.this.name or join.this.alias_or_name}",
            )
        where = query.args.get("where")
        if where:
            current.set("where", where.copy())
            emit(current, Operation.FILTER, "Filter rows")

        group = query.args.get("group")
        having = query.args.get("having")
        qualify = query.args.get("qualify")
        nodes = list(
            query.walk(prune=lambda n: n is not query and isinstance(n, exp.Query))
        )
        windows = [n for n in nodes if isinstance(n, exp.Window)]
        aggregate = (
            group
            or having
            or any(
                isinstance(n, exp.AggFunc) and not isinstance(n.parent, exp.Window)
                for n in nodes
            )
        )
        expressions = [e.copy() for e in query.expressions]
        if aggregate:
            if group:
                current.set("group", group.copy())
            basic = [e.copy() for e in expressions if not e.find(exp.Window)]
            current.set("expressions", basic or [exp.Count(this=exp.Star())])
            emit(current, Operation.AGGREGATE, "Aggregate rows")
            if having:
                current.set("having", having.copy())
                emit(current, Operation.HAVING, "Filter groups")
        if windows or qualify:
            if query.args.get("windows"):
                current.set("windows", [w.copy() for w in query.args["windows"]])
            current.set("expressions", expressions)
            preview = current.copy()
            if qualify:
                for i, window in enumerate(qualify.find_all(exp.Window), 1):
                    preview.append("expressions", window.copy().as_(f"_qualify_{i}"))
            emit(preview, Operation.WINDOW, "Compute windows")
            if qualify:
                current.set("qualify", qualify.copy())
                emit(current, Operation.QUALIFY, "Qualify rows")
        elif not aggregate and current.expressions != expressions:
            current.set("expressions", expressions)
            emit(current, Operation.PROJECT, "Project columns")
        if query.args.get("distinct"):
            current.set("distinct", query.args["distinct"].copy())
            emit(current, Operation.DISTINCT, "Remove duplicates")
        if order:
            current.set("order", order.copy())
            emit(current, Operation.ORDER, "Order rows")
        if query != current:
            raise UnsupportedSQLError("Query contains unsupported SQL features")

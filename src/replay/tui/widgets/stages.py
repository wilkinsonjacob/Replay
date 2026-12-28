import sqlglot
from rich.text import Text
from sqlglot import exp
from sqlglot.errors import SqlglotError
from textual.binding import Binding
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from replay.agent import stage_anomaly_summary
from replay.models import Operation, Stage, StageResult


def describe_stage(stage: Stage) -> str:
    """Return a short human-readable title for a stage."""
    fallback = stage.name.removeprefix(f"{stage.cte_name} | ")
    try:
        query = sqlglot.parse_one(stage.sql, read="duckdb")
    except SqlglotError:
        return fallback
    if stage.operation == Operation.ORDER:
        order = query.args.get("order")
        if order is None:
            return fallback
        return "Order by " + ", ".join(
            str(k.sql(dialect="duckdb")) for k in order.expressions
        )
    if stage.operation == Operation.WINDOW:
        functions = dict.fromkeys(
            str(w.this.sql_name())
            for w in query.find_all(exp.Window)
            if isinstance(w.this, exp.Func) and w.find_ancestor(exp.Select) is query
        )
        return "Window " + ", ".join(functions)
    if stage.operation in (Operation.QUALIFY, Operation.HAVING):
        return str(query.args.get(stage.operation.value) or fallback)
    if not isinstance(query, exp.Select) or stage.operation in (
        Operation.BRANCH,
        Operation.UNION,
        Operation.DISTINCT,
        Operation.SEED,
        Operation.RECURSIVE,
    ):
        return fallback
    if stage.operation == Operation.PROJECT:
        count = len(query.expressions)
        if any(item.is_star for item in query.expressions):
            return "Select wildcard columns"
        return f"Select {count} column{'s' if count != 1 else ''}"
    if stage.operation == Operation.FILTER:
        where = query.args.get("where")
        if where is None or not isinstance(where.this, exp.Expr):
            return fallback
        predicate = where.this
        if isinstance(predicate, exp.And):
            return f"Filter by {len(list(predicate.flatten()))} conditions"
        condition = predicate.sql(dialect="duckdb")
        return (
            f"Filter {condition}"
            if len(condition) <= 52
            else "Filter rows by condition"
        )
    if stage.operation == Operation.AGGREGATE:
        group = query.args.get("group")
        if not group:
            return "Aggregate all rows"
        assert isinstance(group, exp.Group)
        keys = group.expressions
        if len(keys) > 2:
            return f"Group by {len(keys)} keys"
        names = ", ".join(key.sql(dialect="duckdb") for key in keys)
        return f"Group by {names}"
    if stage.operation == Operation.JOIN:
        joins = query.args.get("joins")
        if not joins:
            return fallback
        join = joins[-1]
        table = join.this
        action = "Left join" if join.side else "Inner join"
    else:
        source = query.args.get("from_")
        if source is None:
            return fallback
        table = source.this
        action = "Scan"
    if isinstance(table, exp.Subquery):
        return f"{action} subquery {table.alias}"
    if not table.db:
        cte = next(
            (c for c in query.ctes if c.alias.lower() == table.name.lower()), None
        )
        if cte is not None:
            if cte.args.get("materialized"):
                prefix = "Read" if action == "Scan" else action
                return f"{prefix} volatile {table.name}"
            action = "Read CTE" if action == "Scan" else f"{action} CTE"
    alias = f" ({table.alias})" if table.alias else ""
    return f"{action} {table.name}{alias}"


def compact_count(count: int) -> str:
    """Format a row count compactly with K, M, or B suffixes."""
    for factor, suffix in ((10**9, "B"), (10**6, "M"), (1000, "K")):
        if count >= factor * 0.9995:
            value = count / factor
            return f"{value:.0f}{suffix}" if value >= 100 else f"{value:.3g}{suffix}"
    return str(count)


class StageNavigator(OptionList):
    """Navigable stages grouped by the SELECT that produced them."""

    BINDINGS = [
        Binding("left", "fold(True)", show=False),
        Binding("right", "fold(False)", show=False),
        Binding("home", "boundary(False)", show=False),
        Binding("end", "boundary(True)", show=False),
        Binding("z", "fold_all(True)", show=False),
        Binding("x", "fold_all(False)", show=False),
    ]

    _anomalies: dict[int, tuple[str, str, str]] = {}

    def load(
        self, stages: tuple[StageResult, ...], plan: tuple[Stage, ...] = ()
    ) -> None:
        """Populate the stage list from loaded results and optional full plan."""
        plan = plan or tuple(r.stage for r in stages)
        self._loading_id: int | None = None
        self._plan = {stage.id: stage for stage in plan}
        self._titles = {stage.id: describe_stage(stage) for stage in plan}
        self._groups: dict[str, list[Stage]] = {}
        self._membership: dict[str, str] = {}
        self._closed_groups: set[str] = set()
        self._loaded = {r.stage.id: r for r in stages}
        self._anomalies = stage_anomaly_summary(stages)
        for stage in plan:
            group = stage.scope or (
                f"CTE: {stage.cte_name}" if stage.cte_name else "Main Query"
            )
            self._groups.setdefault(group, []).append(stage)
            self._membership[str(stage.id)] = group
        self._rebuild()
        if stages:
            self.reveal(stages[0].stage.id)

    def sync_loaded(self, stages: tuple[StageResult, ...]) -> None:
        """Update loaded stage results and rebuild if the set changed."""
        if self._loaded.keys() != {item.stage.id for item in stages}:
            self._loaded = {item.stage.id: item for item in stages}
            self._anomalies = stage_anomaly_summary(stages)
            self._rebuild()

    def anomaly_summary(self, stage_id: int) -> tuple[str, str, str] | None:
        """Return the (badge, severity, summary) annotation for a stage, if any."""
        return self._anomalies.get(stage_id)

    def stage_title(self, stage_id: int) -> str:
        """Return the display title for a stage ID."""
        return self._titles[stage_id]

    def _label(self, stage: Stage) -> Text:
        """Build the styled option label for a stage."""
        color = {
            Operation.JOIN: "magenta",
            Operation.FILTER: "yellow",
            Operation.AGGREGATE: "green",
            Operation.WINDOW: "blue",
            Operation.SCAN: "cyan",
        }.get(stage.operation, "bold")
        label = Text(f"{stage.id:02d} ", style="bold")
        label.append(self.stage_title(stage.id), style=color)
        result = self._loaded.get(stage.id)
        status, style = "On demand", "dim"
        if self._loading_id == stage.id:
            status, style = "Loading…", "yellow"
        elif result:
            status = compact_count(result.row_count)
            previous = self._loaded.get(stage.id - 1)
            if (
                previous
                and not stage.starts_branch
                and result.row_count != previous.row_count
            ):
                growth = result.row_count > previous.row_count
                status += "↑" if growth else "↓"
                style = "green" if growth else "yellow"
        anomaly = self.anomaly_summary(stage.id)
        badge_width = 2 if anomaly else 0
        label.truncate(
            max(6, self.size.width - 4 - len(status) - badge_width),
            overflow="ellipsis",
            pad=True,
        )
        if anomaly:
            glyph, severity, _ = anomaly
            badge_style = {
                "high": "bold red",
                "medium": "bold yellow",
                "low": "bold cyan",
            }[severity]
            label.append(f" {glyph}", style=badge_style)
        label.append(" " + status, style=style)
        return label

    def on_resize(self) -> None:
        """Re-render stage labels to fit the updated width."""
        for option in self.options:
            if option.id and option.id.isdecimal():
                self.replace_option_prompt(
                    option.id, self._label(self._plan[int(option.id)])
                )

    def mark_loading(self, stage_id: int | None) -> None:
        """Highlight a stage as currently loading, or clear the indicator."""
        old, self._loading_id = self._loading_id, stage_id
        for key in (old, stage_id):
            if key and self._membership[str(key)] not in self._closed_groups:
                self.replace_option_prompt(str(key), self._label(self._plan[key]))

    def _rebuild(self) -> None:
        """Rebuild all group headers and stage options."""
        self.clear_options()
        severity_rank = {"high": 0, "medium": 1, "low": 2}
        for group, results in self._groups.items():
            if len(self._groups) > 1:
                closed = group in self._closed_groups
                marker = "▶ " if closed else "▼ "
                # Keep the innermost name visible even in a narrow sidebar.
                parts = group.split(" / ")
                caption = (
                    group
                    if len(parts) == 1
                    else "  " * min(len(parts) - 1, 2) + parts[-1]
                )
                header = Text(f"{marker}{caption} ({len(results)})", style="bold cyan")
                if closed:
                    group_anomalies = [
                        item
                        for stage in results
                        if (item := self.anomaly_summary(stage.id)) is not None
                    ]
                    if group_anomalies:
                        worst = min(
                            group_anomalies, key=lambda item: severity_rank[item[1]]
                        )
                        badge_style = {
                            "high": "bold red",
                            "medium": "bold yellow",
                            "low": "bold cyan",
                        }[worst[1]]
                        header.append(f" {worst[0]}", style=badge_style)
                self.add_option(Option(header, id=group))
                if closed:
                    continue
            for stage in results:
                self.add_option(Option(self._label(stage), id=str(stage.id)))

    def reveal(self, stage_id: int) -> None:
        """Expand the containing group if needed and highlight a stage."""
        group = self._membership[str(stage_id)]
        if group in self._closed_groups:
            self._closed_groups.remove(group)
            self._rebuild()
        self.highlighted = self.get_option_index(str(stage_id))

    def action_boundary(self, last: bool) -> None:
        """Jump to the first or last stage in the plan."""
        if self._titles:
            self.reveal(max(self._titles) if last else min(self._titles))

    def action_fold_all(self, closed: bool) -> None:
        """Collapse or expand all stage groups."""
        if self.highlighted is None or len(self._groups) < 2:
            return
        key = self.get_option_at_index(self.highlighted).id
        if not key:
            return
        self._closed_groups = set(self._groups) if closed else set()
        self._rebuild()
        self.highlighted = self.get_option_index(
            self._membership.get(key, key) if closed else key
        )

    def action_fold(self, closed: bool) -> None:
        """Collapse or expand the group containing the highlighted option."""
        if self.highlighted is None or len(self._groups) < 2:
            return
        key = self.get_option_at_index(self.highlighted).id
        if key is None:
            return
        group = self._membership.get(key, key)
        if closed == (group in self._closed_groups):
            return
        if closed:
            self._closed_groups.add(group)
        else:
            self._closed_groups.remove(group)
        self._rebuild()
        self.highlighted = self.get_option_index(group)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Toggle group folding when a group header is selected."""
        if event.option_id in self._groups:
            self.action_fold(event.option_id not in self._closed_groups)

    @property
    def selected_stage_id(self) -> int | None:
        """Return the currently highlighted stage ID, if any."""
        if self.highlighted is None:
            return None
        option = self.get_option_at_index(self.highlighted)
        return int(option.id) if option.id and option.id.isdecimal() else None

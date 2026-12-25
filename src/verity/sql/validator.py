"""SQL safety gate. NOTHING reaches the database without passing through validate_sql().

Checks (all pure code, no LLM):
  1. parses as exactly one statement
  2. is a read-only SELECT (CTEs / UNIONs allowed)
  3. contains no DDL/DML/command nodes anywhere in the tree
  4. calls no file-access or table functions (read_csv, glob, ...)
  5. only touches tables in the allowlist (CTE names excluded)
  6. optional column-existence check against the semantic layer (handles aliases, CTEs, subqueries, *)
  7. row cap is enforced by wrapping in an outer LIMIT

Separate `dry_run()` runs EXPLAIN on the read-only connection after validate_sql passes.
"""
from __future__ import annotations

import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import sqlglot
from rapidfuzz import process
from sqlglot import exp
from sqlglot.errors import ErrorLevel, OptimizeError, ParseError, UnsupportedError
from sqlglot.optimizer.scope import Scope, ScopeType, build_scope

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_PLACEHOLDER_RE = re.compile(r"<[^<>]+>")
_RAW_PLACEHOLDER_RE = re.compile(r"<[A-Za-z_][\w. ]{0,80}>")

DUCKDB_CHEAT_SHEET = (
    "DuckDB syntax cheat sheet:\n"
    "- Format timestamps with strftime(ts, '%Y-%m'); never use to_char with a format.\n"
    "- Bucket timestamps with date_trunc('month', ts) or date_trunc('day', ts).\n"
    "- Extract date parts with EXTRACT(hour FROM ts) or EXTRACT(year FROM ts).\n"
    "- Date arithmetic uses INTERVAL '14 days' or ts - INTERVAL 14 DAY.\n"
    "- Cast timestamps to date with CAST(ts AS DATE); use ILIKE '%pat%' for case-insensitive text.\n"
    "- Conditional counts: COUNT(*) FILTER (WHERE condition).\n"
    "- Percentage change between two windows: compute each window in a subquery/CTE with "
    "COUNT(*) FILTER (WHERE window condition) (or SUM(...) FILTER), then combine as "
    "(later - earlier) * 100.0 / earlier; never divide by the whole-table COUNT(*).\n"
    "- Ratios/shares: divide the filtered count by the total count with * 1.0."
)

_FORBIDDEN_NAMES = [
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Copy",
    "Pragma", "Set", "Use", "Attach", "Detach", "TruncateTable", "Merge", "Grant", "Transaction",
]
FORBIDDEN_NODES = tuple(getattr(exp, n) for n in _FORBIDDEN_NAMES if hasattr(exp, n))

BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto", "read_text",
    "read_blob", "glob", "query", "query_table", "sniff_csv", "parquet_scan", "csv_scan",
    "duckdb_settings", "duckdb_tables", "duckdb_columns", "getenv", "current_setting",
}


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    sql: str = ""  # normalized, row-capped SQL (only meaningful when ok)
    clean_sql: str = ""  # normalized SELECT without the row-cap wrapper


def clean_error_text(text: str, max_chars: int = 600) -> str:
    """Strip ANSI codes and trim long parser/DB error messages."""
    cleaned = _ANSI_RE.sub("", str(text)).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


ERROR_CLASSES = (
    "parse",
    "unknown column",
    "unknown table",
    "conformance",
    "value-existence",
    "execution",
    "timeout",
)


def classify_error(
    validation_errors: Iterable[str] | None = None,
    db_error: str | None = None,
) -> str:
    """Map validation/db errors to one coarse error class for repair history."""
    errors = [str(e) for e in (validation_errors or []) if e]
    db_text = str(db_error or "")
    if db_text:
        low_db = db_text.casefold()
        if any(tok in low_db for tok in ("timeout", "timed out", "interrupt", "cancel")):
            return "timeout"
    joined = "\n".join([*errors, db_text] if db_text else errors).casefold()
    if not joined:
        return "execution"
    if "is not a value of" in joined:
        return "value-existence"
    if any(
        tok in joined
        for tok in (
            "must select and group by",
            "date range must be",
            "missing filter",
            "must include order by",
            "must join on",
            "missing metric filter",
            "breakdown sums to",
            "unrequested join/table",
            "not needed for the requested",
            "unrequested metric",
            "must use expression",
            "must include order by",
            "must order by",
        )
    ):
        return "conformance"
    if any(
        tok in joined
        for tok in (
            "unknown or disallowed table",
            "catalog error",
            "table with name",
            "table functions are not allowed",
        )
    ):
        return "unknown table"
    if any(
        tok in joined
        for tok in (
            "unknown column",
            "unknown table alias",
            "referenced column",
        )
    ):
        return "unknown column"
    if any(
        tok in joined
        for tok in (
            "parse error",
            "parser error",
            "placeholder text",
            "only select is allowed",
            "forbidden",
            "exactly one statement",
            "unsupported sql",
        )
    ):
        return "parse"
    return "execution"


def _suggest(name: str, choices: Iterable[str], limit: int = 3) -> str:
    pool = sorted({c for c in choices if c})
    if not pool:
        return ""
    matches = process.extract(name.lower(), pool, limit=limit, score_cutoff=55)
    if not matches:
        return ""
    return f" (did you mean: {', '.join(m[0] for m in matches)}?)"


def _cte_explicit_columns(scope: Scope) -> list[str] | None:
    parent = scope.expression.parent
    if isinstance(parent, exp.CTE):
        alias = parent.args.get("alias")
        if alias is not None and getattr(alias, "columns", None):
            return [c.name.lower() for c in alias.columns if c.name]
    return None


def _scope_source_columns(
    scope: Scope,
    schema_cols: dict[str, set[str]],
    output_cols: dict[int, set[str] | None],
) -> dict[str, set[str] | None]:
    resolved: dict[str, set[str] | None] = {}
    for alias, (_, source) in scope.selected_sources.items():
        key = alias.lower()
        if isinstance(source, exp.Table):
            tname = (source.name or "").lower()
            resolved[key] = schema_cols.get(tname)
        elif isinstance(source, Scope):
            resolved[key] = output_cols.get(id(source))
        else:
            resolved[key] = None
    return resolved


def _compute_output_columns(
    scope: Scope,
    source_cols: dict[str, set[str] | None],
    output_cols: dict[int, set[str] | None] | None = None,
) -> set[str] | None:
    explicit = _cte_explicit_columns(scope)
    if explicit is not None:
        return set(explicit)

    expr = scope.expression
    if isinstance(expr, exp.Union):
        branches = (
            getattr(scope, "set_operation_scopes", None)
            or getattr(scope, "union_scopes", None)
            or ()
        )
        left = next(iter(branches), None)
        if left is None:
            return None
        if output_cols is not None and id(left) in output_cols:
            return output_cols[id(left)]
        return _compute_output_columns(left, source_cols, output_cols)

    if not isinstance(expr, exp.Select):
        return None

    cols: set[str] = set()
    for item in expr.expressions:
        if isinstance(item, exp.Star):
            if not source_cols:
                return None
            for src_set in source_cols.values():
                if src_set is None:
                    return None
                cols.update(src_set)
        elif isinstance(item, exp.Column) and isinstance(item.this, exp.Star):
            talias = item.table.lower()
            src_set = source_cols.get(talias)
            if src_set is None:
                return None
            cols.update(src_set)
        else:
            name = (item.alias_or_name or "").lower()
            if name:
                cols.add(name)
    return cols


def _select_aliases(scope: Scope) -> set[str]:
    expr = scope.expression
    if not isinstance(expr, exp.Select):
        return set()
    aliases: set[str] = set()
    for item in expr.expressions:
        if isinstance(item, exp.Alias):
            name = (item.alias or "").lower()
            if name:
                aliases.add(name)
    return aliases


def _lookup_alias_columns(
    scope: Scope,
    alias: str,
    all_source_cols: dict[int, dict[str, set[str] | None]],
) -> tuple[bool, set[str] | None]:
    current: Scope | None = scope
    while current is not None:
        src_map = all_source_cols.get(id(current), {})
        if alias in src_map:
            return True, src_map[alias]
        current = current.parent
    return False, None


def _visible_columns(
    scope: Scope,
    all_source_cols: dict[int, dict[str, set[str] | None]],
    include_parents: bool = False,
) -> tuple[bool, set[str]]:
    known = True
    combined: set[str] = set()
    current: Scope | None = scope
    while current is not None:
        for src_set in all_source_cols.get(id(current), {}).values():
            if src_set is None:
                known = False
            else:
                combined.update(src_set)
        if not include_parents:
            break
        current = current.parent
    return known, combined


def _check_columns(
    tree: exp.Expression,
    table_columns: dict[str, set[str]],
) -> list[str]:
    schema_cols = {t.lower(): {c.lower() for c in cols} for t, cols in table_columns.items()}
    root = build_scope(tree)
    if root is None:
        return []

    output_cols: dict[int, set[str] | None] = {}
    all_source_cols: dict[int, dict[str, set[str] | None]] = {}
    errors: list[str] = []

    scopes = list(root.traverse())
    for scope in scopes:
        src_map = _scope_source_columns(scope, schema_cols, output_cols)
        all_source_cols[id(scope)] = src_map
        output_cols[id(scope)] = _compute_output_columns(scope, src_map, output_cols)

    for scope in scopes:
        if not isinstance(scope.expression, exp.Select):
            continue
        aliases = _select_aliases(scope)
        src_map = all_source_cols.get(id(scope), {})
        if not src_map:
            continue

        # Also skip validating unqualified columns inside clauses if a table in scope is unknown
        for col in scope.columns:
            if not col.name or isinstance(col.this, exp.Star):
                continue
            if col.find_ancestor(exp.Select) is not scope.expression:
                continue
            cname = col.name.lower()
            talias = col.table.lower() if col.table else ""
            if talias:
                found, cols = _lookup_alias_columns(scope, talias, all_source_cols)
                if not found:
                    hint = _suggest(col.table, src_map.keys())
                    errors.append(f"unknown table alias: {col.table}{hint}")
                elif cols is not None and cname not in cols:
                    hint = _suggest(col.name, cols)
                    errors.append(f"unknown column: {col.table}.{col.name}{hint}")
            else:
                if cname in aliases:
                    continue
                is_subquery = scope.scope_type in {ScopeType.SUBQUERY, ScopeType.DERIVED_TABLE}
                local_known, local_cols = _visible_columns(scope, all_source_cols, False)
                if cname in local_cols:
                    continue
                if not local_known:
                    continue
                if is_subquery and scope.parent is not None:
                    parent_known, parent_cols = _visible_columns(scope, all_source_cols, True)
                    if not parent_known or cname in parent_cols:
                        continue
                    hint = _suggest(col.name, local_cols | parent_cols)
                else:
                    hint = _suggest(col.name, local_cols)
                errors.append(f"unknown column: {col.name}{hint}")

    return sorted(set(errors))


def _direct_select_tables(sel: exp.Select) -> list[str]:
    """Return table names directly referenced by a SELECT (not nested subqueries)."""
    tables: list[str] = []
    nodes: list[exp.Expression] = []
    from_clause = sel.args.get("from_")
    if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table):
        nodes.append(from_clause.this)
    for join in sel.args.get("joins") or []:
        if isinstance(join, exp.Join) and isinstance(join.this, exp.Table):
            nodes.append(join.this)
    for node in nodes:
        if isinstance(node, exp.Table):
            name = (node.name or "").lower()
            if name:
                tables.append(name)
    return tables


def _check_pii_columns(
    tree: exp.Expression,
    pii_columns: dict[str, set[str]],
) -> list[str]:
    """Reject any reference to a PII column or SELECT * on a table containing PII."""
    pii = {
        str(table).lower(): {str(col).lower() for col in cols if str(col).strip()}
        for table, cols in pii_columns.items()
    }
    pii = {table: cols for table, cols in pii.items() if cols}
    if not pii:
        return []
    aliases = _table_alias_map(tree)
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    table_names = {
        (tbl.name or "").lower()
        for tbl in tree.find_all(exp.Table)
        if (tbl.name or "").lower() not in cte_names
    }
    errors: set[str] = set()

    def table_for(qualifier: str) -> str | None:
        q = qualifier.lower()
        return aliases.get(q, q if q in pii else None)

    for sel in tree.find_all(exp.Select):
        sources = [aliases.get(t, t) for t in _direct_select_tables(sel)]
        for item in sel.expressions:
            if isinstance(item, exp.Star):
                protected = sorted(t for t in sources if pii.get(t))
                if protected:
                    errors.add(
                        f"PII column reference: SELECT * from {protected[0]} "
                        "includes protected columns"
                    )

    for col in tree.find_all(exp.Column):
        if isinstance(col.this, exp.Star):
            if col.table:
                table = table_for(col.table)
                if table and pii.get(table):
                    errors.add(
                        f"PII column reference: {table}.* includes protected columns"
                    )
            continue
        cname = (col.name or "").lower()
        if not cname:
            continue
        if col.table:
            table = table_for(col.table)
            if table and cname in pii.get(table, set()):
                errors.add(
                    f"PII column reference: {table}.{cname} is protected and cannot be queried"
                )
        else:
            for table in sorted(table_names):
                if cname in pii.get(table, set()):
                    errors.add(
                        f"PII column reference: {table}.{cname} is protected and cannot be queried"
                    )
    return sorted(errors)


def validate_sql(
    sql: str,
    allowed_tables: set[str],
    max_rows: int = 1000,
    table_columns: dict[str, set[str]] | None = None,
    pii_columns: dict[str, set[str]] | None = None,
) -> ValidationResult:
    allowed = {t.lower() for t in allowed_tables}
    try:
        statements = [s for s in sqlglot.parse(sql, dialect="duckdb") if s is not None]
    except ParseError as e:
        raw_placeholders = _RAW_PLACEHOLDER_RE.findall(sql)
        if raw_placeholders:
            return ValidationResult(
                False,
                [f"placeholder text in SQL: {p}" for p in dict.fromkeys(raw_placeholders)],
            )
        return ValidationResult(False, [f"parse error: {clean_error_text(str(e))}"])

    if len(statements) != 1:
        return ValidationResult(False, ["exactly one statement is allowed"])
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.Union, exp.Subquery)):
        return ValidationResult(False, [f"only SELECT is allowed, got {type(tree).__name__}"])

    errors: list[str] = []
    for node in tree.walk():
        node = node[0] if isinstance(node, tuple) else node
        if isinstance(node, FORBIDDEN_NODES):
            errors.append(f"forbidden operation: {type(node).__name__}")
        if isinstance(node, exp.Func):
            fname = (node.name or node.sql_name() or "").lower()
            if fname in BLOCKED_FUNCTIONS:
                errors.append(f"forbidden function: {fname}")
        if isinstance(node, exp.Table) and not isinstance(node.this, exp.Identifier):
            errors.append("table functions are not allowed")
        if isinstance(node, exp.Literal) and node.is_string:
            match = _PLACEHOLDER_RE.search(str(node.this))
            if match:
                errors.append(f"placeholder text in SQL: {match.group(0)}")
        if isinstance(node, exp.Identifier):
            match = _PLACEHOLDER_RE.search(str(node.this))
            if match:
                errors.append(f"placeholder text in SQL: {match.group(0)}")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    unknown_tables = False
    for t in tree.find_all(exp.Table):
        name = (t.name or "").lower()
        if name and name not in cte_names and name not in allowed:
            unknown_tables = True
            hint = _suggest(t.name, allowed)
            errors.append(f"unknown or disallowed table: {t.name}{hint}")

    effective_pii = pii_columns
    if effective_pii is None and table_columns is not None:
        effective_pii = getattr(table_columns, "pii_columns", None)
    if effective_pii:
        errors.extend(_check_pii_columns(tree, effective_pii))

    if table_columns is not None and not unknown_tables and not errors:
        try:
            errors.extend(_check_columns(tree, table_columns))
        except OptimizeError as e:
            msg = clean_error_text(str(e))
            if "alias already used" in msg.lower():
                msg = f"{msg} (use distinct table aliases like s1 and s2 when joining a table twice)"
            errors.append(msg)

    if errors:
        return ValidationResult(False, sorted(set(errors)))

    try:
        inner = tree.sql(dialect="duckdb", unsupported_level=ErrorLevel.RAISE)
    except UnsupportedError as e:
        msg = clean_error_text(str(e))
        if "tochar" in msg.lower():
            return ValidationResult(
                False,
                [f"to_char with a format is not supported in DuckDB; use strftime ({msg})"],
            )
        return ValidationResult(False, [f"unsupported SQL for DuckDB: {msg}"])
    return ValidationResult(
        True,
        [],
        f"SELECT * FROM ({inner}) AS _q LIMIT {int(max_rows)}",
        inner,
    )


def _unwrap_cast_col(node: exp.Expression) -> exp.Column | None:
    cur = node
    while isinstance(cur, (exp.Cast, exp.TryCast, exp.Paren)):
        cur = cur.this
    return cur if isinstance(cur, exp.Column) else None


def _extract_date_literal(node: exp.Expression) -> str | None:
    cur = node
    while isinstance(cur, exp.Paren):
        cur = cur.this
    if isinstance(cur, (exp.Cast, exp.TryCast)) and isinstance(cur.this, exp.Literal):
        text = str(cur.this.this).strip()
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
        return m.group(1) if m else None
    if isinstance(cur, exp.Literal) and cur.is_string:
        text = str(cur.this).strip()
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
        return m.group(1) if m else None
    return None


def _table_alias_map(tree: exp.Expression) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for tbl in tree.find_all(exp.Table):
        tname = (tbl.name or "").lower()
        if not tname:
            continue
        aliases[tname] = tname
        alias = (tbl.alias or "").lower()
        if alias:
            aliases[alias] = tname
    return aliases


def _resolve_col_table(
    col: exp.Column,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> tuple[str | None, str]:
    cname = (col.name or "").lower()
    if col.table:
        return aliases.get(col.table.lower(), col.table.lower()), cname
    owners = col_to_tables.get(cname, set())
    if len(owners) == 1:
        return next(iter(owners)), cname
    return None, cname


def _col_matches_target(
    col: exp.Column,
    target_table: str,
    target_col: str,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
    *,
    allow_any_table: bool = False,
) -> bool:
    table, cname = _resolve_col_table(col, aliases, col_to_tables)
    if cname != target_col.lower():
        return False
    if allow_any_table or not target_table:
        return True
    if table is None:
        # Unqualified column with multiple tables owning it -> conservatively accept only if target owns it
        return target_table.lower() in col_to_tables.get(cname, set())
    return table == target_table.lower()


def _string_matches_value(literal: str, expected: str, *, is_like: bool) -> bool:
    if is_like:
        return literal.strip("%").casefold() == expected.casefold()
    return literal == expected


def _comparison_pairs(tree: exp.Expression) -> list[tuple[exp.Column, str, bool, str]]:
    """Return (column, string_literal, is_like, op_kind) across =, !=, IN, LIKE, ILIKE."""
    pairs: list[tuple[exp.Column, str, bool, str]] = []
    for node in tree.find_all((exp.EQ, exp.NEQ, exp.Like, exp.ILike)):
        lhs = _unwrap_cast_col(node.this)
        rhs = node.expression
        is_like = isinstance(node, (exp.Like, exp.ILike))
        if lhs is not None and isinstance(rhs, exp.Literal) and rhs.is_string:
            op = "like" if is_like else "eq"
            pairs.append((lhs, str(rhs.this), is_like, op))
        elif isinstance(node, (exp.EQ, exp.NEQ)):
            lhs_r = _unwrap_cast_col(rhs)
            if lhs_r is not None and isinstance(node.this, exp.Literal) and node.this.is_string:
                pairs.append((lhs_r, str(node.this.this), False, "eq"))
    for node in tree.find_all(exp.In):
        lhs = _unwrap_cast_col(node.this)
        if lhs is None:
            continue
        for item in node.expressions:
            if isinstance(item, exp.Literal) and item.is_string:
                pairs.append((lhs, str(item.this), False, "in"))
    return pairs


def _has_join_column(tree: exp.Expression, join_col: str) -> bool:
    target = join_col.lower().split(".")[-1]
    for join in tree.find_all(exp.Join):
        on = join.args.get("on")
        if on is None:
            continue
        for col in on.find_all(exp.Column):
            if (col.name or "").lower() == target:
                return True
    return False


def _time_predicate_window(
    tree: exp.Expression,
    constraint: dict[str, Any],
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> tuple[str, str] | None:
    """Best-effort union window of date predicates on the constrained column."""
    target_col = str(constraint.get("column") or "").lower()
    alt_cols = {c.lower() for c in constraint.get("alt_columns") or []}
    accepted_cols = {target_col, *alt_cols}
    starts: list[date] = []
    ends: list[date] = []

    def accept(col: exp.Column | None) -> bool:
        if col is None:
            return False
        _, cname = _resolve_col_table(col, aliases, col_to_tables)
        return cname in accepted_cols

    def parse_day(text: str | None) -> date | None:
        if not text:
            return None
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None

    for node in tree.find_all((exp.GTE, exp.GT, exp.LTE, exp.LT, exp.EQ)):
        lhs = _unwrap_cast_col(node.this)
        rhs = node.expression
        day = parse_day(_extract_date_literal(rhs))
        if accept(lhs) and day is not None:
            if isinstance(node, exp.GTE):
                starts.append(day)
            elif isinstance(node, exp.GT):
                starts.append(day + timedelta(days=1))
            elif isinstance(node, exp.LT):
                ends.append(day)
            elif isinstance(node, exp.LTE):
                ends.append(day + timedelta(days=1))
            elif isinstance(node, exp.EQ):
                starts.append(day)
                ends.append(day + timedelta(days=1))
            continue
        rhs_col = _unwrap_cast_col(rhs)
        day = parse_day(_extract_date_literal(node.this))
        if accept(rhs_col) and day is not None:
            if isinstance(node, exp.LTE):
                starts.append(day)
            elif isinstance(node, exp.LT):
                starts.append(day + timedelta(days=1))
            elif isinstance(node, exp.GTE):
                ends.append(day)
            elif isinstance(node, exp.GT):
                ends.append(day + timedelta(days=1))
            elif isinstance(node, exp.EQ):
                starts.append(day)
                ends.append(day + timedelta(days=1))

    for node in tree.find_all(exp.Between):
        col = _unwrap_cast_col(node.this)
        if not accept(col):
            continue
        low = parse_day(_extract_date_literal(node.args.get("low")))
        high = parse_day(_extract_date_literal(node.args.get("high")))
        if low is not None:
            starts.append(low)
        if high is not None:
            ends.append(high + timedelta(days=1))

    if not starts or not ends:
        return None
    return min(starts).isoformat(), max(ends).isoformat()


def _window_is_narrower(covered: tuple[str, str], start: str, end: str) -> bool:
    try:
        c_start = date.fromisoformat(covered[0][:10])
        c_end = date.fromisoformat(covered[1][:10])
        r_start = date.fromisoformat(start[:10])
        r_end = date.fromisoformat(end[:10])
    except ValueError:
        return False
    return c_start > r_start or c_end < r_end


def _time_constraint_satisfied(
    tree: exp.Expression,
    constraint: dict[str, Any],
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> bool:
    start = str(constraint.get("start") or "")
    end = str(constraint.get("end") or "")
    target_col = str(constraint.get("column") or "").lower()
    alt_cols = {c.lower() for c in constraint.get("alt_columns") or []}
    accepted_cols = {target_col, *alt_cols}

    has_gte_start = False
    has_lt_end = False
    has_eq_single_day = False

    try:
        is_single_day = date.fromisoformat(end) == date.fromisoformat(start) + timedelta(days=1)
    except ValueError:
        is_single_day = False

    # Build inclusive end for <= checks if ever used
    try:
        inclusive_end = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    except ValueError:
        inclusive_end = ""

    for node in tree.find_all((exp.GTE, exp.LT, exp.LTE, exp.GT, exp.EQ)):
        lhs = _unwrap_cast_col(node.this)
        rhs = node.expression
        date_lit = _extract_date_literal(rhs)
        if lhs is None or date_lit is None:
            # Handle flipped literal <= col etc.
            lhs_r = _unwrap_cast_col(rhs)
            date_lit_l = _extract_date_literal(node.this)
            if lhs_r is None or date_lit_l is None:
                continue
            lhs = lhs_r
            date_lit = date_lit_l
            if isinstance(node, exp.LTE):
                node_kind = "gte"
            elif isinstance(node, exp.GT):
                node_kind = "lt"
            elif isinstance(node, exp.EQ):
                node_kind = "eq"
            else:
                continue
        else:
            if isinstance(node, exp.GTE):
                node_kind = "gte"
            elif isinstance(node, exp.LT):
                node_kind = "lt"
            elif isinstance(node, exp.LTE):
                node_kind = "lte"
            elif isinstance(node, exp.EQ):
                node_kind = "eq"
            else:
                continue

        _, cname = _resolve_col_table(lhs, aliases, col_to_tables)
        if cname not in accepted_cols:
            continue
        if node_kind == "gte" and date_lit == start:
            has_gte_start = True
        elif (
            (node_kind == "lt" and date_lit == end)
            or (
                node_kind == "lte"
                and inclusive_end
                and date_lit == inclusive_end
                and isinstance(lhs.parent, (exp.Cast, exp.TryCast))
            )
        ):
            has_lt_end = True
        elif node_kind == "eq" and is_single_day and date_lit == start:
            has_eq_single_day = True

    return (has_gte_start and has_lt_end) or has_eq_single_day


def _norm_expr_sql(node: exp.Expression) -> str:
    return " ".join(node.sql(dialect="duckdb").casefold().split())


_METRIC_NAME_STOPWORDS = {
    "avg", "average", "count", "max", "min", "sum", "total", "per", "day", "days",
    "rate", "mean",
}


def _metric_name_in_question(name: str, question: str) -> bool:
    if not question:
        return False
    words = re.findall(r"[a-z0-9]+", name.casefold().replace("_", " "))
    meaningful: set[str] = set()
    for word in words:
        if word in _METRIC_NAME_STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        meaningful.add(word)
    if not meaningful:
        return False
    q_words = set(re.findall(r"[a-z0-9]+", question.casefold()))
    q_canonical = {
        word[:-1]
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss")
        else word
        for word in q_words
    }
    return meaningful <= q_canonical


def _unrequested_metric_errors(
    tree: exp.Expression,
    requested_metrics: list[str],
    metric_definitions: dict[str, str],
    question: str = "",
) -> list[str]:
    requested = {str(m).lower() for m in requested_metrics}
    defs: dict[str, str] = {
        str(name).lower(): _norm_expr_sql(sqlglot.parse_one(str(expr), read="duckdb"))
        for name, expr in metric_definitions.items()
        if expr
    }
    expr_to_names: dict[str, list[str]] = {}
    for name, expr in defs.items():
        expr_to_names.setdefault(expr, []).append(name)
    requested_exprs = {defs[name] for name in requested if name in defs}
    errors: list[str] = []
    outer = _outer_select(tree)
    for select in [outer] if outer is not None else []:
        for item in select.expressions:
            alias = (item.alias or "").lower() if isinstance(item, exp.Alias) else ""
            inner = item.this if isinstance(item, exp.Alias) else item
            inner_norm = _norm_expr_sql(inner)
            if (
                alias
                and alias in defs
                and alias not in requested
                and inner_norm not in requested_exprs
                and not _metric_name_in_question(alias, question)
            ):
                errors.append(
                    f"Unrequested metric: {alias} is not in the requested metrics "
                    f"({', '.join(sorted(requested)) or 'none'})"
                )
                continue
            names = expr_to_names.get(inner_norm, [])
            if (
                len(names) == 1
                and names[0] not in requested
                and not _metric_name_in_question(names[0], question)
            ):
                name = names[0]
                errors.append(
                    f"Unrequested metric: {name} is not in the requested metrics "
                    f"({', '.join(sorted(requested)) or 'none'})"
                )
    return sorted(set(errors))


def _required_expression_errors(
    tree: exp.Expression,
    requested_metrics: list[str],
    required_expressions: dict[str, str],
) -> list[str]:
    if not requested_metrics or not required_expressions:
        return []
    requested = {str(name).lower() for name in requested_metrics}
    sel = _outer_select(tree)
    if sel is None:
        return []
    errors: list[str] = []
    for name, expr in required_expressions.items():
        if name.lower() not in requested or not str(expr).strip():
            continue
        expected = ""
        try:
            expected = _norm_expr_sql(sqlglot.parse_one(str(expr), read="duckdb"))
        except Exception:  # noqa: BLE001 - invalid definitions are ignored here
            expected = ""
        if not expected:
            continue
        alias_item = next(
            (
                item
                for item in sel.expressions
                if isinstance(item, exp.Alias)
                and (item.alias or "").lower() == name.lower()
            ),
            None,
        )
        if alias_item is not None:
            if _norm_expr_sql(alias_item.this) != expected:
                errors.append(f"Metric {name} must use expression {expr}")
            continue
        if not any(
            _norm_expr_sql(item.this if isinstance(item, exp.Alias) else item) == expected
            for item in sel.expressions
        ):
            errors.append(f"Metric {name} must use expression {expr}")
    return errors


def _outer_order(tree: exp.Expression) -> exp.Order | None:
    sel = _outer_select(tree)
    if sel is None:
        return None
    order = sel.args.get("order")
    return order if isinstance(order, exp.Order) else None


def _order_item_expr(item: exp.Expression) -> exp.Expression:
    return item.this if isinstance(item, exp.Ordered) else item


def _select_index_expr(sel: exp.Select | None, expr: exp.Expression) -> exp.Expression | None:
    if sel is None:
        return None
    cur = expr
    while isinstance(cur, exp.Paren):
        cur = cur.this
    if isinstance(cur, exp.Literal) and not cur.is_string:
        try:
            idx = int(str(cur.this))
        except ValueError:
            return None
        if 1 <= idx <= len(sel.expressions):
            item = sel.expressions[idx - 1]
            return item.this if isinstance(item, exp.Alias) else item
    if isinstance(cur, exp.Column) and not cur.table:
        name = (cur.name or "").lower()
        for item in sel.expressions:
            if isinstance(item, exp.Alias) and (item.alias or "").lower() == name:
                return item.this
    return cur


def _order_matches_item(
    order_expr: exp.Expression,
    select_item: exp.Expression,
) -> bool:
    target = select_item.this if isinstance(select_item, exp.Alias) else select_item
    cand = _select_index_expr(None, order_expr)
    if (
        isinstance(order_expr, exp.Column)
        and not order_expr.table
        and isinstance(select_item, exp.Alias)
        and (select_item.alias or "").lower() == (order_expr.name or "").lower()
    ):
        return True
    return _norm_expr_sql(cand if cand is not None else order_expr) == _norm_expr_sql(target)


def _is_aggregate_expr(node: exp.Expression) -> bool:
    return isinstance(node, exp.AggFunc) or any(
        isinstance(child, exp.AggFunc) for child in node.walk()
    )


def _question_ascending(question: str) -> bool:
    low = question.casefold()
    return bool(
        re.search(
            r"\b(?:ascending|lowest|least|fewest|bottom|smallest|alphabetical)\b",
            low,
        )
    )


def _question_alphabetical(question: str) -> bool:
    return bool(re.search(r"\b(?:alphabetical|alphabetically|by name)\b", question.casefold()))


def _ordering_errors(
    tree: exp.Expression,
    constraints: list[dict[str, Any]],
    question: str,
    requested_metrics: list[str],
    metric_definitions: dict[str, str],
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> list[str]:
    time_bd = next((c for c in constraints if c.get("kind") == "time_breakdown"), None)
    dim_bd = next((c for c in constraints if c.get("kind") == "breakdown"), None)
    if time_bd is None and dim_bd is None:
        return []
    sel = _outer_select(tree)
    if sel is None:
        return []
    order = _outer_order(tree)
    ordered = list(order.expressions) if order is not None else []
    errors: list[str] = []

    if time_bd is not None:
        grain = str(time_bd.get("grain") or "").lower()
        time_col = str(time_bd.get("column") or "").lower()
        time_idx = None
        for idx, item in enumerate(sel.expressions):
            expr = item.this if isinstance(item, exp.Alias) else item
            alias = (item.alias or "").lower() if isinstance(item, exp.Alias) else ""
            if alias == grain or any(
                (c.name or "").lower() == time_col for c in expr.find_all(exp.Column)
            ):
                time_idx = idx
                break
        sup = next((c for c in constraints if c.get("kind") == "superlative"), None)
        if sup is not None:
            if not ordered:
                errors.append("Superlative time breakdown must include ORDER BY")
            else:
                first = ordered[0]
                expr = _order_item_expr(first)
                matched_metric = False
                for idx, item in enumerate(sel.expressions):
                    if idx == time_idx:
                        continue
                    inner = item.this if isinstance(item, exp.Alias) else item
                    if not _is_aggregate_expr(inner):
                        continue
                    if _order_matches_item(expr, item):
                        matched_metric = True
                        break
                if not matched_metric:
                    errors.append(
                        "Superlative time breakdown must ORDER BY the metric aggregate"
                    )
        else:
            if not ordered:
                errors.append(
                    "Time-grain breakdown must include ORDER BY the time bucket ascending"
                )
            else:
                first = ordered[0]
                expr = _order_item_expr(first)
                desc = bool(getattr(first, "args", {}).get("desc"))
                matches = False
                if time_idx is not None and _order_matches_item(expr, sel.expressions[time_idx]):
                    matches = True
                if not matches and isinstance(expr, exp.Literal) and time_idx is not None:
                    try:
                        matches = int(str(expr.this)) == time_idx + 1
                    except ValueError:
                        matches = False
                if not matches or desc:
                    errors.append(
                        "Time-grain breakdown must ORDER BY the time bucket ascending"
                    )
        return errors

    if dim_bd is not None:
        tname = str(dim_bd.get("table") or "")
        cname = str(dim_bd.get("column") or "")
        dim_idx = None
        for idx, item in enumerate(sel.expressions):
            if _select_item_references_col(item, tname, cname, aliases, col_to_tables):
                dim_idx = idx
                break
        if not ordered:
            errors.append(
                "Dimension breakdown must include ORDER BY the metric aggregate descending"
            )
            return errors
        first = ordered[0]
        expr = _order_item_expr(first)
        desc = bool(getattr(first, "args", {}).get("desc"))
        if _question_alphabetical(question) and dim_idx is not None:
            if not _order_matches_item(expr, sel.expressions[dim_idx]) or desc:
                errors.append("Dimension breakdown must ORDER BY the dimension ascending")
            return errors
        expected_desc = not _question_ascending(question)
        matched_metric = False
        for idx, item in enumerate(sel.expressions):
            if idx == dim_idx:
                continue
            inner = item.this if isinstance(item, exp.Alias) else item
            if not _is_aggregate_expr(inner):
                continue
            if _order_matches_item(expr, item):
                matched_metric = True
                break
        if not matched_metric or desc != expected_desc:
            errors.append(
                "Dimension breakdown must ORDER BY the metric aggregate "
                + ("descending" if expected_desc else "ascending")
            )
        return errors
    return errors


def check_conformance(
    sql: str,
    required_constraints: list[dict[str, Any]],
    categorical_values: dict[str, list[str]],
    table_columns: dict[str, set[str]],
    needed_tables: set[str] | None = None,
    time_columns: set[tuple[str, str]] | None = None,
    *,
    question: str | None = None,
    requested_metrics: list[str] | None = None,
    metric_definitions: dict[str, str] | None = None,
    required_expressions: dict[str, str] | None = None,
) -> list[str]:
    """Pure-code semantic conformance and categorical value-existence check."""
    if not sql:
        return []
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except ParseError:
        return []

    col_to_tables: dict[str, set[str]] = {}
    for tbl, cols in table_columns.items():
        for c in cols:
            col_to_tables.setdefault(c.lower(), set()).add(tbl.lower())

    aliases = _table_alias_map(tree)
    pairs = _comparison_pairs(tree)
    errors: list[str] = []

    for constraint in required_constraints or []:
        kind = constraint.get("kind")
        if kind == "time":
            if not _time_constraint_satisfied(tree, constraint, aliases, col_to_tables):
                col = constraint.get("column") or "date"
                start = constraint.get("start") or ""
                end = constraint.get("end") or ""
                covered = _time_predicate_window(
                    tree, constraint, aliases, col_to_tables
                )
                if covered is not None and _window_is_narrower(covered, start, end):
                    errors.append(
                        f"Date range must be {col} >= '{start}' AND {col} < '{end}'; "
                        f"SQL only covers {col} >= '{covered[0]}' AND {col} < '{covered[1]}' "
                        "(the requested window must be covered)"
                    )
                else:
                    errors.append(
                        f"Date range must be {col} >= '{start}' AND {col} < '{end}'"
                    )
        elif kind in {"entity", "categorical"}:
            tname = str(constraint.get("table") or "")
            cname = str(constraint.get("column") or "")
            value = str(constraint.get("value") or "")
            matched_on_target = any(
                _col_matches_target(col, tname, cname, aliases, col_to_tables)
                and _string_matches_value(lit, value, is_like=is_like)
                for col, lit, is_like, _ in pairs
            )
            matched_on_alt = False
            if not matched_on_target:
                # Allow station_id matched directly on trips.start_station_id / end_station_id
                alt_cols = constraint.get("alt_columns") or []
                matched_on_alt = any(
                    _col_matches_target(
                        col,
                        str(alt_t),
                        str(alt_c),
                        aliases,
                        col_to_tables,
                    )
                    and _string_matches_value(lit, value, is_like=is_like)
                    for alt_t, alt_c in alt_cols
                    for col, lit, is_like, _ in pairs
                )
            if not matched_on_target and not matched_on_alt:
                errors.append(f"Missing filter {tname}.{cname} = '{value}'")
            elif matched_on_target and constraint.get("role") == "end" and constraint.get("join_on"):
                left_col = str(constraint["join_on"]).split("=")[0].strip()
                if not _has_join_column(tree, left_col):
                    errors.append(
                        f"Filter for '{value}' must join on {constraint['join_on']}"
                    )
        elif kind == "breakdown":
            tname = str(constraint.get("table") or "")
            cname = str(constraint.get("column") or "")
            if not _breakdown_satisfied(tree, tname, cname, aliases, col_to_tables):
                errors.append(
                    f"Must SELECT and GROUP BY {tname}.{cname} (not a different column or alias)"
                )
        elif kind == "time_breakdown":
            tname = str(constraint.get("table") or "")
            cname = str(constraint.get("column") or "")
            grain = str(constraint.get("grain") or "")
            if not _time_breakdown_satisfied(tree, tname, cname, grain, aliases, col_to_tables):
                if grain == "hour":
                    hint = f"EXTRACT(hour FROM {cname}) or strftime('%H', {cname})"
                else:
                    hint = (
                        f"date_trunc('{grain}', {cname}) or "
                        f"EXTRACT({grain} FROM {cname})"
                    )
                errors.append(
                    f"Must SELECT and GROUP BY the {grain} time bucket of {tname}.{cname} "
                    f"(use {hint})"
                )
        elif kind == "metric_filter":
            tname = str(constraint.get("table") or "")
            cname = str(constraint.get("column") or "")
            operator = str(constraint.get("operator") or "")
            value = str(constraint.get("value") or "")
            if not _metric_filter_satisfied(
                tree, tname, cname, operator, value, aliases, col_to_tables
            ):
                errors.append(
                    f"Missing metric filter {tname}.{cname} {operator} {value}"
                )
        elif kind == "superlative":
            expected_limit = int(constraint.get("limit") or 1)
            if _is_single_row_aggregate(tree):
                sel = _outer_select(tree)
                if _outer_order(tree) is not None or (
                    sel is not None and sel.args.get("limit") is not None
                ):
                    errors.append(
                        "Superlative ORDER BY/LIMIT must not be applied to a single-row aggregate"
                    )
            elif not _superlative_satisfied(tree, expected_limit):
                errors.append(
                    f"Superlative query must include ORDER BY on the aggregate and LIMIT {expected_limit}"
                )

    if requested_metrics is not None:
        errors.extend(
            _unrequested_metric_errors(
                tree,
                requested_metrics,
                metric_definitions or {},
                question or "",
            )
        )
        if required_expressions:
            errors.extend(
                _required_expression_errors(
                    tree,
                    requested_metrics,
                    required_expressions,
                )
            )
    if question is not None:
        errors.extend(
            _ordering_errors(
                tree,
                required_constraints or [],
                question,
                requested_metrics or [],
                metric_definitions or {},
                aliases,
                col_to_tables,
            )
        )

    requested_time = any(c.get("kind") == "time" for c in required_constraints or [])
    if time_columns and not requested_time:
        for col, date_lit, _ in _date_filter_pairs(tree):
            if not date_lit:
                continue
            for tname, cname in time_columns:
                if _col_matches_target(col, tname, cname, aliases, col_to_tables):
                    errors.append(
                        f"Unrequested time filter: remove date predicate on "
                        f"{tname}.{cname} because no time period was requested"
                    )
                    break
    if needed_tables is not None:
        cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        allowed_needed = {str(t).lower() for t in needed_tables}
        for tbl in tree.find_all(exp.Table):
            tname = (tbl.name or "").lower()
            if not tname or tname in cte_names or tname in allowed_needed:
                continue
            errors.append(
                f"Unrequested join/table: {tbl.name} is not needed for the requested "
                "metrics, dimensions, filters, or required join paths"
            )

    # Value-existence check for low-cardinality categorical columns
    cat_norm = {
        key.lower(): [str(v) for v in vals]
        for key, vals in (categorical_values or {}).items()
        if vals
    }
    for col, lit, is_like, _ in pairs:
        table, cname = _resolve_col_table(col, aliases, col_to_tables)
        if not table:
            continue
        fq = f"{table}.{cname}"
        valid_vals = cat_norm.get(fq)
        if not valid_vals:
            continue
        check_lit = lit.strip("%") if is_like else lit
        if is_like and ("%" in check_lit or "_" in check_lit):
            continue
        if check_lit not in valid_vals:
            valid_str = ", ".join(sorted(valid_vals))
            hint = _suggest(check_lit, valid_vals, limit=2)
            errors.append(
                f"'{lit}' is not a value of {fq}; valid: {valid_str}{hint}"
            )

    return sorted(set(errors))


def _date_filter_pairs(tree: exp.Expression) -> list[tuple[exp.Column, str | None, bool]]:
    pairs: list[tuple[exp.Column, str | None, bool]] = []
    for node in tree.find_all(exp.Between):
        col = _unwrap_cast_col(node.this)
        low = _extract_date_literal(node.args.get("low"))
        high = _extract_date_literal(node.args.get("high"))
        if col is not None and (low or high):
            pairs.append((col, low or high, True))
    for node in tree.find_all(exp.Binary):
        if not isinstance(node, (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NEQ)):
            continue
        for col_node, lit_node in ((node.this, node.expression), (node.expression, node.this)):
            col = _unwrap_cast_col(col_node)
            date_lit = _extract_date_literal(lit_node)
            if col is not None and date_lit:
                pairs.append((col, date_lit, False))
    return pairs


def _metric_filter_satisfied(
    tree: exp.Expression,
    tname: str,
    cname: str,
    operator: str,
    value: str,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> bool:
    try:
        expected = float(value)
    except ValueError:
        return True
    op_map = {
        exp.GT: ">",
        exp.GTE: ">=",
        exp.LT: "<",
        exp.LTE: "<=",
        exp.EQ: "=",
    }
    actual_to_expected = {
        ">": ">",
        ">=": ">=",
        "<": "<",
        "<=": "<=",
        "=": "=",
        "!=": "!=",
        "<>": "!=",
    }
    expected_norm = actual_to_expected.get(operator, operator)
    for node in tree.find_all(tuple(op_map)):
        op = op_map[type(node)]
        lhs = _unwrap_cast_col(node.this)
        rhs = node.expression
        for col_node, lit_node, actual_op in (
            (lhs, rhs, op),
            (_unwrap_cast_col(rhs), node.this, _flip_op(op)),
        ):
            if col_node is None:
                continue
            lit = lit_node
            while isinstance(lit, exp.Paren):
                lit = lit.this
            if not isinstance(lit, exp.Literal) or lit.is_string:
                continue
            if not _col_matches_target(col_node, tname, cname, aliases, col_to_tables):
                continue
            try:
                actual = float(lit.this)
            except (TypeError, ValueError):
                continue
            if actual_op == expected_norm and abs(actual - expected) < 1e-9:
                return True
    return False


def _flip_op(operator: str) -> str:
    return {
        ">": "<",
        ">=": "<=",
        "<": ">",
        "<=": ">=",
        "=": "=",
        "!=": "!=",
    }.get(operator, operator)


def _outer_select(tree: exp.Expression) -> exp.Select | None:
    if isinstance(tree, exp.Select):
        return tree
    if isinstance(tree, exp.Subquery) and isinstance(tree.this, exp.Select):
        return tree.this
    return tree.find(exp.Select)


def _select_item_references_col(
    item: exp.Expression,
    tname: str,
    cname: str,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> bool:
    expr = item.this if isinstance(item, exp.Alias) else item
    if isinstance(expr, exp.Column):
        return _col_matches_target(expr, tname, cname, aliases, col_to_tables)
    return any(
        _col_matches_target(col, tname, cname, aliases, col_to_tables)
        for col in expr.find_all(exp.Column)
    )


def _breakdown_satisfied(
    tree: exp.Expression,
    tname: str,
    cname: str,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> bool:
    sel = _outer_select(tree)
    if sel is None:
        return True
    matching_positions: set[int] = set()
    matching_aliases: set[str] = set()
    for idx, item in enumerate(sel.expressions, start=1):
        if _select_item_references_col(item, tname, cname, aliases, col_to_tables):
            matching_positions.add(idx)
            if isinstance(item, exp.Alias) and item.alias:
                matching_aliases.add(item.alias.lower())
    if not matching_positions:
        return False
    group = sel.args.get("group")
    if group is None:
        return False
    for g_expr in group.expressions:
        if isinstance(g_expr, exp.Literal) and g_expr.is_int:
            try:
                if int(g_expr.this) in matching_positions:
                    return True
            except ValueError:
                continue
        elif isinstance(g_expr, exp.Column):
            if _col_matches_target(g_expr, tname, cname, aliases, col_to_tables):
                return True
            if not g_expr.table and g_expr.name.lower() in matching_aliases:
                return True
        elif any(
            _col_matches_target(col, tname, cname, aliases, col_to_tables)
            for col in g_expr.find_all(exp.Column)
        ):
            return True
    return False


def _contains_target_column(
    expr: exp.Expression,
    tname: str,
    cname: str,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> bool:
    return any(
        _col_matches_target(col, tname, cname, aliases, col_to_tables)
        for col in expr.find_all(exp.Column)
    )


def _time_bucket_matches(
    expr: exp.Expression,
    tname: str,
    cname: str,
    grain: str,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> bool:
    grain = grain.lower()
    if isinstance(expr, (exp.Alias, exp.Paren)):
        expr = expr.this
    nodes = [expr]
    nodes.extend(n for n in expr.walk() if not isinstance(n, tuple))
    for node in nodes:
        if isinstance(node, (exp.TimestampTrunc, exp.DateTrunc)):
            unit_node = node.args.get("unit")
            unit = str(getattr(unit_node, "name", "") or getattr(unit_node, "this", "")).casefold()
            if (
                unit == grain
                and grain != "hour"
                and _contains_target_column(node, tname, cname, aliases, col_to_tables)
            ):
                return True
        elif isinstance(node, exp.Extract):
            unit_node = node.this
            unit = str(getattr(unit_node, "name", "") or getattr(unit_node, "this", "")).casefold()
            if (
                unit in {grain, f"{grain}s"}
                and _contains_target_column(node, tname, cname, aliases, col_to_tables)
            ):
                return True
        elif isinstance(node, exp.TimeToStr):
            fmt_node = node.args.get("format") if isinstance(node.this, exp.Column) else node.this
            fmt = str(getattr(fmt_node, "this", "") or "")
            if not isinstance(fmt_node, exp.Literal):
                fmt = str(node.this.this) if isinstance(node.this, exp.Literal) else ""
            g_fmt = grain == "month" and "%m" in fmt
            g_fmt = g_fmt or (grain == "day" and ("%d" in fmt or "%j" in fmt))
            g_fmt = g_fmt or (
                grain == "year" and "%Y" in fmt and "%m" not in fmt and "%d" not in fmt
            )
            g_fmt = g_fmt or (grain == "hour" and ("%H" in fmt or "%I" in fmt))
            g_fmt = g_fmt or (
                grain == "week" and any(tok in fmt for tok in ("%W", "%U", "%V"))
            )
            if g_fmt and _contains_target_column(node, tname, cname, aliases, col_to_tables):
                return True
        elif isinstance(node, exp.Cast) and grain == "day":
            to = node.args.get("to")
            type_sql = to.sql().upper() if isinstance(to, exp.Expression) else ""
            if type_sql.endswith("DATE") and _contains_target_column(
                node, tname, cname, aliases, col_to_tables
            ):
                return True
    return False


def _time_breakdown_satisfied(
    tree: exp.Expression,
    tname: str,
    cname: str,
    grain: str,
    aliases: dict[str, str],
    col_to_tables: dict[str, set[str]],
) -> bool:
    for sel in tree.find_all(exp.Select):
        matching_positions: set[int] = set()
        matching_aliases: set[str] = set()
        for idx, item in enumerate(sel.expressions, start=1):
            if _time_bucket_matches(item, tname, cname, grain, aliases, col_to_tables):
                matching_positions.add(idx)
                if isinstance(item, exp.Alias) and item.alias:
                    matching_aliases.add(item.alias.lower())
        if not matching_positions:
            continue
        group = sel.args.get("group")
        if group is None:
            continue
        for g_expr in group.expressions:
            if isinstance(g_expr, exp.Literal) and g_expr.is_int:
                try:
                    if int(g_expr.this) in matching_positions:
                        return True
                except ValueError:
                    continue
            elif isinstance(g_expr, exp.Column):
                if not g_expr.table and g_expr.name.lower() in matching_aliases:
                    return True
                if _time_bucket_matches(g_expr, tname, cname, grain, aliases, col_to_tables):
                    return True
            else:
                if _time_bucket_matches(g_expr, tname, cname, grain, aliases, col_to_tables):
                    return True
                if isinstance(g_expr, exp.Var) and (g_expr.name or "").casefold() == "all":
                    return True
    return False


def _is_single_row_aggregate(tree: exp.Expression) -> bool:
    sel = _outer_select(tree)
    if sel is None or sel.args.get("group") is not None:
        return False
    return any(_is_aggregate_expr(item) for item in sel.expressions)


def _superlative_satisfied(tree: exp.Expression, expected_limit: int) -> bool:
    sel = _outer_select(tree)
    if sel is None:
        return True
    order = sel.args.get("order")
    limit = sel.args.get("limit")
    if order is None or limit is None:
        return False
    limit_expr = limit.expression
    if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
        try:
            return int(limit_expr.this) == expected_limit
        except ValueError:
            return False
    return False


def find_extra_equality_filters(
    sql: str,
    required_constraints: list[dict[str, Any]],
    question: str,
    table_columns: dict[str, set[str]],
) -> list[str]:
    """Identify extra string equality/IN/LIKE filters not requested (hint only, never an error)."""
    if not sql:
        return []
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except ParseError:
        return []

    col_to_tables: dict[str, set[str]] = {}
    for tbl, cols in table_columns.items():
        for c in cols:
            col_to_tables.setdefault(c.lower(), set()).add(tbl.lower())

    aliases = _table_alias_map(tree)
    pairs = _comparison_pairs(tree)
    expected: set[tuple[str, str]] = set()
    for c in required_constraints or []:
        if c.get("kind") in {"entity", "categorical"}:
            col = str(c.get("column") or "").lower()
            val = str(c.get("value") or "").casefold()
            if col and val:
                expected.add((col, val))

    q_lower = question.casefold()
    extras: list[str] = []
    seen: set[str] = set()
    for col, lit, is_like, _ in pairs:
        table, cname = _resolve_col_table(col, aliases, col_to_tables)
        val_norm = lit.strip("%").casefold() if is_like else lit.casefold()
        if (cname, val_norm) in expected:
            continue
        if val_norm and val_norm in q_lower:
            continue
        fq = f"{table}.{cname}" if table else cname
        desc = f"{fq} = '{lit}'"
        if desc not in seen:
            seen.add(desc)
            extras.append(desc)
    return extras


def dry_run(
    sql: str,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    timeout_s: float | None = None,
) -> list[str]:
    """Run EXPLAIN on already-validated SQL using a read-only connection.

    Returns [] on success, or a list containing the cleaned error message on failure.
    """
    from verity.config import settings
    from verity.db.connection import connect_readonly

    if not sql:
        return ["no SQL to dry-run"]
    owns_con = con is None
    conn = connect_readonly(str(db_path or settings.db_path)) if owns_con else con
    timeout = timeout_s if timeout_s is not None else settings.query_timeout_s
    timer = threading.Timer(timeout, conn.interrupt)
    timer.start()
    try:
        conn.execute(f"EXPLAIN {sql}")
        return []
    except Exception as exc:  # noqa: BLE001 - dry-run reports DB planner errors
        return [clean_error_text(str(exc))]
    finally:
        timer.cancel()
        if owns_con:
            conn.close()

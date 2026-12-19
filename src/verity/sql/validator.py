"""SQL safety gate. NOTHING reaches the database without passing through validate_sql().

Checks (all pure code, no LLM):
  1. parses as exactly one statement
  2. is a read-only SELECT (CTEs / UNIONs allowed)
  3. contains no DDL/DML/command nodes anywhere in the tree
  4. calls no file-access or table functions (read_csv, glob, ...)
  5. only touches tables in the allowlist (CTE names excluded)
  6. row cap is enforced by wrapping in an outer LIMIT
TODO (Step 4): column-existence check, EXPLAIN dry-run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError, UnsupportedError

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


def validate_sql(sql: str, allowed_tables: set[str], max_rows: int = 1000) -> ValidationResult:
    allowed = {t.lower() for t in allowed_tables}
    try:
        statements = [s for s in sqlglot.parse(sql, dialect="duckdb") if s is not None]
    except ParseError as e:
        return ValidationResult(False, [f"parse error: {e}"])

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

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name = (t.name or "").lower()
        if name and name not in cte_names and name not in allowed:
            errors.append(f"unknown or disallowed table: {t.name}")

    if errors:
        return ValidationResult(False, sorted(set(errors)))

    try:
        inner = tree.sql(dialect="duckdb", unsupported_level=ErrorLevel.RAISE)
    except UnsupportedError as e:
        msg = str(e)
        if "tochar" in msg.lower():
            return ValidationResult(
                False,
                [f"to_char with a format is not supported in DuckDB; use strftime ({msg})"],
            )
        return ValidationResult(False, [f"unsupported SQL for DuckDB: {msg}"])
    return ValidationResult(True, [], f"SELECT * FROM ({inner}) AS _q LIMIT {int(max_rows)}")

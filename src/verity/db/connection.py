"""Read-only DuckDB access with a hard timeout and row cap."""
from __future__ import annotations

import threading
from typing import Any

import duckdb

from verity.config import settings


def connect_readonly(path: str | None = None) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(path or settings.db_path, read_only=True)


class QueryTimeout(Exception):
    pass


def execute_readonly(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    max_rows: int | None = None,
    timeout_s: float | None = None,
) -> list[dict[str, Any]]:
    """Run an already-validated SELECT. Interrupts the query if it exceeds the timeout."""
    max_rows = max_rows or settings.max_rows
    timeout_s = timeout_s or settings.query_timeout_s
    timer = threading.Timer(timeout_s, con.interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(max_rows)
        return [dict(zip(cols, r)) for r in rows]
    except duckdb.InterruptException as e:
        raise QueryTimeout(f"query exceeded {timeout_s}s") from e
    finally:
        timer.cancel()

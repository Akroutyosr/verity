import pytest

from verity.sql.validator import validate_sql

ALLOWED = {"trips", "stations"}


def ok(sql):
    return validate_sql(sql, ALLOWED, max_rows=100)


def test_simple_select_passes_and_is_row_capped():
    r = ok("SELECT COUNT(*) FROM trips")
    assert r.ok and "LIMIT 100" in r.sql


def test_cte_and_join_pass():
    r = ok("WITH t AS (SELECT * FROM trips) SELECT s.station_name FROM t JOIN stations s ON t.start_station_id = s.station_id")
    assert r.ok, r.errors


@pytest.mark.parametrize("sql", [
    "DROP TABLE trips",
    "DELETE FROM trips",
    "UPDATE trips SET duration_min = 0",
    "INSERT INTO trips VALUES (1)",
    "CREATE TABLE x AS SELECT 1",
    "COPY trips TO 'out.csv'",
    "SELECT 1; DROP TABLE trips",
    "ATTACH 'x.db'",
    "PRAGMA database_list",
])
def test_destructive_or_multi_statements_rejected(sql):
    assert not ok(sql).ok


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('x.parquet')",
    "SELECT glob('*')",
])
def test_file_access_rejected(sql):
    assert not ok(sql).ok


def test_unknown_table_rejected():
    r = ok("SELECT * FROM customers")
    assert not r.ok and any("customers" in e for e in r.errors)


def test_garbage_rejected():
    assert not ok("SELEC FROM WHERE").ok


def test_to_char_with_format_rejected_as_unsupported():
    r = ok("SELECT TO_CHAR(started_at, 'YYYY-MM') AS ym, COUNT(*) FROM trips GROUP BY 1")
    assert not r.ok
    assert any("strftime" in e.lower() for e in r.errors)

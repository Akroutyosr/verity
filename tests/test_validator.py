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


TABLE_COLUMNS = {
    "trips": {"trip_id", "started_at", "duration_min", "start_station_id", "end_station_id", "user_type"},
    "stations": {"station_id", "station_name", "neighborhood", "capacity"},
}


def test_column_check_handles_aliases_ctes_subqueries_and_wildcard():
    for sql in [
        "SELECT * FROM trips",
        "SELECT s.neighborhood, COUNT(*) AS n FROM trips t JOIN stations s ON t.start_station_id = s.station_id GROUP BY s.neighborhood",
        "WITH c AS (SELECT start_station_id AS sid FROM trips) SELECT c.sid FROM c",
        "SELECT sub.station_name FROM (SELECT * FROM stations) AS sub",
        "SELECT s.station_name FROM (SELECT station_id, station_name FROM stations) s",
    ]:
        r = validate_sql(sql, ALLOWED, max_rows=100, table_columns=TABLE_COLUMNS)
        assert r.ok, f"{sql} failed: {r.errors}"


def test_unknown_column_and_table_include_did_you_mean_suggestions():
    bad_col = validate_sql(
        "SELECT COUNT(*) FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE neighborhoods = 'Harlem'",
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not bad_col.ok
    assert any("neighborhoods" in e and "did you mean: neighborhood" in e for e in bad_col.errors)

    bad_table = validate_sql(
        "SELECT COUNT(*) FROM trip",
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not bad_table.ok
    assert any("trip" in e and "did you mean: trips" in e for e in bad_table.errors)


def test_unknown_cte_and_subquery_columns_rejected():
    bad_cte = validate_sql(
        "WITH c AS (SELECT start_station_id AS sid FROM trips) SELECT c.wrong_col FROM c",
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not bad_cte.ok and any("wrong_col" in e for e in bad_cte.errors)

    bad_sub = validate_sql(
        "SELECT sub.bad FROM (SELECT * FROM stations) AS sub",
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not bad_sub.ok and any("sub.bad" in e for e in bad_sub.errors)


def test_dry_run_explain_checks_db(demo_paths):
    from verity.sql.validator import dry_run

    db_path, _ = demo_paths
    assert dry_run("SELECT * FROM (SELECT COUNT(*) FROM trips) AS _q LIMIT 10", db_path=db_path) == []
    errs = dry_run("SELECT * FROM (SELECT nope FROM trips) AS _q LIMIT 10", db_path=db_path)
    assert errs and "nope" in errs[0]


def test_placeholder_guard_rejects_angle_bracket_literals_and_raw_tokens():
    r_lit = validate_sql(
        "SELECT COUNT(*) FROM trips JOIN stations ON trips.start_station_id = stations.station_id "
        "WHERE stations.neighborhood ILIKE '<resolved_entities.East Village>'",
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not r_lit.ok
    assert any("placeholder text in SQL: <resolved_entities.East Village>" in e for e in r_lit.errors)

    r_raw = validate_sql(
        "SELECT COUNT(*) FROM trips WHERE started_at >= '2025-01-01' AND <date> < '2026-01-01'",
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not r_raw.ok
    assert any("placeholder text in SQL: <date>" in e for e in r_raw.errors)

    r_ident = validate_sql(
        'SELECT "<date>" FROM trips',
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not r_ident.ok
    assert any("placeholder text in SQL: <date>" in e for e in r_ident.errors)


def test_conformance_rejects_step4_failures_and_allows_correct_and_extra_filters(demo_paths):
    from verity.resolve.constraints import resolve_constraints
    from verity.resolve.index import build_entity_index
    from verity.semantic.loader import load_semantic_layer
    from verity.sql.validator import check_conformance

    db_path, _ = demo_paths
    layer = load_semantic_layer("src/verity/semantic/datasets/bikeshare.yaml")
    index = build_entity_index(layer, db_path)
    tcols = layer.table_columns()

    cases = [
        (
            "bs-015",
            "What was the average duration of casual trips ending in Brooklyn Heights, excluding trips under 1 minute?",
            {"Brooklyn Heights": "Brooklyn Heights", "casual": "casual"},
            "SELECT AVG(duration_min) FROM trips JOIN stations ON trips.start_station_id = stations.station_id WHERE stations.neighborhood ILIKE '%Brooklyn Heights%' AND user_type = 'casual' AND duration_min >= 1",
            "end_station_id",
            "SELECT AVG(t.duration_min) FROM trips t JOIN stations s ON t.end_station_id = s.station_id WHERE s.neighborhood = 'Brooklyn Heights' AND t.user_type = 'casual' AND t.duration_min >= 1",
        ),
        (
            "bs-028",
            "How many casual trips started in Williamsburg over Labor Day weekend 2025 (August 30 through September 1)?",
            {"Williamsburg": "Williamsburg", "casual": "casual"},
            "SELECT COUNT(*) FROM trips JOIN stations ON trips.start_station_id = stations.station_id WHERE trips.user_type = 'casual' AND trips.started_at >= '2025-08-30' AND trips.started_at < '2025-09-02' AND stations.station_name = 'Williamsburg'",
            "Missing filter stations.neighborhood = 'Williamsburg'",
            "SELECT COUNT(*) FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE s.neighborhood = 'Williamsburg' AND t.user_type = 'casual' AND t.started_at >= '2025-08-30' AND t.started_at < '2025-09-02'",
        ),
        (
            "bs-019",
            "How many trips started in East Village during 2025?",
            {"East Village": "East Village"},
            "SELECT COUNT(*) FROM stations JOIN trips ON stations.station_id = trips.start_station_id WHERE stations.neighborhood ILIKE '<resolved_entities.East Village>' AND started_at >= '2025-01-01' AND started_at < '2025-02-01'",
            "placeholder text in SQL",
            "SELECT COUNT(*) FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE s.neighborhood = 'East Village' AND t.started_at >= '2025-01-01' AND t.started_at < '2026-01-01'",
        ),
        (
            "bs-029",
            "What was the peak hour of day for trips in 2025?",
            {},
            "SELECT strftime('%Y-%m-%d', started_at) AS d, COUNT(*) FILTER (WHERE user_type = 'Subscriber') FROM trips WHERE CAST(strftime('%Y', started_at) AS INTEGER) >= 2025 GROUP BY 1",
            "not a value of trips.user_type",
            "SELECT EXTRACT(hour FROM started_at) AS hr, COUNT(*) AS n FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' GROUP BY 1 ORDER BY n DESC LIMIT 1",
        ),
        (
            "bs-027",
            "How many trips started during the rainy week of November 11-17, 2024?",
            {},
            "SELECT COUNT(*) FROM trips WHERE started_at >= '2024-11-11' AND started_at < '2024-11-18' AND user_type IN ('Customer', 'Subscriber')",
            "not a value of trips.user_type",
            "SELECT COUNT(*) FROM trips WHERE started_at >= '2024-11-11' AND started_at < '2024-11-18'",
        ),
        (
            "bs-017",
            "How many member trips started in Harlem in 2024?",
            {"Harlem": "Harlem", "member": "member"},
            "SELECT COUNT(*) FROM stations JOIN trips ON stations.station_id = trips.start_station_id WHERE station_name IN ('Harlem') AND user_type = 'member' AND strftime('%Y', started_at) = '2024'",
            "Missing filter stations.neighborhood = 'Harlem'",
            "SELECT COUNT(*) FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE s.neighborhood = 'Harlem' AND t.user_type = 'member' AND t.started_at >= '2024-01-01' AND t.started_at < '2025-01-01'",
        ),
        (
            "bs-030",
            "By what percentage did trips starting at W 34 St & 8 Ave change during May 5-18, 2025 compared with the previous 14 days (April 21 - May 4, 2025)?",
            {"W 34 St & 8 Ave": "W 34 St & 8 Ave"},
            "SELECT COUNT(*) FILTER (WHERE started_at >= '2025-04-29' AND started_at < '2025-05-13') FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE s.station_name = 'W 34 St & 8 Ave'",
            "Date range must be started_at >= '2025-05-05' AND started_at < '2025-05-19'",
            "WITH c AS (SELECT COUNT(*) FILTER (WHERE t.started_at >= '2025-05-05' AND t.started_at < '2025-05-19') AS a, COUNT(*) FILTER (WHERE t.started_at >= '2025-04-21' AND t.started_at < '2025-05-05') AS b FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE s.station_name = 'W 34 St & 8 Ave') SELECT (a - b) * 100.0 / b FROM c",
        ),
    ]

    for case_id, question, entities, bad_sql, expected_substr, good_sql in cases:
        _, constraints, cat_vals = resolve_constraints(
            question, entities, layer, index, db_path=str(db_path)
        )
        v_bad = validate_sql(bad_sql, layer.table_names(), 1000, tcols)
        errs = v_bad.errors if not v_bad.ok else check_conformance(bad_sql, constraints, cat_vals, tcols)
        assert any(expected_substr in e for e in errs), f"{case_id}: expected {expected_substr!r} in {errs}"

        v_good = validate_sql(good_sql, layer.table_names(), 1000, tcols)
        assert v_good.ok, f"{case_id} good failed validate_sql: {v_good.errors}"
        assert check_conformance(good_sql, constraints, cat_vals, tcols) == [], case_id

    # Unrelated extra filter is not falsely rejected
    extra_sql = "SELECT COUNT(*) FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' AND duration_min >= 5"
    _, constraints, cat_vals = resolve_constraints("How many trips in 2025?", {}, layer, index, db_path=str(db_path))
    assert check_conformance(extra_sql, constraints, cat_vals, tcols) == []

    # Case-sensitive categorical check ('Member' vs 'member')
    member_errs = check_conformance(
        "SELECT COUNT(*) FROM trips WHERE user_type = 'Member'",
        [],
        {"trips.user_type": ["casual", "member"]},
        tcols,
    )
    assert any("'Member' is not a value of trips.user_type; valid: casual, member" in e for e in member_errs)


def test_duplicate_table_alias_returns_validation_error_instead_of_raising():
    r = validate_sql(
        "SELECT COUNT(*) FROM trips JOIN stations ON trips.start_station_id = stations.station_id "
        "JOIN stations ON trips.end_station_id = stations.station_id",
        ALLOWED,
        max_rows=100,
        table_columns=TABLE_COLUMNS,
    )
    assert not r.ok
    assert any("alias" in e.lower() for e in r.errors)


def test_breakdown_and_superlative_conformance_rules(demo_paths):
    from verity.resolve.constraints import resolve_constraints
    from verity.resolve.index import build_entity_index
    from verity.semantic.loader import load_semantic_layer
    from verity.sql.validator import check_conformance, find_extra_equality_filters

    db_path, _ = demo_paths
    layer = load_semantic_layer("src/verity/semantic/datasets/bikeshare.yaml")
    index = build_entity_index(layer, db_path)
    tcols = layer.table_columns()

    # Breakdown: wrong column aliased as neighborhood is rejected
    _, c_nb, cat = resolve_constraints(
        "How many trips were taken in each neighborhood?", {}, layer, index, db_path=str(db_path)
    )
    bad_nb = "SELECT station_name AS neighborhood, COUNT(*) AS trips FROM stations s JOIN trips t ON s.station_id = t.start_station_id GROUP BY station_name"
    good_nb = "SELECT s.neighborhood, COUNT(*) AS trips FROM stations s JOIN trips t ON s.station_id = t.start_station_id GROUP BY s.neighborhood"
    good_nb_pos = "SELECT s.neighborhood, COUNT(*) AS trips FROM stations s JOIN trips t ON s.station_id = t.start_station_id GROUP BY 1"
    assert any("GROUP BY stations.neighborhood" in e for e in check_conformance(bad_nb, c_nb, cat, tcols))
    assert check_conformance(good_nb, c_nb, cat, tcols) == []
    assert check_conformance(good_nb_pos, c_nb, cat, tcols) == []

    # Superlative: missing LIMIT or wrong LIMIT N rejected
    _, c_top5, _ = resolve_constraints(
        "What are the top 5 neighborhoods by total trips?", {}, layer, index, db_path=str(db_path)
    )
    bad_no_limit = "SELECT s.neighborhood, COUNT(*) AS n FROM trips t JOIN stations s ON t.start_station_id = s.station_id GROUP BY s.neighborhood ORDER BY n DESC"
    bad_limit1 = bad_no_limit + " LIMIT 1"
    good_limit5 = bad_no_limit + " LIMIT 5"
    assert any("LIMIT 5" in e for e in check_conformance(bad_no_limit, c_top5, cat, tcols))
    assert any("LIMIT 5" in e for e in check_conformance(bad_limit1, c_top5, cat, tcols))
    assert check_conformance(good_limit5, c_top5, cat, tcols) == []

    # Peak hour requires LIMIT 1
    _, c_peak, _ = resolve_constraints(
        "What was the peak hour of day for trips in 2025?", {}, layer, index, db_path=str(db_path)
    )
    bad_peak = "SELECT EXTRACT(hour FROM started_at) AS hr, COUNT(*) AS n FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' GROUP BY 1"
    good_peak = bad_peak + " ORDER BY n DESC LIMIT 1"
    assert any("LIMIT 1" in e for e in check_conformance(bad_peak, c_peak, cat, tcols))
    assert check_conformance(good_peak, c_peak, cat, tcols) == []

    # Extra equality filters are hints (not conformance errors)
    extras = find_extra_equality_filters(
        "SELECT COUNT(*) FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' AND user_type = 'Customer'",
        c_peak,
        "What was the peak hour of day for trips in 2025?",
        tcols,
    )
    assert extras == ["trips.user_type = 'Customer'"]

    # Direct end_station_id filter does not falsely demand a stations join
    _, c_end_id, _ = resolve_constraints(
        "How many trips ended at station s015?", {}, layer, index, db_path=str(db_path)
    )
    good_end_id = "SELECT COUNT(*) AS n FROM trips WHERE end_station_id = 's015'"
    bad_start_id = "SELECT COUNT(*) AS n FROM trips WHERE start_station_id = 's015'"
    assert check_conformance(good_end_id, c_end_id, cat, tcols) == []
    assert check_conformance(bad_start_id, c_end_id, cat, tcols)


def test_zero_conformance_false_positives_on_dev_and_heldout(demo_paths):
    import yaml

    from verity.resolve.constraints import resolve_constraints
    from verity.resolve.index import build_entity_index
    from verity.resolve.mentions import scan_question
    from verity.semantic.loader import load_semantic_layer
    from verity.sql.validator import check_conformance

    db_path, _ = demo_paths
    layer = load_semantic_layer("src/verity/semantic/datasets/bikeshare.yaml")
    index = build_entity_index(layer, db_path)
    tcols = layer.table_columns()

    for split_name, path in [
        ("dev", "evals/golden/bikeshare.yaml"),
        ("heldout", "evals/golden/bikeshare_heldout.yaml"),
    ]:
        with open(path, encoding="utf-8") as f:
            items = yaml.safe_load(f)
        fp_count = 0
        for item in items:
            sql = item.get("gold_sql")
            if not sql:
                continue
            scan = scan_question(item["question"], index, layer)
            entities = {
                m.text: m.canonical
                for m in scan.mentions
                if m.kind == "entity" and m.canonical
            }
            _, constraints, cat_vals = resolve_constraints(
                item["question"], entities, layer, index, db_path=str(db_path)
            )
            if check_conformance(sql, constraints, cat_vals, tcols):
                fp_count += 1
        assert fp_count == 0, f"{split_name} split had {fp_count} conformance false positives"


def test_classify_error_covers_all_classes():
    from verity.sql.validator import ERROR_CLASSES, classify_error

    cases = [
        (["parse error: unexpected token"], None, "parse"),
        (["placeholder text in SQL: <date>"], None, "parse"),
        (["unknown column: foo"], None, "unknown column"),
        (["unknown or disallowed table: foo"], None, "unknown table"),
        (["Date range must be started_at >= '2025-01-01' AND started_at < '2026-01-01'"], None, "conformance"),
        (["Must SELECT and GROUP BY stations.neighborhood"], None, "conformance"),
        (["'Customer' is not a value of trips.user_type"], None, "value-existence"),
        ([], "Binder Error: division by zero", "execution"),
        ([], "Query timed out after 10.0 seconds", "timeout"),
        ([], "INTERRUPT Error: Interrupted", "timeout"),
    ]
    for errors, db_error, expected in cases:
        assert classify_error(errors, db_error) == expected, (errors, db_error)
    assert set(ERROR_CLASSES) == {
        "parse",
        "unknown column",
        "unknown table",
        "conformance",
        "value-existence",
        "execution",
        "timeout",
    }


def test_time_breakdown_constraint_and_conformance(demo_paths):
    from verity.resolve.constraints import resolve_constraints
    from verity.resolve.index import build_entity_index
    from verity.semantic.loader import load_semantic_layer
    from verity.sql.validator import check_conformance

    db_path, _ = demo_paths
    layer = load_semantic_layer("src/verity/semantic/datasets/bikeshare.yaml")
    index = build_entity_index(layer, db_path)
    tcols = layer.table_columns()

    _, c_month, cat = resolve_constraints(
        "Which month in 2024 had the most trips?", {}, layer, index, db_path=str(db_path)
    )
    assert any(c.get("kind") == "time_breakdown" and c.get("grain") == "month" for c in c_month)
    bad_month = (
        "SELECT s.station_name, COUNT(*) AS n FROM trips t "
        "JOIN stations s ON t.start_station_id = s.station_id "
        "GROUP BY s.station_name ORDER BY n DESC LIMIT 1"
    )
    good_month = (
        "SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2024-01-01' AND started_at < '2025-01-01' "
        "GROUP BY 1 ORDER BY n DESC, month LIMIT 1"
    )
    errs = check_conformance(bad_month, c_month, cat, tcols)
    assert any("month time bucket" in e for e in errs), errs
    assert check_conformance(good_month, c_month, cat, tcols) == []

    _, c_hour, cat = resolve_constraints(
        "What was the peak hour of day for trips in 2025?", {}, layer, index, db_path=str(db_path)
    )
    assert any(c.get("kind") == "time_breakdown" and c.get("grain") == "hour" for c in c_hour)
    good_hour = (
        "SELECT EXTRACT(hour FROM started_at) AS hour, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "GROUP BY 1 ORDER BY n DESC, hour LIMIT 1"
    )
    assert check_conformance(good_hour, c_hour, cat, tcols) == []
    bad_hour = good_hour.replace("EXTRACT(hour FROM started_at)", "date_trunc('hour', started_at)")
    assert any("hour time bucket" in e for e in check_conformance(bad_hour, c_hour, cat, tcols))

    # Parsed dimensions the question never mentions must not leak into constraints.
    _, c_parsed_noise, _ = resolve_constraints(
        "How many trips were taken per month in 2024?",
        {},
        layer,
        index,
        parsed={"dimensions": ["neighborhood", "user_type"], "metrics": ["trips"]},
        db_path=str(db_path),
    )
    assert not any(c.get("kind") == "breakdown" for c in c_parsed_noise)

    _, c_parsed_real, _ = resolve_constraints(
        "How many trips were taken per month by neighborhood in 2024?",
        {},
        layer,
        index,
        parsed={"dimensions": ["neighborhood"], "metrics": ["trips"]},
        db_path=str(db_path),
    )
    assert any(
        c.get("kind") == "breakdown" and c.get("column") == "neighborhood"
        for c in c_parsed_real
    )

    # "per day on average" is a rate metric, not a breakdown.
    _, c_avg_day, _ = resolve_constraints(
        "How many trips per day on average were taken in summer 2024 (June through August)?",
        {}, layer, index, db_path=str(db_path),
    )
    assert not any(c.get("kind") == "time_breakdown" for c in c_avg_day)

    _, c_day, cat = resolve_constraints(
        "How many trips per day in 2024?", {}, layer, index, db_path=str(db_path)
    )
    assert any(c.get("kind") == "time_breakdown" and c.get("grain") == "day" for c in c_day)
    good_day = (
        "SELECT CAST(started_at AS DATE) AS d, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2024-01-01' AND started_at < '2025-01-01' GROUP BY 1"
    )
    bad_day = "SELECT user_type, COUNT(*) AS n FROM trips GROUP BY user_type"
    assert check_conformance(good_day, c_day, cat, tcols) == []
    assert any("day time bucket" in e for e in check_conformance(bad_day, c_day, cat, tcols))

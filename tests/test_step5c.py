"""Step 5c tests: response quality, latency budget, receipts, and deterministic builder."""
from __future__ import annotations

import importlib.util
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from verity.agent import nodes, routing
from verity.agent.nodes import (
    FollowUpDelta,
    UnderstandResult,
    _display_rows,
    _merge_followup,
    generate_sql,
    repair,
    respond,
    validate,
)
from verity.api.main import app
from verity.config import settings
from verity.db.connection import connect_readonly, execute_readonly
from verity.resolve.constraints import resolve_constraints
from verity.resolve.index import build_entity_index
from verity.semantic.loader import load_semantic_layer
from verity.sql.builder import build_sql
from verity.sql.validator import check_conformance, validate_sql

ROOT = Path(__file__).resolve().parents[1]
DEV_GOLDEN = ROOT / "evals" / "golden" / "bikeshare.yaml"


def _load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "evals" / "run_eval.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _patch_runtime(monkeypatch, demo_paths, tmp_path, *, builder: bool = True, budget_s: float = 45.0):
    cp = str(tmp_path / "checkpoints.sqlite")
    monkeypatch.setattr(
        "verity.agent.nodes.settings",
        replace(
            settings,
            db_path=str(demo_paths[0]),
            sql_builder_enabled=builder,
            question_budget_s=budget_s,
        ),
    )
    monkeypatch.setattr(
        "verity.agent.runner.settings",
        replace(
            settings,
            db_path=str(demo_paths[0]),
            checkpoint_path=cp,
            sql_builder_enabled=builder,
            question_budget_s=budget_s,
        ),
    )


def test_exact_two_turn_sequence_via_api_uses_builder_and_formats_response(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_runtime(monkeypatch, demo_paths, tmp_path, builder=True)
    # Turn 1 hits understand fast path; turn 2 hits understand + followup delta.
    # Neither turn should call generate_sql, repair, or respond LLM.
    fake = fake_llm(
        {
            "understand": json.dumps(
                {
                    "intent": "data",
                    "metrics": ["trips"],
                    "dimensions": [],
                    "filters": {},
                    "time_range": None,
                    "clarification": None,
                }
            ),
            "followup": json.dumps({"time_grain": "month"}),
        }
    )
    client = TestClient(app)

    r1 = client.post("/ask", json={"question": "How many trips in 2025?"})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["status"] == "answer"
    assert b1["rows"] == [{"trips": 152272}]
    assert b1["display_rows"] == [{"trips": "152,272"}]
    assert "There were 152,272 trips in 2025." in b1["answer"]
    assert b1["sql_path"] == "builder"
    assert "SELECT * FROM (" not in b1["sql"]
    assert "LIMIT 1000" in b1["executed_sql"]
    assert b1["row_cap"] == settings.max_rows
    assert b1["repairs"] == []
    assert b1["receipts"]["sql"] == b1["sql"]
    assert b1["receipts"]["executed_sql"] == b1["executed_sql"]

    thread_id = b1["thread_id"]
    r2 = client.post(
        "/ask",
        json={"question": "now break that down by month", "thread_id": thread_id},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["status"] == "answer"
    assert b2["sql_path"] == "builder"
    assert len(b2["rows"]) == 12
    assert "month" in b2["columns"]
    assert "avg_duration_min" not in b2["columns"]
    assert "2025-01-01" in b2["sql"]
    assert "2026-01-01" in b2["sql"]
    assert "weather_daily" not in b2["sql"]
    assert "SELECT * FROM (" not in b2["sql"]
    assert "LIMIT 1000" in b2["executed_sql"]
    assert sum(row["trips"] for row in b2["rows"]) == 152272
    months = [row["month"] for row in b2["rows"]]
    assert months == sorted(months)
    # display_rows formats month buckets as YYYY-MM and counts with thousands separators
    assert b2["display_rows"][0]["month"] == "2025-01"
    assert b2["display_rows"][0]["trips"] == "7,390"
    assert "T00:00:00" not in b2["answer"]
    assert "00:00:00" not in b2["answer"]
    assert "Highest trips:" in b2["answer"]
    assert "lowest trips:" in b2["answer"]
    # Raw API rows remain unformatted
    assert b2["rows"][0]["trips"] == 7390
    assert "2025-01-01" in str(b2["rows"][0]["month"])
    assert all(
        call["node"] not in {"generate_sql", "repair", "respond"}
        for call in fake.calls
    )


def test_b1_unrequested_metric_rejected_and_carry_forward_keeps_asked_metrics():
    layer = load_semantic_layer(settings.semantic_layer)
    bad_sql = (
        "SELECT date_trunc('month', started_at) AS month, "
        "AVG(duration_min) AS avg_duration_min, COUNT(*) AS trips "
        "FROM trips "
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "GROUP BY 1 ORDER BY month ASC"
    )
    errors = check_conformance(
        bad_sql,
        [
            {
                "kind": "time",
                "table": "trips",
                "column": "started_at",
                "start": "2025-01-01",
                "end": "2026-01-01",
                "label": "2025",
            },
            {
                "kind": "time_breakdown",
                "table": "trips",
                "column": "started_at",
                "grain": "month",
                "label": "time_grain=month",
            },
        ],
        {},
        layer.table_columns(),
        question="now break that down by month",
        requested_metrics=["trips"],
        metric_definitions={m.name: m.expression for m in layer.metrics},
    )
    assert any("avg_duration_min" in err and "unrequested metric" in err.lower() for err in errors)

    alias_errors = check_conformance(
        "SELECT COUNT(*) AS rainy_days FROM trips",
        [],
        {},
        layer.table_columns(),
        question="How many trips started on rainy days?",
        requested_metrics=["trips"],
        metric_definitions={m.name: m.expression for m in layer.metrics},
    )
    assert not any("unrequested metric" in err.lower() for err in alias_errors)

    scalar_errors = check_conformance(
        "SELECT COUNT(*) AS n FROM trips WHERE CAST(started_at AS DATE) = "
        "(SELECT date FROM weather_daily ORDER BY precip_mm DESC LIMIT 1)",
        [],
        {},
        layer.table_columns(),
        question="How many trips started on the rainiest day?",
        requested_metrics=["trips"],
        metric_definitions={m.name: m.expression for m in layer.metrics},
        needed_tables={"trips", "weather_daily"},
    )
    assert not any("unrequested metric" in err.lower() for err in scalar_errors)

    union_res = validate_sql(
        "SELECT station_id FROM stations UNION ALL SELECT start_station_id AS station_id FROM trips",
        layer.table_names(),
        settings.max_rows,
        layer.table_columns(),
    )
    assert union_res.ok, union_res.errors

    # Carry-forward ignores hallucinated delta/parsed metrics not mentioned by user.
    last_request = {
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {},
        "time_range": "2025",
        "time_constraints": [],
        "time_grain": None,
        "entity_role": "start",
    }
    merged = _merge_followup(
        last_request,
        FollowUpDelta(metrics=["trips", "avg_duration_min"], time_grain="month"),
        "now break that down by month",
        UnderstandResult(intent="data", metrics=["avg_duration_min"]),
        layer,
    )
    assert merged["metrics"] == ["trips"]
    assert merged["time_grain"] == "month"

    avg_merged = _merge_followup(
        last_request,
        FollowUpDelta(metrics=["avg_trips_per_day"], time_grain="day"),
        "Same but show average trips per day.",
        UnderstandResult(intent="data", metrics=["avg_trips_per_day"]),
        layer,
    )
    assert avg_merged["metrics"] == ["avg_trips_per_day"]
    assert avg_merged["time_grain"] is None

    hallucinated = nodes._ground_metrics(
        UnderstandResult(intent="data", metrics=["trips"], time_range="2020"),
        "How many trips used station s001 as their start station?",
        layer,
    )
    assert hallucinated.time_range is None
    kept_time = nodes._ground_metrics(
        UnderstandResult(intent="data", metrics=["trips"], time_range="2024"),
        "How many trips in 2024?",
        layer,
    )
    assert kept_time.time_range == "2024"

    ordering_fixed = nodes._fix_ordering_sql(
        "SELECT s.station_name AS most_trips FROM trips t "
        "JOIN stations s ON t.start_station_id = s.station_id "
        "WHERE t.started_at >= '2025-01-01' AND t.started_at < '2026-01-01' "
        "GROUP BY s.station_name ORDER BY COUNT(*) DESC LIMIT 1",
        ["Dimension breakdown must ORDER BY the metric aggregate descending"],
        "Which start station had the most trips in 2025?",
        layer,
    )
    assert "COUNT(*) AS trips" in ordering_fixed
    assert validate_sql(
        ordering_fixed, layer.table_names(), settings.max_rows, layer.table_columns()
    ).ok


def test_b2_ordering_conformance_enforces_time_asc_and_dimension_metric_desc():
    layer = load_semantic_layer(settings.semantic_layer)
    tcols = layer.table_columns()
    mdefs = {m.name: m.expression for m in layer.metrics}

    time_constraints = [
        {
            "kind": "time_breakdown",
            "table": "trips",
            "column": "started_at",
            "grain": "month",
            "label": "time_grain=month",
        }
    ]
    time_desc = (
        "SELECT date_trunc('month', started_at) AS month, COUNT(*) AS trips "
        "FROM trips GROUP BY 1 ORDER BY month DESC"
    )
    assert check_conformance(
        time_desc,
        time_constraints,
        {},
        tcols,
        question="trips per month",
        requested_metrics=["trips"],
        metric_definitions=mdefs,
    )
    time_asc = (
        "SELECT date_trunc('month', started_at) AS month, COUNT(*) AS trips "
        "FROM trips GROUP BY 1 ORDER BY month ASC"
    )
    assert (
        check_conformance(
            time_asc,
            time_constraints,
            {},
            tcols,
            question="trips per month",
            requested_metrics=["trips"],
            metric_definitions=mdefs,
        )
        == []
    )

    dim_constraints = [
        {
            "kind": "breakdown",
            "table": "trips",
            "column": "user_type",
            "label": "group_by=trips.user_type",
        }
    ]
    dim_missing_order = (
        "SELECT user_type, COUNT(*) AS trips FROM trips GROUP BY user_type"
    )
    assert check_conformance(
        dim_missing_order,
        dim_constraints,
        {},
        tcols,
        question="trips by user type",
        requested_metrics=["trips"],
        metric_definitions=mdefs,
    )
    dim_wrong_asc = (
        "SELECT user_type, COUNT(*) AS trips FROM trips GROUP BY user_type ORDER BY trips ASC"
    )
    assert check_conformance(
        dim_wrong_asc,
        dim_constraints,
        {},
        tcols,
        question="trips by user type",
        requested_metrics=["trips"],
        metric_definitions=mdefs,
    )
    dim_desc = (
        "SELECT user_type, COUNT(*) AS trips FROM trips GROUP BY user_type ORDER BY trips DESC"
    )
    assert (
        check_conformance(
            dim_desc,
            dim_constraints,
            {},
            tcols,
            question="trips by user type",
            requested_metrics=["trips"],
            metric_definitions=mdefs,
        )
        == []
    )
    # Ascending cue is honored when user explicitly asks for lowest/ascending.
    assert (
        check_conformance(
            dim_wrong_asc,
            dim_constraints,
            {},
            tcols,
            question="trips by user type ascending",
            requested_metrics=["trips"],
            metric_definitions=mdefs,
        )
        == []
    )


def test_b3_b4_display_formatting_and_code_only_answers(fake_llm):
    fake = fake_llm({"respond": "Should never be called."})
    state = {
        "question": "How many trips in 2025?",
        "parsed": {"metrics": ["trips"]},
        "required_constraints": [
            {
                "kind": "time",
                "table": "trips",
                "column": "started_at",
                "start": "2025-01-01",
                "end": "2026-01-01",
                "label": "2025",
            }
        ],
        "result": [{"trips": 152272}],
        "sql": "SELECT COUNT(*) AS trips FROM trips",
        "intent": "data",
    }
    single_out = respond(state)
    assert single_out["answer"].startswith("There were 152,272 trips in 2025.")
    assert single_out["display_rows"] == [{"trips": "152,272"}]
    assert fake.calls == []

    rows = [
        {"month": datetime(2025, 1, 1, 0, 0), "trips": 7390, "avg_duration_min": 12.3456},
        {"month": datetime(2025, 7, 1, 0, 0), "trips": 19599, "avg_duration_min": 18.9},
        {"day": datetime(2025, 7, 4, 0, 0), "year": 2025, "hour": 17},
    ]
    display = _display_rows(rows[:2], {
        "parsed": {"metrics": ["trips", "avg_duration_min"]},
        "required_constraints": [{"kind": "time_breakdown", "grain": "month", "column": "started_at"}],
    })
    assert display == [
        {"month": "2025-01", "trips": "7,390", "avg_duration_min": "12.35"},
        {"month": "2025-07", "trips": "19,599", "avg_duration_min": "18.90"},
    ]
    extra = _display_rows([rows[2]], {"required_constraints": []})
    assert extra == [{"day": "2025-07-04", "year": "2025", "hour": "17"}]

    multi_out = respond(
        {
            "question": "Trips by month in 2025?",
            "parsed": {"metrics": ["trips"]},
            "required_constraints": [
                {"kind": "time_breakdown", "grain": "month", "column": "started_at"}
            ],
            "result": [
                {"month": datetime(2025, 1, 1, 0, 0), "trips": 7390},
                {"month": datetime(2025, 7, 1, 0, 0), "trips": 19599},
            ],
            "sql": "SELECT DATE_TRUNC('MONTH', started_at) AS month, COUNT(*) AS trips FROM trips GROUP BY 1 ORDER BY month ASC",
            "intent": "data",
        }
    )
    assert "Highest trips: 2025-07 (19,599 trips); lowest trips: 2025-01 (7,390 trips)." in multi_out["answer"]
    assert "00:00:00" not in multi_out["answer"]
    assert fake.calls == []


def test_b5_receipts_record_deterministic_and_llm_repairs(fake_llm, demo_paths, monkeypatch):
    monkeypatch.setattr(
        "verity.agent.nodes.settings",
        replace(settings, db_path=str(demo_paths[0]), sql_builder_enabled=False),
    )
    # Deterministic fix happens before LLM repair and records rule name + before/after.
    v_out = validate(
        {
            "question": "How many member trips?",
            "parsed": {"metrics": ["trips"]},
            "sql_raw": "SELECT COUNT(*) AS trips FROM trips WHERE user_types = 'member'",
        }
    )
    assert v_out["validation_errors"] == []
    assert "SELECT * FROM (" not in v_out["sql"]
    assert "LIMIT 1000" in v_out["executed_sql"]
    assert v_out["row_cap"] == 1000
    assert v_out["sql_path"] == "repaired"
    assert any(
        r["rule"] == "unknown_column_typo" and "user_types" in r["before"] and "user_type" in r["after"]
        for r in v_out["repairs"]
    )

    # LLM repair records rule="llm" with before/after SQL.
    fake_llm({"repair": "SELECT COUNT(*) AS trips FROM trips"})
    r_out = repair(
        {
            "question": "How many trips?",
            "parsed": {"metrics": ["trips"]},
            "sql_raw": "SELECT COUNT(*) AS trips FROM no_such_table",
            "validation_errors": ["unknown or disallowed table: no_such_table"],
            "attempts": 0,
            "repairs": [],
        }
    )
    assert r_out["sql_path"] == "repaired"
    assert any(
        r["rule"] == "llm"
        and "no_such_table" in r["before"]
        and "FROM trips" in r["after"]
        for r in r_out["repairs"]
    )


def test_c_question_budget_stops_llm_and_repair_and_eval_reports_percentiles(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "verity.agent.nodes.settings",
        replace(
            settings,
            db_path=str(demo_paths[0]),
            question_budget_s=0.05,
            sql_builder_enabled=False,
        ),
    )
    fake = fake_llm({"generate_sql": "SELECT 1", "repair": "SELECT 1"})
    expired_start = time.monotonic() - 10.0

    gen_out = generate_sql(
        {
            "question": "How many trips?",
            "parsed": {"metrics": ["trips"]},
            "question_started_at": expired_start,
        }
    )
    assert gen_out["budget_exceeded"] is True
    assert fake.calls == []

    rep_out = repair(
        {
            "question": "How many trips?",
            "parsed": {"metrics": ["trips"]},
            "sql_raw": "SELECT * FROM nope",
            "validation_errors": ["unknown table: nope"],
            "question_started_at": expired_start,
        }
    )
    assert rep_out["budget_exceeded"] is True
    assert rep_out["repair_stopped"] is True
    assert fake.calls == []

    assert routing.route_after_understand({"intent": "data", "budget_exceeded": True}) == "respond"
    assert routing.route_after_validate({"validation_errors": ["x"], "budget_exceeded": True}) == "respond"
    assert routing.route_after_execute({"db_error": "boom", "budget_exceeded": True}) == "respond"

    resp_out = respond({"budget_exceeded": True})
    assert "budget" in resp_out["answer"].lower()

    # Eval report includes p50_latency_s, p90_latency_s, sql_path_counts, and builder_share.
    run_eval = _load_run_eval()
    layer = load_semantic_layer(settings.semantic_layer)
    items = [
        {
            "id": f"q-{i}",
            "question": "How many trips?",
            "difficulty": "simple",
            "gold_sql": "SELECT COUNT(*) AS n FROM trips",
            "expect": "answer",
        }
        for i in range(5)
    ]
    latencies = [1.0, 2.0, 3.0, 4.0, 10.0]
    idx = {"i": 0}

    def solve(item, layer, con):
        i = idx["i"]
        idx["i"] += 1
        return {
            "kind": "answer",
            "sql": item["gold_sql"],
            "sql_path": "builder" if i < 3 else "llm",
            "valid_sql": True,
            "rows": [{"n": 305260}],
            "latency_s": latencies[i],
        }

    report = run_eval.evaluate(
        items,
        solve,
        system="graph",
        layer=layer,
        db_path=str(demo_paths[0]),
        out_dir=tmp_path,
    )
    assert report["p50_latency_s"] == 3.0
    assert report["p90_latency_s"] == 7.6
    assert report["sql_path_counts"] == {"builder": 3, "llm": 2}
    assert report["builder_share"] == 0.6


def test_d_builder_matches_gold_on_dev_subset_and_returns_none_for_unsupported(demo_paths):
    layer = load_semantic_layer(settings.semantic_layer)
    index = build_entity_index(layer, str(demo_paths[0]))
    items = {it["id"]: it for it in yaml.safe_load(DEV_GOLDEN.read_text(encoding="utf-8"))}
    run_eval = _load_run_eval()
    con = connect_readonly(str(demo_paths[0]))

    expressible = [
        ("bs-001", {"metrics": ["trips"]}, {}),
        ("bs-002", {"metrics": ["trips"]}, {}),
        ("bs-003", {"metrics": ["station_count"]}, {}),
        ("bs-005", {"metrics": ["trips"]}, {}),
        ("bs-006", {"metrics": ["max_capacity"]}, {}),
        ("bs-009", {"metrics": ["avg_duration_min"]}, {}),
        ("bs-011", {"metrics": ["trips"]}, {"station": "W 34 St & 8 Ave"}),
        ("bs-013", {"metrics": ["trips"]}, {}),
        ("bs-016", {"metrics": ["trips"]}, {}),
            ("bs-021", {"metrics": ["avg_duration_min", "rainy_days", "trips"]}, {}),
            ("bs-022", {"metrics": ["trips"]}, {}),
            ("bs-023", {"metrics": ["avg_duration_min"]}, {}),
            ("bs-026", {"metrics": ["total_capacity", "trips"]}, {}),
            ("bs-029", {"metrics": ["max_capacity", "avg_duration_min", "trips"]}, {}),
        ]
    try:
        for qid, req, ents in expressible:
            it = items[qid]
            _, constraints, _ = resolve_constraints(
                it["question"],
                ents,
                layer,
                index,
                parsed=req,
                db_path=str(demo_paths[0]),
            )
            sql = build_sql(layer, req, constraints, question=it["question"])
            assert sql is not None, f"expected builder SQL for {qid}"
            v = validate_sql(sql, layer.table_names(), settings.max_rows, layer.table_columns())
            assert v.ok, f"builder SQL failed validation for {qid}: {v.errors}"
            got = execute_readonly(con, v.sql)
            gv = validate_sql(it["gold_sql"], layer.table_names(), settings.max_rows, layer.table_columns())
            gold = execute_readonly(con, gv.sql)
            assert run_eval.rows_match(got, gold), f"mismatch on {qid}: {sql}"

        followups = {
            it["id"]: it
            for it in yaml.safe_load(
                (ROOT / "evals" / "golden" / "followups.yaml").read_text(encoding="utf-8")
            )
        }
        fu008 = followups["fu-008"]
        _, constraints, _ = resolve_constraints(
            "How many trips were taken in 2025?",
            {},
            layer,
            index,
            parsed={"metrics": ["avg_trips_per_day"]},
            db_path=str(demo_paths[0]),
        )
        sql = build_sql(
            layer,
            {"metrics": ["avg_trips_per_day"]},
            constraints,
            question="Show avg_trips_per_day for 2025",
        )
        assert sql is not None
        v = validate_sql(sql, layer.table_names(), settings.max_rows, layer.table_columns())
        got = execute_readonly(con, v.sql)
        gv = validate_sql(
            fu008["gold_sql"], layer.table_names(), settings.max_rows, layer.table_columns()
        )
        gold = execute_readonly(con, gv.sql)
        assert run_eval.rows_match(got, gold)
    finally:
        con.close()

    # Unsupported constructs return None.
    layer = load_semantic_layer(settings.semantic_layer)
    assert not nodes._has_unknown_breakdown(
        "By what percentage did trips starting at W 34 St & 8 Ave change during "
        "May 5-18, 2025 compared with the previous 14 days (April 21 - May 4, 2025)?",
        layer,
        UnderstandResult(intent="data", metrics=["trips"]),
    )
    assert nodes._has_unknown_breakdown(
        "Show trips by area.",
        layer,
        UnderstandResult(intent="data", metrics=["trips"]),
    )
    assert build_sql(layer, {"metrics": ["trips", "station_count", "rainy_days"]}, []) is None
    assert (
        build_sql(
            layer,
            {"metrics": ["trips"]},
            [
                {"kind": "breakdown", "table": "trips", "column": "user_type"},
                {"kind": "time_breakdown", "table": "trips", "column": "started_at", "grain": "month"},
            ],
        )
        is None
    )
    assert build_sql(layer, {"metrics": ["trips"]}, [{"kind": "unknown_kind"}]) is None
    assert (
        build_sql(
            layer,
            {"metrics": ["trips"]},
            [],
            question="What was the percentage change in total trips from 2024 to 2025?",
        )
        is None
    )
    assert (
        build_sql(
            layer,
            {"metrics": ["trips"]},
            [],
            question="How many trips started on days with more than 5 mm of precipitation?",
        )
        is None
    )
    assert (
        build_sql(
            layer,
            {"metrics": ["trips"]},
            [],
            question="How many trips started on the rainiest day of 2024?",
        )
        is None
    )
    assert (
        build_sql(
            layer,
            {"metrics": ["trips"]},
            [],
            question="How many trips started and ended in the same neighborhood?",
        )
        is None
    )
    assert (
        build_sql(
            layer,
            {"metrics": ["trips"]},
            [
                {
                    "kind": "time",
                    "table": "trips",
                    "column": "started_at",
                    "start": "2025-05-05",
                    "end": "2025-05-19",
                },
                {
                    "kind": "time",
                    "table": "trips",
                    "column": "started_at",
                    "start": "2025-04-21",
                    "end": "2025-05-05",
                },
            ],
            question="Trips in two windows",
        )
        is None
    )
    # Period template is env-gated and uses only resolved windows.
    from dataclasses import replace

    import verity.sql.builder as sql_builder

    two_windows = [
        {
            "kind": "time",
            "table": "trips",
            "column": "started_at",
            "start": "2025-05-05",
            "end": "2025-05-19",
        },
        {
            "kind": "time",
            "table": "trips",
            "column": "started_at",
            "start": "2025-04-21",
            "end": "2025-05-05",
        },
    ]
    entity_station = [
        {
            "kind": "entity",
            "table": "stations",
            "column": "station_name",
            "value": "W 34 St & 8 Ave",
        }
    ]
    question = (
        "By what percentage did trips starting at W 34 St & 8 Ave change during "
        "May 5-18, 2025 compared with the previous 14 days (April 21 - May 4, 2025)?"
    )
    build_constraints = two_windows + entity_station
    assert build_sql(layer, {"metrics": ["trips"]}, build_constraints, question=question) is None
    original_settings = sql_builder.settings
    sql_builder.settings = replace(original_settings, period_template_enabled=True)
    try:
        sql = build_sql(layer, {"metrics": ["trips"]}, build_constraints, question=question)
        assert sql is not None
        assert "abs_change" in sql and "pct_change" in sql
        assert build_sql(
            layer,
            {"metrics": ["trips"]},
            build_constraints,
            question="Trips in two windows",
        ) is not None
        con = connect_readonly(demo_paths[0])
        try:
            validated = validate_sql(
                sql, layer.table_names(), settings.max_rows, layer.table_columns()
            )
            assert validated.ok, validated.errors
            got = execute_readonly(con, validated.sql)
            gold = execute_readonly(
                con,
                "WITH counts AS ("
                " SELECT COUNT(*) FILTER (WHERE t.started_at >= '2025-05-05' "
                "AND t.started_at < '2025-05-19') AS during_window, "
                "COUNT(*) FILTER (WHERE t.started_at >= '2025-04-21' "
                "AND t.started_at < '2025-05-05') AS prior_window "
                "FROM trips t JOIN stations s ON t.start_station_id = s.station_id "
                "WHERE s.station_name = 'W 34 St & 8 Ave') "
                "SELECT (during_window - prior_window) * 100.0 / prior_window AS pct_change "
                "FROM counts",
            )
            assert run_eval.rows_match(got, gold)
            breakdown = build_sql(
                layer,
                {"metrics": ["trips"]},
                build_constraints
                + [
                    {
                        "kind": "breakdown",
                        "table": "stations",
                        "column": "neighborhood",
                    }
                ],
                question=question,
            )
            assert breakdown is not None
            bv = validate_sql(
                breakdown, layer.table_names(), settings.max_rows, layer.table_columns()
            )
            assert bv.ok, bv.errors
            rows = execute_readonly(con, bv.sql)
            assert rows and {
                "neighborhood",
                "current_value",
                "previous_value",
                "abs_change",
                "pct_change",
            }.issubset(rows[0])
        finally:
            con.close()
    finally:
        sql_builder.settings = original_settings

    # Silence unused import warning for nodes module used for direct inspection if needed.
    assert nodes.settings is not None

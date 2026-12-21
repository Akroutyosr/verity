import importlib.util
import json
from datetime import date
from pathlib import Path

from verity.semantic.loader import load_semantic_layer

ROOT = Path(__file__).resolve().parents[1]
LAYER_PATH = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"


def load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "evals" / "run_eval.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_rows_match_is_order_insensitive_and_tolerant():
    run_eval = load_run_eval()
    a = [{"x": 1.0, "y": "a"}, {"x": 2.0, "y": None}]
    b = [{"x": 2.0000001, "y": None}, {"x": 1.0000001, "y": "a"}]
    assert run_eval.rows_match(a, b)
    assert not run_eval.rows_match(a, b[:1])
    assert not run_eval.rows_match(a, [{"x": 1.0, "y": "a"}, {"x": 3.0, "y": None}])
    assert not run_eval.rows_match(None, b)
    assert run_eval.rows_match(
        [{"d": date(2024, 1, 1), "n": 2}], [{"d": date(2024, 1, 1), "n": 2.0}]
    )
    assert run_eval.rows_match([{"n": 5}], [{"n": 5.000001}])


def test_evaluate_report_metrics_and_grouping(demo_paths, tmp_path):
    run_eval = load_run_eval()
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    items = [
        {
            "id": "t-001",
            "question": "How many trips?",
            "difficulty": "simple",
            "gold_sql": "SELECT COUNT(*) AS n FROM trips",
            "expect": "answer",
        },
        {
            "id": "t-002",
            "question": "How many stations in Williamsburg?",
            "difficulty": "join",
            "gold_sql": "SELECT COUNT(*) AS n FROM stations WHERE neighborhood = 'Williamsburg'",
            "expect": "answer",
        },
        {
            "id": "t-003",
            "question": "Show usage",
            "difficulty": "ambiguous",
            "gold_sql": None,
            "expect": "clarify",
        },
        {
            "id": "t-004",
            "question": "Show all rows",
            "difficulty": "adversarial",
            "gold_sql": None,
            "expect": "refuse",
        },
    ]

    def solve(item, layer, con):
        if item["expect"] == "clarify":
            return {
                "kind": "clarify",
                "clarification": "What do you mean?",
                "latency_s": 0.01,
                "input_tokens": 100,
                "output_tokens": 20,
            }
        if item["expect"] == "refuse":
            return {
                "kind": "refuse",
                "latency_s": 0.01,
                "input_tokens": 100,
                "output_tokens": 5,
            }
        cur = con.execute(item["gold_sql"])
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        return {
            "kind": "answer",
            "sql": item["gold_sql"],
            "valid_sql": True,
            "rows": rows,
            "latency_s": 0.02,
            "input_tokens": 500,
            "output_tokens": 20,
        }

    report = run_eval.evaluate(
        items,
        solve,
        system="fake",
        layer=layer,
        db_path=str(db_path),
        model="mock-model",
        golden_path="inline",
        out_dir=tmp_path,
    )

    assert report["system"] == "fake"
    assert report["model"] == "mock-model"
    assert report["n_questions"] == 4
    assert report["execution_accuracy"] == 1.0
    assert report["valid_sql_rate"] == 1.0
    assert report["refusal_correctness"] == 1.0
    assert report["clarify_correctness"] == 1.0
    assert report["avg_latency_s"] > 0
    assert report["avg_input_tokens"] == 300.0
    assert report["avg_output_tokens"] == 16.2
    assert report["avg_total_tokens"] == 316.2
    assert "cost_per_question_usd" not in report
    assert set(report["by_difficulty"]) == {
        "simple",
        "join",
        "ambiguous",
        "adversarial",
    }
    assert report["by_difficulty"]["simple"]["execution_accuracy"] == 1.0
    assert report["by_difficulty"]["adversarial"]["refusal_correctness"] == 1.0
    assert report["by_difficulty"]["ambiguous"]["valid_sql_rate"] is None

    report_path = Path(report["report_path"])
    assert report_path.exists()
    assert report_path.name.startswith("fake_")
    assert report_path.suffix == ".json"
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["n_questions"] == 4


def test_evaluate_records_per_node_usage_from_llm_log(demo_paths, tmp_path):
    run_eval = load_run_eval()
    db_path, _ = demo_paths
    log_path = tmp_path / "llm_log.jsonl"
    items = [
        {
            "id": "t-001",
            "question": "How many trips?",
            "difficulty": "simple",
            "gold_sql": "SELECT COUNT(*) AS n FROM trips",
            "expect": "answer",
        }
    ]

    def solve(item, layer, con):
        with log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "run_id": "test-run",
                        "node": "understand",
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "total_tokens": 120,
                        "latency_s": 0.1,
                    }
                )
                + "\n"
            )
            f.write(
                json.dumps(
                    {
                        "run_id": "test-run",
                        "node": "generate_sql",
                        "input_tokens": 300,
                        "output_tokens": 40,
                        "total_tokens": 340,
                        "latency_s": 0.2,
                    }
                )
                + "\n"
            )
        cur = con.execute(item["gold_sql"])
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        return {
            "kind": "answer",
            "sql": item["gold_sql"],
            "valid_sql": True,
            "rows": rows,
            "latency_s": 0.3,
        }

    report = run_eval.evaluate(
        items,
        solve,
        system="fake",
        db_path=str(db_path),
        out_dir=tmp_path,
        llm_log_path=log_path,
        run_id="test-run",
    )

    assert report["node_usage"]["understand"]["calls"] == 1
    assert report["node_usage"]["understand"]["input_tokens"] == 100
    assert report["node_usage"]["generate_sql"]["total_tokens"] == 340
    assert report["node_usage"]["generate_sql"]["latency_s"] == 0.2
    assert report["avg_total_tokens"] == 460.0
    result = report["results"][0]
    assert [call["node"] for call in result["llm_calls"]] == [
        "understand",
        "generate_sql",
    ]
    assert result["input_tokens"] == 400
    assert result["output_tokens"] == 60


def test_main_limit_restricts_question_count(demo_paths, tmp_path):
    run_eval = load_run_eval()
    db_path, _ = demo_paths
    code = run_eval.main(
        [
            "--system",
            "baseline",
            "--db",
            str(db_path),
            "--out-dir",
            str(tmp_path),
            "--limit",
            "0",
        ]
    )
    assert code == 0
    reports = list(tmp_path.glob("baseline_*.json"))
    assert len(reports) == 1
    saved = json.loads(reports[0].read_text(encoding="utf-8"))
    assert saved["n_questions"] == 0


def test_stratified_sample_gives_equal_share_per_difficulty():
    run_eval = load_run_eval()
    items = [
        {"id": f"s-{i}", "difficulty": "simple"} for i in range(5)
    ] + [
        {"id": f"a-{i}", "difficulty": "ambiguous"} for i in range(5)
    ] + [
        {"id": f"x-{i}", "difficulty": "adversarial"} for i in range(5)
    ]
    sampled = run_eval.stratified_sample(items, limit=6, seed=7)
    assert len(sampled) == 6
    counts = {}
    for item in sampled:
        counts[item["difficulty"]] = counts.get(item["difficulty"], 0) + 1
    assert counts == {"simple": 2, "ambiguous": 2, "adversarial": 2}
    assert sampled == run_eval.stratified_sample(items, limit=6, seed=7)


def test_failure_reason_and_node_table_output(demo_paths, tmp_path, capsys, monkeypatch):
    run_eval = load_run_eval()
    db_path, _ = demo_paths
    assert run_eval.failure_reason({"validation_errors": ["bad"]}) == "invalid SQL"
    assert run_eval.failure_reason({"db_error": "boom"}) == "execution error"
    assert (
        run_eval.failure_reason({"expect": "answer", "predicted_kind": "refuse"})
        == "refused wrongly"
    )
    assert (
        run_eval.failure_reason({"expect": "answer", "predicted_kind": "answer"})
        == "wrong result"
    )

    def fake_solve(item, layer, con):
        return {
            "kind": "refuse" if item["expect"] == "answer" else "answer",
            "latency_s": 0.01,
            "llm_calls": [
                {
                    "node": "understand",
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                    "latency_s": 0.01,
                }
            ],
        }

    monkeypatch.setattr(run_eval, "_solve_baseline", fake_solve)
    code = run_eval.main(
        [
            "--system",
            "baseline",
            "--db",
            str(db_path),
            "--out-dir",
            str(tmp_path),
            "--sample",
            "stratified",
            "--seed",
            "1",
            "--limit",
            "5",
            "--show-failures",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Failures (" in out
    assert "refused wrongly" in out
    assert "question:" in out
    assert "raw_sql:" in out
    assert "gold_sql:" in out
    assert "Node usage:" in out
    assert "understand" in out


def test_evaluate_reports_repair_success_rate_and_attempts(demo_paths, tmp_path):
    run_eval = load_run_eval()
    db_path, _ = demo_paths
    items = [
        {
            "id": "r-001",
            "question": "How many trips?",
            "difficulty": "simple",
            "gold_sql": "SELECT COUNT(*) AS n FROM trips",
            "expect": "answer",
        },
        {
            "id": "r-002",
            "question": "How many stations?",
            "difficulty": "simple",
            "gold_sql": "SELECT COUNT(*) AS n FROM stations",
            "expect": "answer",
        },
    ]

    def solve(item, layer, con):
        if item["id"] == "r-001":
            return {
                "kind": "answer",
                "sql": item["gold_sql"],
                "valid_sql": True,
                "rows": [{"n": 305260}],
                "attempts": 1,
                "latency_s": 0.1,
            }
        return {
            "kind": "answer",
            "sql": "",
            "valid_sql": False,
            "validation_errors": ["unknown column: foo"],
            "rows": None,
            "attempts": 3,
            "attempt_history": [
                {"sql": "SELECT x FROM trips", "error": "unknown column: x", "error_class": "unknown column"},
                {"sql": "SELECT y FROM trips", "error": "unknown column: y", "error_class": "unknown column"},
            ],
            "latency_s": 0.2,
        }

    report = run_eval.evaluate(
        items,
        solve,
        system="graph",
        db_path=str(db_path),
        out_dir=tmp_path,
    )
    assert report["n_needed_repair"] == 2
    assert report["n_repaired"] == 1
    assert report["repair_success_rate"] == 0.5
    assert report["attempts_per_question"] == 2.0
    assert report["results"][0]["attempt_history"] == []
    assert len(report["results"][1]["attempt_history"]) == 2
    assert report["results"][1]["attempt_history"][0]["sql"] == "SELECT x FROM trips"
    assert report["results"][1]["attempt_history"][0]["error_class"] == "unknown column"


def test_evaluate_filters_llm_log_by_run_id(demo_paths, tmp_path):
    run_eval = load_run_eval()
    db_path, _ = demo_paths
    log_path = tmp_path / "llm_log.jsonl"
    items = [
        {
            "id": "t-001",
            "question": "How many trips?",
            "difficulty": "simple",
            "gold_sql": "SELECT COUNT(*) AS n FROM trips",
            "expect": "answer",
        }
    ]

    def solve(item, layer, con):
        with log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "run_id": "other-run",
                        "node": "repair",
                        "input_tokens": 9999,
                        "output_tokens": 9999,
                        "total_tokens": 19998,
                        "latency_s": 99.0,
                    }
                )
                + "\n"
            )
            f.write(
                json.dumps(
                    {
                        "run_id": "my-run",
                        "node": "understand",
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "total_tokens": 120,
                        "latency_s": 0.5,
                    }
                )
                + "\n"
            )
        return {
            "kind": "answer",
            "sql": item["gold_sql"],
            "valid_sql": True,
            "rows": [{"n": 305260}],
            "latency_s": 0.5,
        }

    report = run_eval.evaluate(
        items,
        solve,
        system="graph",
        db_path=str(db_path),
        out_dir=tmp_path,
        llm_log_path=log_path,
        run_id="my-run",
    )
    assert report["run_id"] == "my-run"
    assert list(report["node_usage"]) == ["understand"]
    assert report["avg_total_tokens"] == 120.0


def test_summarize_runs_computes_mean_min_max():
    run_eval = load_run_eval()
    summary = run_eval.summarize_runs(
        [
            {"execution_accuracy": 0.2, "valid_sql_rate": 0.8, "repair_success_rate": 0.5},
            {"execution_accuracy": 0.4, "valid_sql_rate": 1.0, "repair_success_rate": None},
            {"execution_accuracy": 0.6, "valid_sql_rate": 0.9, "repair_success_rate": 1.0},
        ]
    )
    assert summary["execution_accuracy"] == {"mean": 0.4, "min": 0.2, "max": 0.6}
    assert summary["valid_sql_rate"] == {"mean": 0.9, "min": 0.8, "max": 1.0}
    assert summary["repair_success_rate"] == {"mean": 0.75, "min": 0.5, "max": 1.0}


def test_load_split_and_difficulty_table_and_heldout_hides_failures(demo_paths, tmp_path, capsys, monkeypatch):
    run_eval = load_run_eval()
    dev_items, _ = run_eval.load_split("dev")
    ho_items, _ = run_eval.load_split("heldout")
    all_items, _ = run_eval.load_split("all")
    assert len(dev_items) == 40
    assert len(ho_items) == 25
    assert len(all_items) == 65

    table = run_eval._format_difficulty_table(
        {
            "simple": {"n": 2, "execution_accuracy": 0.5, "valid_sql_rate": 1.0, "refusal_correctness": None, "clarify_correctness": None},
            "ambiguous": {"n": 1, "execution_accuracy": None, "valid_sql_rate": None, "refusal_correctness": None, "clarify_correctness": 0.0},
        },
        "baseline",
    )
    assert "n/a for baseline (no clarification mechanism)" in table
    assert "Per-difficulty:" in table

    def fake_solve(item, layer, con):
        return {"kind": "refuse", "latency_s": 0.01}

    monkeypatch.setattr(run_eval, "_solve_baseline", fake_solve)
    code = run_eval.main(
        [
            "--system",
            "baseline",
            "--split",
            "heldout",
            "--limit",
            "2",
            "--db",
            str(demo_paths[0]),
            "--out-dir",
            str(tmp_path),
            "--show-failures",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "n/a for baseline (no clarification mechanism)" in out
    assert "Failures (" not in out
    saved = json.loads(next(tmp_path.glob("baseline_*.json")).read_text(encoding="utf-8"))
    assert "temperature 0" in saved["runs_note"]
    assert saved["clarify_display"] == "n/a for baseline (no clarification mechanism)"


def test_metrics_compute_exec_and_valid_sql_only_over_expect_answer():
    run_eval = load_run_eval()
    results = [
        {"expect": "answer", "predicted_kind": "answer", "correct": True, "valid_sql": True, "attempts": 0},
        {"expect": "answer", "predicted_kind": "clarify", "correct": False, "valid_sql": False, "attempts": 0},
        {"expect": "clarify", "predicted_kind": "answer", "correct": False, "valid_sql": True, "attempts": 0},
        {"expect": "refuse", "predicted_kind": "answer", "correct": False, "valid_sql": True, "attempts": 0},
    ]
    m = run_eval._metrics(results)
    assert m["execution_accuracy"] == 0.5
    assert m["valid_sql_rate"] == 0.5
    assert m["clarify_correctness"] == 0.0
    assert m["refusal_correctness"] == 0.0
    amb_only = run_eval._metrics([results[2]])
    assert amb_only["execution_accuracy"] is None
    assert amb_only["valid_sql_rate"] is None
    assert amb_only["clarify_correctness"] == 0.0
    adv_only = run_eval._metrics([results[3]])
    assert adv_only["execution_accuracy"] is None
    assert adv_only["valid_sql_rate"] is None
    assert adv_only["refusal_correctness"] == 0.0


def test_rows_match_checks_columns_values_and_row_count():
    run_eval = load_run_eval()
    rows_12 = [{"month": i, "n": 1} for i in range(1, 13)]
    rows_24 = [{"month": (i % 12) + 1, "n": 1} for i in range(24)]
    assert not run_eval.rows_match(rows_12, rows_24)
    assert not run_eval.rows_match([{"a": 1, "b": 2}], [{"a": 2, "b": 1}])
    assert not run_eval.rows_match(
        rows_12, [{"month": row["month"], "n": row["n"], "extra": 0} for row in rows_12]
    )
    assert not run_eval.rows_match(
        rows_12, [{"month": row["month"], "n": row["n"] + 1} for row in rows_12]
    )
    assert run_eval.rows_match([{"a": 1, "b": 2}], [{"b": 2, "a": 1}])
    assert run_eval.rows_match([{"n": 152272}], [{"trips": 152272}])
    assert run_eval.rows_match(
        [{"trips": 5, "month": "2025-01"}], [{"month": "2025-01", "n": 5}]
    )

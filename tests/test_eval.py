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


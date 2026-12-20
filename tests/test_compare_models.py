import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "scripts" / "compare_models.py"
    spec = importlib.util.spec_from_file_location("compare_models", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(label: str, split: str = "dev", n: int = 2) -> dict:
    return {
        "system": "graph",
        "split": split,
        "model": label,
        "n": n,
        "n_questions": n,
        "results": [{} for _ in range(n)],
        "execution_accuracy": 0.5,
        "valid_sql_rate": 0.75,
        "repair_success_rate": 0.0,
        "attempts_per_question": 1.1,
        "avg_latency_s": 2.5,
        "avg_total_tokens": 100.0,
        "by_difficulty": {
            "simple": {
                "n": 2,
                "execution_accuracy": 0.5,
                "valid_sql_rate": 0.75,
                "repair_success_rate": 0.0,
                "attempts_per_question": 1.1,
                "avg_latency_s": 2.5,
                "avg_total_tokens": 100.0,
            }
        },
    }


def test_find_latest_valid_dev_report(tmp_path):
    mod = _load_module()
    label = "fast=fast,strong=strong"
    (tmp_path / "graph_20261220T100000Z.json").write_text(json.dumps(_report(label)))
    (tmp_path / "graph_20261220T110000Z.json").write_text(json.dumps(_report(label, n=3)))
    (tmp_path / "graph_20261221T100000Z.json").write_text(json.dumps(_report(label, split="heldout")))
    (tmp_path / "graph_20261222T100000Z.json").write_text("{not json")
    latest = tmp_path / "graph_20261223T100000Z.json"
    latest.write_text(json.dumps(_report(label)))
    assert mod.find_latest_dev_report(tmp_path, "fast", "strong", 2) == latest
    assert mod.find_latest_dev_report(tmp_path, "fast", "other", 2) is None


def test_compare_models_markdown_includes_per_difficulty_and_status():
    mod = _load_module()
    rows = [{**_report("fast=fast,strong=strong"), "model": "strong", "reused": True}]
    text = mod._format_markdown(rows, ["missing"], "fast", 2)
    assert "reused existing dev report" in text
    assert "Per-Difficulty Metrics" in text
    assert "| simple | 2 | 0.5000 | 0.7500 |" in text
    assert "skipped (not pulled)" in text
    assert "missing" in text


def test_stop_model_calls_ollama_stop(monkeypatch):
    mod = _load_module()
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return type("R", (), {"stdout": "", "stderr": ""})()

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    mod.stop_model("phi4-mini")
    assert calls == [["ollama", "stop", "phi4-mini"]]


def test_recompute_metrics_uses_answer_only_valid_sql():
    mod = _load_module()
    report = {
        "valid_sql_rate": 0.99,
        "results": [
            {"expect": "answer", "correct": True, "valid_sql": True, "difficulty": "simple"},
            {"expect": "answer", "correct": False, "valid_sql": True, "difficulty": "simple"},
            {"expect": "answer", "correct": False, "valid_sql": False, "difficulty": "simple"},
            {
                "expect": "refuse",
                "correct": True,
                "valid_sql": True,
                "difficulty": "adversarial",
            },
        ],
    }
    refreshed = mod._recompute_metrics(report)
    assert refreshed["valid_sql_rate"] == 0.6667
    assert refreshed["execution_accuracy"] == 0.3333
    assert refreshed["by_difficulty"]["simple"]["valid_sql_rate"] == 0.6667

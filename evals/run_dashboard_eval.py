"""Run the code-first dashboard dev eval (10 representative phrasings per dataset).

Usage:
    VERITY_DATASET=bikeshare python evals/run_dashboard_eval.py
    VERITY_DATASET=luxury python evals/run_dashboard_eval.py

Writes evals/reports/dashboard_<dataset>_<timestamp>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "evals"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_eval import _aggregate_node_usage, _percentile, _read_new_llm_calls

from verity.agent.runner import pending_interrupt, run_question
from verity.config import settings
from verity.dashboard.spec import DashboardSpec, validate_spec_metrics
from verity.llm import DEFAULT_LOG_PATH, reset_run_id, set_run_id
from verity.semantic.loader import load_semantic_layer

DASHBOARD_QUESTIONS: dict[str, list[dict[str, Any]]] = {
    "bikeshare": [
        {"question": "Show me a dashboard overview of trips in 2025.", "style": "overview"},
        {"question": "How are we doing on trips in 2025?", "style": "overview"},
        {"question": "Show me bike usage performance in 2025.", "style": "overview"},
        {"question": "Monitor trips in April 2025.", "style": "monitor"},
        {"question": "Compare trips by user type in 2024 vs 2025.", "style": "compare"},
        {"question": "Compare trips in 2024 vs 2025.", "style": "compare"},
        {
            "question": "Why did trips drop in May 5-18, 2025?",
            "style": "diagnose",
            "expected_top_driver": "W 34 St & 8 Ave",
        },
        {"question": "What drove trips by neighborhood in May 2025?", "style": "diagnose"},
        {"question": "Why did total trips drop in 2024?", "style": "diagnose"},
        {"question": "What should we do about trips in 2025?", "style": "diagnose"},
    ],
    "luxury": [
        {"question": "Show me a dashboard overview of net revenue in 2025.", "style": "overview"},
        {"question": "How are we doing on net revenue in 2025?", "style": "overview"},
        {"question": "Show me sales performance in 2025.", "style": "overview"},
        {"question": "Monitor net revenue in July 2025.", "style": "monitor"},
        {"question": "Compare net revenue by region in 2024 vs 2025.", "style": "compare"},
        {"question": "Compare net revenue in 2024 vs 2025.", "style": "compare"},
        {
            "question": "Why did net revenue drop in Dubai in July-August 2025?",
            "style": "diagnose",
        },
        {
            "question": "Why did net revenue drop in July-August 2025?",
            "style": "diagnose",
            "expected_top_driver": "Dubai",
        },
        {"question": "What drove net revenue by category in 2025?", "style": "diagnose"},
        {"question": "Why did net revenue drop in 2025?", "style": "diagnose"},
        {"question": "What should we do about net revenue in 2025?", "style": "diagnose"},
    ],
}


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=settings.dataset, choices=sorted(DASHBOARD_QUESTIONS))
    parser.add_argument("--out-dir", default=str(ROOT / "evals" / "reports"))
    parser.add_argument("--label", default="step7a")
    args = parser.parse_args()
    dataset = args.dataset
    if dataset != settings.dataset:
        raise SystemExit(
            f"settings.dataset is {settings.dataset!r}; run with VERITY_DATASET={dataset}"
        )

    layer = load_semantic_layer(settings.semantic_layer)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"dashboard_{dataset}_{timestamp}_{uuid.uuid4().hex[:8]}"
    token = set_run_id(run_id)
    log_offset = DEFAULT_LOG_PATH.stat().st_size if DEFAULT_LOG_PATH.exists() else 0

    details: list[dict[str, Any]] = []
    progress_path = ROOT / "evals" / "reports" / f".dashboard_{dataset}_progress.txt"
    with tempfile.TemporaryDirectory(prefix="verity_dashboard_eval_") as tmp_dir:
        checkpoint = str(Path(tmp_dir) / "checkpoints.sqlite")
        try:
            for index, item in enumerate(DASHBOARD_QUESTIONS[dataset], start=1):
                progress_path.write_text(
                    f"{index}/{len(DASHBOARD_QUESTIONS[dataset])} {item['question']}\n",
                    encoding="utf-8",
                )
                thread_id = f"dashboard-{uuid.uuid4().hex}"
                started = time.perf_counter()
                state = run_question(item["question"], thread_id, checkpoint_path=checkpoint)
                elapsed = round(time.perf_counter() - started, 4)
                spec = state.get("dashboard_spec")
                valid = False
                error = state.get("dashboard_error")
                panels: list[dict[str, Any]] = []
                if isinstance(spec, dict):
                    try:
                        parsed_spec = DashboardSpec.model_validate(spec)
                        validate_spec_metrics(parsed_spec, layer)
                        valid = True
                        panels = parsed_spec.model_dump()["panels"]
                    except Exception as exc:  # noqa: BLE001 - report invalid specs
                        error = str(exc)
                expected_driver = item.get("expected_top_driver")
                top_driver = None
                planted_hit = False if expected_driver else None
                waterfall_top_drivers: list[str] = []
                for panel in panels:
                    if panel.get("type") == "waterfall" and panel.get("rows"):
                        first_seg = panel["rows"][0].get("segment")
                        if first_seg is not None:
                            waterfall_top_drivers.append(str(first_seg))
                        neg_rows = [
                            r
                            for r in panel["rows"]
                            if isinstance(r, dict)
                            and isinstance(r.get("change"), (int, float))
                            and r["change"] < 0
                        ]
                        top_neg = (
                            min(neg_rows, key=lambda r: float(r["change"])).get("segment")
                            if neg_rows
                            else None
                        )
                        if expected_driver and expected_driver in {first_seg, top_neg}:
                            top_driver = expected_driver
                            planted_hit = True
                if top_driver is None and waterfall_top_drivers:
                    top_driver = waterfall_top_drivers[0]
                is_clarified = pending_interrupt(state) is not None
                usage_rows = list(state.get("llm_usage") or [])
                llm_ms = round(
                    sum(float(u.get("latency_s") or 0.0) for u in usage_rows if isinstance(u, dict)) * 1000.0,
                    1,
                )
                details.append(
                    {
                        "question": item["question"],
                        "style": item["style"],
                        "status": (
                            "dashboard"
                            if spec is not None
                            else "clarify"
                            if is_clarified
                            else "other"
                        ),
                        "valid_spec": valid,
                        "error": None if is_clarified else error,
                        "clarification": state.get("clarification") if is_clarified else None,
                        "pending_interrupt": is_clarified,
                        "llm_ms": llm_ms,
                        "template": (state.get("dashboard_plan_meta") or {}).get("template"),
                        "confidence": (spec or {}).get("confidence"),
                        "n_panels": len(panels),
                        "n_failed_panels": sum(
                            1 for p in panels if p.get("status") == "failed"
                        ),
                        "all_panels_have_sql": bool(panels)
                        and all(
                            bool(p.get("sql")) and bool(p.get("executed_sql"))
                            for p in panels
                            if p.get("status") == "ok"
                        ),
                        "all_panels_have_takeaway": bool(panels)
                        and all(bool(p.get("takeaway")) for p in panels),
                        "expected_top_driver": expected_driver,
                        "top_driver": top_driver,
                        "planted_driver_hit": planted_hit,
                        "latency_s": elapsed,
                    }
                )
        finally:
            calls = _read_new_llm_calls(DEFAULT_LOG_PATH, log_offset, run_id=run_id)
            reset_run_id(token)
            progress_path.unlink(missing_ok=True)

    n = len(details)
    valid_items = [d for d in details if d["valid_spec"]]
    driver_checks = [d for d in details if d["expected_top_driver"]]
    latencies = [float(d["latency_s"]) for d in details]
    llm_ms_list = [float(d.get("llm_ms") or 0.0) for d in details]
    total_panels = sum(d["n_panels"] for d in details)
    failed_panels = sum(d["n_failed_panels"] for d in details)
    confidences = {
        level: sum(1 for d in details if d["confidence"] == level)
        for level in ("low", "medium", "high")
    }
    node_usage = _aggregate_node_usage(calls)
    total_tokens = sum(int(c.get("total_tokens") or 0) for c in calls)
    report = {
        "run_id": run_id,
        "dataset": dataset,
        "split": "dashboard_dev",
        "timestamp": timestamp,
        "model": f"fast={settings.fast_model},strong={settings.strong_model}",
        "n_questions": n,
        "dashboard_rate": _mean([1.0 if d["status"] == "dashboard" else 0.0 for d in details]),
        "valid_spec_rate": _mean([1.0 if d["valid_spec"] else 0.0 for d in details]),
        "clarified_count": sum(1 for d in details if d["pending_interrupt"]),
        "error_count": sum(1 for d in details if d["error"] and not d["pending_interrupt"]),
        "panel_success_rate": (
            round((total_panels - failed_panels) / total_panels, 4)
            if total_panels
            else None
        ),
        "planted_driver_hit_rate": _mean(
            [1.0 if d["planted_driver_hit"] else 0.0 for d in driver_checks]
        ),
        "n_planted_driver_checks": len(driver_checks),
        "all_panels_have_sql_rate": _mean(
            [1.0 if d["all_panels_have_sql"] else 0.0 for d in valid_items]
        ),
        "all_panels_have_takeaway_rate": _mean(
            [1.0 if d["all_panels_have_takeaway"] else 0.0 for d in valid_items]
        ),
        "avg_panels": round(total_panels / n, 2) if n else 0.0,
        "confidence_counts": confidences,
        "avg_latency_s": _mean(latencies),
        "p50_latency_s": _percentile(latencies, 0.5),
        "p90_latency_s": _percentile(latencies, 0.9),
        "avg_llm_ms": _mean(llm_ms_list),
        "p50_llm_ms": _percentile(llm_ms_list, 0.5),
        "p90_llm_ms": _percentile(llm_ms_list, 0.9),
        "total_llm_calls": len(calls),
        "total_tokens": total_tokens,
        "avg_total_tokens_per_question": round(total_tokens / n, 1) if n else 0.0,
        "node_usage": node_usage,
        "details": details,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"dashboard_{dataset}_{args.label}_{timestamp}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(path)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

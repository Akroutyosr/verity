"""Run the golden question set against the baseline or the graph.

Writes a JSON report to evals/reports/<system>_<timestamp>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from verity.baseline import answer_question
from verity.config import dataset_golden_paths, settings
from verity.db.connection import connect_readonly, execute_readonly
from verity.llm import DEFAULT_LOG_PATH, reset_run_id, set_run_id
from verity.semantic.loader import load_semantic_layer
from verity.semantic.schema import SemanticLayer
from verity.sql.validator import validate_sql

FLOAT_REL_TOL = 1e-6
FLOAT_ABS_TOL = 1e-6


def _read_new_llm_calls(
    path: Path, offset: int, run_id: str | None = None
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read().decode("utf-8", errors="replace")
    calls: list[dict[str, Any]] = []
    for line in data.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if run_id is not None and record.get("run_id") != run_id:
            continue
        calls.append(record)
    return calls


def _aggregate_node_usage(calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    usage: dict[str, dict[str, Any]] = {}
    for call in calls:
        node = str(call.get("node") or "unknown")
        entry = usage.setdefault(
            node,
            {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_s": 0.0,
            },
        )
        entry["calls"] += 1
        entry["input_tokens"] += int(call.get("input_tokens") or 0)
        entry["output_tokens"] += int(call.get("output_tokens") or 0)
        entry["total_tokens"] += int(
            call.get("total_tokens")
            or int(call.get("input_tokens") or 0) + int(call.get("output_tokens") or 0)
        )
        entry["latency_s"] += float(call.get("latency_s") or 0.0)
    for entry in usage.values():
        entry["latency_s"] = round(entry["latency_s"], 4)
        entry["avg_latency_s"] = round(entry["latency_s"] / entry["calls"], 4)
    return usage


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        items = yaml.safe_load(f)
    if not isinstance(items, list):
        raise TypeError("golden file must be a YAML list")
    return items


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def _is_temporal(value: Any) -> bool:
    return isinstance(value, (datetime, date))


def values_match(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if _is_number(a) and _is_number(b):
        return math.isclose(
            float(a), float(b), rel_tol=FLOAT_REL_TOL, abs_tol=FLOAT_ABS_TOL
        )
    if _is_temporal(a) and _is_temporal(b):
        return a == b or str(a) == str(b)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return a == b


def _row_shape(row: Any) -> tuple[str, ...] | None:
    if isinstance(row, dict):
        return tuple(str(key) for key in row)
    if isinstance(row, (list, tuple)):
        return tuple(str(index) for index in range(len(row)))
    return None


def _row_values_by_shape(row: Any, shape: tuple[str, ...]) -> list[Any] | None:
    if isinstance(row, dict):
        if tuple(str(key) for key in row) != shape:
            return None
        return list(row.values())
    if isinstance(row, (list, tuple)):
        if tuple(str(index) for index in range(len(row))) != shape:
            return None
        return list(row)
    return None


def _values_match_rows(
    values_a: list[Any],
    values_b: list[Any],
    names_a: tuple[str, ...],
    names_b: tuple[str, ...],
) -> bool:
    if len(values_a) != len(values_b):
        return False
    if set(names_a) == set(names_b) and len(names_a) == len(names_b):
        by_name_a = dict(zip(names_a, values_a, strict=True))
        by_name_b = dict(zip(names_b, values_b, strict=True))
        return all(values_match(by_name_a[name], by_name_b[name]) for name in names_a)
    common = [name for name in names_a if name in set(names_b)]
    if common:
        by_name_a = dict(zip(names_a, values_a, strict=True))
        by_name_b = dict(zip(names_b, values_b, strict=True))
        if not all(values_match(by_name_a[name], by_name_b[name]) for name in common):
            return False
        rest_a = [values_a[i] for i, name in enumerate(names_a) if name not in common]
        rest_b = [values_b[i] for i, name in enumerate(names_b) if name not in common]
        return sorted(map(repr, rest_a)) == sorted(map(repr, rest_b)) or all(
            values_match(x, y) for x, y in zip(rest_a, rest_b)
        )
    return all(values_match(x, y) for x, y in zip(values_a, values_b))


def rows_match(rows_a: list[Any] | None, rows_b: list[Any] | None) -> bool:
    """Order-insensitive comparison of result sets, column count, and float values."""
    if rows_a is None or rows_b is None:
        return False
    if len(rows_a) != len(rows_b):
        return False
    if not rows_a:
        return True
    shape_a = _row_shape(rows_a[0])
    shape_b = _row_shape(rows_b[0])
    if shape_a is None or shape_b is None or len(shape_a) != len(shape_b):
        return False
    if any(_row_shape(row) != shape_a for row in rows_a):
        return False
    if any(_row_shape(row) != shape_b for row in rows_b):
        return False
    remaining = list(rows_b)
    for row_a in rows_a:
        values_a = _row_values_by_shape(row_a, shape_a)
        if values_a is None:
            return False
        matched_index = None
        for i, row_b in enumerate(remaining):
            values_b = _row_values_by_shape(row_b, shape_b)
            if values_b is not None and _values_match_rows(
                values_a, values_b, shape_a, shape_b
            ):
                matched_index = i
                break
        if matched_index is None:
            return False
        remaining.pop(matched_index)
    return not remaining


def _execute_gold(
    con: Any, layer: SemanticLayer, item: dict[str, Any]
) -> list[dict[str, Any]] | None:
    sql = item.get("gold_sql")
    if not sql:
        return None
    validation = validate_sql(sql, layer.table_names(), max_rows=settings.max_rows)
    if not validation.ok:
        raise ValueError(f"gold_sql failed validation for {item.get('id')}: {validation.errors}")
    return execute_readonly(con, validation.sql)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return round(ordered[low], 4)
    weight = pos - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 4)


def _metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    answer_items = [r for r in results if r["expect"] == "answer"]
    refuse_items = [r for r in results if r["expect"] == "refuse"]
    clarify_items = [r for r in results if r["expect"] == "clarify"]

    def rate(items: list[dict[str, Any]]) -> float | None:
        return round(sum(1 for r in items if r["correct"]) / len(items), 4) if items else None

    total_input_tokens = sum(int(r.get("input_tokens") or 0) for r in results)
    total_output_tokens = sum(int(r.get("output_tokens") or 0) for r in results)
    needed_repair = [r for r in results if int(r.get("attempts") or 0) > 0]
    repaired = [
        r
        for r in needed_repair
        if r.get("valid_sql")
        and not r.get("validation_errors")
        and not r.get("db_error")
    ]
    total_attempts = sum(int(r.get("attempts") or 0) for r in results)
    return {
        "n": n,
        "execution_accuracy": rate(answer_items),
        "valid_sql_rate": (
            round(sum(1 for r in answer_items if r.get("valid_sql")) / len(answer_items), 4)
            if answer_items
            else None
        ),
        "repair_success_rate": (
            round(len(repaired) / len(needed_repair), 4) if needed_repair else None
        ),
        "n_needed_repair": len(needed_repair),
        "n_repaired": len(repaired),
        "attempts_per_question": round(total_attempts / n, 4) if n else 0.0,
        "refusal_correctness": rate(refuse_items),
        "clarify_correctness": rate(clarify_items),
        "avg_latency_s": (
            round(sum(float(r.get("latency_s") or 0.0) for r in results) / n, 4)
            if n
            else 0.0
        ),
        "p50_latency_s": _percentile(
            [float(r.get("latency_s") or 0.0) for r in results], 0.5
        ),
        "p90_latency_s": _percentile(
            [float(r.get("latency_s") or 0.0) for r in results], 0.9
        ),
        "avg_input_tokens": round(total_input_tokens / n, 1) if n else 0.0,
        "avg_output_tokens": round(total_output_tokens / n, 1) if n else 0.0,
        "avg_total_tokens": (
            round((total_input_tokens + total_output_tokens) / n, 1) if n else 0.0
        ),
    }


def evaluate(
    items: list[dict[str, Any]],
    solve: Callable[[dict[str, Any], SemanticLayer, Any], dict[str, Any]],
    *,
    system: str,
    layer: SemanticLayer | None = None,
    db_path: str | None = None,
    model: str | None = None,
    golden_path: str | None = None,
    out_dir: str | Path | None = None,
    llm_log_path: str | Path | None = None,
    run_id: str | None = None,
    seed: int | None = None,
    split: str | None = None,
    runs_note: str | None = None,
    label: str | None = None,
    dataset: str | None = None,
) -> dict[str, Any]:
    layer = layer or load_semantic_layer(settings.semantic_layer)
    db = db_path or settings.db_path
    log_path = Path(llm_log_path) if llm_log_path is not None else DEFAULT_LOG_PATH
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    active_run_id = run_id or f"{system}_{timestamp}_{uuid.uuid4().hex[:8]}"
    token = set_run_id(active_run_id)
    con = connect_readonly(db)
    detailed: list[dict[str, Any]] = []
    try:
        for item in items:
            gold_rows = _execute_gold(con, layer, item)
            log_offset = log_path.stat().st_size if log_path.exists() else 0
            started = time.perf_counter()
            result = solve(item, layer, con)
            elapsed = time.perf_counter() - started
            latency = float(result.get("latency_s") or elapsed)
            llm_calls = _read_new_llm_calls(log_path, log_offset, run_id=active_run_id)
            if not llm_calls:
                llm_calls = [
                    c
                    for c in (result.get("llm_calls") or [])
                    if c.get("run_id") in (None, active_run_id)
                ]
            if llm_calls:
                input_tokens = sum(int(call.get("input_tokens") or 0) for call in llm_calls)
                output_tokens = sum(int(call.get("output_tokens") or 0) for call in llm_calls)
                total_tokens = sum(
                    int(call.get("total_tokens") or 0)
                    or int(call.get("input_tokens") or 0)
                    + int(call.get("output_tokens") or 0)
                    for call in llm_calls
                )
            else:
                input_tokens = int(result.get("input_tokens") or 0)
                output_tokens = int(result.get("output_tokens") or 0)
                total_tokens = int(result.get("total_tokens") or input_tokens + output_tokens)
            node_usage = _aggregate_node_usage(llm_calls)

            expected = item.get("expect", "answer")
            kind = result.get("kind", "answer")
            rows = result.get("rows")
            if expected == "answer":
                correct = (
                    kind == "answer"
                    and rows is not None
                    and gold_rows is not None
                    and rows_match(rows, gold_rows)
                )
            else:
                correct = kind == expected

            turns = item.get("turns") or []
            detailed.append(
                {
                    "id": item.get("id"),
                    "question": item.get("question") or (turns[-1] if turns else None),
                    "turns": turns,
                    "difficulty": item.get("difficulty"),
                    "expect": expected,
                    "predicted_kind": kind,
                    "correct": bool(correct),
                    "sql": result.get("sql"),
                    "sql_raw": result.get("sql_raw"),
                    "sql_path": result.get("sql_path"),
                    "repairs": result.get("repairs") or [],
                    "gold_sql": item.get("gold_sql"),
                    "valid_sql": result.get("valid_sql"),
                    "validation_errors": result.get("validation_errors", []),
                    "db_error": result.get("db_error"),
                    "clarification": result.get("clarification"),
                    "attempts": int(result.get("attempts") or 0),
                    "attempt_history": result.get("attempt_history") or [],
                    "n_rows": len(rows) if isinstance(rows, list) else None,
                    "latency_s": round(latency, 4),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "node_usage": node_usage,
                    "llm_calls": llm_calls,
                }
            )
    finally:
        con.close()
        reset_run_id(token)

    overall = _metrics(detailed)
    difficulties = sorted({r["difficulty"] for r in detailed if r["difficulty"]})
    by_difficulty = {
        difficulty: _metrics([r for r in detailed if r["difficulty"] == difficulty])
        for difficulty in difficulties
    }
    all_calls = [
        call for result in detailed for call in result.get("llm_calls", [])
    ]
    path_counts: dict[str, int] = {}
    answer_results = [r for r in detailed if r.get("expect") == "answer"]
    for result in answer_results:
        path = str(result.get("sql_path") or "unknown")
        path_counts[path] = path_counts.get(path, 0) + 1
    report: dict[str, Any] = {
        "run_id": active_run_id,
        "system": system,
        "label": label,
        "dataset": dataset or layer.name,
        "split": split,
        "timestamp": timestamp,
        "seed": seed,
        "runs_note": runs_note,
        "model": model,
        "golden_path": golden_path,
        "n_questions": len(detailed),
        **overall,
        "clarify_display": (
            "n/a for baseline (no clarification mechanism)"
            if system == "baseline"
            else overall.get("clarify_correctness")
        ),
        "node_usage": _aggregate_node_usage(all_calls),
        "sql_builder_enabled": settings.sql_builder_enabled,
        "sql_path_counts": path_counts,
        "builder_share": (
            round(path_counts.get("builder", 0) / len(answer_results), 4)
            if answer_results
            else 0.0
        ),
        "by_difficulty": by_difficulty,
        "results": detailed,
    }
    if split == "followups" or any(item.get("turns") for item in items):
        report["followups"] = {
            "n_scripts": len(detailed),
            "n_turns": sum(
                len(item.get("turns") or []) or 1 for item in items
            ),
            "final_turn_execution_accuracy": overall.get("execution_accuracy"),
            "final_turn_valid_sql_rate": overall.get("valid_sql_rate"),
            "final_turn_attempts_per_question": overall.get("attempts_per_question"),
        }
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        prefix = f"{system}_{label}" if label else system
        report_path = out_path / f"{prefix}_{timestamp}.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_path"] = str(report_path)
    return report


def _solve_baseline(
    item: dict[str, Any], layer: SemanticLayer, con: Any
) -> dict[str, Any]:
    return answer_question(item["question"], layer=layer, con=con)


def _solve_graph(item: dict[str, Any], layer: SemanticLayer, con: Any) -> dict[str, Any]:
    started = time.perf_counter()
    from verity.agent.runner import pending_interrupt, run_question

    thread_id = f"eval-{uuid.uuid4().hex}"
    out = run_question(item["question"], thread_id)
    elapsed = time.perf_counter() - started
    interrupt_payload = pending_interrupt(out)
    if interrupt_payload is not None:
        kind = "clarify"
        clarification = interrupt_payload.get("question")
    elif out.get("clarification"):
        kind = "clarify"
        clarification = out.get("clarification")
    elif out.get("intent") == "off_topic":
        kind = "refuse"
        clarification = None
    else:
        kind = "answer"
        clarification = None
    rows = out.get("result")
    llm_usage = out.get("llm_usage") or []
    input_tokens = sum(int(call.get("input_tokens") or 0) for call in llm_usage)
    output_tokens = sum(int(call.get("output_tokens") or 0) for call in llm_usage)
    return {
        "kind": kind,
        "rows": rows,
        "sql": out.get("sql"),
        "sql_raw": out.get("sql_raw"),
        "sql_path": (
            out.get("sql_path")
            or ("repaired" if int(out.get("attempts", 0) or 0) > 0 else None)
        ),
        "repairs": out.get("repairs") or [],
        "valid_sql": bool(out.get("sql")) and not out.get("validation_errors") and rows is not None,
        "validation_errors": out.get("validation_errors", []),
        "db_error": out.get("db_error"),
        "clarification": clarification,
        "attempts": int(out.get("attempts", 0) or 0),
        "attempt_history": out.get("attempt_history") or [],
        "latency_s": round(elapsed, 4),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _solve_followup_graph(
    item: dict[str, Any], layer: SemanticLayer, con: Any
) -> dict[str, Any]:
    started = time.perf_counter()
    from verity.agent.runner import pending_interrupt, run_question

    turns = list(item.get("turns") or [])
    if not turns:
        turns = [item.get("question", "")]
    thread_id = f"followup-{uuid.uuid4().hex}"
    out: dict[str, Any] = {}
    interrupt_payload = None
    for turn in turns:
        out = run_question(turn, thread_id)
        interrupt_payload = pending_interrupt(out)
        if interrupt_payload is not None:
            break
    elapsed = time.perf_counter() - started
    if interrupt_payload is not None:
        kind = "clarify"
        clarification = interrupt_payload.get("question")
    elif out.get("clarification"):
        kind = "clarify"
        clarification = out.get("clarification")
    elif out.get("intent") == "off_topic":
        kind = "refuse"
        clarification = None
    else:
        kind = "answer"
        clarification = None
    rows = out.get("result")
    llm_usage = out.get("llm_usage") or []
    input_tokens = sum(int(call.get("input_tokens") or 0) for call in llm_usage)
    output_tokens = sum(int(call.get("output_tokens") or 0) for call in llm_usage)
    return {
        "kind": kind,
        "rows": rows,
        "sql": out.get("sql"),
        "sql_raw": out.get("sql_raw"),
        "sql_path": (
            out.get("sql_path")
            or ("repaired" if int(out.get("attempts", 0) or 0) > 0 else None)
        ),
        "repairs": out.get("repairs") or [],
        "valid_sql": bool(out.get("sql")) and not out.get("validation_errors") and rows is not None,
        "validation_errors": out.get("validation_errors", []),
        "db_error": out.get("db_error"),
        "clarification": clarification,
        "attempts": int(out.get("attempts", 0) or 0),
        "attempt_history": out.get("attempt_history") or [],
        "latency_s": round(elapsed, 4),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def stratified_sample(
    items: list[dict[str, Any]], limit: int | None, seed: int | None
) -> list[dict[str, Any]]:
    """Select an equal share per difficulty using round-robin over shuffled groups."""
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        diff = str(item.get("difficulty") or "unknown")
        groups.setdefault(diff, []).append(item)
    for group in groups.values():
        rng.shuffle(group)

    ordered: list[dict[str, Any]] = []
    keys = list(groups.keys())
    idx = 0
    while True:
        added = False
        for key in keys:
            if idx < len(groups[key]):
                ordered.append(groups[key][idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered[:limit] if limit is not None else ordered


def failure_reason(result: dict[str, Any]) -> str:
    if result.get("validation_errors"):
        return "invalid SQL"
    if result.get("db_error"):
        return "execution error"
    if result.get("expect") != "refuse" and result.get("predicted_kind") == "refuse":
        return "refused wrongly"
    return "wrong result"


DEV_GOLDEN, HELDOUT_GOLDEN = (
    ROOT / part for part in dataset_golden_paths()
)
FOLLOWUPS_GOLDEN = ROOT / "evals" / "golden" / "followups.yaml"


def load_split(split: str, golden_path: str | None = None) -> tuple[list[dict[str, Any]], str]:
    """Load golden questions for dev, heldout, all, followups, or an explicit YAML path."""
    if golden_path is not None:
        return load_golden(golden_path), str(golden_path)
    if split == "dev":
        return load_golden(DEV_GOLDEN), str(DEV_GOLDEN)
    if split == "heldout":
        return load_golden(HELDOUT_GOLDEN), str(HELDOUT_GOLDEN)
    if split == "followups":
        return load_golden(FOLLOWUPS_GOLDEN), str(FOLLOWUPS_GOLDEN)
    if split == "all":
        return [*load_golden(DEV_GOLDEN), *load_golden(HELDOUT_GOLDEN)], f"{DEV_GOLDEN}+{HELDOUT_GOLDEN}"
    raise ValueError(f"unknown split: {split!r}")


def _format_difficulty_table(by_difficulty: dict[str, dict[str, Any]], system: str) -> str:
    order = ["simple", "join", "aggregation", "ambiguous", "adversarial"]
    keys = [k for k in order if k in by_difficulty] + [
        k for k in sorted(by_difficulty) if k not in order
    ]
    lines = [
        "Per-difficulty:",
        f"{'difficulty':<14} {'n':>4} {'exec_acc':>10} {'valid_sql':>10} {'refuse':>10} {'clarify':>10}",
    ]
    def fmt(v: float | None) -> str:
        return "–" if v is None else f"{v:.4f}"

    for diff in keys:
        m = by_difficulty[diff]
        clar = (
            "n/a"
            if system == "baseline" and m.get("clarify_correctness") is not None
            else fmt(m.get("clarify_correctness"))
        )
        lines.append(
            f"{diff:<14} {m['n']:>4} {fmt(m.get('execution_accuracy')):>10} "
            f"{fmt(m.get('valid_sql_rate')):>10} {fmt(m.get('refusal_correctness')):>10} "
            f"{clar:>10}"
        )
    if system == "baseline":
        lines.append("  (clarify: n/a for baseline (no clarification mechanism))")
    return "\n".join(lines)


def _format_node_table(node_usage: dict[str, dict[str, Any]]) -> str:
    lines = [
        "Node usage:",
        f"{'node':<16} {'calls':>5} {'avg_lat_s':>9} {'tot_lat_s':>9} {'in_tok':>8} {'out_tok':>8} {'tot_tok':>8}",
    ]
    for node, stats in node_usage.items():
        lines.append(
            f"{node:<16} {stats['calls']:>5} {stats['avg_latency_s']:>9.4f} "
            f"{stats['latency_s']:>9.4f} {stats['input_tokens']:>8} "
            f"{stats['output_tokens']:>8} {stats['total_tokens']:>8}"
        )
    return "\n".join(lines)


def summarize_runs(reports: list[dict[str, Any]]) -> dict[str, dict[str, float] | None]:
    """Compute mean/min/max across repeated eval runs."""
    summary: dict[str, dict[str, float] | None] = {}
    for metric in ("execution_accuracy", "valid_sql_rate", "repair_success_rate"):
        vals = [float(r[metric]) for r in reports if r.get(metric) is not None]
        if not vals:
            summary[metric] = None
        else:
            summary[metric] = {
                "mean": round(sum(vals) / len(vals), 4),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
            }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Verity golden evals.")
    parser.add_argument("--system", required=True, choices=["baseline", "graph"])
    parser.add_argument(
        "--split", choices=["dev", "heldout", "all", "followups"], default="dev"
    )
    parser.add_argument("--golden", default=None)
    parser.add_argument("--db", default=None)
    parser.add_argument("--out-dir", default=str(ROOT / "evals" / "reports"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", choices=["none", "stratified"], default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--runs-note",
        default="With temperature 0, repeated seeds vary the sample, not the model.",
    )
    parser.add_argument("--show-failures", action="store_true")
    parser.add_argument("--label", default=None)
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    all_items, golden_label = load_split(args.split, args.golden)
    if args.system == "baseline":
        if args.split == "followups":
            parser.error("followups split requires --system graph")
        model = settings.strong_model
        solve = _solve_baseline
    else:
        model = f"fast={settings.fast_model},strong={settings.strong_model}"
        solve = _solve_followup_graph if args.split == "followups" else _solve_graph

    reports: list[dict[str, Any]] = []
    for run_idx in range(args.runs):
        run_seed = args.seed + run_idx
        if args.sample == "stratified":
            items = stratified_sample(all_items, args.limit, run_seed)
        elif args.limit is not None:
            items = all_items[: args.limit]
        else:
            items = list(all_items)

        report = evaluate(
            items,
            solve,
            system=args.system,
            db_path=args.db,
            model=model,
            golden_path=golden_label,
            out_dir=args.out_dir,
            seed=run_seed,
            split=args.split,
            runs_note=args.runs_note,
            label=args.label,
            dataset=settings.dataset,
        )
        reports.append(report)
        prefix = f"[run {run_idx + 1}/{args.runs} seed={run_seed} split={args.split} run_id={report['run_id']}] "
        print(f"{prefix}Wrote {report.get('report_path')}")
        clar_display = (
            "n/a for baseline (no clarification mechanism)"
            if args.system == "baseline"
            else report["clarify_correctness"]
        )
        print(
            f"{prefix}n={report['n_questions']} "
            f"exec_acc={report['execution_accuracy']} "
            f"valid_sql_rate={report['valid_sql_rate']} "
            f"repair_success_rate={report['repair_success_rate']} "
            f"attempts_per_q={report['attempts_per_question']} "
            f"refusal_correctness={report['refusal_correctness']} "
            f"clarify_correctness={clar_display} "
            f"avg_latency_s={report['avg_latency_s']} "
            f"p50_latency_s={report['p50_latency_s']} "
            f"p90_latency_s={report['p90_latency_s']} "
            f"avg_total_tokens={report['avg_total_tokens']} "
            f"builder_share={report['builder_share']}"
        )
        if report.get("followups"):
            followups = report["followups"]
            print(
                f"{prefix}followups: scripts={followups['n_scripts']} "
                f"turns={followups['n_turns']} "
                f"final_turn_exec_acc={followups['final_turn_execution_accuracy']} "
                f"final_turn_valid_sql={followups['final_turn_valid_sql_rate']}"
            )
        if report.get("by_difficulty"):
            print(_format_difficulty_table(report["by_difficulty"], args.system))
        if args.show_failures and args.split != "heldout":
            failures = [r for r in report["results"] if not r["correct"]]
            print(f"Failures ({len(failures)}):")
            for r in failures:
                print(
                    f"  {r['id']}: {failure_reason(r)} "
                    f"(expect={r['expect']}, got={r['predicted_kind']})"
                )
                print(f"    question: {r.get('question')}")
                print(f"    raw_sql: {r.get('sql_raw') or r.get('sql') or ''}")
                if r.get("validation_errors"):
                    print(f"    validation_errors: {r['validation_errors']}")
                if r.get("db_error"):
                    print(f"    db_error: {r['db_error']}")
                if r.get("clarification"):
                    print(f"    clarification: {r['clarification']}")
                print(f"    gold_sql: {(r.get('gold_sql') or '').strip()}")
        if report.get("node_usage"):
            print(_format_node_table(report["node_usage"]))

    if args.runs > 1:
        summary = summarize_runs(reports)
        print(f"Aggregate ({args.runs} runs, seeds {args.seed}..{args.seed + args.runs - 1}):")
        print(f"  note: {args.runs_note}")
        for metric, stats in summary.items():
            if stats is None:
                print(f"  {metric}: None")
            else:
                print(
                    f"  {metric}: mean={stats['mean']} "
                    f"(min={stats['min']}, max={stats['max']})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

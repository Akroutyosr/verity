"""Run the golden question set against the baseline or the graph.

Writes a JSON report to evals/reports/<system>_<timestamp>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
from verity.config import settings
from verity.db.connection import connect_readonly, execute_readonly
from verity.semantic.loader import load_semantic_layer
from verity.semantic.schema import SemanticLayer
from verity.sql.validator import validate_sql

FLOAT_REL_TOL = 1e-6
FLOAT_ABS_TOL = 1e-6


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


def _row_values(row: Any) -> list[Any]:
    if isinstance(row, dict):
        return list(row.values())
    return list(row)


def rows_match(rows_a: list[Any] | None, rows_b: list[Any] | None) -> bool:
    """Order-insensitive comparison of result sets with float tolerance."""
    if rows_a is None or rows_b is None:
        return False
    if len(rows_a) != len(rows_b):
        return False
    remaining = list(rows_b)
    for row_a in rows_a:
        values_a = _row_values(row_a)
        matched_index = None
        for i, row_b in enumerate(remaining):
            values_b = _row_values(row_b)
            if len(values_a) == len(values_b) and all(
                values_match(x, y) for x, y in zip(values_a, values_b)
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


def _metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    answer_items = [r for r in results if r["expect"] == "answer"]
    sql_attempts = [r for r in results if r["predicted_kind"] == "answer"]
    refuse_items = [r for r in results if r["expect"] == "refuse"]
    clarify_items = [r for r in results if r["expect"] == "clarify"]

    def rate(items: list[dict[str, Any]]) -> float | None:
        return round(sum(1 for r in items if r["correct"]) / len(items), 4) if items else None

    total_input_tokens = sum(int(r.get("input_tokens") or 0) for r in results)
    total_output_tokens = sum(int(r.get("output_tokens") or 0) for r in results)
    return {
        "n": n,
        "execution_accuracy": rate(answer_items),
        "valid_sql_rate": (
            round(sum(1 for r in sql_attempts if r.get("valid_sql")) / len(sql_attempts), 4)
            if sql_attempts
            else None
        ),
        "refusal_correctness": rate(refuse_items),
        "clarify_correctness": rate(clarify_items),
        "avg_latency_s": (
            round(sum(float(r.get("latency_s") or 0.0) for r in results) / n, 4)
            if n
            else 0.0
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
) -> dict[str, Any]:
    layer = layer or load_semantic_layer(settings.semantic_layer)
    db = db_path or settings.db_path
    con = connect_readonly(db)
    detailed: list[dict[str, Any]] = []
    try:
        for item in items:
            gold_rows = _execute_gold(con, layer, item)
            started = time.perf_counter()
            result = solve(item, layer, con)
            elapsed = time.perf_counter() - started
            latency = float(result.get("latency_s") or elapsed)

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

            detailed.append(
                {
                    "id": item.get("id"),
                    "question": item.get("question"),
                    "difficulty": item.get("difficulty"),
                    "expect": expected,
                    "predicted_kind": kind,
                    "correct": bool(correct),
                    "sql": result.get("sql"),
                    "valid_sql": result.get("valid_sql"),
                    "validation_errors": result.get("validation_errors", []),
                    "db_error": result.get("db_error"),
                    "clarification": result.get("clarification"),
                    "n_rows": len(rows) if isinstance(rows, list) else None,
                    "latency_s": round(latency, 4),
                    "input_tokens": int(result.get("input_tokens") or 0),
                    "output_tokens": int(result.get("output_tokens") or 0),
                    "total_tokens": int(
                        result.get("total_tokens")
                        or int(result.get("input_tokens") or 0)
                        + int(result.get("output_tokens") or 0)
                    ),
                }
            )
    finally:
        con.close()

    overall = _metrics(detailed)
    difficulties = sorted({r["difficulty"] for r in detailed if r["difficulty"]})
    by_difficulty = {
        difficulty: _metrics([r for r in detailed if r["difficulty"] == difficulty])
        for difficulty in difficulties
    }
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {
        "system": system,
        "timestamp": timestamp,
        "model": model,
        "golden_path": golden_path,
        "n_questions": len(detailed),
        **overall,
        "by_difficulty": by_difficulty,
        "results": detailed,
    }
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        report_path = out_path / f"{system}_{timestamp}.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_path"] = str(report_path)
    return report


def _solve_baseline(
    item: dict[str, Any], layer: SemanticLayer, con: Any, *, model: str
) -> dict[str, Any]:
    return answer_question(
        item["question"], layer=layer, con=con, model=model
    )


def _solve_graph(item: dict[str, Any], layer: SemanticLayer, con: Any) -> dict[str, Any]:
    started = time.perf_counter()
    from verity.agent.graph import build_graph

    out = build_graph().invoke({"question": item["question"]})
    elapsed = time.perf_counter() - started
    if out.get("clarification"):
        kind = "clarify"
    elif out.get("intent") == "off_topic":
        kind = "refuse"
    else:
        kind = "answer"
    rows = out.get("result")
    return {
        "kind": kind,
        "rows": rows,
        "sql": out.get("sql"),
        "valid_sql": bool(out.get("sql")) and not out.get("validation_errors") and rows is not None,
        "validation_errors": out.get("validation_errors", []),
        "db_error": out.get("db_error"),
        "clarification": out.get("clarification"),
        "latency_s": round(elapsed, 4),
        "input_tokens": int(out.get("input_tokens", 0) or 0),
        "output_tokens": int(out.get("output_tokens", 0) or 0),
        "total_tokens": int(out.get("total_tokens", 0) or 0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Verity golden evals.")
    parser.add_argument("--system", required=True, choices=["baseline", "graph"])
    parser.add_argument("--golden", default=str(ROOT / "evals" / "golden" / "bikeshare.yaml"))
    parser.add_argument("--db", default=None)
    parser.add_argument("--out-dir", default=str(ROOT / "evals" / "reports"))
    args = parser.parse_args(argv)

    items = load_golden(args.golden)
    if args.system == "baseline":
        model = settings.strong_model
        solve = lambda item, layer, con: _solve_baseline(item, layer, con, model=model)
    else:
        model = None
        solve = _solve_graph

    report = evaluate(
        items,
        solve,
        system=args.system,
        db_path=args.db,
        model=model,
        golden_path=str(args.golden),
        out_dir=args.out_dir,
    )
    print(f"Wrote {report.get('report_path')}")
    print(
        f"n={report['n_questions']} "
        f"exec_acc={report['execution_accuracy']} "
        f"valid_sql_rate={report['valid_sql_rate']} "
        f"refusal_correctness={report['refusal_correctness']} "
        f"avg_latency_s={report['avg_latency_s']} "
        f"avg_total_tokens={report['avg_total_tokens']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

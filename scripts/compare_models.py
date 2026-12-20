"""Compare strong SQL models on the dev golden set with the same fast model.

Writes docs/model_comparison.md. Skips models that are not pulled locally in Ollama.
Reuses an existing valid full-dev graph report for a model unless --rerun is passed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EVALS = ROOT / "evals"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(EVALS) not in sys.path:
    sys.path.insert(0, str(EVALS))

import run_eval

from verity import config, llm
from verity.agent import nodes

DEFAULT_MODELS = ["qwen2.5:3b", "phi4-mini"]


def list_pulled_models(base_url: str) -> set[str]:
    url = f"{base_url.rstrip('/')}/api/tags"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    names: set[str] = set()
    for item in data.get("models") or []:
        name = str(item.get("name") or "")
        if name:
            names.add(name)
            if name.endswith(":latest"):
                names.add(name.removesuffix(":latest"))
    return names


def is_pulled(model: str, pulled: set[str]) -> bool:
    return model in pulled or f"{model}:latest" in pulled


def stop_model(model: str) -> None:
    try:
        res = subprocess.run(
            ["ollama", "stop", model],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        detail = (res.stdout or res.stderr or "").strip() or "ok"
        print(f"OLLAMA STOP {model}: {detail}")
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"OLLAMA STOP {model}: skipped ({exc})")


def find_latest_dev_report(
    reports_dir: Path, fast_model: str, strong_model: str, n: int
) -> Path | None:
    label = f"fast={fast_model},strong={strong_model}"
    for path in sorted(Path(reports_dir).glob("graph_*.json"), reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            report.get("system") == "graph"
            and report.get("split") == "dev"
            and report.get("model") == label
            and report.get("n") == n
            and report.get("n_questions") == n
            and len(report.get("results", [])) == n
        ):
            return path
    return None


def _recompute_metrics(report: dict[str, Any]) -> dict[str, Any]:
    results = report.get("results") or []
    if not results:
        return report
    refreshed = dict(report)
    refreshed.update(run_eval._metrics(results))
    by_difficulty: dict[str, Any] = {}
    for difficulty in sorted({r.get("difficulty") for r in results if r.get("difficulty")}):
        subset = [r for r in results if r.get("difficulty") == difficulty]
        by_difficulty[difficulty] = run_eval._metrics(subset)
    refreshed["by_difficulty"] = by_difficulty
    return refreshed


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.4f}"


def _format_markdown(
    rows: list[dict[str, Any]], skipped: list[str], fast_model: str, n: int
) -> str:
    lines = [
        "# Strong-Model Comparison (Dev Set)",
        "",
        f"- Fast model (fixed): `{fast_model}`",
        f"- Split: `dev` (`n={n}`)",
        "- Note: With temperature 0, single full-dev runs compare models deterministically on the same questions.",
        "- Note: `qwen2.5:3b` reuses the latest valid full-dev report; `phi4-mini` is evaluated on the same dev split.",
        "",
        "| Strong Model | Status | Exec Acc | Valid-SQL Rate | Repair Success | Attempts/Q | Avg Latency (s) | Avg Total Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        status = "reused existing dev report" if row.get("reused") else "evaluated"
        lines.append(
            f"| `{row['model']}` | {status} | {_fmt(row.get('execution_accuracy'))} "
            f"| {_fmt(row.get('valid_sql_rate'))} | {_fmt(row.get('repair_success_rate'))} "
            f"| {_fmt(row.get('attempts_per_question'))} "
            f"| {row.get('avg_latency_s', 0.0):.2f} "
            f"| {row.get('avg_total_tokens', 0.0):.1f} |"
        )
    for model in skipped:
        lines.append(f"| `{model}` | skipped (not pulled) | – | – | – | – | – | – |")

    if rows:
        lines.extend(["", "## Per-Difficulty Metrics", ""])
        for row in rows:
            lines.extend(
                [
                    f"### `{row['model']}`",
                    "",
                    "| Difficulty | n | Exec Acc | Valid-SQL Rate | Repair Success | Attempts/Q | Avg Latency (s) | Avg Total Tokens |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for difficulty, metrics in (row.get("by_difficulty") or {}).items():
                lines.append(
                    f"| {difficulty} | {metrics.get('n', 0)} "
                    f"| {_fmt(metrics.get('execution_accuracy'))} "
                    f"| {_fmt(metrics.get('valid_sql_rate'))} "
                    f"| {_fmt(metrics.get('repair_success_rate'))} "
                    f"| {_fmt(metrics.get('attempts_per_question'))} "
                    f"| {metrics.get('avg_latency_s', 0.0):.2f} "
                    f"| {metrics.get('avg_total_tokens', 0.0):.1f} |"
                )
            lines.append("")

    if skipped:
        lines.extend(
            [
                "## Skipped Models",
                "",
                "The following models were not present in `ollama list` and were skipped:",
                "",
            ]
        )
        for model in skipped:
            lines.append(f"- `{model}` (`ollama pull {model}`)")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare strong SQL models on the dev set.")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated list of Ollama models for role='strong'.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(ROOT / "docs" / "model_comparison.md"))
    parser.add_argument("--reports-dir", default=str(ROOT / "evals" / "reports"))
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Ignore existing valid dev reports and run the models again.",
    )
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    fast_model = config.settings.fast_model
    pulled = list_pulled_models(config.settings.ollama_base_url)

    items, golden_label = run_eval.load_split("dev")
    if args.limit is not None:
        items = items[: args.limit]

    orig_cfg = config.settings
    orig_llm_cfg = llm.settings
    orig_nodes_cfg = nodes.settings

    evaluated: list[dict[str, Any]] = []
    skipped: list[str] = []
    previous_model: str | None = None

    try:
        for model in models:
            if not is_pulled(model, pulled):
                print(f"SKIP {model}: not pulled in Ollama (run `ollama pull {model}`)")
                skipped.append(model)
                continue

            existing = None
            if not args.rerun:
                existing = find_latest_dev_report(
                    Path(args.reports_dir), fast_model, model, len(items)
                )
            if existing is not None:
                report = _recompute_metrics(json.loads(existing.read_text(encoding="utf-8")))
                evaluated.append(
                    {**report, "model": model, "reused": True, "report_path": str(existing)}
                )
                print(
                    f"REUSE {model}: {existing.name} "
                    f"exec_acc={report['execution_accuracy']} "
                    f"valid_sql={report['valid_sql_rate']}"
                )
                previous_model = model
                continue

            if previous_model is not None and previous_model != model:
                stop_model(previous_model)

            print(f"RUN {model} (fast={fast_model}, dev n={len(items)})...")
            updated = replace(orig_cfg, strong_model=model)
            config.settings = updated
            llm.settings = updated
            nodes.settings = updated

            report = _recompute_metrics(
                run_eval.evaluate(
                    items,
                    run_eval._solve_graph,
                    system="graph",
                    model=f"fast={fast_model},strong={model}",
                    golden_path=golden_label,
                    out_dir=args.reports_dir,
                    split="dev",
                    runs_note="Single full-dev run for strong-model comparison.",
                )
            )
            evaluated.append({**report, "model": model, "reused": False})
            previous_model = model
            print(
                f"DONE {model}: exec_acc={report['execution_accuracy']} "
                f"valid_sql={report['valid_sql_rate']} "
                f"repair={report['repair_success_rate']} "
                f"lat={report['avg_latency_s']}s "
                f"tok={report['avg_total_tokens']}"
            )
    finally:
        config.settings = orig_cfg
        llm.settings = orig_llm_cfg
        nodes.settings = orig_nodes_cfg
        if previous_model is not None:
            stop_model(previous_model)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        _format_markdown(evaluated, skipped, fast_model, len(items)),
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

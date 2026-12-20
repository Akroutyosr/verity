"""Compare strong SQL models on the dev golden set with the same fast model.

Writes docs/model_comparison.md. Skips models that are not pulled locally in Ollama.
"""
from __future__ import annotations

import argparse
import json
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

DEFAULT_MODELS = ["qwen2.5:3b", "qwen2.5-coder:7b", "llama3.1:8b"]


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


def _format_markdown(rows: list[dict[str, Any]], skipped: list[str], fast_model: str, n: int) -> str:
    lines = [
        "# Strong-Model Comparison (Dev Set)",
        "",
        f"- Fast model (fixed): `{fast_model}`",
        f"- Split: `dev` (`n={n}`)",
        "- Note: With temperature 0, single full-dev runs compare models deterministically on the same questions.",
        "",
        "| Strong Model | Status | Exec Acc | Valid-SQL Rate | Repair Success | Attempts/Q | Avg Latency (s) | Avg Total Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(v: float | None) -> str:
        return "–" if v is None else f"{v:.4f}"

    for r in rows:
        lines.append(
            f"| `{r['model']}` | evaluated | {fmt(r.get('execution_accuracy'))} "
            f"| {fmt(r.get('valid_sql_rate'))} | {fmt(r.get('repair_success_rate'))} "
            f"| {fmt(r.get('attempts_per_question'))} | {r.get('avg_latency_s', 0.0):.2f} "
            f"| {r.get('avg_total_tokens', 0.0):.1f} |"
        )
    for model in skipped:
        lines.append(f"| `{model}` | skipped (not pulled) | – | – | – | – | – | – |")

    if skipped:
        lines.extend(
            [
                "",
                "## Skipped Models",
                "",
                "The following models were not present in `ollama list` and were skipped:",
                "",
            ]
        )
        for model in skipped:
            lines.append(f"- `{model}` (`ollama pull {model}`)")
    return "\n".join(lines) + "\n"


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

    try:
        for model in models:
            if not is_pulled(model, pulled):
                print(f"SKIP {model}: not pulled in Ollama (run `ollama pull {model}`)")
                skipped.append(model)
                continue

            print(f"RUN {model} (fast={fast_model}, dev n={len(items)})...")
            updated = replace(orig_cfg, strong_model=model)
            config.settings = updated
            llm.settings = updated
            nodes.settings = updated

            report = run_eval.evaluate(
                items,
                run_eval._solve_graph,
                system="graph",
                model=f"fast={fast_model},strong={model}",
                golden_path=golden_label,
                out_dir=args.reports_dir,
                split="dev",
                runs_note="Single full-dev run for strong-model comparison.",
            )
            evaluated.append({"model": model, **report})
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

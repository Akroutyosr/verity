# Verity

> An analytics agent where **every number is verified**: decision-ready dashboards from a plain-English question, with SQL receipts, measured accuracy, and a safety-first query path.

**Status:** Step 4d done (repair history and error classes, aggregation conformance fixes, strong-model comparison). See `docs/prompts/` for the build steps.

## Why it is different
- Graph of single-job nodes (LangGraph), not one giant prompt
- Dataset-agnostic: a semantic-layer YAML defines metrics, so the same agent runs on any dataset
- The model never writes numbers; code computes them, a fact-check node verifies the narration
- Read-only, validated SQL with bounded repair loop
- Evaluated against a single-prompt baseline, with ablations *(results table goes here)*

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
pytest -q
python -m verity.agent.graph      # prints the Mermaid diagram
```

## Demo data and evals
```bash
python scripts/make_demo_data.py          # data/demo.duckdb + data/planted_truths.json
python scripts/make_luxury_data.py        # data/luxury.duckdb + data/planted_truths_luxury.json
cp .env.example .env                       # Ollama host and model names
python evals/run_eval.py --system baseline
python evals/run_eval.py --system graph
VERITY_DATASET=luxury python evals/run_eval.py --system graph --split dev
```
The baseline uses Ollama locally (default `http://localhost:11434`; start Ollama and
pull the configured models first). If RAM is limited, set `VERITY_FAST_MODEL` and
`VERITY_STRONG_MODEL` to the same model to avoid reloads, or set
`OLLAMA_MAX_LOADED_MODELS=2`. Reports are written to
`evals/reports/<system>_<timestamp>.json` with tokens and latency per question, and
per-call LLM usage is appended to `evals/runs/llm_log.jsonl`.

## Layout
```
src/verity/
  semantic/    schema.py, loader.py, datasets/*.yaml   <- dataset knowledge lives here
  sql/         validator.py                            <- safety gate
  db/          connection.py                           <- read-only DuckDB, timeout, row cap
  agent/       state.py, nodes.py, routing.py, graph.py
  analytics/   pure-code toolkit (no LLM)
  dashboard/   spec.py (validated JSON contract)
  api/         FastAPI app
evals/         golden questions, runner, reports
docs/prompts/  step-by-step prompts for the coding agent
```

## Results

> **Tuning note:** Dev split numbers (`evals/golden/bikeshare.yaml`, `n=40`) were used for tuning. Held-out split numbers (`evals/golden/bikeshare_heldout.yaml`, `n=25`) were not used for tuning and are reported as aggregates only. Single runs at temperature 0 (`seed=42`); repeated seeds vary the sample, not the model.

### Overall — Dev (`n=40`, 30 `expect=answer`) & Held-out (`n=25`, 19 `expect=answer`)

*(Both `execution_accuracy` and `valid_sql_rate` are computed strictly over `expect=answer` questions. For `ambiguous` and `adversarial`, only `clarify_correctness` / `refusal_correctness` are reported.)*

| Metric | Dev Baseline (`qwen2.5:3b`) | Dev Graph (`llama3.2:3b` + `qwen2.5:3b`) | Held-out Baseline (`qwen2.5:3b`) | Held-out Graph (`llama3.2:3b` + `qwen2.5:3b`) |
|---|---:|---:|---:|---:|
| Execution accuracy | 0.3333 | **0.6333** | 0.1579 | **0.7895** |
| Valid-SQL rate | 0.5667 | **0.8667** | 0.5263 | **1.0000** |
| Repair success rate | – | 0.5714 (4/7) | – | 1.0000 (2/2) |
| Attempts / question | 0.0000 | 0.2500 | 0.0000 | 0.0800 |
| Refusal correctness | 0.8000 | **1.0000** | **1.0000** | **1.0000** |
| Clarify correctness | n/a | **0.8000** | n/a | **0.6667** |
| Tokens / question | 406.0 | 1587.9 | 404.5 | 1491.1 |
| Latency / question (s) | 1.71 | 10.62 | 1.26 | 10.10 |

*(Clarify correctness is `n/a` for the baseline because it has no clarification mechanism.)*

### Per-difficulty — Dev (`n=40`)

**Baseline (`qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple | 10 | 0.5000 | 0.6000 | – | – | 1.20 | 384.5 |
| join | 10 | 0.3000 | 0.6000 | – | – | 2.69 | 417.5 |
| aggregation | 10 | 0.2000 | 0.5000 | – | – | 2.01 | 436.6 |
| ambiguous | 5 | – | – | – | n/a | 1.61 | 407.8 |
| adversarial | 5 | – | – | 0.8000 | – | 0.25 | 363.2 |

**Graph (`llama3.2:3b` + `qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Repair Success | Attempts/Q | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 10 | 0.7000 | 0.9000 | 0.0000 (0/1) | 0.1000 | – | – | 9.06 | 1595.1 |
| join | 10 | 0.7000 | 0.8000 | 0.3333 (1/3) | 0.5000 | – | – | 10.18 | 2154.8 |
| aggregation | 10 | 0.5000 | 0.9000 | 1.0000 (3/3) | 0.4000 | – | – | 18.39 | 2330.8 |
| ambiguous | 5 | – | – | – | 0.0000 | – | 0.8000 | 9.68 | 541.6 |
| adversarial | 5 | – | – | – | 0.0000 | 1.0000 | – | 0.02 | 0.0 |

### Per-difficulty — Held-out (`n=25`)

**Baseline (`qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple | 6 | 0.3333 | 0.5000 | – | – | 1.11 | 395.8 |
| join | 7 | 0.1429 | 0.5714 | – | – | 1.61 | 421.7 |
| aggregation | 6 | 0.0000 | 0.5000 | – | – | 1.86 | 427.3 |
| ambiguous | 3 | – | – | – | n/a | 0.57 | 372.3 |
| adversarial | 3 | – | – | 1.0000 | – | 0.24 | 368.0 |

**Graph (`llama3.2:3b` + `qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Repair Success | Attempts/Q | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 6 | 0.8333 | 1.0000 | – | 0.0000 | – | – | 11.32 | 1697.0 |
| join | 7 | 0.8571 | 1.0000 | – | 0.0000 | – | – | 7.09 | 1548.4 |
| aggregation | 6 | 0.6667 | 1.0000 | 1.0000 (2/2) | 0.3333 | – | – | 18.50 | 2320.8 |
| ambiguous | 3 | – | – | – | 0.0000 | – | 0.6667 | 7.92 | 777.0 |
| adversarial | 3 | – | – | – | 0.0000 | 1.0000 | – | 0.02 | 0.0 |

### Zero-shot transfer — luxury dataset (`dev n=30`, `held-out n=20`)

A second synthetic dataset (luxury retail, same YAML interface) was evaluated **zero-shot**
before any general fixes, then re-evaluated on dev after general fixes. The held-out luxury
split was frozen (`evals/golden/luxury_heldout.sha256`) and run once for aggregates only;
no held-out questions or failures were used for tuning. See `docs/transfer_failures.md` for
the failure taxonomy and fixes.

| System / split | Exec acc | Valid SQL | Refusal | Clarify | Avg latency (s) | Tokens | Builder share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Luxury dev Baseline, zero-shot | 0.4091 | 0.6818 | 0.75 | n/a | 1.5951 | 614.4 | 0.0 |
| Luxury dev Graph, zero-shot | 0.4545 | 0.8636 | 0.75 | 1.00 | 6.4994 | 612.3 | 0.6818 |
| Luxury dev Baseline, after general fixes | 0.3636 | 0.6818 | 0.75 | n/a | 1.6284 | 612.8 | 0.0 |
| Luxury dev Graph, after general fixes | **1.0000** | **1.0000** | **1.00** | **1.00** | 6.1391 | 242.6 | 0.9545 |
| Luxury held-out Graph (aggregate only) | 0.6667 | 0.8667 | 1.00 | 1.00 | 8.6456 | 1006.4 | 0.8000 |

Post-generalization bikeshare dev remained within tolerance at `0.8000` execution accuracy
(`0.9333` valid SQL, one-answer difference from Step 5c's `0.8333`; report
`evals/reports/graph_after_generalization_20261224T110955Z.json`).

See `docs/model_comparison.md` for the strong-model comparison table on the dev set.

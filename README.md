# Verity

> An analytics agent where **every number is verified**: decision-ready dashboards from a plain-English question, with SQL receipts, measured accuracy, and a safety-first query path.

**Status:** Step 4c done (held-out eval split, conformance rules, strong-model comparison setup). See `docs/prompts/` for the build steps.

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
cp .env.example .env                       # Ollama host and model names
python evals/run_eval.py --system baseline
python evals/run_eval.py --system graph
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

### Overall — Dev (`n=40`) & Held-out (`n=25`)

| Metric | Dev Baseline (`qwen2.5:3b`) | Dev Graph (`llama3.2:3b` + `qwen2.5:3b`) | Held-out Baseline (`qwen2.5:3b`) | Held-out Graph (`llama3.2:3b` + `qwen2.5:3b`) |
|---|---:|---:|---:|---:|
| Execution accuracy | 0.3333 | **0.5667** | 0.1579 | **0.6316** |
| Valid-SQL rate | 0.6000 | **0.8333** | 0.5714 | **0.8947** |
| Repair success rate | – | 0.2857 (2/7) | – | 0.0000 (0/2) |
| Attempts / question | 0.0000 | 0.3250 | 0.0000 | 0.2400 |
| Refusal correctness | 0.8000 | **1.0000** | **1.0000** | **1.0000** |
| Clarify correctness | n/a | **0.8000** | n/a | **0.6667** |
| Tokens / question | 406.0 | 1337.8 | 404.5 | 1309.0 |
| Latency / question (s) | 1.71 | 10.08 | 1.26 | 10.22 |

*(Clarify correctness is `n/a` for the baseline because it has no clarification mechanism.)*

### Per-difficulty — Dev (`n=40`)

**Baseline (`qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple | 10 | 0.5000 | 0.6000 | – | – | 1.20 | 384.5 |
| join | 10 | 0.3000 | 0.6000 | – | – | 2.69 | 417.5 |
| aggregation | 10 | 0.2000 | 0.5556 | – | – | 2.01 | 436.6 |
| ambiguous | 5 | – | 0.6000 | – | n/a | 1.61 | 407.8 |
| adversarial | 5 | – | 1.0000 | 0.8000 | – | 0.25 | 363.2 |

**Graph (`llama3.2:3b` + `qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Repair Success | Attempts/Q | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 10 | 0.7000 | 1.0000 | 1.0000 (1/1) | 0.1000 | – | – | 7.77 | 1167.3 |
| join | 10 | 0.7000 | 0.9000 | 0.5000 (1/2) | 0.3000 | – | – | 8.81 | 1519.8 |
| aggregation | 10 | 0.3000 | 0.6000 | 0.0000 (0/4) | 0.9000 | – | – | 19.38 | 2288.2 |
| ambiguous | 5 | – | 1.0000 | – | 0.0000 | – | 0.8000 | 8.70 | 751.8 |
| adversarial | 5 | – | – | – | 0.0000 | 1.0000 | – | 0.02 | 0.0 |

### Per-difficulty — Held-out (`n=25`)

**Baseline (`qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple | 6 | 0.3333 | 0.5000 | – | – | 1.11 | 395.8 |
| join | 7 | 0.1429 | 0.5714 | – | – | 1.61 | 421.7 |
| aggregation | 6 | 0.0000 | 0.5000 | – | – | 1.86 | 427.3 |
| ambiguous | 3 | – | 1.0000 | – | n/a | 0.57 | 372.3 |
| adversarial | 3 | – | – | 1.0000 | – | 0.24 | 368.0 |

**Graph (`llama3.2:3b` + `qwen2.5:3b`)**

| Difficulty | n | Exec Acc | Valid-SQL | Repair Success | Attempts/Q | Refuse | Clarify | Avg Latency (s) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 6 | 1.0000 | 1.0000 | – | 0.0000 | – | – | 11.11 | 1383.2 |
| join | 7 | 0.5714 | 0.8333 | 0.0000 (0/1) | 0.4286 | – | – | 6.04 | 1353.3 |
| aggregation | 6 | 0.3333 | 0.8333 | 0.0000 (0/1) | 0.5000 | – | – | 19.93 | 2144.7 |
| ambiguous | 3 | – | 1.0000 | – | 0.0000 | – | 0.6667 | 8.95 | 695.0 |
| adversarial | 3 | – | – | – | 0.0000 | 1.0000 | – | 0.02 | 0.0 |

See `docs/model_comparison.md` for the strong-model comparison table on the dev set.

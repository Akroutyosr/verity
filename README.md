# Verity

> An analytics agent where **every number is verified**: decision-ready dashboards from a plain-English question, with SQL receipts, measured accuracy, and a safety-first query path.

**Status:** Step 1 done (demo data, golden set, single-prompt baseline). See `docs/prompts/` for the build steps.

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
| Metric | Baseline | Verity |
|---|---|---|
| Execution accuracy | – | – |
| Valid-SQL rate | – | – |
| Repair success rate | – | – |
| Tokens / question | – | – |

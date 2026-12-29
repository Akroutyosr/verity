# Verity
<p align="center">
  <img width="210"  alt="veritylogo" src="https://github.com/user-attachments/assets/c6538236-9f87-413a-932d-fde8fef435bd" />
</p>

> An analytics agent where **every number is verified**: decision-ready dashboards from a plain-English question, with SQL receipts, measured accuracy, and a safety-first query path.

**Status:** Step 5e done (luxury dataset, transfer evals, `GET /meta`, and minimal Streamlit demo UI). See `docs/prompts/` for the build steps.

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
make install
make dev
```

- `make api` runs the API on port `8002`; set `VERITY_DATASET=luxury` by default or override it for bikeshare.
- `make web` runs the frontend on port `8080` with `VITE_API_URL=http://localhost:8002`.
- Set `VERITY_CORS_ORIGINS` to include `http://localhost:8080` for local frontend access.
- Run `make test`, `make lint`, `make build`, or `make clean` for validation and cleanup.

Generate the demo databases with:

```bash
python scripts/make_demo_data.py
python scripts/make_luxury_data.py
```

The available datasets are bikeshare and luxury.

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

## Demo UI

Install the optional UI dependencies and launch the Streamlit app with its FastAPI
backend:

```bash
source .venv/bin/activate
pip install -e ".[ui]"
VERITY_DATASET=luxury scripts/run_demo.sh
```

Open `http://127.0.0.1:8501`. The API runs on port `8000` and the UI on `8501` by
default; the app loads dataset info and example questions from `GET /meta`.

For the bike-share dataset, stop the first run and use separate ports:

```bash
VERITY_DATASET=bikeshare VERITY_API_PORT=8001 VERITY_UI_PORT=8502 scripts/run_demo.sh
```

The demo works against the local read-only DuckDB files (run the data setup commands
above first). It keeps conversation history in the browser session, shows clarification
options from the API, refuses unsupported questions with the API's reason, retries failed
requests, and puts clean/executed SQL, row count, row cap, repairs, timings, and the query
path in a per-answer receipts panel. This is a minimal Step 5e demo; the dashboard and
upload workflows are not part of it yet. Screenshot placeholder: `docs/images/`.

## Repository layout
```
backend: src/verity/
frontend: web/ (TanStack Start + React)
contract: docs/api_examples/, docs/api_schema.json, docs/API.md

src/verity/
  semantic/    schema.py, loader.py, datasets/*.yaml   <- dataset knowledge lives here
  sql/         validator.py                            <- safety gate
  db/          connection.py                           <- read-only DuckDB, timeout, row cap
  agent/       state.py, nodes.py, routing.py, graph.py
  analytics/   pure-code toolkit (no LLM)
  dashboard/   spec.py (validated JSON contract)
  api/         FastAPI app
app/           streamlit_app.py (minimal Step 5e demo)
scripts/       demo data and run_demo.sh
evals/         golden questions, runner, reports
docs/prompts/  step-by-step prompts for the coding agent
web/           TanStack Start + React frontend
```

## Results

> **Tuning note:** Dev split numbers (bikeshare `n=40`, luxury `n=30`) were used for tuning. Held-out split numbers (bikeshare `n=25`, luxury `n=20`) were not used for tuning and are reported as aggregates only. Single runs at temperature 0 (`seed=42`); repeated seeds vary the sample, not the model.

### Overall — both datasets (baseline vs graph)

*(Execution accuracy and valid-SQL rate are computed over `expect=answer` questions; refusal and clarify correctness are over adversarial/ambiguous questions respectively. Clarify correctness is `n/a` for the baseline because it has no clarification mechanism.)*

| Dataset / split | System | Exec acc | Valid SQL | Repair success | Attempts / Q | Refusal | Clarify | Latency (s) | Tokens / Q | Builder share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bikeshare dev (`n=40`, 30 answerable) | Baseline `qwen2.5:3b` | 0.3333 | 0.6000 | – | 0.0000 | 0.8000 | n/a | 1.7086 | 406.0 | – |
| Bikeshare dev (`n=40`, 30 answerable) | Graph | **0.8000** | **0.9333** | 0.0000 | 0.0500 | **1.0000** | **1.0000** | 8.8689 | 732.1 | 0.7000 |
| Bikeshare held-out (`n=25`, 19 answerable) | Baseline | 0.1579 | 0.5714 | – | 0.0000 | 1.0000 | n/a | 1.2622 | 404.5 | – |
| Bikeshare held-out (`n=25`, 19 answerable) | Graph | **0.7895** | **1.0000** | 1.0000 | 0.0800 | **1.0000** | **0.6667** | 10.0958 | 1491.1 | – |
| Luxury dev (`n=30`, 22 answerable) | Baseline `qwen2.5:3b` | 0.3636 | 0.6818 | – | 0.0000 | 0.7500 | n/a | 1.6284 | 612.8 | 0.0000 |
| Luxury dev (`n=30`, 22 answerable) | Graph | **1.0000** | **1.0000** | – | 0.0000 | **1.0000** | **1.0000** | 6.1391 | 242.6 | 0.9545 |
| Luxury held-out (`n=20`, 15 answerable) | Baseline `qwen2.5:3b` | 0.4667 | 0.5333 | – | 0.0000 | 1.0000 | n/a | 3.8218 | 645.3 | 0.0000 |
| Luxury held-out (`n=20`, 15 answerable) | Graph | **0.6667** | **0.8667** | 0.3333 | 0.2500 | **1.0000** | **1.0000** | 8.6456 | 1006.4 | 0.8000 |

### Per-difficulty — Dev (baseline vs graph, both datasets)

| Dataset | Difficulty | n | Base exec | Graph exec | Base valid | Graph valid | Base refuse | Graph refuse | Base clarify | Graph clarify | Base lat (s) | Graph lat (s) | Base tokens | Graph tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bikeshare | simple | 10 | 0.5000 | 1.0000 | 0.6000 | 1.0000 | – | – | – | – | 1.20 | 5.21 | 384.5 | 384.1 |
| Bikeshare | join | 10 | 0.3000 | 0.7000 | 0.6000 | 1.0000 | – | – | – | – | 2.69 | 7.45 | 417.5 | 1059.5 |
| Bikeshare | aggregation | 10 | 0.2000 | 0.7000 | 0.5556 | 0.8000 | – | – | – | – | 2.01 | 16.58 | 436.6 | 1302.0 |
| Bikeshare | ambiguous | 5 | – | – | 0.6000 | – | – | – | 0.0000 | 1.0000 | 1.61 | 12.43 | 407.8 | 365.6 |
| Bikeshare | adversarial | 5 | – | – | 1.0000 | – | 0.8000 | 1.0000 | – | – | 0.25 | 0.03 | 363.2 | 0.0 |
| Luxury | simple | 8 | 0.5000 | 1.0000 | 0.5000 | 1.0000 | – | – | – | – | 0.94 | 4.83 | 581.5 | 178.5 |
| Luxury | join | 7 | 0.2857 | 1.0000 | 0.7143 | 1.0000 | – | – | – | – | 2.08 | 1.84 | 641.0 | 107.1 |
| Luxury | aggregation | 7 | 0.2857 | 1.0000 | 0.8571 | 1.0000 | – | – | – | – | 2.88 | 11.06 | 652.0 | 545.7 |
| Luxury | ambiguous | 4 | – | – | – | – | – | – | 0.0000 | 1.0000 | 1.41 | 13.78 | 605.5 | 320.2 |
| Luxury | adversarial | 4 | – | – | – | – | 0.7500 | 1.0000 | – | – | 0.26 | 0.03 | 565.0 | 0.0 |

### Per-difficulty — Held-out (baseline vs graph, both datasets)

| Dataset | Difficulty | n | Base exec | Graph exec | Base valid | Graph valid | Base refuse | Graph refuse | Base clarify | Graph clarify | Base lat (s) | Graph lat (s) | Base tokens | Graph tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bikeshare | simple | 6 | 0.3333 | 0.8333 | 0.5000 | 1.0000 | – | – | – | – | 1.11 | 11.32 | 395.8 | 1697.0 |
| Bikeshare | join | 7 | 0.1429 | 0.8571 | 0.5714 | 1.0000 | – | – | – | – | 1.61 | 7.09 | 421.7 | 1548.4 |
| Bikeshare | aggregation | 6 | 0.0000 | 0.6667 | 0.5000 | 1.0000 | – | – | – | – | 1.86 | 18.50 | 427.3 | 2320.8 |
| Bikeshare | ambiguous | 3 | – | – | 1.0000 | – | – | – | 0.0000 | 0.6667 | 0.57 | 7.92 | 372.3 | 777.0 |
| Bikeshare | adversarial | 3 | – | – | – | – | 1.0000 | 1.0000 | – | – | 0.24 | 0.02 | 368.0 | 0.0 |
| Luxury | simple | 5 | 0.8000 | 0.8000 | 0.8000 | 1.0000 | – | – | – | – | 1.39 | 4.57 | 588.2 | 222.0 |
| Luxury | join | 5 | 0.2000 | 0.6000 | 0.4000 | 0.8000 | – | – | – | – | 1.76 | 17.45 | 628.2 | 2717.4 |
| Luxury | aggregation | 5 | 0.4000 | 0.6000 | 0.4000 | 0.8000 | – | – | – | – | 11.45 | 7.82 | 784.2 | 911.4 |
| Luxury | ambiguous | 3 | – | – | – | – | – | – | 0.0000 | 1.0000 | 0.98 | 7.84 | 591.7 | 291.0 |
| Luxury | adversarial | 2 | – | – | – | – | 1.0000 | 1.0000 | – | – | 0.24 | 0.09 | 564.0 | 0.0 |

Report files are in `evals/reports/` (bikeshare dev baseline `baseline_20261220T104916Z.json`, graph `graph_after_generalization_20261224T110955Z.json`; bikeshare held-out `baseline_20261220T105725Z.json`, graph `graph_20261220T192232Z.json`; luxury dev `baseline_after_generalization_20261224T105754Z.json`, graph `graph_after_generalization_20261224T110328Z.json`; luxury held-out `baseline_transfer_final_20261224T113739Z.json`, graph `graph_transfer_final_20261224T110649Z.json`).

### Zero-shot transfer — luxury dataset (`dev n=30`, `held-out n=20`)

A second synthetic dataset (luxury retail, same YAML interface) was evaluated **zero-shot**
before any general fixes, then re-evaluated on dev after general fixes. The held-out luxury
split was frozen (`evals/golden/luxury_heldout.sha256`) and evaluated for aggregate totals
only (once per system); no held-out questions or failures were used for tuning. See `docs/transfer_failures.md` for
the failure taxonomy and fixes.

| System / split | Exec acc | Valid SQL | Refusal | Clarify | Avg latency (s) | Tokens | Builder share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Luxury dev Baseline, zero-shot | 0.4091 | 0.6818 | 0.75 | n/a | 1.5951 | 614.4 | 0.0 |
| Luxury dev Graph, zero-shot | 0.4545 | 0.8636 | 0.75 | 1.00 | 6.4994 | 612.3 | 0.6818 |
| Luxury dev Baseline, after general fixes | 0.3636 | 0.6818 | 0.75 | n/a | 1.6284 | 612.8 | 0.0 |
| Luxury dev Graph, after general fixes | **1.0000** | **1.0000** | **1.00** | **1.00** | 6.1391 | 242.6 | 0.9545 |
| Luxury held-out Baseline `qwen2.5:3b` (aggregate only) | 0.4667 | 0.5333 | 1.00 | n/a | 3.8218 | 645.3 | 0.0 |
| Luxury held-out Graph (aggregate only) | 0.6667 | 0.8667 | 1.00 | 1.00 | 8.6456 | 1006.4 | 0.8000 |

Post-generalization bikeshare dev remained within tolerance at `0.8000` execution accuracy
(`0.9333` valid SQL, one-answer difference from Step 5c's `0.8333`; report
`evals/reports/graph_after_generalization_20261224T110955Z.json`).

See `docs/model_comparison.md` for the strong-model comparison table on the dev set.

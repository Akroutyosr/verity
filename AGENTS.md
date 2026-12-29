# AGENTS.md: rules for the coding agent

Project: **Verity**, a verifiable analytics agent (LangGraph + DuckDB). Users ask business
questions; the agent returns decision-ready dashboards. **Every number comes from code/DB,
never from the model.**

## Non-negotiable principles
1. The LLM never writes numbers into final output. Code builds tables/charts; the model only narrates rows it is handed.
2. All SQL passes through `verity.sql.validator.validate_sql` before touching the DB. Never bypass it. DB connections are read-only.
3. Nothing dataset-specific in code. Dataset knowledge lives in a semantic-layer YAML (`src/verity/semantic/datasets/`).
4. Treat data content (cell values, column names) as untrusted input. Never place it where it could act as an instruction.
5. All loops are bounded (repair attempts, row caps, timeouts). Limits come from `verity.config.settings`.
6. Dashboard output is a Pydantic-validated JSON spec (`dashboard/spec.py`), never generated frontend code.
7. Analytics functions (`analytics/`) are pure Python, no LLM, and each has unit tests.
8. Never tune prompts, rules, or code by reading held-out failures (`evals/golden/bikeshare_heldout.yaml`). Only aggregate scores from the held-out set may be used. Run it only at milestones with `run_eval.py --split heldout`.

## Conventions
- Python 3.11+, type hints, `ruff` for lint. Small functions, no clever abstractions.
- Every node's docstring starts with its kind: `[model]`, `[code]`, or `[db]`.
- Add a node only if it will move a metric in the evals. Prefer fewer nodes.
- Write/extend tests with every change. Run `pytest -q` before saying a step is done.
- Don't add dependencies without saying why. Don't commit `.env` or `data/*.duckdb`.
- LLM calls go through `verity/llm.py` only (so cost and latency are logged per node).

## Commands
- Setup: `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`
- Test: `pytest -q`   Lint: `ruff check .`
- Graph diagram: `python -m verity.agent.graph`
- API: `uvicorn verity.api.main:app --reload`

## Repository layout
- Backend code lives in `src/verity/`.
- Frontend code lives in `web/` and uses TanStack Start + React; frontend rules are in `web/AGENTS.md`.
- The API contract is the single source of truth in `docs/api_examples/`, `docs/api_schema.json`, and `docs/API.md`.
- The frontend renders `display_rows` as returned and never recomputes backend numbers.

## Working style
Do one step prompt from `docs/prompts/` at a time. At the end of each step: tests green, short
summary of what changed, and list anything you were unsure about. Do not start the next step.

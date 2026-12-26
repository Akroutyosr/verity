# Step 7a dashboard dev evaluation

Code-first dashboard mode was evaluated on both datasets with 10 representative
dashboard phrasings each (overview, monitor, compare, diagnose, and
"what should we do" style questions). This is a **dev** measurement only; no
held-out questions were inspected, and no held-out files were modified.

## Method

- Tool: `evals/run_dashboard_eval.py` (one run per dataset via `VERITY_DATASET`).
- Path: live `run_question` through the full LangGraph, including the local LLM
  for `understand`/`match`, real read-only DuckDB execution, deterministic
  planner/panel execution, Pydantic `DashboardSpec` validation, and semantic
  metric/dimension validation.
- Model: `fast=llama3.2:3b,strong=qwen2.5:3b`.
- Dashboard mode in Step 7a is code-first: `insights` and `recommendations`
  are intentionally empty; no LLM narrator is called.
- Planted check: the diagnose question targeting each dataset's planted event
  was checked for the expected top waterfall driver
  (`W 34 St & 8 Ave` for bikeshare, `Dubai` for luxury).
- Reports, including per-question details and node usage:
  - `evals/reports/dashboard_bikeshare_step7a_20261226T103234Z.json`
  - `evals/reports/dashboard_luxury_step7a_20261226T103042Z.json`
- LLM call logs are tagged with run IDs in `evals/runs/llm_log.jsonl`
  (`dashboard_bikeshare_20261226T103234Z_1de348da`,
  `dashboard_luxury_20261226T103042Z_c79f2ae8`).

## Aggregate results

| metric | bikeshare | luxury |
| --- | ---: | ---: |
| questions | 10 | 10 |
| dashboard_rate | 0.90 | 0.80 |
| valid_spec_rate | 0.90 | 0.80 |
| panel_success_rate | 1.00 | 1.00 |
| planted_driver_hit_rate | 1.00 (1/1) | 1.00 (1/1) |
| all_panels_have_sql_rate | 1.00 | 1.00 |
| all_panels_have_takeaway_rate | 1.00 | 1.00 |
| avg_panels | 3.4 | 3.3 |
| confidence counts (low/medium/high) | 3 / 4 / 2 | 4 / 2 / 2 |
| avg_latency_s | 7.78 | 9.58 |
| p50_latency_s | 8.07 | 8.64 |
| p90_latency_s | 12.11 | 13.23 |
| total_llm_calls | 15 | 14 |
| avg_total_tokens_per_question | 377.3 | 373.7 |

`dashboard_rate` and `valid_spec_rate` are below 1.0 because free-form
phrasings occasionally did not reach a dashboard spec, primarily when the
fast model's `understand` result omitted a clear metric/period
(`What should we do about trips in 2025?`,
`Show me sales performance in 2025.`, and
`What should we do about net revenue in 2025?`). No panel execution failures
were observed on scenarios that produced a spec; per-panel failure isolation
is covered separately by `tests/test_step7a.py`.

Node usage from the tagged LLM logs:

| node | bikeshare calls | bikeshare avg latency (s) | luxury calls | luxury avg latency (s) |
| --- | ---: | ---: | ---: | ---: |
| understand | 10 | 6.13 | 10 | 8.23 |
| match | 5 | 2.91 | 4 | 2.42 |

Dashboard planning, panel execution, reconciliation, and layout made **zero**
LLM calls.

## Planted-truth checks and API examples

- **Bikeshare** (`docs/api_examples/dashboard_bikeshare.json`):
  - Question: `Why did trips drop in May 5-18, 2025?`
  - Headline: `trips moved from 6,045.00 to 6,433.00 (+388.00; +6.4%); W 34 St & 8 Ave was the largest negative station driver.`
  - Waterfall top driver: `W 34 St & 8 Ave` (`-71.00`, `7.5%` of absolute change),
    matching `data/planted_truths.json`.
  - Panels: 4 (`kpi_row`, `line`, `waterfall`, `table`), confidence `medium`
    (observed change smaller than normal trend variation).
- **Luxury** (`docs/api_examples/dashboard_luxury.json`):
  - Question: `Why did net revenue drop in Dubai in July-August 2025?`
  - Headline: `Net revenue moved from 804,795.87 to 370,554.03 (-434,241.84; -54.0%); Dubai was the largest negative city driver.`
    The KPI is generated from SQL/analytics and is `-434,241.84` (`-54.0%`)
    from `804,795.87` to approximately `370,554.03` (planted truth
    `370,554.04`; floating-point sum display rounds at the cent boundary).
  - Waterfall top driver: `Dubai` (`-434,241.84`, `100.0%` of absolute change),
    matching `data/planted_truths_luxury.json`.
  - Panels: 5 (`kpi_row`, `line`, `waterfall`, `fx_waterfall`, `table`),
    confidence `high`.

All numeric values above are produced by code/DB; the model is not used to
write numbers into the spec.

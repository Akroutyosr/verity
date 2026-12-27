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
- **Luxury** (`docs/api_examples/dashboard_luxury_broad_based.json`):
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

## Step 7a3: Proportional-baseline driver dispersion

Top-3-concentration ranking in `_rank_driver_candidates` was replaced with a
scale-free, bounded proportional-baseline dispersion score
(`verity.analytics.drivers.driver_dispersion`):

- `expected_i = previous_i * (total_change / previous_total)` (or `0.0` when `|previous_total| <= 1e-12`)
- `residual_i = change_i - expected_i`
- `L1 = sum(|residual_i|)`
- `scale = max(sum(|change_i|), 0.01 * sum(|previous_i|))`
- `dispersion = L1 / (L1 + scale)`

Properties: scale-free, `0.0` for exactly proportional movement, bounded in
`[0, 1)`, stable when `total_change` is near zero (via `scale` floor), and does
not favor dimensions merely because they have few segments.

### Threshold selection (`VERITY_DASHBOARD_MIN_DISPERSION = 0.25`)

Measured across all qualified dimensions on the three dev diagnose cases:

| Case | Dimension | Segments | `%` change range | Dispersion |
| --- | --- | ---: | --- | ---: |
| Bikeshare May 5-18, 2025 | `station` | 60 | `-48.6%` to `+64.8%` | **0.473** |
| Bikeshare May 5-18, 2025 | `neighborhood` | 8 | `-2.5%` to `+18.3%` | 0.386 |
| Bikeshare May 5-18, 2025 | `user_type` | 2 | `+4.0%` to `+13.2%` | 0.356 |
| Luxury Jul-Aug 2025 (unfiltered) | `boutique` | 48 | `-58.0%` to `+527.5%` | **0.486** |
| Luxury Jul-Aug 2025 (unfiltered) | `city` | 12 | `-54.0%` to `+52.7%` | **0.444** |
| Luxury Jul-Aug 2025 (unfiltered) | `category` | 6 | `-12.4%` to `+19.7%` | 0.366 |
| Luxury Jul-Aug 2025 (Dubai) | `home_country` | 13 | `-74.9%` to `-35.7%` | **0.191** |
| Luxury Jul-Aug 2025 (Dubai) | `maison` | 8 | `-62.4%` to `-39.4%` | 0.130 |
| Luxury Jul-Aug 2025 (Dubai) | `category` | 6 | `-62.1%` to `-45.9%` | 0.080 |
| Luxury Jul-Aug 2025 (Dubai) | `boutique` | 4 | `-58.0%` to `-40.4%` | 0.063 |
| Luxury Jul-Aug 2025 (Dubai) | `client_tier` | 3 | `-59.1%` to `-51.5%` | 0.054 |
| Luxury Jul-Aug 2025 (Dubai) | `channel` | 3 | `-55.8%` to `-40.4%` | 0.048 |
| Luxury Jul-Aug 2025 (Dubai) | `business_group` | 4 | `-54.8%` to `-51.6%` | 0.018 |

Setting `dashboard_min_dispersion = 0.25` cleanly separates genuine uneven
drivers (`0.356`–`0.486`) from the uniform Dubai-wide drop (`0.018`–`0.191`),
where every qualified dimension moves sharply downward by similar proportions.
When `max(dispersion) < dashboard_min_dispersion`, broad-based mode omits the
waterfalls, keeps `delta_table` (so `change_pct` shows the uniformity), emits
a `broad_based_change` fact, and builds a non-causal broad-based headline.

### Threshold calibration (`scripts/calibrate_dispersion.py`, seed=42, 400 trials/k)

Simulated unequal segment sizes (log-uniform ~1× to ~20×) for `k = 3, 6, 12`:
(1) uniform change (`-35%`, noise SD `4%`) for **false-driver rate**, and
(2) one planted outlier (`+5%` baseline, shock `±35%..80%`) for
**false-broad-based rate**.

| Threshold | False-driver rate | False-broad-based rate | k=3 (FD/FB) | k=6 (FD/FB) | k=12 (FD/FB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 14.7% | 0.0% | 15.5%/0.0% | 15.5%/0.0% | 13.0%/0.0% |
| 0.15 | 0.8% | 0.0% | 1.5%/0.0% | 0.8%/0.0% | 0.0%/0.0% |
| 0.20 | 0.2% | 0.2% | 0.2%/0.5% | 0.2%/0.0% | 0.0%/0.0% |
| 0.25 **← default** | **0.0%** | **0.4%** | 0.0%/1.2% | 0.0%/0.0% | 0.0%/0.0% |
| 0.30 | 0.0% | 1.2% | 0.0%/3.5% | 0.0%/0.0% | 0.0%/0.0% |
| 0.35 | 0.0% | 2.6% | 0.0%/6.0% | 0.0%/0.0% | 0.0%/1.8% |
| 0.40 | 0.0% | 5.5% | 0.0%/12.2% | 0.0%/0.5% | 0.0%/3.8% |

`0.25` keeps both false-driver (**0.0%**) and false-broad-based (**0.4%**) well
under 10% across all segment counts, so the default is kept unchanged.

### Step 7a3 dev dashboard eval results

Reports:
- `evals/reports/dashboard_bikeshare_step7a3_20261226T185859Z.json`
- `evals/reports/dashboard_luxury_step7a3_20261226T190124Z.json`

| metric | bikeshare (n=10) | luxury (n=11) |
| --- | ---: | ---: |
| dashboard_rate | 1.00 (10/10) | 1.00 (11/11) |
| valid_spec_rate | 1.00 (10/10) | 1.00 (11/11) |
| clarified_count / error_count | 0 / 0 | 0 / 0 |
| panel_success_rate | 1.00 | 1.00 |
| planted_driver_hit_rate | 1.00 (1/1) | 0.00\* (0/1) |
| avg_latency_s | 2.01 | 1.58 |
| p50 / p90 latency_s | 2.30 / 3.17 | 1.70 / 3.08 |
| avg / p50 / p90 llm_ms | 1789.5 / 2105.1 / 2907.8 | 1182.2 / 1463.6 / 2711.4 |
| understand / match LLM calls | 0 / 6 | 0 / 6 |
| avg_total_tokens_per_question | 106.7 | 98.4 |

*\*On unfiltered luxury Jul–Aug 2025, `evals/run_dashboard_eval.py` checks only
the first waterfall's top row (`boutique`: `Paris - Champs-Élysées`); `Dubai` is
the top negative `city` driver in waterfall #2 (`by="city"`).*

### Read-only diagnosis of `hs-lux-07` (`dashboard_phrasings_heldout_style.yaml`)

- Question: `"Why did net revenue fall in Dubai in July-August 2025?"`
- Frozen expectation: `expected_top_driver: "Dubai"` (from pre-7a2 behavior).
- Status: **stale expectation** — after Step 7a2 excluded filtered dimensions
  (`city = 'Dubai'`), `Dubai` can no longer appear as a waterfall driver. The
  frozen YAML and its `.sha256` were left untouched; `evals/run_dashboard_eval.py`
  already removed `expected_top_driver: "Dubai"` from the filtered question and
  added the unfiltered Dubai check, and now separates `clarified_count` from
  `error_count`.

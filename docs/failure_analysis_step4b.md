# Step 4b Failure Analysis (3 Stratified Runs, n=20 each, seeds 1–3)

Reports:
- Seed 1: `evals/reports/graph_20261219T224501Z.json` (`exec_acc=0.6667`, `valid_sql_rate=1.0000`, `repair_success_rate=1.0000`, 4 failures)
- Seed 2: `evals/reports/graph_20261219T224732Z.json` (`exec_acc=0.4167`, `valid_sql_rate=0.8333`, `repair_success_rate=0.7143`, 7 failures)
- Seed 3: `evals/reports/graph_20261219T225200Z.json` (`exec_acc=0.7500`, `valid_sql_rate=1.0000`, `repair_success_rate=1.0000`, 4 failures)

Aggregate (mean (min–max)):
- `execution_accuracy`: **0.6111 (0.4167–0.7500)** (vs fair baseline **0.5000 (0.4167–0.5833)**)
- `valid_sql_rate`: **0.9444 (0.8333–1.0000)** (vs fair baseline **0.7569 (0.7059–0.8000)**)
- `repair_success_rate`: **0.9048 (0.7143–1.0000)**
- `refusal_correctness`: **1.0000 (1.0000–1.0000)** (vs fair baseline **0.8333 (0.7500–1.0000)**)
- `clarify_correctness`: **0.9167 (0.7500–1.0000)** (vs fair baseline **0.0000**)

## What Step 4b Eliminated Completely
- **0 placeholder errors** (`<date>`, `<resolved_entities.*>`, `<MASKED>`) across all 60 question evaluations.
- **0 wrong `user_type` literals** (`'Member'`, `'Customer'`, `'Subscriber'`) in final queries.
- **0 wrong-column entity filters** (`station_name = 'Williamsburg'` or `'Harlem'` instead of `neighborhood`) in final queries.
- **0 wrong `start_station_id` vs `end_station_id` join errors** on `bs-015` (all runs joined on `trips.end_station_id = stations.station_id`).
- **0 date-range misses** on single-window queries (`bs-017`, `bs-019`, `bs-028`, `bs-029`).

---

## Remaining Failures Grouped by Cause (15 total across 60 question evaluations)

### Group 1: `SELECT`/`GROUP BY` Granularity & Wrong Metric Column (6 failures)
Not caught by filter-conformance checks because no filter value is wrong; the model picked the wrong grouping column or wrong aggregation.
- **`bs-013` (seeds 1, 3)** — *"How many trips were taken in each neighborhood?"*
  - Raw SQL selected `station_name AS neighborhood ... GROUP BY station_name` instead of `s.neighborhood` (on seed 1 it also wrote an unjoined `WHERE station_name IN (SELECT DISTINCT start_station_id FROM trips)`).
- **`bs-026` (seed 2)** — *"What are the top 5 neighborhoods by total trips?"*
  - Raw SQL selected `station_name AS neighborhood, SUM(duration_min) AS total_trips ... GROUP BY station_name`.
- **`bs-006` (seeds 2, 3)** — *"What is the maximum station capacity?"*
  - Raw SQL added an unrequested `GROUP BY station_name`, returning 60 rows instead of the scalar `MAX(capacity)`.
- **`bs-004` (seed 2)** — *"How many stations are in Williamsburg?"*
  - Raw SQL unnecessarily joined `trips` (`COUNT(s.station_id)`), counting trips rather than distinct stations.

### Group 2: Complex Multi-Window Percentage-Change Formula Errors (3 failures)
- **`bs-030` (seeds 1, 2, 3)** — *"By what percentage did trips starting at W 34 St & 8 Ave change during May 5-18, 2025 compared with the previous 14 days (April 21 - May 4, 2025)?"*
  - Seed 1: divided `(during - prior)` by total `COUNT(*)` across all history instead of `prior_window`.
  - Seed 2: failed conformance after repair cap (`Date range must be started_at >= '2025-04-21' AND started_at < '2025-05-05'`); used `BETWEEN date_trunc('day', '2025-04-21') AND ...`.
  - Seed 3: placed `started_at >= '2025-04-21' AND started_at < '2025-05-05'` in `WHERE`, so `FILTER (WHERE started_at >= '2025-05-05' ...)` evaluated to `0`!

### Group 3: Extra Unrequested Filter / Missing `LIMIT 1` / Wrong Subquery (5 failures)
- **`bs-010` (seed 1)** — *"How many trips used station s001 as their start station?"*
  - Kept the required `trips.start_station_id = 's001'` AND added an impossible extra `AND trips.start_station_id IN (SELECT station_id FROM stations WHERE station_name = 's001')`.
- **`bs-027` (seed 1)** — *"How many trips started during the rainy week of November 11-17, 2024?"*
  - Added an extra `AND stations.station_name ILIKE '%rainy%'` (returned 0 rows).
- **`bs-015` (seed 2)** — *"What was the average duration of casual trips ending in Brooklyn Heights, excluding trips under 1 minute?"*
  - Used `duration_min > 1` instead of `>= 1` and added a bizarre self-join on `started_at`.
- **`bs-022` (seed 2)** — *"Which month in 2024 had the most trips?"*
  - Correct `GROUP BY` and `ORDER BY trips DESC`, missing `LIMIT 1`.
- **`bs-024` (seed 2)** — *"What was the percentage change in total trips from 2024 to 2025?"*
  - Stopped at repair cap with invalid SQL (`CAST(... AS PERCENT)`, `trips` used as a column name, `'2024-01-00'`).

### Group 4: Ambiguous Question Routed to `data` (1 failure)
- **`bs-034` (seed 3)** — *"Show trips by area."*
  - `understand` classified `"area"` as `neighborhood` (`intent="data"`) instead of asking for clarification (`neighborhood` vs `station`).

## Why These Remain
1. Most remaining errors are **pure SQL reasoning errors** by `qwen2.5:3b` (wrong `GROUP BY`, missing `LIMIT 1`, wrong denominator/formula in multi-window percentage change, or unnecessary extra filters/joins).
2. A single targeted follow-up (e.g., Step 5's `retrieve_schema` narrowing + few-shot examples for percentage-change CTEs and `GROUP BY` alignment) or a stronger SQL model is the natural lever — `validate_sql` + `check_conformance` + `dry_run` already drove `valid_sql_rate` to **94.4% mean (100% on 2 of 3 seeds)**.

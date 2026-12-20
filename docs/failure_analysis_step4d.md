# Step 4d Failure Analysis — Dev Aggregation Weak Spot

Source: latest pre-fix dev graph report `evals/reports/graph_20261220T110745Z.json` (dev split only, `n=40`; aggregation subset `n=10`, 7 failures).

## Dev aggregation failures

| ID | Question | Raw SQL | Final error / wrong-result reason | Attempts |
|---|---|---|---|---:|
| bs-022 | Which month in 2024 had the most trips? | `SELECT s.station_name, s.neighborhood, t.user_type, MAX(t.trips) AS most_trips FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE t.started_at >= '2024-01-01' AND t.started_at < '2025-01-01' GROUP BY s.station_name, s.neighborhood, t.user_type ORDER BY most_trips DESC LIMIT 1` | `unknown column: t.trips` (metric name used as a column); also grouped by station/user instead of month | 2 |
| bs-023 | What was the average trip duration by user type, excluding trips under 1 minute? | `SELECT user_type, AVG(duration_min) AS avg_duration_min FROM trips WHERE duration_min > 1 GROUP BY user_type` | Wrong result: metric filter drifted from `duration_min >= 1` to `duration_min > 1` | 0 |
| bs-024 | What was the percentage change in total trips from 2024 to 2025? | `SELECT ((SUM(CASE WHEN started_at >= '2024-01-01' AND started_at < '2024-02-01' THEN 1 ELSE 0 END) - SUM(CASE WHEN started_at >= '2025-01-01' AND started_at < '2025-02-01' THEN 1 ELSE 0 END)) * 100 / SUM(CASE WHEN started_at >= '2024-01-01' OR started_at < '2025-01-01' THEN 1 ELSE 0 END)) AS trips_percentage_change FROM trips` | Wrong result: wrong year windows and wrong percentage denominator | 0 |
| bs-025 | How many trips per day on average were taken in summer 2024 (June through August)? | `SELECT AVG(CAST(started_at AS DATE) - DATE_TRUNC('day', CAST(started_at AS DATE)) * 1.0 / COUNT(DISTINCT CAST(start_station_id AS DATE)) AS avg_trips_per_day FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE started_at >= '2024-06-01' AND started_at < '2024-09-01' GROUP BY s.neighborhood` | `parse error: Expecting )`; also spurious join and `GROUP BY` not requested | 3 |
| bs-026 | What are the top 5 neighborhoods by total trips? | `SELECT s.neighborhood, SUM(t.trips) as total_trips FROM stations s JOIN trips t ON s.station_id = t.start_station_id GROUP BY s.neighborhood ORDER BY total_trips DESC LIMIT 5` | `unknown column: t.trips` (metric name used as a column instead of `COUNT(*)`) | 1 |
| bs-027 | How many trips started during the rainy week of November 11-17, 2024? | `SELECT COUNT(*) AS trips FROM trips JOIN stations ON trips.start_station_id = stations.station_id JOIN weather_daily ON CAST(trips.started_at AS DATE) >= date_trunc('week', '2024-11-11') AND CAST(trips.started_at AS DATE) < date_trunc('week', '2024-11-18') WHERE trips.started_at >= '2024-11-11' AND trips.started_at < '2024-11-18' FILTER (WHERE weather_daily.precip_mm > 0)` | `parse error: Invalid expression / Unexpected token`; trailing `FILTER` and spurious weather join | 3 |
| bs-030 | By what percentage did trips starting at W 34 St & 8 Ave change during May 5-18, 2025 compared with the previous 14 days (April 21 - May 4, 2025)? | `SELECT ((COUNT(*) FILTER (WHERE T1.started_at >= '2025-04-21' AND T1.started_at < '2025-05-05') - COUNT(*) FILTER (WHERE T1.started_at >= '2025-05-05' AND T1.started_at < '2025-05-19')) * 1.0 / COUNT(*)) AS trips_percentage_change FROM trips AS T1 JOIN stations AS T2 ON T1.start_station_id = T2.station_id WHERE T2.station_name = 'W 34 St & 8 Ave'` | Wrong result: percentage-change windows/denominator and direction wrong | 0 |

## Grouped by cause

### 1. Metric name used as a column / wrong aggregate (bs-022, bs-026)
The model wrote `MAX(t.trips)` / `SUM(t.trips)` instead of the semantic-layer expression `COUNT(*)`.
**General fix:** generation and repair system prompts now include explicit rules that metric names are labels,
never columns (`SUM(metric_name)` / `MAX(metric_name)` / `SELECT metric_name` are forbidden), positive examples
(`SELECT expression AS metric_name FROM table ...`), and each metric's declared filter verbatim. The output
must start with `SELECT`/`WITH`; `METRIC` definitions are never emitted as SQL. Repair prompts also receive the
previous failed attempts (SQL, error, error class) so the same unknown-column failure is not repeated.
Tests: `tests/test_core_graph.py::test_generate_sql_uses_semantic_context_and_strips_fences`,
`test_repair_prompt_lists_previous_attempts_without_angle_bracket_tags`.

### 2. Requested breakdown ignored (bs-022) and spurious grouping/joins (bs-025, bs-027)
- bs-022 asked for a **month** breakdown but grouped by station/user; time-grain groupings were not checked.
- bs-025/bs-027 added a `GROUP BY neighborhood` / weather join not requested by the question.
**General fix:** added a time-breakdown constraint (`month`, `day`, `week`, `year`, `quarter`, `hour`) plus a
pure-code conformance check that the outer query selects and groups by a matching time bucket
(`date_trunc`, `EXTRACT`, `strftime`, or `CAST(... AS DATE)` for day). "per day on average" is treated as a
rate metric, not a breakdown. Prompt rules now say not to add `GROUP BY`, `JOIN`, or `WHERE` filters unless the
question or a required predicate asks for them.
Tests: `tests/test_validator.py::test_time_breakdown_constraint_and_conformance`,
`test_zero_conformance_false_positives_on_dev_and_heldout` (runs the validator on dev and held-out gold SQL only).

### 3. Percentage-change / ratio shapes (bs-024, bs-030)
Both wrote ad-hoc arithmetic with the wrong windows or denominator.
**General fix:** the DuckDB cheat sheet used by both generate and repair now includes a template: compute each
window in a subquery/CTE with `COUNT(*) FILTER (WHERE window condition)` (or `SUM(...) FILTER`), then combine
as `(later - earlier) * 100.0 / earlier`; never divide by the whole-table `COUNT(*)`. A ratio/share template is
also included.
Tests: asserted in `test_generate_sql_uses_semantic_context_and_strips_fences` and
`test_repair_prompt_includes_extra_filter_hint`.

### 4. Metric filter operator drift (bs-023)
The query used `duration_min > 1` instead of the declared `duration_min >= 1`.
**General fix:** metric rules now list each metric's declared filters and explicitly instruct copying filter
operators verbatim (`>=` vs `>`). No question-specific rule was added.

### 5. Parse/syntax failures (bs-025, bs-027)
Malformed expressions (`Expecting )`, trailing `FILTER (WHERE ...)` not attached to an aggregate).
**General fix:** repair prompt now includes the metric rules, the percentage-window template, and an explicit
parse-error instruction to return one complete balanced SELECT and to attach `FILTER (WHERE ...)` directly to
an aggregate. Repair attempt history also records error classes (`parse`, `unknown column`, `unknown table`,
`conformance`, `value-existence`, `execution`, `timeout`) and stops early after two consecutive attempts with
the same error class or the same SQL.
Tests: `tests/test_core_graph.py::test_repair_stops_early_on_repeated_error_class`,
`test_repair_stops_after_max_attempts_on_permanent_failure`,
`tests/test_validator.py::test_classify_error_covers_all_classes`.

## No question-specific rules added
bs-027 mentions "rainy week" but the gold query only filters the explicit date window; that remains a general
"do not add joins/filters not asked for" prompt rule rather than a question-specific rule.

## Post-fix dev validation
Final dev graph report `evals/reports/graph_20261220T191507Z.json` (same `n=40`, `qwen2.5:3b` strong):
- Execution accuracy: `0.6333` (up from `0.5667`).
- Valid-SQL rate: `0.8667` (up from `0.8000` under the answer-only metric definition).
- Repair success rate: `0.5714` (`4/7`, up from `0.2857` / `2/7`).
- Attempts per question: `0.2500` (down from `0.3250`).
- Aggregation execution accuracy: `0.5000` (up from `0.3000`), aggregation valid-SQL `0.9000`.
- Ambiguous clarify correctness stayed `0.8000`; refusal correctness stayed `1.0000`.

Remaining dev failures from the final dev report are still general, not question-specific:
1. **Unrequested filter/join or wrong window scope** (bs-001, bs-004, bs-024, bs-027, bs-030):
   added a 2024 filter on an all-time question, joined `trips` when counting stations, used wrong
   percentage-change windows, or put a prior-window predicate in the outer `WHERE`.
2. **SQL syntax / subquery shape** (bs-008, bs-014, bs-020): `FILTER (WHERE ...)` placed after `WHERE`
   or after a subquery instead of on an aggregate, or an invalid correlated join (`day`).
3. **Wrong aggregation/grain or metric expression** (bs-018, bs-023, bs-025): tautological
   neighborhood comparison, missing SQL for the filtered average, and `COUNT(*)` grouped by day instead
   of the `avg_trips_per_day` metric. One ambiguous question (bs-034) was answered instead of clarified.

Held-out results were checked only as aggregates (`n=25`, once): execution accuracy `0.7895`,
valid-SQL rate `1.0000`, repair success `1.0000 (2/2)`, attempts/question `0.0800`, refusal `1.0000`,
clarify `0.6667`.

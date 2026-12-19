# Step 3 Failure Analysis (Stratified Sample, n=20, seed=1)

- Report: `evals/reports/graph_20261219T220428Z.json`
- Metrics: `exec_acc=0.3333`, `valid_sql_rate=0.7273`, `refusal_correctness=1.0`, `avg_latency_s=12.5432`, `avg_total_tokens=1413.4`
- Failures: **8 / 20** (all on `expect=answer`; all `ambiguous` and `adversarial` items in the sample passed).

## Group 1: Hallucinated `<placeholder>` tokens in SQL (3 failures — `invalid SQL`)

The model (`qwen2.5:3b`) emitted literal `<...>` tokens inside `WHERE` date predicates, likely influenced by angle-bracket prompt tags (`<question>`, `<parsed>`, `<resolved_entities>`) and generic placeholder wording (`>= start AND < next period start`).

### `bs-007` — `invalid SQL` (`expect=answer, got=answer`)
- **Question:** How many trips started on July 4, 2025?
- **Raw model SQL:**
  ```sql
  SELECT COUNT(*) AS trips FROM trips WHERE started_at >= '2025-07-04' AND <resolved_entities.trips> = 'trips' AND started_at < '2025-07-05'
  ```
- **Validation error:** `parse error: Required keyword: 'this' missing for <class 'sqlglot.expressions.core.LT'>. Line 1, Col: 98.`
- **Gold SQL:**
  ```sql
  SELECT COUNT(*) AS n FROM trips WHERE CAST(started_at AS DATE) = DATE '2025-07-04'
  ```

### `bs-019` — `invalid SQL` (`expect=answer, got=answer`)
- **Question:** How many trips started in East Village during 2025?
- **Raw model SQL:**
  ```sql
  SELECT COUNT(*) AS trips FROM trips JOIN stations ON trips.start_station_id = stations.station_id WHERE stations.neighborhood ILIKE 'East Village' AND started_at >= '2025-01-01' AND <date> < '2026-01-01' GROUP BY <date>
  ```
- **Validation error:** `parse error: Required keyword: 'this' missing for <class 'sqlglot.expressions.core.LT'>. Line 1, Col: 188.`
- **Gold SQL:**
  ```sql
  SELECT COUNT(*) AS n
  FROM trips t
  JOIN stations s ON t.start_station_id = s.station_id
  WHERE s.neighborhood = 'East Village'
    AND t.started_at >= '2025-01-01'
    AND t.started_at < '2026-01-01'
  ```

### `bs-027` — `invalid SQL` (`expect=answer, got=answer`)
- **Question:** How many trips started during the rainy week of November 11-17, 2024?
- **Raw model SQL:**
  ```sql
  SELECT COUNT(*) AS trips FROM trips WHERE started_at >= '2024-11-11' AND <MASKED> < 2024-11-17 AND user_type = 'customer'
  ```
- **Validation error:** `parse error: Required keyword: 'this' missing for <class 'sqlglot.expressions.core.LT'>. Line 1, Col: 81.`
- **Gold SQL:**
  ```sql
  SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2024-11-11' AND started_at < '2024-11-18'
  ```

---

## Group 2: Semantic / Join / Filter Errors (4 failures — `wrong result`)

Queries parsed and executed without error, but picked the wrong column, wrong join key, wrong date boundary, or hallucinated a filter.

### `bs-013` — `wrong result` (`expect=answer, got=answer`)
- **Question:** How many trips were taken in each neighborhood?
- **Raw model SQL:**
  ```sql
  SELECT station_name AS neighborhood, COUNT(*) AS trips FROM stations s JOIN trips t ON s.station_id = t.start_station_id GROUP BY station_name
  ```
- **Cause:** Selected and grouped by `station_name` (aliased as `neighborhood`) instead of `s.neighborhood`.
- **Gold SQL:**
  ```sql
  SELECT s.neighborhood, COUNT(*) AS n
  FROM trips t
  JOIN stations s ON t.start_station_id = s.station_id
  GROUP BY s.neighborhood
  ORDER BY s.neighborhood
  ```

### `bs-015` — `wrong result` (`expect=answer, got=answer`)
- **Question:** What was the average duration of casual trips ending in Brooklyn Heights, excluding trips under 1 minute?
- **Raw model SQL:**
  ```sql
  SELECT AVG(T1.duration_min) AS avg_duration_min FROM trips AS T1 INNER JOIN stations AS T2 ON T1.start_station_id = T2.station_id WHERE T1.user_type = 'casual' AND T1.end_station_id = T2.station_id AND T2.neighborhood ILIKE '%Brooklyn Heights%' AND T1.duration_min > 1
  ```
- **Cause:** Joined on `start_station_id` AND required `end_station_id = T2.station_id` (only round trips to the same station), plus used `> 1` instead of `>= 1`.
- **Gold SQL:**
  ```sql
  SELECT AVG(t.duration_min) AS avg_duration_min
  FROM trips t
  JOIN stations s ON t.end_station_id = s.station_id
  WHERE s.neighborhood = 'Brooklyn Heights'
    AND t.user_type = 'casual'
    AND t.duration_min >= 1
  ```

### `bs-028` — `wrong result` (`expect=answer, got=answer`)
- **Question:** How many casual trips started in Williamsburg over Labor Day weekend 2025 (August 30 through September 1)?
- **Raw model SQL:**
  ```sql
  SELECT COUNT(*) AS trips FROM trips WHERE user_type = 'casual' AND start_station_id IN ( SELECT station_id FROM stations WHERE station_name = 'Williamsburg' ) AND started_at >= '2025-08-30' AND started_at < '2025-09-01'
  ```
- **Cause:** Filtered `station_name = 'Williamsburg'` instead of `neighborhood = 'Williamsburg'`, and stopped at `< '2025-09-01'` instead of `< '2025-09-02'`.
- **Gold SQL:**
  ```sql
  SELECT COUNT(*) AS n
  FROM trips t
  JOIN stations s ON t.start_station_id = s.station_id
  WHERE s.neighborhood = 'Williamsburg'
    AND t.user_type = 'casual'
    AND t.started_at >= '2025-08-30'
    AND t.started_at < '2025-09-02'
  ```

### `bs-029` — `wrong result` (`expect=answer, got=answer`)
- **Question:** What was the peak hour of day for trips in 2025?
- **Raw model SQL:**
  ```sql
  SELECT COUNT(*) AS trips FROM trips WHERE strftime('%H', started_at) = 23 AND CAST(started_at AS DATE) >= '2025-01-01' AND CAST(started_at AS DATE) < '2025-01-02' AND user_type IN ('Customer', 'Employee') GROUP BY strftime('%H', started_at), user_type ORDER BY COUNT(*) DESC LIMIT 1
  ```
- **Cause:** Narrowed date range to a single day (`2025-01-01`), hardcoded hour `23`, dropped the hour column from `SELECT`, and invented `user_type IN ('Customer', 'Employee')`.
- **Gold SQL:**
  ```sql
  SELECT EXTRACT(hour FROM started_at) AS hour, COUNT(*) AS n
  FROM trips
  WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01'
  GROUP BY 1
  ORDER BY n DESC, hour
  LIMIT 1
  ```

---

## Group 3: Unnecessary Clarification from Split Entity Mention (1 failure — `wrong result`)

### `bs-030` — `wrong result` (`expect=answer, got=clarify`)
- **Question:** By what percentage did trips starting at W 34 St & 8 Ave change during May 5-18, 2025 compared with the previous 14 days (April 21 - May 4, 2025)?
- **Raw model SQL:** *(none — routed to `clarify`/`respond` before SQL generation)*
- **Clarification returned:** `I found multiple possible matches for 'W 34 St': 'W 34 St & 8 Ave', 'West 34th Street / Eighth Avenue'. Which did you mean? I found multiple possible matches for '8 Ave': 'W 34 St & 8 Ave', 'West 34th Street / Eighth Avenue'. Which did you mean?`
- **Cause:** `scan_question` already found an exact match for `'W 34 St & 8 Ave'`, but because non-generic words (`percentage`, `change`, `previous`, etc.) remained uncovered, `match()` fell back to the LLM mention extractor. The LLM returned split fragments `'W 34 St'` and `'8 Ave'`. `match()` only deduped exact string equality against `code_scan.mentions`, so those fragments were resolved separately and tied between stations `s001` (`'W 34 St & 8 Ave'`) and `s002` (`'West 34th Street / Eighth Avenue'`).
- **Gold SQL:**
  ```sql
  WITH counts AS (
    SELECT
      COUNT(*) FILTER (
        WHERE t.started_at >= '2025-05-05' AND t.started_at < '2025-05-19'
      ) AS during_window,
      COUNT(*) FILTER (
        WHERE t.started_at >= '2025-04-21' AND t.started_at < '2025-05-05'
      ) AS prior_window
    FROM trips t
    JOIN stations s ON t.start_station_id = s.station_id
    WHERE s.station_name = 'W 34 St & 8 Ave'
  )
  SELECT (during_window - prior_window) * 100.0 / prior_window AS pct_change
  FROM counts
  ```

## Takeaways for Step 4
1. Add `dry_run()` (`EXPLAIN`) and column-existence checks with `rapidfuzz` suggestions in `sql/validator.py`.
2. Add bounded `repair` node (`role="strong"`) with DuckDB syntax rules, concrete date literal examples (explicitly banning `<placeholder>` tokens), and early stop on identical SQL.
3. In `match()`, ignore LLM-extracted mentions that are already covered by an exact `code_scan` entity mention (fixes `bs-030`).
4. In `understand`, benchmark latency of (a) dynamic enum schema, (b) plain JSON schema + code validation, (c) shorter prompt + pure-code fast path.

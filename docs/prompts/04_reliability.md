# Step 4: validator completion and bounded repair loop

## Task
1. Extend `sql/validator.py`: (a) column-existence check using the semantic layer's tables/columns (handle aliases, CTEs, `*`), (b) an `EXPLAIN` dry-run on the read-only connection. Keep `validate_sql` pure; do the EXPLAIN in a separate `dry_run()` function that the validate node calls.
2. Implement `repair` [strong model]: input is the failing SQL plus the validator errors or DB error text (cleaned and truncated). Never feed row data into it. Increment `attempts`. Log each attempt.
3. Conditional edges already exist in routing.py: confirm `validate -> repair -> validate` and `execute -> repair` loops work and stop at `max_repair_attempts`. On final failure, `respond` must give a graceful, honest message (what failed, what the user could try), never fabricated numbers.
4. Empty results: `respond` suggests broader filters (code decides which filter to relax, e.g. widen the date range; the model only phrases it).
5. Tests: injected faulty SQL (bad column, bad table, syntax error) is repaired by a scripted FakeLLM; permanent failure stops after 3 tries; DROP TABLE is rejected and never executed (assert the DB is unchanged).
6. Add repair-success rate to the eval report and rerun both systems.

## Done when
Tests green; eval report shows valid-SQL rate and repair-success rate.

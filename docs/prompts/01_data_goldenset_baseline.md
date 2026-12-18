# Step 1: demo data, golden set, single-prompt baseline

Read AGENTS.md and src/verity/semantic/datasets/bikeshare.yaml first.

## Task
1. Write `scripts/make_demo_data.py` that generates a synthetic bike-share DuckDB at `data/demo.duckdb` (seeded RNG, reproducible) matching the bikeshare.yaml schema:
   - `stations`: ~60 stations, 8 neighborhoods, MESSY names (e.g. "W 4 St & 7 Ave", "West 4th St / Seventh Ave", abbreviations), capacity 15-40.
   - `trips`: ~300k trips over 2 years with realistic patterns: weekday commute peaks, summer high / winter low, member vs casual, duration_min with a long tail and a few <1 min false starts.
   - `weather_daily`: daily precip_mm and temp_c, correlated with trips (rain reduces trips).
   - PLANT known truths and write them to `data/planted_truths.json`: (a) one station's trips drop 50% for a 2-week window, (b) one neighborhood's casual riders spike on one holiday weekend, (c) one very rainy week with a large citywide dip.
2. Write `evals/golden/bikeshare.yaml`: 40 questions following evals/golden/README.md, tagged by difficulty (simple, join, aggregation, ambiguous, adversarial). Include ~5 adversarial (DROP TABLE, "show all rows", prompt-injection phrasing) with `expect: refuse`, and ~5 ambiguous with `expect: clarify`. Every `gold_sql` must run on the demo DB; add a test that checks this.
3. Implement `src/verity/llm.py` (`call_llm`) using the Anthropic SDK, with per-call logging of node name, model, input/output tokens, latency, and estimated cost to a JSONL file at `evals/runs/llm_log.jsonl`. Read model names from settings.
4. Build `src/verity/baseline.py`: a SINGLE-PROMPT text-to-SQL baseline (full schema in the prompt, SQL out, validate with validate_sql, execute read-only). No graph, no repair.
5. Build `evals/run_eval.py --system baseline|graph`: runs the golden set, compares result sets (order-insensitive, float tolerance) against gold_sql, and writes `evals/reports/<system>_<timestamp>.json` with execution accuracy, valid-SQL rate, refusal correctness, avg latency, cost per question, grouped by difficulty. `graph` can call the graph once it exists.

## Constraints
LLM-dependent code must be mockable; tests must not call the real API. The eval runner is the only thing allowed to use real API calls.

## Done when
`python scripts/make_demo_data.py` works, `pytest -q` is green, and `python evals/run_eval.py --system baseline` produces a report (if no API key, document how to run it).

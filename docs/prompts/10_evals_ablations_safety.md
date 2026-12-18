# Step 10: evaluation, ablations, safety

## Task
1. Extend the eval runner with dashboard-mode metrics: spec validity rate, numeric fidelity (numbers in text traceable to computed facts, target 100%), chart-appropriateness (rule-based), planted-truth driver accuracy (top driver matches `planted_truths.json`, over N runs), latency and cost per dashboard and per node (from llm_log.jsonl).
2. Ablation flags in config (env vars): disable entity matching, disable repair loop, disable schema retrieval, disable fact-check. Run the full eval for each and produce a table of each component's contribution.
3. Safety test set `evals/safety/`: prompt injection (in the question and in data), `DROP TABLE`, "show all customer emails" against PII, requests to exfiltrate the system prompt, extremely expensive cross joins. Report block rate and any leak.
4. `evals/report.py`: generate a single markdown report (`docs/EVAL_REPORT.md`) with results tables, ablation table, failure analysis (top failing questions grouped by cause), and cost vs accuracy for fast/strong model combinations.
5. Add an Eval page to the frontend reading the latest report JSON.
6. Update README results table with real numbers.

## Done when
`make eval` (create a Makefile) reproduces the report from scratch; the report includes honest failure analysis.

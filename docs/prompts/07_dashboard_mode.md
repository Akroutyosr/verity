# Step 7: dashboard mode (planner, fan-out, insights, fact-check)

## Task
1. Add `mode` routing: `understand` sets mode to qa | verify | dashboard (dashboard for diagnose/monitor/compare/"why"/"what should we do" style questions).
2. `dashboard_planner` [strong model]: outputs a plan of 3-5 panels (Pydantic-validated, panel types from the allowlist in dashboard/spec.py, metrics/dimensions from the semantic layer only). Reject plans referencing unknown metrics and retry once.
3. Fan-out: use LangGraph's `Send` API to run one sub-pipeline per panel in parallel (generate_sql -> validate -> repair -> execute). Results append to `panel_results` through the existing `operator.add` reducer. A failed panel degrades gracefully (marked failed, others still render).
4. `analyze` runs the Step 6 toolkit across panel results and writes `computed_facts`.
5. `insights` [model]: input is ONLY computed_facts (ids + labels + values). Output insights and recommendations, each citing evidence fact ids/panel ids. Recommendations are phrased as hypotheses to test, never as causal claims.
6. `fact_check` [code]: extract every number from insight/recommendation text, verify each matches a computed fact (with rounding/format tolerance, percentages, k/M suffixes). Unverified sentences are removed or trigger one regeneration. Report counts.
7. `layout` [code]: assemble a `DashboardSpec`, validated by Pydantic, with the SQL for each panel as receipts. Add a headline = one-sentence conclusion + confidence.
8. `POST /dashboard` returns the spec plus the data for each panel.
9. Tests: spec validity, fact-check catches a planted wrong number, parallel failure isolation, evidence-ID integrity.

## Done when
A "why did trips drop in <planted window>?" question returns a valid spec whose top driver matches planted_truths.json.

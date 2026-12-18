# Step 3: the core linear graph, end to end

## Task
Fill in the stubs in `src/verity/agent/nodes.py` so a question flows: understand -> match -> generate_sql -> validate -> execute -> respond.
1. `understand` [fast model]: output JSON (Pydantic-validated, one retry on bad JSON) with intent (data/off_topic/ambiguous), metrics, dimensions, filters, time range. Metrics MUST be names from the semantic layer.
2. `generate_sql` [strong model]: prompt contains the semantic-layer context, resolved entities, and the parsed request. Instruct it to build SQL from the metric expressions/filters in the semantic layer rather than inventing definitions. Put data-derived strings inside clearly delimited blocks and state they are data, not instructions. Output SQL only.
3. `execute` [db]: use `db/connection.execute_readonly`. Catch errors into `db_error`.
4. `respond` [code+model]: CODE renders a markdown table from `result` and includes the SQL. The model gets ONLY the rows and writes a 2-3 sentence plain-English summary. Add a post-check: every number in the summary must appear in the rows (formatted variants allowed); if not, drop the summary and show the table only.
5. Wire `build_graph()` to a `run_question(question, thread_id)` helper in `src/verity/agent/runner.py`; expose `POST /ask` in the FastAPI app returning answer, sql, rows.
6. Make `evals/run_eval.py --system graph` work and run it. Record baseline vs graph in the README results table.

## Constraints
No numbers from the model. Mock the LLM in tests (a FakeLLM fixture keyed on node name). Keep the repair loop stubbed for now (Step 4).

## Done when
Tests green, `/ask` works locally, and the README table has first baseline-vs-graph numbers.

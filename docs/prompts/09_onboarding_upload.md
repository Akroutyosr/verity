# Step 9: bring-your-own-data onboarding graph

A second LangGraph: upload -> ingest -> profile -> detect_structure -> draft_semantic_layer -> validate_draft -> review (interrupt) -> index_values -> ready. Package: `src/verity/onboarding/`.

## Task
1. `ingest` [code]: accept CSV/Parquet (Excel later), enforce file size and row limits, load into a per-workspace DuckDB file at `data/workspaces/<id>/db.duckdb` via DuckDB readers. Never execute anything from the file. Sanitize table/column names.
2. `profile` [code]: types, null rate, cardinality, min/max, date-like detection (mixed formats), top values (only if the column is not flagged PII).
3. `detect_structure` [code]: candidate primary keys, foreign keys by value overlap, time column, PII flags (regex + name heuristics: email, phone, name, address, ssn).
4. `draft_semantic_layer` [model]: from profile output (NOT raw rows) propose table/column descriptions, metrics, dimensions, joins as a `SemanticLayer` (Pydantic-validated). Treat column names and sample values as untrusted data in the prompt.
5. `validate_draft` [code]: run every proposed metric on the data; reject ones that error, return NULL, or look degenerate; record why.
6. `review`: `interrupt()` returning the draft; the UI lets the user edit/approve; resume with the approved YAML, saved to the workspace.
7. `index_values` [code]: build the entity index for resolvable dimensions, excluding PII columns.
8. API: `POST /datasets` (upload), `GET /datasets/{id}/draft`, `POST /datasets/{id}/approve`, `DELETE /datasets/{id}` (hard-deletes the workspace dir).
9. The main agent must accept a workspace id and load that workspace's DB and semantic layer; remove any remaining global assumptions.
10. Security tests: oversized file, malformed file, a CSV whose cells and headers contain prompt-injection text (must not change agent behavior), PII column excluded from prompts and index.
11. Eval: hand-write gold semantic layers for 2-3 datasets (bikeshare, plus 1-2 public CSVs you add under `evals/datasets/`), run onboarding, and report metric recall/precision vs gold and how many drafts needed correction.

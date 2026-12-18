# Step 5: schema retrieval, checkpointer, human-in-the-loop, follow-ups

## Task
1. `retrieve_schema` [code]: score tables/columns/metrics against the parsed request (synonyms + keyword/embedding-lite), include join paths for the chosen tables, and emit only the relevant slice of the semantic layer. Add a test showing the prompt shrinks on a large synthetic layer.
2. Add a SQLite checkpointer (`langgraph-checkpoint-sqlite`) wired in `build_graph`; thread_id = conversation id.
3. `clarify` node: use LangGraph `interrupt()` to ask the user the `clarification` question (ambiguous metric, ambiguous entity candidates, undefined period). Resume with the answer via `Command(resume=...)`. Expose `POST /ask` + `POST /resume` in FastAPI.
4. Optional approval: if EXPLAIN shows an expensive query (row estimate over a configurable threshold), interrupt for approval before executing.
5. Follow-ups: "now break that down by month" must reuse the previous parsed request and modify it. Implement as an `understand` behavior that reads prior state from the thread, merging rather than starting over.
6. Tests: interrupt/resume round trip, follow-up refinement, thread isolation.

## Done when
Tests green; a scripted 3-turn conversation works through the API.

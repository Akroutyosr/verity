# Architecture

```
question
 → understand → (clarify via interrupt) → match → retrieve_schema → generate_sql
 → validate → (repair ≤3) → execute → analyze → respond
```
Dashboard mode (Step 7) replaces generate→execute with: planner → fan-out (one sub-run per panel)
→ analytics → insights → fact-check → layout.

Node kinds: model = LLM call, code = pure Python, db = database. Numbers only ever originate from code/db.

State: see `src/verity/agent/state.py`. Panel results use an `operator.add` reducer so parallel
branches can append safely.

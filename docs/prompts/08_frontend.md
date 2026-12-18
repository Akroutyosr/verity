# Step 8: frontend

Pick ONE: (A) Next.js + Recharts/Vega-Lite or (B) Streamlit + Plotly. Recommended: (A) for portfolio value, (B) if short on time. Ask me which if not specified.

## Task
Build `web/` that renders the DashboardSpec from `POST /dashboard` with a fixed component library:
1. Chat input + history; clarification prompts appear inline (resume via `/resume`).
2. Dashboard view: headline with confidence, KPI cards with deltas, 2-4 charts whose titles state the takeaway, ranked recommendations each with caveat and linked evidence.
3. Filters (date range, dimension) that re-run saved validated SQL with parameters, WITHOUT calling the LLM. Add `POST /rerun` in the backend that takes a panel id and filter params, re-validates, and executes.
4. Click a chart element -> prefilled follow-up question.
5. "Receipts" drawer per panel: SQL, row count, freshness, and trace/log link.
6. Pin/save a dashboard (stored in a local table), export to PNG/PDF.
7. Responsive layout, loading and error states, empty states.

## Constraints
The frontend only renders validated specs; it never evaluates strings from the model as code.

# Verity HTTP API Contract (`v1`)

All endpoints return JSON containing:
- `contract_version`: `"1"` (frozen contract version)
- `notes`: `string[]` (supplementary context, e.g., defaulted period, omitted panels, coverage notes)

Machine-readable JSON Schemas are exported by `scripts/export_api_schema.py` to [`docs/api_schema.json`](api_schema.json). Typed Pydantic models live in [`src/verity/api/models.py`](../src/verity/api/models.py). Every response is validated against these models before returning; validation failure yields `status: "error"`.

> **Client rule:** Clients render `display_rows` as returned and **never recompute numbers**.

---

## Endpoints

### `GET /health`
Returns `{ "status": "ok" }`.

### `GET /meta`
Returns dataset metadata for the active dataset (no PII columns):
- `contract_version`: `"1"`
- `notes`: `string[]`
- `dataset`: dataset identifier
- `description`: human-readable description
- `metrics`: `[{ name, label, description, unit, currency? }]`
- `dimensions`: `[{ name, label }]`
- `example_questions`: 6 representative questions (simple, breakdown, comparison, why, dashboard, ambiguous)
- `capabilities`: `{ rerun, pin, export, share, saved_dashboards, streaming_progress }` (all `false` in v1)

### `POST /ask`
Request body: `{ "question": string, "thread_id"?: string }`

Runs the full Verity graph. Depending on the question, returns one of the five `status` shapes below. Note: in v1, `"why"` and diagnostic questions route automatically to `status: "dashboard"` when `dashboard_routing` is enabled (no separate why-answer endpoint exists).

### `POST /dashboard`
Request body: `{ "question": string, "thread_id"?: string }`

Forces dashboard mode for the question and returns `status: "dashboard"` (or `needs_input` / `refused` / `error`).

### `POST /resume`
Request body: `{ "thread_id": string, "answer": string }`

Resumes a paused clarification thread from `status: "needs_input"` and returns the final response shape.

---

## Response Status Shapes

All five shapes include `contract_version: "1"` and `notes: string[]`.

1. **`status: "answer"`**
   - `answer`: full formatted response (summary + table + SQL block)
   - `summary`: optional string (`string | null`) containing just the code-written summary sentence that precedes the table in `answer` (`null` when no summary sentence applies, e.g. empty results)
   - `sql`, `executed_sql`, `row_cap`, `repairs`, `sql_path`
   - `rows`: raw typed rows from DuckDB
   - `display_rows`: pre-formatted strings/booleans for direct UI rendering
   - `columns`: ordered column names
   - `facts`: `FactItem[]`
   - `analysis`: `{ facts, charts, notes, tools }`
   - `receipts`: `{ sql, executed_sql, row_cap, repairs }`
   - `thread_id`, `timings`: `{ total_ms, llm_ms }`

2. **`status: "dashboard"`**
   - `spec`: `DashboardSpec`
     - `title`, `headline`
     - `panels`: `Panel[]` (1 to `MAX_PANELS = 7`)
     - `confidence`: `"low" | "medium" | "high"`
     - `confidence_reasons`: `string[]` (lists both passing and downgrading checks)
     - `facts`: `FactItem[]`
     - `filters`: `object[]`
     - `notes`: `string[]`
     - `insights`, `recommendations` (empty in code-first mode)
   - `thread_id`, `timings`: `{ total_ms, llm_ms }`

3. **`status: "needs_input"`**
   - `question`: clarification question
   - `options`: `string[]`
   - `kind`: clarification kind (e.g. `"metric"`, `"entity"`, `"time_range"`)
   - `thread_id`: pass back to `POST /resume`

4. **`status: "refused"`**
   - `reason`: safe refusal message (e.g. unsafe SQL, prompt injection, or PII request)

5. **`status: "error"`**
   - `message`: honest, actionable error message (never fabricated numbers)

---

## Key Blocks

### `facts[]`
Every fact follows:
```json
{
  "id": "string",
  "label": "human-readable sentence",
  "value": "number | string | null",
  "unit": "string",
  "direction": "up | down | flat",
  "evidence": { "tool": "...", "panel_id": 1 }
}
```

### `panels[]` (`MAX_PANELS = 7`)
Panel types in use: `kpi_row`, `line`, `waterfall`, `delta_table`, `table`, `bar`.
- `unit`: metric unit string (e.g. `"trips"`, `"EUR"`)
- `variant`: `"volume_basket" | "fx" | null` (identifies decomposition panels without leaking internal mode names)
- `chart`: `{ kind: "line" | "bar" | "waterfall" | "table" | "none", x, y[], series[], comparison?: { label, boundary_date }, unit }`
- Trend (`line`) panels additionally include `windows`, `boundary_date`, and `boundary`.
- Omitted panels (e.g. negligible FX effect `< 5%`, broad-based waterfalls) are **never** included in `panels[]`; they appear only via `notes[]` and `facts[]` (e.g. `"FX effect is negligible (+0.00 EUR)."`, `broad_based_change`).

### `confidence` and `confidence_reasons`
- `confidence` is `"high"`, `"medium"`, or `"low"`, scored deterministically from panel status, comparison availability, sample size, trend variation vs. observed change, driver dispersion (`broad_based_change`), and reconciliation (trivial single-segment reconciliation counts as a downgrade).
- `confidence_reasons` lists every evaluated check so clients can explain *why* confidence is high, medium, or low.

### `notes`
Top-level `notes[]` (and `spec.notes[]` on dashboards) carry non-fatal advisories such as defaulted periods (`"No period given; using 2025."`), premise corrections, broad-based waterfall omissions, and negligible FX omissions.

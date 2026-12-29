# Verity Insights

Frontend workspace for the Verity analytics API (contract `v1`). It provides a plain-English chat interface with inspectable SQL receipts, clarification flows, safe refusal/error states, and a generic renderer for diagnostic dashboards returned by the API.

All numeric values and `display_rows` are rendered exactly as returned by the backend without client-side recomputation.

## Connect to the Verity API

Set `VITE_API_URL` to the base URL of your running Verity HTTP server:

```bash
VITE_API_URL=http://localhost:8000 bun run dev
```

### Mock mode

When `VITE_API_URL` is unset or empty, the app runs in **mock mode** and serves the real contract examples from `../docs/api_examples/*.json` through the `@contract` alias using keyword routing (see `selectMockResponse` in `src/lib/api.ts`).

### CORS

When pointing `VITE_API_URL` at a backend on another origin, ensure the Verity API allows CORS requests from your frontend origin (for example `http://localhost:8080` during local development) for `GET /meta`, `POST /ask`, and `POST /resume`, including the `Content-Type: application/json` header.

## Commands

```bash
bun install        # install dependencies
bun run dev        # start local dev server
bun run test       # run Vitest unit and component tests
bun run lint       # run ESLint
bun run build      # production build
```

## Contract & Schemas

- Single source of truth: root `docs/API.md`, `docs/api_schema.json`, and `docs/api_examples/`
- Runtime Zod validation: `src/lib/api-schema.ts` (all objects use `.passthrough()`)
- API client & mock router: `src/lib/api.ts` (180 s timeout, `AbortController`)
- Dashboard session store: `src/lib/dashboard-store.ts` (in-memory + `sessionStorage`)

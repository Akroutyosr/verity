#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATASET="${VERITY_DATASET:-luxury}"
API_PORT="${VERITY_API_PORT:-8000}"
UI_PORT="${VERITY_UI_PORT:-8501}"
API_URL="${VERITY_API_URL:-http://127.0.0.1:${API_PORT}}"
API_URL="${API_URL%/}"

case "$DATASET" in
  bikeshare|luxury) ;;
  *)
    echo "VERITY_DATASET must be 'bikeshare' or 'luxury' (got '$DATASET')." >&2
    exit 1
    ;;
esac

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

export VERITY_DATASET="$DATASET"
export VERITY_API_URL="$API_URL"

"$PYTHON" -m uvicorn verity.api.main:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!
cleanup() {
  if kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

ready=0
for _ in $(seq 1 40); do
  if curl -fsS "$API_URL/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    break
  fi
  sleep 0.25
done
if [[ "$ready" -ne 1 ]]; then
  echo "Verity API did not become ready at $API_URL. Check the API output above." >&2
  exit 1
fi

echo "Verity API ($DATASET): $API_URL"
echo "Verity UI: http://127.0.0.1:${UI_PORT}"
"$PYTHON" -m streamlit run app/streamlit_app.py \
  --server.address 127.0.0.1 \
  --server.port "$UI_PORT" \
  --server.headless true \
  --browser.gatherUsageStats false

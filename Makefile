.PHONY: install api web dev test lint build clean

install:
	python -m pip install -e ".[dev,ui]"
	cd web && bun install

api:
	VERITY_DATASET=$${VERITY_DATASET:-luxury} uvicorn verity.api.main:app --host 127.0.0.1 --port 8002

web:
	cd web && VITE_API_URL=http://localhost:8002 bun run dev -- --host 0.0.0.0 --port 8080

dev:
	@set -e; \
	VERITY_DATASET=$${VERITY_DATASET:-luxury} uvicorn verity.api.main:app --host 127.0.0.1 --port 8002 & api_pid=$$!; \
	cd web && VITE_API_URL=http://localhost:8002 bun run dev -- --host 0.0.0.0 --port 8080 & web_pid=$$!; \
	trap 'kill $$api_pid $$web_pid 2>/dev/null || true' INT TERM EXIT; \
	wait $$api_pid $$web_pid

test:
	pytest -q
	cd web && bun run test

lint:
	ruff check .
	cd web && bun run lint

build:
	cd web && bun run build

clean:
	rm -rf web/.output web/dist web/.nitro web/.wrangler web/.vinxi web/.vite web/.cache web/coverage

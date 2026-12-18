# Step 11: ship and present

## Task
1. Dockerfile + `docker-compose.yml` (api + web), env-based config, a seeded demo DB baked in or created on startup.
2. GitHub Actions: ruff + pytest on push (LLM mocked, no secrets needed).
3. Tracing: integrate LangSmith or Langfuse via env flag; each answer exposes a trace link in the Receipts drawer.
4. README overhaul: one-paragraph pitch, GIF/screenshot, architecture diagram (Mermaid from `python -m verity.agent.graph`), results table with baseline vs graph, ablations summary, 'How it stays honest' section (numbers-from-code, validator, fact-check), 'When NOT to use LangGraph' section (compare to a plain tool-calling agent), limitations, and a quickstart.
5. `docs/BLOG_POST.md`: 800-word write-up: problem, design, measured results, what failed, what I'd do next.
6. Deploy instructions for a free-tier host; add the live URL placeholder to the README.
7. Add `LICENSE` (MIT) and a short CONTRIBUTING.md.

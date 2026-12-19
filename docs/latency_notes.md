# `understand` Node Latency Investigation

Benchmark run against local Ollama (`fast_model=llama3.2:3b`, `strong_model=qwen2.5:3b`, `VERITY_OLLAMA_KEEP_ALIVE=30m`) on 10 stratified golden questions (`seed=1`: `bs-007`, `bs-015`, `bs-028`, `bs-033`, `bs-036`, `bs-009`, `bs-019`, `bs-029`, `bs-031`, `bs-038`).

## Variant Comparison

| Variant | Intent Accuracy | Avg Latency (s) | Total Latency (s) | LLM Calls | Skipped (Code) | Avg Input Tok | Avg Output Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) Dynamic enum schema (full prompt) | 100% (10/10) | 5.9411 | 59.4111 | 10 | 0 | 711.5 | 37.7 |
| (b) Plain JSON schema + code validation (full prompt) | 100% (10/10) | 7.1014 | 71.0143 | 10 | 0 | 711.5 | 45.9 |
| (c) Short prompt (<300 tok) + pure-code fast path | **100% (10/10)** | **1.6649** | **16.6492** | **4** | **6** | **163.8** | **26.0** |

### Findings
- Variant **(c)** is **3.6× faster** than (a) and **4.3× faster** than (b) with **zero accuracy loss** (10/10 on intent classification) and **4.3× fewer input tokens** per LLM call.
- Between (a) and (b), dynamic enum schema (a) was faster than plain JSON schema (b) (`5.94s` vs `7.10s`) because constraining the output enums reduced average output tokens (`37.7` vs `45.9`).
- **Decision:** Keep **(c)** (short prompt under 300 tokens + pure-code fast path) while retaining the dynamic enum schema from (a) on LLM calls.

## Model Swapping Check (`keep_alive=30m`)

| Sequence | First Model | Second Model | Call 2nd Model (s) | Call Back 1st Model (s) |
|---|---|---|---:|---:|
| Different (`fast` -> `strong` -> `fast`) | `llama3.2:3b` | `qwen2.5:3b` | 0.6261 | 0.5457 |
| Same strong (`strong` -> `strong` -> `strong`) | `qwen2.5:3b` | `qwen2.5:3b` | 2.0216 | 1.3148 |
| Same fast (`fast` -> `fast` -> `fast`) | `llama3.2:3b` | `llama3.2:3b` | 0.4783 | 0.2771 |

### Findings
- With `VERITY_OLLAMA_KEEP_ALIVE=30m`, **no cold model swapping occurred** when alternating between `llama3.2:3b` and `qwen2.5:3b` (`0.63s` / `0.55s`).
- The original `~8.7s` per `understand` call was caused primarily by the large prompt (`~712` input tokens) and running the LLM on every simple/unsafe question, not by reloading models.

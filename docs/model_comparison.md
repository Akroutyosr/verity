# Strong-Model Comparison (Dev Set)

- Fast model (fixed): `llama3.2:3b`
- Split: `dev` (`n=40`)
- Note: With temperature 0, single full-dev runs compare models deterministically on the same questions.
- Source for `qwen2.5:3b`: reused existing complete dev graph report `evals/reports/graph_20261220T110745Z.json` (no redundant rerun).

| Strong Model | Status | Exec Acc | Valid-SQL Rate | Repair Success | Attempts/Q | Avg Latency (s) | Avg Total Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5:3b` | evaluated | 0.5667 | 0.8333 | 0.2857 | 0.3250 | 10.08 | 1337.8 |
| `qwen2.5-coder:7b` | skipped (not pulled) | – | – | – | – | – | – |
| `llama3.1:8b` | skipped (not pulled) | – | – | – | – | – | – |

## Skipped Models

The following models were not present in `ollama list` and were skipped (no automatic pulls performed):

- `qwen2.5-coder:7b` (`ollama pull qwen2.5-coder:7b`)
- `llama3.1:8b` (`ollama pull llama3.1:8b`)

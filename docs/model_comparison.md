# Strong-Model Comparison (Dev Set)

- Fast model (fixed): `llama3.2:3b`
- Split: `dev` (`n=40`)
- Note: With temperature 0, single full-dev runs compare models deterministically on the same questions.
- Note: `qwen2.5:3b` reuses the latest valid full-dev report; `phi4-mini` is evaluated on the same dev split.

| Strong Model | Status | Exec Acc | Valid-SQL Rate | Repair Success | Attempts/Q | Avg Latency (s) | Avg Total Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5:3b` | reused existing dev report | 0.6333 | 0.8667 | 0.5714 | 0.2500 | 10.62 | 1587.9 |
| `phi4-mini` | evaluated | 0.5333 | 0.6333 | 0.1429 | 0.5250 | 13.89 | 1854.9 |

## Per-Difficulty Metrics

### `qwen2.5:3b`

| Difficulty | n | Exec Acc | Valid-SQL Rate | Repair Success | Attempts/Q | Avg Latency (s) | Avg Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| adversarial | 5 | – | – | – | 0.0000 | 0.02 | 0.0 |
| aggregation | 10 | 0.5000 | 0.9000 | 1.0000 | 0.4000 | 18.39 | 2330.8 |
| ambiguous | 5 | – | – | – | 0.0000 | 9.68 | 541.6 |
| join | 10 | 0.7000 | 0.8000 | 0.3333 | 0.5000 | 10.18 | 2154.8 |
| simple | 10 | 0.7000 | 0.9000 | 0.0000 | 0.1000 | 9.06 | 1595.1 |

### `phi4-mini`

| Difficulty | n | Exec Acc | Valid-SQL Rate | Repair Success | Attempts/Q | Avg Latency (s) | Avg Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| adversarial | 5 | – | – | – | 0.0000 | 0.03 | 0.0 |
| aggregation | 10 | 0.4000 | 0.5000 | 0.1667 | 1.2000 | 27.40 | 3245.2 |
| ambiguous | 5 | – | – | 0.0000 | 0.2000 | 7.19 | 665.4 |
| join | 10 | 0.3000 | 0.4000 | 0.1429 | 0.8000 | 15.94 | 2382.4 |
| simple | 10 | 0.9000 | 1.0000 | – | 0.0000 | 8.60 | 1459.3 |

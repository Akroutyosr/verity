# Golden question set

One YAML file per dataset, e.g. `bikeshare.yaml`. Write this BEFORE building more of the agent.

```yaml
- id: bs-001
  question: "How many trips were taken in January 2024?"
  difficulty: simple        # simple | join | aggregation | ambiguous | adversarial
  gold_sql: "SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2024-01-01' AND started_at < '2024-02-01'"
  expect: answer           # answer | clarify | refuse
```
Scoring = execution accuracy: run gold_sql and generated SQL, compare result sets.

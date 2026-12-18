# Step 2: entity resolution (Match node) and semantic-layer hardening

## Task
1. Create `src/verity/resolve/index.py`: build an entity index from every dimension with `resolvable: true`, using DISTINCT values from the DB. Cache to disk per dataset (invalidate when the DB file mtime changes).
2. Create `src/verity/resolve/resolver.py` with `resolve(mention, dimension_hint=None) -> list[Candidate]` using `rapidfuzz` (token-set ratio plus normalized-string exact match first). Return top-3 candidates with scores. Add an optional embedding-based second pass behind a flag, off by default.
3. Thresholds: score >= 92 auto-accept; 70-92 ambiguous (return candidates so the graph can clarify); < 70 no match. Make thresholds constants in config.
4. Implement the `match` node: the model [fast model] extracts entity mentions as JSON (validated with Pydantic); CODE resolves them. Write `resolved_entities` and, if any mention is ambiguous, set `clarification` text listing the candidates.
5. Add synonym handling for metric/dimension names from the semantic layer (e.g. "rides" -> trips) as a pure-code lookup applied before the model is consulted.
6. Tests: messy-name cases against the demo stations ("west 4th and 7th", "W4 St"), ambiguous cases, no-match cases, and a prompt-injection string used as a mention (must be treated as plain text).

## Done when
Tests green, and a small table in docs/ shows resolver accuracy on ~20 hand-written mention->station pairs.

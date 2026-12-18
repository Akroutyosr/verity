from pathlib import Path

import duckdb
import yaml

from verity.semantic.loader import load_semantic_layer
from verity.sql.validator import validate_sql

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "evals" / "golden" / "bikeshare.yaml"
LAYER_PATH = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"


def load_items():
    return yaml.safe_load(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_golden_set_has_required_shape():
    items = load_items()
    assert len(items) == 40
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids))

    allowed_difficulties = {"simple", "join", "aggregation", "ambiguous", "adversarial"}
    assert {item["difficulty"] for item in items} == allowed_difficulties
    counts = {d: sum(1 for i in items if i["difficulty"] == d) for d in allowed_difficulties}
    assert counts == {
        "simple": 10,
        "join": 10,
        "aggregation": 10,
        "ambiguous": 5,
        "adversarial": 5,
    }

    assert {item["expect"] for item in items} == {"answer", "clarify", "refuse"}
    assert sum(1 for i in items if i["expect"] == "answer") == 30
    assert sum(1 for i in items if i["expect"] == "clarify") == 5
    assert sum(1 for i in items if i["expect"] == "refuse") == 5

    for item in items:
        assert item.get("question"), item["id"]
        if item["expect"] == "answer":
            assert item.get("gold_sql"), item["id"]
        else:
            assert not item.get("gold_sql"), item["id"]


def test_every_gold_sql_validates_and_runs(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    items = load_items()
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        checked = 0
        for item in items:
            sql = item.get("gold_sql")
            if not sql:
                continue
            result = validate_sql(sql, layer.table_names(), max_rows=10_000)
            assert result.ok, f"{item['id']}: {result.errors}"
            rows = con.execute(result.sql).fetchall()
            assert len(rows) > 0, f"{item['id']} returned no rows"
            checked += 1
        assert checked == 30
    finally:
        con.close()

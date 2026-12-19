from verity.resolve.constraints import (
    detect_entity_role,
    extract_time_constraints,
    resolve_constraints,
)
from verity.resolve.index import build_entity_index
from verity.semantic.loader import load_semantic_layer

LAYER_PATH = "src/verity/semantic/datasets/bikeshare.yaml"


def test_detect_entity_role_start_end_both():
    layer = load_semantic_layer(LAYER_PATH)
    assert detect_entity_role("How many trips started in Harlem?", layer) == "start"
    assert detect_entity_role("How many trips in Williamsburg?", layer) == "start"
    assert detect_entity_role("Trips ending in Brooklyn Heights?", layer) == "end"
    assert detect_entity_role("Destination Midtown trips?", layer) == "end"
    assert detect_entity_role("Started and ended in the same neighborhood?", layer) == "both"


def test_extract_time_constraints_all_formats():
    layer = load_semantic_layer(LAYER_PATH)
    assert extract_time_constraints("Trips in 2025?", layer)[0]["sql_predicate"] == (
        "started_at >= '2025-01-01' AND started_at < '2026-01-01'"
    )
    assert extract_time_constraints("Trips in January 2024?", layer)[0]["sql_predicate"] == (
        "started_at >= '2024-01-01' AND started_at < '2024-02-01'"
    )
    assert extract_time_constraints("Trips in Q2 2025?", layer)[0]["sql_predicate"] == (
        "started_at >= '2025-04-01' AND started_at < '2025-07-01'"
    )
    assert extract_time_constraints("Trips on July 4, 2025?", layer)[0]["sql_predicate"] == (
        "started_at >= '2025-07-04' AND started_at < '2025-07-05'"
    )
    assert extract_time_constraints(
        "Labor Day weekend 2025 (August 30 through September 1)?", layer
    )[0]["sql_predicate"] == (
        "started_at >= '2025-08-30' AND started_at < '2025-09-02'"
    )
    assert extract_time_constraints(
        "Trips in summer 2024 (June through August)?", layer
    )[0]["sql_predicate"] == (
        "started_at >= '2024-06-01' AND started_at < '2024-09-01'"
    )
    two = extract_time_constraints(
        "Compare May 5-18, 2025 with April 21 - May 4, 2025", layer
    )
    assert [c["sql_predicate"] for c in two] == [
        "started_at >= '2025-05-05' AND started_at < '2025-05-19'",
        "started_at >= '2025-04-21' AND started_at < '2025-05-05'",
    ]
    assert extract_time_constraints("Percentage change from 2024 to 2025?", layer) == []


def test_resolve_constraints_entities_role_categorical_and_station_id(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    index = build_entity_index(layer, db_path)

    role, constraints, cats = resolve_constraints(
        "Average duration of casual trips ending in Brooklyn Heights?",
        {"Brooklyn Heights": "Brooklyn Heights", "casual": "casual"},
        layer,
        index,
        db_path=str(db_path),
    )
    assert role == "end"
    preds = [c["sql_predicate"] for c in constraints]
    assert any("stations.neighborhood = 'Brooklyn Heights'" in p and "end_station_id" in p for p in preds)
    assert any("trips.user_type = 'casual'" in p for p in preds)
    assert cats["trips.user_type"] == ["casual", "member"]

    _, id_constraints, _ = resolve_constraints(
        "How many trips used station s001 as their start station?",
        {},
        layer,
        index,
        db_path=str(db_path),
    )
    assert any(c["value"] == "s001" and c["kind"] == "entity" for c in id_constraints)

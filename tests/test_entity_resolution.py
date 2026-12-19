import json
import os
from pathlib import Path

import duckdb
import pytest

from verity.config import (
    ENTITY_AMBIGUOUS_MIN_SCORE,
    ENTITY_AUTO_ACCEPT_SCORE,
    ENTITY_USE_EMBEDDINGS,
    settings,
)
from verity.resolve.index import EntityIndex, build_entity_index
from verity.resolve.resolver import normalize_text, resolve
from verity.semantic.loader import load_semantic_layer

ROOT = Path(__file__).resolve().parents[1]
LAYER_PATH = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"


def _make_tiny_db(path: Path) -> None:
    con = duckdb.connect(str(path))
    try:
        con.execute("CREATE TABLE stations (station_name VARCHAR, neighborhood VARCHAR)")
        con.execute(
            "INSERT INTO stations VALUES "
            "('W 4 St & 7 Ave', 'West Side'), "
            "('Upper West Side', 'Upper West Side')"
        )
        con.execute("CREATE TABLE trips (user_type VARCHAR)")
        con.execute("INSERT INTO trips VALUES ('member'), ('casual')")
    finally:
        con.close()


def test_config_thresholds_are_named_and_embeddings_off_by_default():
    assert ENTITY_AUTO_ACCEPT_SCORE == 92
    assert ENTITY_AMBIGUOUS_MIN_SCORE == 70
    assert ENTITY_USE_EMBEDDINGS is False
    assert settings.entity_auto_accept_score == 92
    assert settings.entity_ambiguous_min_score == 70
    assert settings.entity_use_embeddings is False


def test_entity_index_builds_from_resolvable_dimensions(tmp_path):
    db = tmp_path / "tiny.duckdb"
    _make_tiny_db(db)
    layer = load_semantic_layer(LAYER_PATH)

    index = build_entity_index(layer, db, cache_dir=tmp_path / "cache")

    assert isinstance(index, EntityIndex)
    assert set(index.values) == {"station", "neighborhood", "user_type"}
    assert index.get("station") == ["Upper West Side", "W 4 St & 7 Ave"]
    assert index.get("neighborhood") == ["Upper West Side", "West Side"]
    assert index.get("user_type") == ["casual", "member"]
    assert index.sources["station"] == "stations.station_name"


def test_entity_index_skips_non_resolvable_dimensions(tmp_path):
    db = tmp_path / "tiny.duckdb"
    _make_tiny_db(db)
    layer = load_semantic_layer(LAYER_PATH)
    layer = layer.model_copy(
        update={
            "dimensions": [
                dimension.model_copy(update={"resolvable": False})
                for dimension in layer.dimensions
            ]
        }
    )

    index = build_entity_index(layer, db, cache_dir=tmp_path / "cache")

    assert index.values == {}
    assert index.sources == {}


def test_entity_index_cache_is_used_and_invalidated_by_db_mtime(tmp_path):
    db = tmp_path / "tiny.duckdb"
    _make_tiny_db(db)
    layer = load_semantic_layer(LAYER_PATH)
    cache_dir = tmp_path / "cache"
    cache_file = cache_dir / "bikeshare.json"

    first = build_entity_index(layer, db, cache_dir=cache_dir)
    assert first.get("station") == ["Upper West Side", "W 4 St & 7 Ave"]
    assert cache_file.exists()
    cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cached_payload["dataset"] == "bikeshare"

    cached_payload["values"]["station"] = ["FROM CACHE"]
    cache_file.write_text(json.dumps(cached_payload), encoding="utf-8")
    from_cache = build_entity_index(layer, db, cache_dir=cache_dir)
    assert from_cache.get("station") == ["FROM CACHE"]

    new_mtime_ns = db.stat().st_mtime_ns + 1_000_000_000
    os.utime(db, ns=(new_mtime_ns, new_mtime_ns))
    rebuilt = build_entity_index(layer, db, cache_dir=cache_dir)
    assert rebuilt.get("station") == ["Upper West Side", "W 4 St & 7 Ave"]


@pytest.fixture(scope="session")
def demo_entity_index(demo_paths, tmp_path_factory) -> EntityIndex:
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    cache_dir = tmp_path_factory.mktemp("entity_index_cache")
    return build_entity_index(layer, db_path, cache_dir=cache_dir)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("W 4 St & 7 Ave", "w 4 7"),
        ("West 4th St / Seventh Ave", "w 4 7"),
        ("west 4th and 7th", "w 4 7"),
        ("W 34 St & 8 Ave", "w 34 8"),
        ("West 34th Street / Eighth Avenue", "w 34 8"),
        ("W4 St", "w 4"),
        ("Times Sq", "times"),
    ],
)
def test_normalize_text_handles_messy_names(text, expected):
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("mention", "expected"),
    [
        ("west 4th and 7th", "W 4 St & 7 Ave"),
        ("W4 St", "W 4 St & 7 Ave"),
        ("W 42 St & Bway", "W 42 St & Broadway"),
        ("Broadway and West 100th Street", "Broadway & W 100th St"),
        ("Metropoltan Ave & Berry St", "Metropolitan Ave & Berry St"),
        ("Times Sq", "Times Sq-42 St"),
        ("Marcus Garvey", "Marcus Garvey Park"),
        ("West Side", "West Side"),
        ("Upper West Side", "Upper West Side"),
    ],
)
def test_resolver_handles_hard_mentions(demo_entity_index, mention, expected):
    candidates = resolve(mention, index=demo_entity_index)
    assert candidates
    assert candidates[0].value == expected
    assert candidates[0].score >= settings.entity_auto_accept_score
    assert len(candidates) <= 3


def test_resolver_returns_exact_match_first(demo_entity_index):
    candidates = resolve("W 34 St & 8 Ave", index=demo_entity_index)
    assert candidates[0].value == "W 34 St & 8 Ave"
    assert candidates[0].score == 100.0
    assert candidates[0].dimension == "station"


def test_resolver_marks_near_duplicates_as_ambiguous_candidates(demo_entity_index):
    candidates = resolve("Wall St", index=demo_entity_index)
    top_values = {candidate.value for candidate in candidates[:2]}
    assert top_values == {"Wall St & Broad St", "Wall Street / Broad Street"}
    assert candidates[0].score == candidates[1].score == 100.0


def test_resolver_low_score_is_below_no_match_threshold(demo_entity_index):
    candidates = resolve("Jupiter Station", index=demo_entity_index)
    assert candidates
    assert candidates[0].score < settings.entity_ambiguous_min_score


def test_resolver_honors_dimension_hint_and_empty_input(demo_entity_index):
    candidates = resolve("W4 St", "station", index=demo_entity_index)
    assert candidates[0].value == "W 4 St & 7 Ave"
    assert all(candidate.dimension == "station" for candidate in candidates)

    neighborhood = resolve("West Side", "neighborhood", index=demo_entity_index)
    assert neighborhood[0].value == "West Side"
    assert resolve("   ", index=demo_entity_index) == []


def test_embedding_second_pass_is_optional_and_off_by_default(demo_entity_index):
    calls = []

    def fake_embed(texts):
        calls.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    resolve("W4 St", index=demo_entity_index, embed=fake_embed)
    assert calls == []

    resolve(
        "W4 St",
        index=demo_entity_index,
        use_embeddings=True,
        embed=fake_embed,
    )
    assert calls

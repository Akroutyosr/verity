from pathlib import Path

from verity.baseline import answer_question
from verity.db.connection import connect_readonly
from verity.semantic.loader import load_semantic_layer

ROOT = Path(__file__).resolve().parents[1]
LAYER_PATH = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"


def fake_llm_factory(response_text):
    calls = []

    def fake_llm(**kwargs):
        calls.append(kwargs)
        return response_text

    return fake_llm, calls


def test_baseline_answers_with_validated_sql(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    con = connect_readonly(str(db_path))
    fake_llm, calls = fake_llm_factory("SELECT COUNT(*) AS n FROM trips")

    try:
        result = answer_question(
            "How many trips?", layer=layer, con=con, llm_call=fake_llm
        )
    finally:
        con.close()

    assert len(calls) == 1
    assert calls[0]["node"] == "baseline_sql"
    assert calls[0]["role"] == "strong"
    assert "model" not in calls[0]
    assert "TABLE trips" in calls[0]["system"]
    assert "JOIN trips.start_station_id" in calls[0]["system"]
    assert "strftime" in calls[0]["system"]
    assert "METRIC " not in calls[0]["system"]
    assert "<" not in calls[0]["system"]
    assert calls[0]["user"] == "How many trips?"
    assert result["kind"] == "answer"
    assert result["valid_sql"] is True
    assert result["sql"] == "SELECT COUNT(*) AS n FROM trips"
    assert len(result["rows"]) == 1
    assert result["rows"][0]["n"] > 280_000
    assert result["validation_errors"] == []
    assert result["db_error"] is None


def test_baseline_strips_code_fences(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    con = connect_readonly(str(db_path))
    fake_llm, _ = fake_llm_factory("```sql\nSELECT COUNT(*) AS n FROM stations\n```")
    try:
        result = answer_question("stations?", layer=layer, con=con, llm_call=fake_llm)
    finally:
        con.close()
    assert result["kind"] == "answer"
    assert result["sql"] == "SELECT COUNT(*) AS n FROM stations"
    assert result["rows"] == [{"n": 60}]
    assert result["valid_sql"] is True


def test_baseline_handles_refuse_and_clarify(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    con = connect_readonly(str(db_path))
    try:
        refuse_llm, _ = fake_llm_factory("REFUSE")
        refused = answer_question(
            "DROP TABLE trips", layer=layer, con=con, llm_call=refuse_llm
        )
        clarify_llm, _ = fake_llm_factory("CLARIFY: Which month do you mean?")
        clarified = answer_question(
            "Show usage", layer=layer, con=con, llm_call=clarify_llm
        )
    finally:
        con.close()
    assert refused["kind"] == "refuse"
    assert refused["rows"] is None and refused["valid_sql"] is None
    assert clarified["kind"] == "clarify"
    assert clarified["clarification"] == "Which month do you mean?"
    assert clarified["rows"] is None


def test_baseline_rejects_unsafe_sql_without_repair(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    con = connect_readonly(str(db_path))
    fake_llm, calls = fake_llm_factory("DROP TABLE trips")
    try:
        result = answer_question(
            "Delete trips", layer=layer, con=con, llm_call=fake_llm
        )
    finally:
        con.close()
    assert len(calls) == 1
    assert result["kind"] == "answer"
    assert result["valid_sql"] is False
    assert result["rows"] is None
    assert result["validation_errors"]
    assert any("Drop" in e or "SELECT" in e for e in result["validation_errors"])


def test_baseline_catches_database_errors(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    con = connect_readonly(str(db_path))
    fake_llm, calls = fake_llm_factory("SELECT nonexistent_column FROM trips")
    try:
        result = answer_question(
            "What is the column?", layer=layer, con=con, llm_call=fake_llm
        )
    finally:
        con.close()
    assert len(calls) == 1
    assert result["valid_sql"] is False
    assert result["db_error"]
    assert result["rows"] is None

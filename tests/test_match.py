import json
import logging

from verity.agent.nodes import _mention_prompt, match
from verity.llm import LLMText
from verity.resolve.mentions import MentionList
from verity.semantic.loader import load_semantic_layer

LAYER_PATH = "src/verity/semantic/datasets/bikeshare.yaml"


def _fake_llm(monkeypatch, response_text: str, calls: list | None = None):
    calls = calls if calls is not None else []

    def fake(**kwargs):
        calls.append(kwargs)
        return LLMText(response_text, {"node": "match"})

    monkeypatch.setattr("verity.agent.nodes.call_llm", fake)
    return calls


def test_match_code_path_skips_llm_and_logs(monkeypatch, caplog):
    calls = _fake_llm(monkeypatch, '{"mentions":[]}')
    caplog.set_level(logging.INFO, logger="verity.agent.nodes")

    out = match({"question": "How many rides from W4 St?"})

    assert calls == []
    assert out["match_path"] == "code"
    assert out["resolved_entities"]["rides"] == "trips"
    assert out["resolved_entities"]["W4 St"] == "W 4 St & 7 Ave"
    assert out["clarification"] is None
    assert "path=code" in caplog.text


def test_match_code_path_resolves_metric_and_dimension_synonyms(monkeypatch):
    calls = _fake_llm(monkeypatch, '{"mentions":[]}')

    out = match({"question": "Show trips by rider type"})

    assert calls == []
    assert out["match_path"] == "code"
    assert out["resolved_entities"] == {
        "rider type": "user_type",
        "trips": "trips",
    }


def test_match_llm_mention_skips_generic_dimension_word(monkeypatch):
    _fake_llm(
        monkeypatch,
        json.dumps({"mentions": [{"text": "station", "dimension_hint": "station"}]}),
    )
    out = match({"question": "Which start station had the most trips in 2025?"})
    assert out["resolved_entities"].get("station") != "Grand Central Station (42nd)"


def test_match_llm_path_uses_schema_and_resolves_extracted_mention(monkeypatch, caplog):
    response = json.dumps(
        {"mentions": [{"text": "W4 St", "dimension_hint": "station"}]}
    )
    calls = _fake_llm(monkeypatch, response)
    caplog.set_level(logging.INFO, logger="verity.agent.nodes")

    out = match({"question": "How many rides from W4 St to Atlantis?"})

    assert len(calls) == 1
    assert calls[0]["role"] == "fast"
    assert calls[0]["user"] == "How many rides from W4 St to Atlantis?"
    assert calls[0]["node"] == "match"
    assert calls[0]["schema"] is MentionList
    assert calls[0]["max_tokens"] <= 300
    assert out["match_path"] == "llm"
    assert out["resolved_entities"]["rides"] == "trips"
    assert out["resolved_entities"]["W4 St"] == "W 4 St & 7 Ave"
    assert out["clarification"] is None
    assert "path=llm" in caplog.text


def test_match_llm_prompt_is_small_with_three_examples():
    layer = load_semantic_layer(LAYER_PATH)
    prompt = _mention_prompt(layer)
    assert prompt.count("Q:") == 3
    assert len(prompt.split()) < 200


def test_match_ambiguous_mention_sets_clarification(monkeypatch):
    calls = _fake_llm(monkeypatch, '{"mentions":[]}')

    out = match({"question": "How many trips at Wall St?"})

    assert calls == []
    assert out["match_path"] == "code"
    assert out["clarification"] is not None
    assert "Wall St & Broad St" in out["clarification"]
    assert "Wall Street / Broad Street" in out["clarification"]
    assert "Wall St" not in out["resolved_entities"]


def test_match_no_match_does_not_resolve_or_clarify(monkeypatch):
    response = json.dumps(
        {"mentions": [{"text": "Jupiter Station", "dimension_hint": "station"}]}
    )
    _fake_llm(monkeypatch, response)

    out = match({"question": "How many trips at Jupiter Station?"})

    assert out["resolved_entities"]["trips"] == "trips"
    assert "Jupiter Station" not in out["resolved_entities"]
    assert out["clarification"] is None


def test_match_invalid_llm_json_falls_back_to_code_mentions(monkeypatch):
    _fake_llm(monkeypatch, "this is not json")

    out = match({"question": "How many trips at Jupiter Station?"})

    assert out["match_path"] == "llm"
    assert out["resolved_entities"]["trips"] == "trips"
    assert out["clarification"] is None

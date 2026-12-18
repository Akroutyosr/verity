import json
from types import SimpleNamespace

import pytest

from verity.llm import LLMText, call_llm, estimate_cost_usd


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeClient:
    def __init__(self, response):
        self.messages = FakeMessages(response)


def make_response(text="SELECT 1", input_tokens=1000, output_tokens=500):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def test_call_llm_returns_text_metadata_and_logs(tmp_path):
    client = FakeClient(make_response())
    log_path = tmp_path / "llm_log.jsonl"

    result = call_llm(
        model="claude-haiku-4-5",
        system="system prompt",
        user="user question",
        node="test_node",
        max_tokens=256,
        client=client,
        log_path=log_path,
    )

    assert isinstance(result, str) and isinstance(result, LLMText)
    assert result == "SELECT 1"
    assert result.meta["node"] == "test_node"
    assert result.meta["model"] == "claude-haiku-4-5"
    assert result.meta["input_tokens"] == 1000
    assert result.meta["output_tokens"] == 500
    assert result.meta["estimated_cost_usd"] == pytest.approx(0.0035)
    assert result.meta["latency_s"] >= 0

    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-4-5"
    assert call["system"] == "system prompt"
    assert call["max_tokens"] == 256
    assert call["messages"] == [{"role": "user", "content": "user question"}]

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["node"] == "test_node"
    assert record["model"] == "claude-haiku-4-5"
    assert record["input_tokens"] == 1000
    assert record["output_tokens"] == 500
    assert record["latency_s"] >= 0
    assert record["estimated_cost_usd"] == pytest.approx(0.0035)
    assert "timestamp" in record


def test_call_llm_appends_to_existing_log(tmp_path):
    client = FakeClient(make_response("ok"))
    log_path = tmp_path / "llm_log.jsonl"
    call_llm(
        model="claude-sonnet-4-5",
        system="s",
        user="u",
        node="n1",
        client=client,
        log_path=log_path,
    )
    call_llm(
        model="claude-sonnet-4-5",
        system="s",
        user="u",
        node="n2",
        client=client,
        log_path=log_path,
    )
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["node"] for line in lines] == ["n1", "n2"]


def test_estimate_cost_usd():
    assert estimate_cost_usd("claude-haiku-4-5", 1_000_000, 0) == pytest.approx(1.0)
    assert estimate_cost_usd("claude-sonnet-4-5", 0, 1_000_000) == pytest.approx(15.0)
    assert estimate_cost_usd("claude-haiku-4-5-20251001", 1000, 1000) == pytest.approx(
        0.006
    )
    assert estimate_cost_usd("unknown-model", 1000, 1000) == 0.0

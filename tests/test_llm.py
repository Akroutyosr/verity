import json

import pytest
from pydantic import BaseModel

from verity.config import settings
from verity.llm import LLMText, call_llm


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def make_response(text="SELECT 1", input_tokens=1000, output_tokens=500):
    return {
        "message": {"role": "assistant", "content": text},
        "prompt_eval_count": input_tokens,
        "eval_count": output_tokens,
    }


def test_call_llm_returns_text_metadata_and_logs(tmp_path):
    client = FakeClient(make_response())
    log_path = tmp_path / "llm_log.jsonl"

    result = call_llm(
        role="strong",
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
    assert result.meta["role"] == "strong"
    assert result.meta["model"] == settings.strong_model
    assert result.meta["input_tokens"] == 1000
    assert result.meta["output_tokens"] == 500
    assert result.meta["total_tokens"] == 1500
    assert result.meta["latency_s"] >= 0
    assert "estimated_cost_usd" not in result.meta

    call = client.calls[0]
    assert call["model"] == settings.strong_model
    assert call["system"] == "system prompt"
    assert call["user"] == "user question"
    assert call["max_tokens"] == 256

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["node"] == "test_node"
    assert record["role"] == "strong"
    assert record["model"] == settings.strong_model
    assert record["input_tokens"] == 1000
    assert record["output_tokens"] == 500
    assert record["total_tokens"] == 1500
    assert record["latency_s"] >= 0
    assert "estimated_cost_usd" not in record
    assert "timestamp" in record


def test_call_llm_appends_to_existing_log(tmp_path):
    client = FakeClient(make_response("ok"))
    log_path = tmp_path / "llm_log.jsonl"
    call_llm(
        role="fast",
        system="s",
        user="u",
        node="n1",
        client=client,
        log_path=log_path,
    )
    call_llm(
        role="strong",
        system="s",
        user="u",
        node="n2",
        client=client,
        log_path=log_path,
    )
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["node"] for line in lines] == ["n1", "n2"]


def test_ollama_client_posts_chat_payload(monkeypatch, tmp_path):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(make_response("hello", 12, 7)).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("verity.llm.urllib.request.urlopen", fake_urlopen)

    result = call_llm(
        role="strong",
        system="sys",
        user="usr",
        node="n",
        max_tokens=42,
        base_url="http://localhost:11434/",
        timeout_s=5,
        log_path=tmp_path / "llm_log.jsonl",
    )

    assert result == "hello"
    assert result.meta["input_tokens"] == 12
    assert result.meta["output_tokens"] == 7
    assert result.meta["total_tokens"] == 19
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["timeout"] == 5
    body = captured["body"]
    assert body["model"] == settings.strong_model
    assert body["stream"] is False
    assert body["keep_alive"] == settings.ollama_keep_alive
    assert body["options"]["num_predict"] == 42
    assert body["options"]["num_ctx"] == settings.num_ctx
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]




def test_call_llm_passes_pydantic_schema_as_json_format(monkeypatch, tmp_path):
    class Answer(BaseModel):
        text: str

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(make_response('{"text":"ok"}', 5, 3)).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("verity.llm.urllib.request.urlopen", fake_urlopen)

    result = call_llm(
        role="fast",
        system="sys",
        user="usr",
        node="schema_node",
        schema=Answer,
        log_path=tmp_path / "llm_log.jsonl",
    )

    assert result == '{"text":"ok"}'
    assert captured["body"]["format"] == Answer.model_json_schema()


def test_call_llm_rejects_unknown_role():
    with pytest.raises(ValueError):
        call_llm(
            role="turbo",
            system="s",
            user="u",
            node="n",
            client=FakeClient(make_response()),
        )


def test_call_llm_logs_run_id_and_warns_near_num_ctx(tmp_path, caplog):
    import logging

    from verity.llm import reset_run_id, set_run_id

    log_path = tmp_path / "llm_log.jsonl"
    token = set_run_id("run-abc")
    caplog.set_level(logging.WARNING, logger="verity.llm")
    try:
        res = call_llm(
            role="fast",
            system="s",
            user="u",
            node="n",
            num_ctx=1000,
            client=FakeClient(make_response("ok", input_tokens=850, output_tokens=10)),
            log_path=log_path,
        )
    finally:
        reset_run_id(token)
    assert res.meta["run_id"] == "run-abc"
    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert record["run_id"] == "run-abc"
    assert "exceed 80% of num_ctx=1000" in caplog.text

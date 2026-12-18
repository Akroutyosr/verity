"""Ollama-backed LLM wrapper with per-call token/latency logging.

All LLM calls in Verity go through this module.
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from verity.config import settings

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = ROOT / "evals" / "runs" / "llm_log.jsonl"


class LLMText(str):
    """String result that also carries per-call metadata for reporting."""

    meta: dict[str, Any]

    def __new__(cls, value: str, meta: dict[str, Any]):
        obj = super().__new__(cls, value)
        obj.meta = meta
        return obj


class OllamaClient:
    """Minimal standard-library client for Ollama's /api/chat endpoint."""

    def __init__(self, base_url: str, timeout_s: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def chat(
        self, *, model: str, system: str, user: str, max_tokens: int
    ) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))


def _extract_text(response: dict[str, Any]) -> str:
    message = response.get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _log_call(record: dict[str, Any], log_path: Path | str | None) -> None:
    path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def _model_for_role(role: str) -> str:
    if role == "fast":
        return settings.fast_model
    if role == "strong":
        return settings.strong_model
    raise ValueError(f"unknown model role: {role!r} (expected 'fast' or 'strong')")


def call_llm(
    *,
    role: Literal["fast", "strong"] = "fast",
    system: str,
    user: str,
    node: str,
    max_tokens: int = 1000,
    client: Any | None = None,
    log_path: Path | str | None = None,
    base_url: str | None = None,
    timeout_s: float | None = None,
) -> LLMText:
    """Call Ollama using a settings-backed role and log tokens + latency.

    `client` and `log_path` exist so tests can avoid the real service.
    """
    model = _model_for_role(role)
    api_client = client or OllamaClient(
        base_url or settings.ollama_base_url,
        timeout_s if timeout_s is not None else settings.llm_timeout_s,
    )

    started = time.perf_counter()
    response = api_client.chat(
        model=model, system=system, user=user, max_tokens=max_tokens
    )
    latency_s = time.perf_counter() - started

    input_tokens = int(response.get("prompt_eval_count", 0) or 0)
    output_tokens = int(response.get("eval_count", 0) or 0)
    meta = {
        "node": node,
        "role": role,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_s": round(latency_s, 4),
    }
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        **meta,
    }
    _log_call(record, log_path)
    return LLMText(_extract_text(response), meta)

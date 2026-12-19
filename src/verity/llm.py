"""Ollama-backed LLM wrapper with per-call token/latency logging.

All LLM calls in Verity go through this module.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from verity.config import settings

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = ROOT / "evals" / "runs" / "llm_log.jsonl"

_CURRENT_RUN_ID: ContextVar[str | None] = ContextVar("verity_run_id", default=None)


def set_run_id(run_id: str | None) -> Any:
    """Set the active run_id for llm_log.jsonl tagging; returns a ContextVar token."""
    return _CURRENT_RUN_ID.set(run_id)


def reset_run_id(token: Any) -> None:
    _CURRENT_RUN_ID.reset(token)


def get_run_id() -> str | None:
    return _CURRENT_RUN_ID.get()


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
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        schema: dict[str, Any] | None = None,
        keep_alive: str | None = None,
        num_ctx: int | None = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {"num_predict": max_tokens}
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": options,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if schema is not None:
            payload["format"] = schema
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


def _schema_json(schema: type[BaseModel] | dict[str, Any] | None) -> dict[str, Any] | None:
    if schema is None:
        return None
    if isinstance(schema, dict):
        return schema
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    raise TypeError("schema must be a Pydantic model class, dict, or None")


def call_llm(
    *,
    role: Literal["fast", "strong"] = "fast",
    system: str,
    user: str,
    node: str,
    schema: type[BaseModel] | dict[str, Any] | None = None,
    max_tokens: int = 1000,
    client: Any | None = None,
    log_path: Path | str | None = None,
    base_url: str | None = None,
    timeout_s: float | None = None,
    run_id: str | None = None,
    num_ctx: int | None = None,
) -> LLMText:
    """Call Ollama using a settings-backed role and log tokens + latency.

    `schema` asks Ollama for structured JSON output using that schema.
    `client` and `log_path` exist so tests can avoid the real service.
    """
    model = _model_for_role(role)
    active_num_ctx = num_ctx if num_ctx is not None else settings.num_ctx
    active_run_id = run_id if run_id is not None else get_run_id()
    api_client = client or OllamaClient(
        base_url or settings.ollama_base_url,
        timeout_s if timeout_s is not None else settings.llm_timeout_s,
    )

    started = time.perf_counter()
    chat_kwargs: dict[str, Any] = {
        "model": model,
        "system": system,
        "user": user,
        "max_tokens": max_tokens,
        "keep_alive": settings.ollama_keep_alive,
        "num_ctx": active_num_ctx,
    }
    schema_payload = _schema_json(schema)
    if schema_payload is not None:
        chat_kwargs["schema"] = schema_payload
    response = api_client.chat(**chat_kwargs)
    latency_s = time.perf_counter() - started

    input_tokens = int(response.get("prompt_eval_count", 0) or 0)
    output_tokens = int(response.get("eval_count", 0) or 0)
    if active_num_ctx > 0 and input_tokens > 0.8 * active_num_ctx:
        logger.warning(
            "llm node=%s prompt tokens %d exceed 80%% of num_ctx=%d",
            node,
            input_tokens,
            active_num_ctx,
        )
    meta: dict[str, Any] = {
        "run_id": active_run_id,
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

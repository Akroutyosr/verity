"""LLM wrapper so the provider can be swapped and cost/latency logged per node.

All LLM calls in Verity go through this module.
"""
from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from anthropic import Anthropic

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = ROOT / "evals" / "runs" / "llm_log.jsonl"

# USD per million tokens: (input, output).
MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-4-5": (3.0, 15.0),
}


class LLMText(str):
    """String result that also carries per-call metadata for reporting."""

    meta: dict[str, Any]

    def __new__(cls, value: str, meta: dict[str, Any]):
        obj = super().__new__(cls, value)
        obj.meta = meta
        return obj


def _pricing_for(model: str) -> tuple[float, float]:
    lowered = model.lower()
    for prefix, prices in MODEL_PRICING_PER_MTOK.items():
        if lowered.startswith(prefix):
            return prices
    return (0.0, 0.0)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = _pricing_for(model)
    return (
        input_tokens * input_price / 1_000_000
        + output_tokens * output_price / 1_000_000
    )


def _extract_text(response: Any) -> str:
    parts: list[str] = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts)


def _log_call(record: dict[str, Any], log_path: Path | str | None) -> None:
    path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def call_llm(
    *,
    model: str,
    system: str,
    user: str,
    node: str,
    max_tokens: int = 1000,
    client: Any | None = None,
    log_path: Path | str | None = None,
) -> LLMText:
    """Call Anthropic's Messages API and append a JSONL usage record.

    `client` and `log_path` exist so tests can avoid the real API and temp files.
    """
    api_client = client
    if api_client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        api_client = Anthropic(api_key=api_key) if api_key else Anthropic()

    started = time.perf_counter()
    response = api_client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    latency_s = time.perf_counter() - started

    usage = getattr(response, "usage", None)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    cost_usd = estimate_cost_usd(model, input_tokens, output_tokens)

    meta = {
        "node": node,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_s": round(latency_s, 4),
        "estimated_cost_usd": round(cost_usd, 8),
    }
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        **meta,
    }
    _log_call(record, log_path)
    return LLMText(_extract_text(response), meta)

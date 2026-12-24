import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from verity.llm import LLMText

ROOT = Path(__file__).resolve().parents[1]


class FakeLLM:
    def __init__(self, responses: dict[str, Any]):
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> LLMText:
        self.calls.append(kwargs)
        node = kwargs["node"]
        if node not in self.responses:
            raise AssertionError(f"unexpected LLM node: {node}")
        response = self.responses[node]
        if callable(response):
            response = response(kwargs)
        elif isinstance(response, list):
            response = response.pop(0)
        meta = {
            "node": node,
            "role": kwargs.get("role"),
            "model": "fake-model",
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "latency_s": 0.01,
        }
        return LLMText(str(response), meta)


@pytest.fixture
def fake_llm(monkeypatch):
    def install(responses: dict[str, Any]) -> FakeLLM:
        fake = FakeLLM(responses)
        monkeypatch.setattr("verity.agent.nodes.call_llm", fake)
        return fake

    return install


@pytest.fixture(scope="session")
def demo_paths() -> tuple[Path, Path]:
    db = ROOT / "data" / "demo.duckdb"
    truths = ROOT / "data" / "planted_truths.json"
    if not db.exists() or not truths.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_demo_data.py")],
            cwd=ROOT,
            check=True,
        )
    return db, truths


@pytest.fixture(scope="session")
def luxury_paths() -> tuple[Path, Path]:
    db = ROOT / "data" / "luxury.duckdb"
    truths = ROOT / "data" / "planted_truths_luxury.json"
    if not db.exists() or not truths.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_luxury_data.py")],
            cwd=ROOT,
            check=True,
        )
    return db, truths

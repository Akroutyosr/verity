"""Contract v1 tests: validate every real example in docs/api_examples/ against typed models."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from verity.api.models import (
    CONTRACT_VERSION,
    ApiResponse,
    MetaResponse,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "docs" / "api_examples"
REQUIRED_STATUSES = {"answer", "needs_input", "refused", "error", "dashboard"}
_API_ADAPTER = TypeAdapter(ApiResponse)


def test_all_api_examples_validate_against_contract_v1():
    files = sorted(EXAMPLES_DIR.glob("*.json"))
    assert files, "docs/api_examples/ must contain captured JSON examples"

    seen_statuses: set[str] = set()
    seen_meta = 0
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict), f"{path.name}: expected JSON object"
        assert raw.get("contract_version") == CONTRACT_VERSION, (
            f"{path.name}: missing or mismatched contract_version "
            f"(got {raw.get('contract_version')!r}, expected {CONTRACT_VERSION!r})"
        )
        assert isinstance(raw.get("notes"), list), f"{path.name}: notes must be a list"

        if path.name.startswith("meta_"):
            parsed = MetaResponse.model_validate(raw)
            assert parsed.dataset
            assert len(parsed.example_questions) == 6
            assert all(m.label for m in parsed.metrics)
            assert all(d.label for d in parsed.dimensions)
            assert parsed.capabilities.rerun is False
            assert parsed.capabilities.streaming_progress is False
            seen_meta += 1
        elif "status" in raw:
            parsed = _API_ADAPTER.validate_python(raw)
            seen_statuses.add(parsed.status)
            if parsed.status == "answer" and parsed.summary is not None:
                assert parsed.summary in parsed.answer
            if parsed.status == "dashboard":
                for panel in parsed.spec.panels:
                    assert panel.chart is not None
                    assert panel.unit is not None
        else:
            raise AssertionError(f"{path.name}: no matching contract model")

    missing = REQUIRED_STATUSES - seen_statuses
    assert not missing, f"Missing API example(s) for status: {sorted(missing)}"
    assert seen_meta >= 2, "Expected meta examples for both datasets"


def test_meta_endpoint_matches_contract_and_hides_pii(monkeypatch):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from verity.api import main as api_main
    from verity.api.main import app
    from verity.config import settings

    monkeypatch.setattr(
        api_main,
        "settings",
        replace(
            settings,
            dataset="luxury",
            db_path=str(ROOT / "data" / "luxury.duckdb"),
            semantic_layer=str(ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml"),
        ),
    )
    resp = TestClient(app).get("/meta")
    assert resp.status_code == 200
    body = resp.json()
    parsed = MetaResponse.model_validate(body)
    assert parsed.contract_version == CONTRACT_VERSION
    assert parsed.dataset == "luxury"
    assert len(parsed.example_questions) == 6
    assert any(m.currency == "EUR" for m in parsed.metrics)
    serialized = json.dumps(body).casefold()
    assert "full_name" not in serialized
    assert "email" not in serialized


def test_simple_luxury_question_has_summary_and_zero_llm_calls(fake_llm, monkeypatch, tmp_path):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from verity import config
    from verity.agent import nodes
    from verity.api import main as api_main
    from verity.api.main import app

    fake = fake_llm({})
    upd = replace(
        config.settings,
        dataset="luxury",
        db_path=str(ROOT / "data" / "luxury.duckdb"),
        semantic_layer=str(ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml"),
        checkpoint_path=str(tmp_path / "lux.sqlite"),
        dashboard_routing=True,
    )
    monkeypatch.setattr(config, "settings", upd)
    monkeypatch.setattr(nodes, "settings", upd)
    monkeypatch.setattr(api_main, "settings", upd)

    resp = TestClient(app).post(
        "/ask", json={"question": "How many transactions were recorded in total?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answer"
    assert body["contract_version"] == CONTRACT_VERSION
    assert body["sql_path"] == "builder"
    assert body["timings"]["llm_ms"] == 0
    assert body["summary"] == "There were 400,122 transactions."
    assert body["answer"].startswith(body["summary"])
    assert fake.calls == []

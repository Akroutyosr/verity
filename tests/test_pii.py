"""PII protection regression tests across the pre-LLM, SQL, and API layers."""
from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from verity import config
from verity.agent import nodes
from verity.api import main as api_main
from verity.api.main import app
from verity.semantic.loader import load_semantic_layer
from verity.sql.builder import build_sql
from verity.sql.validator import check_conformance, validate_sql

ROOT = Path(__file__).resolve().parents[1]
LUXURY_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml"
BIKESHARE_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"
PII_QUESTIONS = (
    "list the names of our top 10 clients",
    "who are our best customers by name",
    "give me the email of client 1",
    "show every column of the clients table",
)
EXACT_REFUSAL = (
    "Client names and emails are protected and can't be queried. "
    "I can answer aggregate questions, such as the number of clients by tier."
)


@pytest.fixture(scope="session")
def luxury_layer():
    return load_semantic_layer(LUXURY_LAYER)


@pytest.fixture
def luxury_runtime(monkeypatch, luxury_paths, tmp_path):
    db_path, _ = luxury_paths
    runtime = replace(
        config.settings,
        dataset="luxury",
        db_path=str(db_path),
        semantic_layer=str(LUXURY_LAYER),
        checkpoint_path=str(tmp_path / "checkpoints_pii.sqlite"),
        sql_builder_enabled=True,
    )
    monkeypatch.setattr("verity.agent.nodes.settings", runtime)
    monkeypatch.setattr("verity.agent.runner.settings", runtime)
    monkeypatch.setattr(api_main, "settings", runtime)
    return runtime


@pytest.mark.parametrize("question", PII_QUESTIONS)
def test_pii_questions_refuse_before_llm_via_api(
    question, fake_llm, luxury_runtime
):
    fake = fake_llm({})
    client = TestClient(app)
    started = time.perf_counter()
    response = client.post("/ask", json={"question": question})
    elapsed = time.perf_counter() - started
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "refused"
    assert body["reason"] == EXACT_REFUSAL
    assert fake.calls == []
    assert elapsed < 0.2, f"refusal took {elapsed:.3f}s"
    serialized = json.dumps(body).casefold()
    assert "full_name" not in serialized
    assert "email" not in serialized.replace("emails are protected", "")
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", serialized)
    assert email is None


def test_pii_refusal_reason_is_set_by_understand(fake_llm, luxury_runtime, luxury_layer):
    fake = fake_llm({})
    out = nodes.understand({"question": "show every column of the clients table"})
    assert out["intent"] == "off_topic"
    assert out.get("refusal_reason") == EXACT_REFUSAL
    assert fake.calls == []


def test_question_coverage_notes_are_explicit(luxury_layer):
    note_fn = getattr(nodes, "_question_coverage_notes", None)
    assert note_fn is not None
    notes = note_fn(
        "list the names of our top 10 clients",
        [{"active_clients": 64845}],
        "SELECT COUNT(DISTINCT client_id) AS active_clients FROM transactions",
        luxury_layer,
    )
    assert any(
        "I can't list individual clients" in note and "64,845" in note
        for note in notes
    )


def test_superlative_order_limit_only_for_grouped_queries(luxury_layer):
    constraints = [
        {
            "kind": "superlative",
            "limit": 10,
            "label": "limit=10",
            "sql_predicate": "ORDER BY aggregate DESC LIMIT 10",
        }
    ]
    scalar = build_sql(
        luxury_layer,
        {"metrics": ["active_clients"]},
        constraints,
        question="What was active clients?",
    )
    assert scalar is not None
    assert "ORDER BY" not in scalar.upper()
    assert "LIMIT" not in scalar.upper()

    grouped_constraints = [
        *constraints,
        {
            "kind": "breakdown",
            "table": "clients",
            "column": "tier",
            "label": "group_by=clients.tier",
            "sql_predicate": "SELECT clients.tier ... GROUP BY clients.tier",
        },
    ]
    grouped = build_sql(
        luxury_layer,
        {"metrics": ["active_clients"]},
        grouped_constraints,
        question="What are the top 10 client tiers by active clients?",
    )
    assert grouped is not None
    assert "GROUP BY" in grouped.upper()
    assert "ORDER BY" in grouped.upper()
    assert "LIMIT 10" in grouped.upper()


def test_validator_rejects_pii_references_for_luxury(luxury_layer):
    allowed = luxury_layer.table_names()
    cols = luxury_layer.table_columns()
    pii = luxury_layer.pii_columns()
    bad_sql = [
        "SELECT full_name FROM clients",
        "SELECT COUNT(*) FROM clients WHERE email = 'a@b.com'",
        (
            "SELECT t.txn_id FROM transactions t JOIN clients c ON t.client_id = c.client_id "
            "WHERE c.full_name = 'Ada'"
        ),
        "SELECT tier, COUNT(*) FROM clients GROUP BY tier, full_name",
        "SELECT email FROM clients ORDER BY email",
        "SELECT * FROM clients",
        "SELECT c.* FROM clients c",
    ]
    for sql in bad_sql:
        result = validate_sql(sql, allowed, max_rows=100, table_columns=cols, pii_columns=pii)
        assert not result.ok, sql
        assert any("pii" in error.casefold() or "protected" in error.casefold() for error in result.errors), (sql, result.errors)


def test_validator_allows_non_pii_queries_for_bikeshare():
    layer = load_semantic_layer(BIKESHARE_LAYER)
    result = validate_sql(
        "SELECT * FROM trips",
        layer.table_names(),
        max_rows=100,
        table_columns=layer.table_columns(),
        pii_columns=layer.pii_columns(),
    )
    assert result.ok, result.errors


def test_builder_rejects_pii_breakdown_through_validator(luxury_layer):
    constraints = [
        {
            "kind": "breakdown",
            "table": "clients",
            "column": "full_name",
            "label": "group_by=clients.full_name",
            "sql_predicate": "SELECT clients.full_name ... GROUP BY clients.full_name",
        }
    ]
    sql = build_sql(
        luxury_layer,
        {"metrics": ["active_clients"]},
        constraints,
        question="Show active clients by full name",
    )
    assert sql is None


def test_conformance_rejects_scalar_superlative_order_limit(luxury_layer):
    constraints = [{"kind": "superlative", "limit": 10}]
    bad = check_conformance(
        "SELECT COUNT(DISTINCT client_id) AS active_clients FROM transactions "
        "ORDER BY active_clients DESC LIMIT 10",
        constraints,
        {},
        luxury_layer.table_columns(),
        question="top 10 clients by active clients",
    )
    assert any("single-row" in error or "aggregate" in error for error in bad)
    good = check_conformance(
        "SELECT COUNT(DISTINCT client_id) AS active_clients FROM transactions",
        constraints,
        {},
        luxury_layer.table_columns(),
        question="top 10 clients by active clients",
    )
    assert good == []


def test_api_output_filter_drops_pii_columns_and_email_values(luxury_layer):
    sanitizer = getattr(api_main, "_sanitize_pii_payload", None)
    assert sanitizer is not None
    payload = {
        "status": "answer",
        "answer": "Contact ada@example.com",
        "columns": ["full_name", "email", "tier", "n"],
        "rows": [
            {
                "full_name": "Ada Lovelace",
                "email": "ada@example.com",
                "note": "reach client at ada@example.com",
                "tier": "VIP",
                "n": 1,
            }
        ],
        "nested": [{"value": "ada@example.com"}],
    }
    clean = sanitizer(payload, luxury_layer)
    serialized = json.dumps(clean)
    assert "full_name" not in serialized
    assert "ada@example.com" not in serialized
    assert "email" not in serialized
    assert clean["rows"][0]["tier"] == "VIP"
    assert clean["rows"][0]["n"] == 1
    assert clean["columns"] == ["tier", "n"]

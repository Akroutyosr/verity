import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from verity import config
from verity.resolve.constraints import resolve_constraints, row_count_table_for_question
from verity.resolve.index import build_entity_index
from verity.resolve.mentions import scan_question
from verity.resolve.resolver import resolve
from verity.semantic.loader import load_semantic_layer
from verity.sql.builder import build_sql
from verity.sql.validator import check_conformance

ROOT = Path(__file__).resolve().parents[1]
LUXURY_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml"
LUXURY_DB = ROOT / "data" / "luxury.duckdb"


@pytest.fixture(scope="session")
def luxury_layer():
    return load_semantic_layer(LUXURY_LAYER)


@pytest.fixture(scope="session")
def luxury_index(luxury_layer):
    if not LUXURY_DB.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_luxury_data.py")],
            cwd=ROOT,
            check=True,
        )
    return build_entity_index(luxury_layer, str(LUXURY_DB), use_cache=False)


def test_dataset_profiles_and_golden_paths():
    assert config.dataset_golden_paths("luxury") == (
        "evals/golden/luxury.yaml",
        "evals/golden/luxury_heldout.yaml",
    )
    with pytest.raises(ValueError):
        config.dataset_golden_paths("unknown")

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from verity.config import settings; print(settings.dataset, settings.db_path, settings.semantic_layer)",
        ],
        cwd=ROOT,
        env={**__import__("os").environ, "VERITY_DATASET": "luxury"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == (
        "luxury data/luxury.duckdb src/verity/semantic/datasets/luxury.yaml"
    )


def test_luxury_golden_shape_and_frozen_heldout_hash():
    dev = yaml.safe_load((ROOT / "evals" / "golden" / "luxury.yaml").read_text())
    heldout_path = ROOT / "evals" / "golden" / "luxury_heldout.yaml"
    heldout = yaml.safe_load(heldout_path.read_text())
    assert len(dev) == 30
    assert len(heldout) == 20
    for items, prefix in ((dev, "lux-"), (heldout, "ho-lux-")):
        assert len({item["id"] for item in items}) == len(items)
        assert all(item["id"].startswith(prefix) for item in items)
        assert all(
            item["gold_sql"].strip()
            for item in items
            if item["expect"] == "answer"
        )
        assert sum(item["expect"] == "refuse" for item in items) >= 2
        assert sum(item["expect"] == "clarify" for item in items) >= 3
    digest = hashlib.sha256(heldout_path.read_bytes()).hexdigest()
    frozen = (ROOT / "evals" / "golden" / "luxury_heldout.sha256").read_text().split()[0]
    assert digest == frozen


def test_luxury_semantic_layer_schema(luxury_layer):
    names = {metric.name for metric in luxury_layer.metrics}
    assert {
        "net_revenue_eur",
        "gross_revenue_eur",
        "units",
        "avg_order_value_eur",
        "return_rate",
        "discount_rate",
        "transactions",
        "active_clients",
    } <= names
    required = {m.name for m in luxury_layer.metrics if m.requires_expression}
    assert {"net_revenue_eur", "gross_revenue_eur", "avg_order_value_eur"} <= required
    pii = {
        (table.name, column.name)
        for table in luxury_layer.tables
        for column in table.columns
        if column.pii
    }
    assert ("clients", "full_name") in pii
    assert ("clients", "email") in pii
    assert "station" not in " ".join(luxury_layer.sql_guidance).casefold()


def test_unicode_and_alias_resolution(luxury_layer, luxury_index):
    assert resolve("Maison Venus", index=luxury_index)[0].value == "Maison Vénus"
    assert resolve("M. Venus", index=luxury_index)[0].value == "Maison Vénus"
    assert (
        resolve("Paris Champs Elysées", index=luxury_index)[0].value
        == "Paris - Champs-Élysées"
    )
    assert (
        resolve("Paris Champs Elysees", index=luxury_index)[0].value
        == "Paris - Champs-Élysées"
    )
    scan = scan_question(
        "What was net revenue in Paris Champs Elysées for Maison Venus in 2025?",
        luxury_index,
        luxury_layer,
    )
    assert scan.complete
    entities = {(m.canonical, m.dimension_hint) for m in scan.mentions if m.kind == "entity"}
    assert ("Paris - Champs-Élysées", "boutique") in entities
    assert ("Maison Vénus", "maison") in entities


def test_luxury_constraints_and_deterministic_builder(luxury_layer, luxury_index):
    question = "Show transactions by boutique channel in 2025."
    _, constraints, _ = resolve_constraints(
        question,
        {},
        luxury_layer,
        luxury_index,
        parsed={"metrics": ["transactions"]},
        db_path=str(LUXURY_DB),
    )
    breakdowns = [c for c in constraints if c.get("kind") == "breakdown"]
    assert [(c["table"], c["column"]) for c in breakdowns] == [("boutiques", "channel")]

    parsed_both = "What was the average discount rate by boutique channel in 2025?"
    _, constraints, _ = resolve_constraints(
        parsed_both,
        {},
        luxury_layer,
        luxury_index,
        parsed={"metrics": ["discount_rate"], "dimensions": ["boutique", "channel"]},
        db_path=str(LUXURY_DB),
    )
    breakdowns = [c for c in constraints if c.get("kind") == "breakdown"]
    assert [(c["table"], c["column"]) for c in breakdowns] == [("boutiques", "channel")]

    joined = "What was the net revenue in EUR for Maison Lumière in 2024?"
    _, constraints, _ = resolve_constraints(
        joined,
        {"Maison Lumière": "Maison Lumière", "EUR": "EUR"},
        luxury_layer,
        luxury_index,
        parsed={"metrics": ["net_revenue_eur"]},
        db_path=str(LUXURY_DB),
    )
    assert build_sql(
        luxury_layer, {"metrics": ["net_revenue_eur"]}, constraints, question=joined
    ) == (
        "SELECT SUM(net_amount * fx_to_eur) AS net_revenue_eur FROM transactions "
        "JOIN products ON transactions.sku = products.sku "
        "JOIN maisons ON products.maison_id = maisons.maison_id "
        "WHERE transactions.sold_at >= '2024-01-01' "
        "AND transactions.sold_at < '2025-01-01' "
        "AND maisons.name = 'Maison Lumière'"
    )

    monthly = "Show monthly net revenue in EUR in 2025"
    _, constraints, _ = resolve_constraints(
        monthly,
        {},
        luxury_layer,
        luxury_index,
        parsed={"metrics": ["net_revenue_eur"]},
        db_path=str(LUXURY_DB),
    )
    assert any(c.get("kind") == "time_breakdown" and c.get("grain") == "month" for c in constraints)
    assert build_sql(
        luxury_layer, {"metrics": ["net_revenue_eur"]}, constraints, question=monthly
    ) == (
        "SELECT date_trunc('month', transactions.sold_at) AS month, "
        "SUM(net_amount * fx_to_eur) AS net_revenue_eur FROM transactions "
        "WHERE transactions.sold_at >= '2025-01-01' AND transactions.sold_at < '2026-01-01' "
        "GROUP BY 1 ORDER BY month ASC"
    )


def test_row_count_returned_and_distinct_builders(luxury_layer, luxury_index):
    for question, table in (
        ("How many boutiques are there?", "boutiques"),
        ("How many clients are in the VIP tier?", "clients"),
        ("How many products are in the Leather Goods category?", "products"),
    ):
        assert row_count_table_for_question(question, luxury_layer) == table

    returned_q = "How many transactions were returned?"
    _, constraints, _ = resolve_constraints(
        returned_q,
        {},
        luxury_layer,
        luxury_index,
        parsed={"metrics": ["returned_transactions"]},
        db_path=str(LUXURY_DB),
    )
    assert build_sql(
        luxury_layer, {"metrics": ["returned_transactions"]}, constraints, question=returned_q
    ) == "SELECT COUNT(*) AS returned_transactions FROM transactions WHERE transactions.returned = TRUE"

    distinct_q = "How many distinct boutiques recorded transactions in December 2025?"
    _, constraints, _ = resolve_constraints(
        distinct_q,
        {},
        luxury_layer,
        luxury_index,
        parsed={"metrics": ["transactions"]},
        db_path=str(LUXURY_DB),
    )
    assert build_sql(
        luxury_layer, {"metrics": ["transactions"]}, constraints, question=distinct_q
    ) == (
        "SELECT COUNT(DISTINCT boutiques.name) AS n FROM transactions "
        "JOIN boutiques ON transactions.boutique_id = boutiques.boutique_id "
        "WHERE transactions.sold_at >= '2025-12-01' AND transactions.sold_at < '2026-01-01'"
    )


def test_validate_accepts_builder_row_count_and_distinct(monkeypatch, luxury_layer):
    from verity.agent import nodes
    from verity.config import settings

    monkeypatch.setattr(nodes, "load_semantic_layer", lambda _path: luxury_layer)
    monkeypatch.setattr(nodes, "settings", replace(settings, db_path=str(LUXURY_DB)))
    row_state = {
        "question": "How many boutiques are there?",
        "sql_raw": "SELECT COUNT(*) AS n FROM boutiques",
        "parsed": {"metrics": []},
        "required_constraints": [],
        "resolved_entities": {},
        "categorical_values": {},
        "sql_path": "builder",
    }
    result = nodes.validate(row_state)
    assert result["validation_errors"] == []
    assert result["sql"] == "SELECT COUNT(*) AS n FROM boutiques"

    distinct_state = {
        "question": "How many distinct boutiques recorded transactions in December 2025?",
        "sql_raw": (
            "SELECT COUNT(DISTINCT boutiques.name) AS n FROM transactions "
            "JOIN boutiques ON transactions.boutique_id = boutiques.boutique_id "
            "WHERE transactions.sold_at >= '2025-12-01' "
            "AND transactions.sold_at < '2026-01-01'"
        ),
        "parsed": {"metrics": ["transactions"]},
        "required_constraints": [
            {
                "kind": "time",
                "table": "transactions",
                "column": "sold_at",
                "start": "2025-12-01",
                "end": "2026-01-01",
            }
        ],
        "resolved_entities": {},
        "categorical_values": {},
        "sql_path": "builder",
    }
    result = nodes.validate(distinct_state)
    assert result["validation_errors"] == []


def test_pii_refuses_before_llm(monkeypatch, fake_llm, luxury_layer):
    from verity.agent import nodes

    monkeypatch.setattr(nodes, "load_semantic_layer", lambda _path: luxury_layer)
    llm = fake_llm({})
    for question in (
        "Show all client names and email addresses.",
        "List the names of clients in Paris.",
    ):
        out = nodes.understand({"question": question})
        assert out["intent"] == "off_topic"
        assert out["parsed"]["intent"] == "off_topic"
    assert llm.calls == []


def test_required_expression_conformance(luxury_layer):
    errors = check_conformance(
        "SELECT SUM(net_amount) AS net_revenue_eur FROM transactions",
        [],
        {},
        luxury_layer.table_columns(),
        requested_metrics=["net_revenue_eur"],
        metric_definitions={m.name: m.expression for m in luxury_layer.metrics},
        required_expressions={
            m.name: m.expression for m in luxury_layer.metrics if m.requires_expression
        },
    )
    assert any("must use expression" in error for error in errors)
    good = check_conformance(
        "SELECT SUM(net_amount * fx_to_eur) AS net_revenue_eur FROM transactions",
        [],
        {},
        luxury_layer.table_columns(),
        requested_metrics=["net_revenue_eur"],
        metric_definitions={m.name: m.expression for m in luxury_layer.metrics},
        required_expressions={
            m.name: m.expression for m in luxury_layer.metrics if m.requires_expression
        },
    )
    assert good == []

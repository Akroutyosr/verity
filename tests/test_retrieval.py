from __future__ import annotations

from dataclasses import replace

from verity.agent.retrieval import retrieve_schema_context, retrieve_schema_slice
from verity.config import settings
from verity.semantic.schema import Column, Dimension, Join, Metric, SemanticLayer, Table


def _large_layer(n: int = 30) -> SemanticLayer:
    tables = [
        Table(
            name=f"t{i}",
            description=f"Entity{i} domain facts about topic{i}",
            columns=[
                Column(name=f"id_{i}", description="primary key"),
                Column(name=f"attr_{i}", description=f"attribute topic{i}"),
                Column(name=f"ts_{i}", description="event timestamp"),
            ],
        )
        for i in range(n)
    ]
    joins = [
        Join(left=f"t{i}.id_{i}", right=f"t{i + 1}.id_{i + 1}", type="many_to_one")
        for i in range(n - 1)
    ]
    metrics = [
        Metric(
            name=f"metric_{i}",
            description=f"aggregate topic{i} measure",
            table=f"t{i}",
            expression="COUNT(*)",
            synonyms=[f"topic{i} count"],
        )
        for i in range(n)
    ]
    dimensions = [
        Dimension(
            name=f"dim_{i}",
            table=f"t{i}",
            column=f"attr_{i}",
            description=f"grouping topic{i}",
            synonyms=[f"topic{i} group"],
        )
        for i in range(n)
    ]
    return SemanticLayer(
        name="synthetic",
        description="Large synthetic layer",
        time_table="t0",
        time_column="ts_0",
        tables=tables,
        joins=joins,
        metrics=metrics,
        dimensions=dimensions,
    )


def test_large_layer_slice_shrinks_prompt_and_keeps_join_path() -> None:
    layer = _large_layer()
    question = "Show metric_20 by dim_25"
    parsed = {"metrics": ["metric_20"], "dimensions": ["dim_25"]}
    slice_ = retrieve_schema_slice(layer, question, parsed, min_tables=6)
    prompt = slice_.to_prompt_context(layer)
    full = layer.to_prompt_context()

    assert len(prompt) < len(full) * 0.5
    assert not slice_.full
    table_names = {table.name for table in slice_.tables}
    assert {"t20", "t21", "t22", "t23", "t24", "t25"} <= table_names
    assert "t10" not in table_names
    assert "metric_20" in prompt
    assert "dim_25" in prompt
    assert "attr_25" in prompt
    for i in range(20, 25):
        assert f"t{i}.id_{i} -> t{i + 1}.id_{i + 1}" in prompt
    assert "metric_10" not in prompt


def test_small_layer_is_passed_through_in_full() -> None:
    layer = _large_layer(n=3)
    prompt = retrieve_schema_context(layer, "Show metric_1 by dim_2", {"metrics": ["metric_1"]}, min_tables=6)
    assert prompt == layer.to_prompt_context()


def test_threshold_controls_slice_activation() -> None:
    layer = _large_layer(n=8)
    assert retrieve_schema_slice(layer, "Show metric_1 by dim_2", {}, min_tables=6).full is False
    assert retrieve_schema_slice(layer, "Show metric_1 by dim_2", {}, min_tables=8).full is True


def test_generate_sql_uses_retrieved_slice(monkeypatch) -> None:
    from verity.agent import nodes

    layer = _large_layer()
    captured: dict[str, str] = {}

    def fake_call_llm(**kwargs):
        captured["system"] = kwargs["system"]
        return "SELECT COUNT(*) AS n FROM t20"

    monkeypatch.setattr(nodes, "load_semantic_layer", lambda _: layer)
    monkeypatch.setattr(nodes, "call_llm", fake_call_llm)
    monkeypatch.setattr(
        nodes,
        "settings",
        replace(settings, retrieval_min_tables=6, sql_builder_enabled=False),
    )
    out = nodes.generate_sql(
        {
            "question": "Show metric_20 by dim_25",
            "parsed": {"metrics": ["metric_20"], "dimensions": ["dim_25"]},
        }
    )
    assert out["sql_raw"] == "SELECT COUNT(*) AS n FROM t20"
    assert "metric_20" in captured["system"]
    assert "dim_25" in captured["system"]
    assert "metric_10" not in captured["system"]
    assert "t10" not in captured["system"]

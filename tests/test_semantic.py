import pytest
from pydantic import ValidationError

from verity.db.connection import connect_readonly, execute_readonly
from verity.semantic.loader import load_semantic_layer
from verity.semantic.schema import SemanticLayer
from verity.sql.validator import validate_sql

PATH = "src/verity/semantic/datasets/bikeshare.yaml"


def test_example_layer_loads():
    layer = load_semantic_layer(PATH)
    assert layer.metric("trips").expression == "COUNT(*)"
    assert "trips" in layer.table_names()
    assert "METRIC trips" in layer.to_prompt_context()


def test_bad_reference_is_rejected():
    layer = load_semantic_layer(PATH).model_dump()
    layer["metrics"][0]["table"] = "nope"
    with pytest.raises(ValidationError):
        SemanticLayer.model_validate(layer)


def test_all_metric_expressions_run_on_demo_db(demo_paths):
    db_path, _ = demo_paths
    layer = load_semantic_layer(PATH)
    con = connect_readonly(str(db_path))
    try:
        for metric in layer.metrics:
            where = f" WHERE {' AND '.join(metric.filters)}" if metric.filters else ""
            sql = f"SELECT {metric.expression} AS val FROM {metric.table}{where}"
            res = validate_sql(sql, layer.table_names(), max_rows=10)
            assert res.ok, f"metric {metric.name} failed validation: {res.errors}"
            rows = execute_readonly(con, res.sql)
            assert len(rows) == 1
            assert rows[0]["val"] is not None
    finally:
        con.close()

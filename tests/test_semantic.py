import pytest
from pydantic import ValidationError

from verity.semantic.loader import load_semantic_layer
from verity.semantic.schema import SemanticLayer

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

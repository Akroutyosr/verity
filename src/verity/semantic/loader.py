from pathlib import Path

import yaml

from verity.semantic.schema import SemanticLayer


def load_semantic_layer(path: str | Path) -> SemanticLayer:
    with open(path, encoding="utf-8") as f:
        return SemanticLayer.model_validate(yaml.safe_load(f))

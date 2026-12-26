"""Export JSON schemas for the frozen Verity API contract v1 to docs/api_schema.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import TypeAdapter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from verity.api.models import (
    CONTRACT_VERSION,
    MAX_PANELS,
    AnswerResponse,
    ApiResponse,
    AskRequest,
    DashboardResponse,
    ErrorResponse,
    HealthResponse,
    MetaResponse,
    NeedsInputResponse,
    RefusedResponse,
    ResumeRequest,
)


def main() -> int:
    out_path = ROOT / "docs" / "api_schema.json"
    schema = {
        "contract_version": CONTRACT_VERSION,
        "max_panels": MAX_PANELS,
        "requests": {
            "AskRequest": AskRequest.model_json_schema(),
            "ResumeRequest": ResumeRequest.model_json_schema(),
        },
        "responses": {
            "ApiResponse": TypeAdapter(ApiResponse).json_schema(),
            "AnswerResponse": AnswerResponse.model_json_schema(),
            "NeedsInputResponse": NeedsInputResponse.model_json_schema(),
            "RefusedResponse": RefusedResponse.model_json_schema(),
            "ErrorResponse": ErrorResponse.model_json_schema(),
            "DashboardResponse": DashboardResponse.model_json_schema(),
            "MetaResponse": MetaResponse.model_json_schema(),
            "HealthResponse": HealthResponse.model_json_schema(),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Central configuration. Everything tunable lives here, read from env vars."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    db_path: str = os.getenv("VERITY_DB_PATH", "data/demo.duckdb")
    semantic_layer: str = os.getenv(
        "VERITY_SEMANTIC_LAYER", "src/verity/semantic/datasets/bikeshare.yaml"
    )
    max_rows: int = int(os.getenv("VERITY_MAX_ROWS", "1000"))
    query_timeout_s: float = float(os.getenv("VERITY_QUERY_TIMEOUT_S", "10"))
    max_repair_attempts: int = int(os.getenv("VERITY_MAX_REPAIR_ATTEMPTS", "3"))
    fast_model: str = os.getenv("VERITY_FAST_MODEL", "llama3.2:3b")
    strong_model: str = os.getenv("VERITY_STRONG_MODEL", "qwen2.5:3b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_timeout_s: float = float(os.getenv("VERITY_LLM_TIMEOUT_S", "120"))


settings = Settings()

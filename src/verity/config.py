"""Central configuration. Everything tunable lives here, read from env vars."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


ENTITY_AUTO_ACCEPT_SCORE = float(os.getenv("VERITY_ENTITY_AUTO_ACCEPT_SCORE", "92"))
ENTITY_AMBIGUOUS_MIN_SCORE = float(os.getenv("VERITY_ENTITY_AMBIGUOUS_MIN_SCORE", "70"))
ENTITY_TOP_K = int(os.getenv("VERITY_ENTITY_TOP_K", "3"))
ENTITY_USE_EMBEDDINGS = _env_bool("VERITY_ENTITY_USE_EMBEDDINGS", False)
ENTITY_INDEX_MAX_ROWS = int(os.getenv("VERITY_ENTITY_INDEX_MAX_ROWS", "10000"))
ENTITY_INDEX_CACHE_DIR = os.getenv("VERITY_ENTITY_INDEX_CACHE_DIR", "data/entity_index_cache")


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
    ollama_keep_alive: str = os.getenv("VERITY_OLLAMA_KEEP_ALIVE", "30m")
    num_ctx: int = int(os.getenv("VERITY_NUM_CTX", "8192"))
    llm_timeout_s: float = float(os.getenv("VERITY_LLM_TIMEOUT_S", "120"))
    entity_auto_accept_score: float = ENTITY_AUTO_ACCEPT_SCORE
    entity_ambiguous_min_score: float = ENTITY_AMBIGUOUS_MIN_SCORE
    entity_top_k: int = ENTITY_TOP_K
    entity_use_embeddings: bool = ENTITY_USE_EMBEDDINGS
    entity_index_max_rows: int = ENTITY_INDEX_MAX_ROWS
    entity_index_cache_dir: str = ENTITY_INDEX_CACHE_DIR
    retrieval_min_tables: int = int(os.getenv("VERITY_RETRIEVAL_MIN_TABLES", "6"))
    question_budget_s: float = float(os.getenv("VERITY_QUESTION_BUDGET_S", "45"))
    sql_builder_enabled: bool = _env_bool("VERITY_SQL_BUILDER", True)
    checkpoint_path: str = os.getenv("VERITY_CHECKPOINT_PATH", "data/checkpoints.sqlite")
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "VERITY_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
        ).split(",")
        if origin.strip()
    )


settings = Settings()

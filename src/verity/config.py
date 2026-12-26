"""Central configuration. Everything tunable lives here, read from env vars."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DATASET_PROFILES = {
    "bikeshare": {
        "db_path": "data/demo.duckdb",
        "semantic_layer": "src/verity/semantic/datasets/bikeshare.yaml",
        "checkpoint_path": "data/checkpoints.sqlite",
    },
    "luxury": {
        "db_path": "data/luxury.duckdb",
        "semantic_layer": "src/verity/semantic/datasets/luxury.yaml",
        "checkpoint_path": "data/checkpoints_luxury.sqlite",
    },
}


def _dataset_name() -> str:
    name = os.getenv("VERITY_DATASET", "bikeshare").strip().lower()
    if name not in DATASET_PROFILES:
        allowed = ", ".join(sorted(DATASET_PROFILES))
        raise ValueError(f"VERITY_DATASET must be one of: {allowed}")
    return name


DATASET = _dataset_name()
_DATASET_DEFAULTS = DATASET_PROFILES[DATASET]


def dataset_golden_paths(dataset: str | None = None) -> tuple[str, str]:
    name = (dataset or DATASET).strip().lower()
    if name not in DATASET_PROFILES:
        allowed = ", ".join(sorted(DATASET_PROFILES))
        raise ValueError(f"unknown dataset {name!r}; choose one of: {allowed}")
    prefix = f"evals/golden/{name}"
    return f"{prefix}.yaml", f"{prefix}_heldout.yaml"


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
    dataset: str = DATASET
    db_path: str = os.getenv("VERITY_DB_PATH", _DATASET_DEFAULTS["db_path"])
    semantic_layer: str = os.getenv(
        "VERITY_SEMANTIC_LAYER", _DATASET_DEFAULTS["semantic_layer"]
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
    period_template_enabled: bool = _env_bool(
        "VERITY_PERIOD_TEMPLATE",
        _env_bool("VERITY_PERIOD_COMPARISON", False),
    )
    why_max_dimensions: int = int(os.getenv("VERITY_WHY_MAX_DIMENSIONS", "12"))
    why_top_dimensions: int = int(os.getenv("VERITY_WHY_TOP_DIMENSIONS", "3"))
    premise_history_blocks: int = int(os.getenv("VERITY_PREMISE_HISTORY_BLOCKS", "10"))
    premise_z_threshold: float = float(os.getenv("VERITY_PREMISE_Z_THRESHOLD", "2.0"))
    dashboard_routing: bool = _env_bool("VERITY_DASHBOARD_ROUTING", True)
    dashboard_panel_timeout_s: float = float(
        os.getenv("VERITY_DASHBOARD_PANEL_TIMEOUT_S", "20")
    )
    dashboard_top_driver_segments: int = int(
        os.getenv("VERITY_DASHBOARD_TOP_DRIVER_SEGMENTS", "3")
    )
    dashboard_min_driver_segments: int = int(
        os.getenv("VERITY_DASHBOARD_MIN_DRIVER_SEGMENTS", "2")
    )
    dashboard_min_dispersion: float = float(
        os.getenv("VERITY_DASHBOARD_MIN_DISPERSION", "0.25")
    )
    dashboard_uniform_spread_pct: float = float(
        os.getenv("VERITY_DASHBOARD_UNIFORM_SPREAD_PCT", "15.0")
    )
    dashboard_max_waterfalls: int = int(
        os.getenv("VERITY_DASHBOARD_MAX_WATERFALLS", "2")
    )
    dashboard_trend_day_max_days: int = int(
        os.getenv("VERITY_DASHBOARD_TREND_DAY_MAX_DAYS", "62")
    )
    dashboard_trend_week_max_days: int = int(
        os.getenv("VERITY_DASHBOARD_TREND_WEEK_MAX_DAYS", "180")
    )
    dashboard_anomaly_threshold: float = float(
        os.getenv("VERITY_DASHBOARD_ANOMALY_THRESHOLD", "3.0")
    )
    dashboard_max_anomalies: int = int(
        os.getenv("VERITY_DASHBOARD_MAX_ANOMALIES", "5")
    )
    dashboard_fx_min_share: float = float(
        os.getenv("VERITY_DASHBOARD_FX_MIN_SHARE", "0.05")
    )
    checkpoint_path: str = os.getenv(
        "VERITY_CHECKPOINT_PATH", _DATASET_DEFAULTS["checkpoint_path"]
    )
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "VERITY_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
        ).split(",")
        if origin.strip()
    )


settings = Settings()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "index"


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _split_csv(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not value:
        return default
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    return items or default


@dataclass(frozen=True)
class Settings:
    app_name: str
    api_prefix: str
    ollama_base_url: str
    ollama_chat_model: str
    ollama_reasoning_model: str
    ollama_embedding_model: str
    ollama_keep_alive: str
    ollama_request_timeout_seconds: float
    ai_semaphore_limit: int
    sqlite_db_path: Path
    index_dir: Path
    index_embeddings_file: str
    index_ids_file: str
    index_meta_file: str
    db_echo: bool
    warmup_enabled: bool
    gift_finder_top_k: int
    guarded_route_prefixes: tuple[str, ...]
    safety_keywords: tuple[str, ...]

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.sqlite_db_path.as_posix()}"

    @property
    def index_embeddings_path(self) -> Path:
        return self.index_dir / self.index_embeddings_file

    @property
    def index_ids_path(self) -> Path:
        return self.index_dir / self.index_ids_file

    @property
    def index_meta_path(self) -> Path:
        return self.index_dir / self.index_meta_file

    def ensure_runtime_dirs(self) -> None:
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    sqlite_path = os.getenv("SQLITE_DB_PATH", str(DATA_DIR / "toystep.db"))

    return Settings(
        app_name=os.getenv("APP_NAME", "ToyStep AI Backend"),
        api_prefix=os.getenv("API_PREFIX", "/api"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen3.5:4b"),
        ollama_reasoning_model=os.getenv("OLLAMA_REASONING_MODEL", "phi4-mini:latest"),
        ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "all-minilm:latest"),
        ollama_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "20m"),
        ollama_request_timeout_seconds=float(os.getenv("OLLAMA_REQUEST_TIMEOUT_SECONDS", "90")),
        ai_semaphore_limit=max(1, int(os.getenv("AI_SEMAPHORE_LIMIT", "2"))),
        sqlite_db_path=Path(sqlite_path).resolve(),
        index_dir=Path(os.getenv("INDEX_DIR", str(INDEX_DIR))).resolve(),
        index_embeddings_file=os.getenv("INDEX_EMBEDDINGS_FILE", "toy_embeddings.npy"),
        index_ids_file=os.getenv("INDEX_IDS_FILE", "toy_ids.npy"),
        index_meta_file=os.getenv("INDEX_META_FILE", "index_meta.json"),
        db_echo=_as_bool(os.getenv("DB_ECHO"), False),
        warmup_enabled=_as_bool(os.getenv("MODEL_WARMUP_ENABLED"), True),
        gift_finder_top_k=max(1, int(os.getenv("GIFT_FINDER_TOP_K", "3"))),
        guarded_route_prefixes=_split_csv(
            os.getenv("AI_GUARDED_ROUTE_PREFIXES"),
            default=("/api/chat", "/api/gift-finder", "/api/reasoning", "/api/vision", "/api/compare"),
        ),
        safety_keywords=_split_csv(
            os.getenv("SAFETY_KEYWORDS"),
            default=("mouth", "choke", "choking", "sharp", "swallow", "small parts", "toddler"),
        ),
    )


settings = get_settings()

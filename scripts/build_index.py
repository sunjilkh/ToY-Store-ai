from __future__ import annotations

import asyncio
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.services.ollama_client import OllamaClient
from app.services.ollama_client import OllamaClientError
from app.services.search_service import SearchService
from app.core.config import settings


async def _build() -> int:
    client = OllamaClient(
        base_url=settings.ollama_base_url,
        keep_alive=settings.ollama_keep_alive,
        timeout_seconds=settings.ollama_request_timeout_seconds,
    )

    try:
        with SessionLocal() as db:
            service = SearchService(db=db, ollama_client=client)
            return await service.rebuild_index()
    finally:
        await client.aclose()


def main() -> None:
    settings.ensure_runtime_dirs()
    Base.metadata.create_all(bind=engine)
    try:
        count = asyncio.run(_build())
        print(f"Built index for {count} toys at {settings.index_embeddings_path.parent}.")
    except OllamaClientError as exc:
        print("Failed to build index because Ollama embedding service is unavailable.")
        print(f"Details: {exc}")
        print(
            "Action: start Ollama and ensure model "
            f"{settings.ollama_embedding_model} is available at {settings.ollama_base_url}."
        )
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()

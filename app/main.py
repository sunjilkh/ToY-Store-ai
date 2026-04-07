from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import app.models  # noqa: F401
from app.api.routes import chat, compare, gift_finder, health, reasoning, vision
from app.core.concurrency import InferenceConcurrencyMiddleware, create_inference_semaphore
from app.core.config import settings
from app.db.base import Base
from app.db.session import engine
from app.services.ollama_client import OllamaClient, OllamaClientError


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

inference_semaphore = create_inference_semaphore(settings.ai_semaphore_limit)


async def _warmup_models(ollama_client: OllamaClient) -> None:
    if not settings.warmup_enabled:
        return

    chat_reasoning_models = [settings.ollama_chat_model, settings.ollama_reasoning_model]
    for model in chat_reasoning_models:
        try:
            await ollama_client.warm_generate(model=model, prompt="warmup")
            logger.info("Warmup complete for model: %s", model)
        except OllamaClientError as exc:
            logger.warning("Warmup failed for model %s: %s", model, exc)

    try:
        await ollama_client.embed(text="warmup", model=settings.ollama_embedding_model)
        logger.info("Warmup complete for embedding model: %s", settings.ollama_embedding_model)
    except OllamaClientError as exc:
        logger.warning("Warmup failed for embedding model %s: %s", settings.ollama_embedding_model, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_runtime_dirs()
    Base.metadata.create_all(bind=engine)

    ollama_client = OllamaClient(
        base_url=settings.ollama_base_url,
        keep_alive=settings.ollama_keep_alive,
        timeout_seconds=settings.ollama_request_timeout_seconds,
    )
    app.state.ollama_client = ollama_client
    app.state.inference_semaphore = inference_semaphore

    await _warmup_models(ollama_client)

    try:
        yield
    finally:
        await ollama_client.aclose()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(
    InferenceConcurrencyMiddleware,
    semaphore=inference_semaphore,
    guarded_prefixes=settings.guarded_route_prefixes,
)
app.include_router(health.router, prefix=settings.api_prefix)
app.include_router(chat.router, prefix=settings.api_prefix)
app.include_router(gift_finder.router, prefix=settings.api_prefix)
app.include_router(reasoning.router, prefix=settings.api_prefix)
app.include_router(compare.router, prefix=settings.api_prefix)
app.include_router(vision.router, prefix=settings.api_prefix)


@app.exception_handler(OllamaClientError)
async def ollama_error_handler(_: Request, exc: OllamaClientError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "ToyStep AI backend online"}

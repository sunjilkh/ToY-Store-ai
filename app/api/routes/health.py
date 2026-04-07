from __future__ import annotations

from fastapi import APIRouter, Request

from app.core.config import settings


router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, object]:
    semaphore = getattr(request.app.state, "inference_semaphore", None)
    slots_available = semaphore._value if semaphore is not None else None

    return {
        "status": "ok",
        "service": settings.app_name,
        "ollama_base_url": settings.ollama_base_url,
        "ai_slots_available": slots_available,
    }

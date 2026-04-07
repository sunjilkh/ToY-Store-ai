from __future__ import annotations

from fastapi import HTTPException, Request

from app.services.ollama_client import OllamaClient


def get_ollama_client(request: Request) -> OllamaClient:
    client = getattr(request.app.state, "ollama_client", None)
    if client is None:
        raise HTTPException(status_code=503, detail="Ollama client is not initialized")
    return client

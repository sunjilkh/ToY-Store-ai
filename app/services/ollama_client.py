from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx


class OllamaClientError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, keep_alive: str, timeout_seconds: float = 90.0) -> None:
        self._keep_alive = keep_alive
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def stream_chat(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        model: str,
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | str | None = None,
    ) -> AsyncIterator[str]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": True,
            "keep_alive": self._keep_alive,
        }
        if options:
            payload["options"] = options
        if format_schema is not None:
            payload["format"] = format_schema

        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                self._raise_for_status(response)
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    event = self._decode_json(line)
                    if event is None:
                        continue
                    if "error" in event:
                        raise OllamaClientError(event["error"])
                    chunk = event.get("message", {}).get("content", "")
                    if chunk:
                        yield chunk
                    if event.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise OllamaClientError(
                f"Ollama streaming request failed: {self._format_http_error(exc)}"
            ) from exc

    async def chat(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        model: str,
        options: dict[str, Any] | None = None,
        format_schema: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": False,
            "keep_alive": self._keep_alive,
        }
        if options:
            payload["options"] = options
        if format_schema is not None:
            payload["format"] = format_schema

        try:
            response = await self._client.post("/api/chat", json=payload)
            self._raise_for_status(response)
            data = response.json()
            if "error" in data:
                raise OllamaClientError(data["error"])
            return data
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, httpx.HTTPError):
                detail = self._format_http_error(exc)
            else:
                detail = str(exc)
            raise OllamaClientError(f"Ollama chat request failed: {detail}") from exc

    async def embed(self, *, text: str, model: str) -> list[float]:
        payload = {
            "model": model,
            "input": text,
            "keep_alive": self._keep_alive,
        }

        try:
            response = await self._client.post("/api/embed", json=payload)
            if response.status_code == 404:
                response = await self._client.post(
                    "/api/embeddings",
                    json={"model": model, "prompt": text, "keep_alive": self._keep_alive},
                )
            self._raise_for_status(response)
            data = response.json()
            if "error" in data:
                raise OllamaClientError(data["error"])

            embeddings = data.get("embeddings")
            if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
                return [float(value) for value in embeddings[0]]

            embedding = data.get("embedding")
            if isinstance(embedding, list):
                return [float(value) for value in embedding]

            raise OllamaClientError("Unexpected embedding response format from Ollama")
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, httpx.HTTPError):
                detail = self._format_http_error(exc)
            else:
                detail = str(exc)
            raise OllamaClientError(f"Ollama embedding request failed: {detail}") from exc

    async def warm_generate(self, *, model: str, prompt: str = "warmup") -> None:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {"num_predict": 1},
        }

        try:
            response = await self._client.post("/api/generate", json=payload)
            self._raise_for_status(response)
            data = response.json()
            if "error" in data:
                raise OllamaClientError(data["error"])
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, httpx.HTTPError):
                detail = self._format_http_error(exc)
            else:
                detail = str(exc)
            raise OllamaClientError(f"Ollama warmup request failed: {detail}") from exc

    @staticmethod
    def attach_images(message: dict[str, Any], image_bytes: Sequence[bytes]) -> dict[str, Any]:
        if not image_bytes:
            return message

        enriched = dict(message)
        enriched["images"] = [base64.b64encode(raw).decode("ascii") for raw in image_bytes]
        return enriched

    @staticmethod
    def _decode_json(line: str) -> dict[str, Any] | None:
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            raise OllamaClientError(
                f"Ollama HTTP {exc.response.status_code}: {body}"
            ) from exc

    @staticmethod
    def _format_http_error(exc: httpx.HTTPError) -> str:
        detail = str(exc).strip()
        if detail:
            return detail

        request = getattr(exc, "request", None)
        url = str(request.url) if request is not None else "unknown endpoint"
        return f"{exc.__class__.__name__} while calling {url}"

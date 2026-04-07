from __future__ import annotations

import asyncio
from typing import Iterable

from starlette.types import ASGIApp, Receive, Scope, Send


def create_inference_semaphore(limit: int) -> asyncio.Semaphore:
    return asyncio.Semaphore(max(1, limit))


class InferenceConcurrencyMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        semaphore: asyncio.Semaphore,
        guarded_prefixes: Iterable[str],
    ) -> None:
        self._app = app
        self._semaphore = semaphore
        self._guarded_prefixes = tuple(guarded_prefixes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not any(path.startswith(prefix) for prefix in self._guarded_prefixes):
            await self._app(scope, receive, send)
            return

        async with self._semaphore:
            await self._app(scope, receive, send)

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import settings


class IndexStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class IndexArtifacts:
    embeddings: np.ndarray
    toy_ids: np.ndarray
    metadata: dict[str, Any]


class IndexStore:
    def __init__(self) -> None:
        self._embeddings_path = settings.index_embeddings_path
        self._ids_path = settings.index_ids_path
        self._meta_path = settings.index_meta_path

    def exists(self) -> bool:
        return (
            self._embeddings_path.exists()
            and self._ids_path.exists()
            and self._meta_path.exists()
        )

    def load(self) -> IndexArtifacts | None:
        if not self.exists():
            return None

        try:
            embeddings = np.load(self._embeddings_path).astype(np.float32, copy=False)
            toy_ids = np.load(self._ids_path).astype(np.int64, copy=False)
            metadata = json.loads(self._meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IndexStoreError(f"Failed to load index artifacts: {exc}") from exc

        if embeddings.ndim != 2:
            raise IndexStoreError("Embedding artifact must be a 2D matrix")
        if toy_ids.ndim != 1:
            raise IndexStoreError("Toy id artifact must be a 1D array")
        if embeddings.shape[0] != toy_ids.shape[0]:
            raise IndexStoreError("Embedding rows and toy id count do not match")

        return IndexArtifacts(embeddings=embeddings, toy_ids=toy_ids, metadata=metadata)

    def save(
        self,
        *,
        embeddings: np.ndarray,
        toy_ids: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if embeddings.ndim != 2:
            raise IndexStoreError("Embeddings must be a 2D matrix")
        if toy_ids.ndim != 1:
            raise IndexStoreError("Toy ids must be a 1D array")
        if embeddings.shape[0] != toy_ids.shape[0]:
            raise IndexStoreError("Embedding rows and toy id count do not match")

        self._embeddings_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(self._embeddings_path, embeddings.astype(np.float32, copy=False))
        np.save(self._ids_path, toy_ids.astype(np.int64, copy=False))

        payload: dict[str, Any] = {
            "toy_count": int(toy_ids.shape[0]),
            "dimensions": int(embeddings.shape[1]) if embeddings.size else 0,
        }
        if metadata:
            payload.update(metadata)

        self._meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

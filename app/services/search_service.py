from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.toy import Toy
from app.services.index_store import IndexArtifacts, IndexStore
from app.services.ollama_client import OllamaClient


@dataclass(frozen=True)
class SearchHit:
    toy: Toy
    score: float


class SearchService:
    _cache_lock: asyncio.Lock = asyncio.Lock()
    _embeddings: np.ndarray | None = None
    _toy_ids: np.ndarray | None = None
    _norms: np.ndarray | None = None
    _loaded: bool = False

    def __init__(self, db: Session, ollama_client: OllamaClient) -> None:
        self._db = db
        self._ollama_client = ollama_client
        self._store = IndexStore()

    @classmethod
    def _set_cache(cls, artifacts: IndexArtifacts) -> None:
        cls._embeddings = artifacts.embeddings
        cls._toy_ids = artifacts.toy_ids
        if artifacts.embeddings.shape[0] == 0:
            cls._norms = np.empty((0,), dtype=np.float32)
        else:
            norms = np.linalg.norm(artifacts.embeddings, axis=1).astype(np.float32, copy=False)
            norms[norms == 0] = 1e-12
            cls._norms = norms
        cls._loaded = True

    async def ensure_index_loaded(self, *, rebuild_if_missing: bool = False) -> None:
        if self.__class__._loaded:
            if (
                rebuild_if_missing
                and self.__class__._embeddings is not None
                and self.__class__._embeddings.shape[0] == 0
            ):
                has_any_toy = self._db.execute(select(Toy.id).limit(1)).scalar_one_or_none() is not None
                if has_any_toy:
                    await self.rebuild_index()
            return

        async with self.__class__._cache_lock:
            if self.__class__._loaded:
                return

            artifacts = self._store.load()
            if artifacts is None and rebuild_if_missing:
                await self.rebuild_index()
                return

            if artifacts is None:
                empty = IndexArtifacts(
                    embeddings=np.empty((0, 0), dtype=np.float32),
                    toy_ids=np.empty((0,), dtype=np.int64),
                    metadata={"toy_count": 0, "dimensions": 0},
                )
                self.__class__._set_cache(empty)
                return

            self.__class__._set_cache(artifacts)

    async def rebuild_index(self) -> int:
        toys = self._db.execute(
            select(Toy).where(Toy.availability_status != "retired").order_by(Toy.id.asc())
        ).scalars().all()

        vectors: list[np.ndarray] = []
        toy_ids: list[int] = []
        expected_dims: int | None = None

        for toy in toys:
            search_text = self._toy_search_text(toy)
            if not search_text:
                continue

            embedding = await self._ollama_client.embed(
                text=search_text,
                model=settings.ollama_embedding_model,
            )
            vector = np.asarray(embedding, dtype=np.float32)
            if vector.ndim != 1 or vector.size == 0:
                continue

            if expected_dims is None:
                expected_dims = int(vector.shape[0])

            if int(vector.shape[0]) != expected_dims:
                continue

            vectors.append(vector)
            toy_ids.append(int(toy.id))

        if vectors:
            matrix = np.vstack(vectors).astype(np.float32, copy=False)
            ids = np.asarray(toy_ids, dtype=np.int64)
        else:
            matrix = np.empty((0, 0), dtype=np.float32)
            ids = np.empty((0,), dtype=np.int64)

        built_at = datetime.now(UTC).isoformat()
        self._store.save(
            embeddings=matrix,
            toy_ids=ids,
            metadata={"rebuilt_at": built_at},
        )

        artifacts = IndexArtifacts(
            embeddings=matrix,
            toy_ids=ids,
            metadata={"rebuilt_at": built_at},
        )
        self.__class__._set_cache(artifacts)
        return int(ids.shape[0])

    async def search(
        self,
        *,
        query_text: str,
        top_k: int,
        child_age_months: int | None = None,
        require_safe: bool = False,
    ) -> list[SearchHit]:
        if not query_text.strip():
            return []

        await self.ensure_index_loaded()
        embeddings = self.__class__._embeddings
        toy_ids = self.__class__._toy_ids
        norms = self.__class__._norms

        if embeddings is None or toy_ids is None or norms is None or embeddings.shape[0] == 0:
            return []

        query_vector = np.asarray(
            await self._ollama_client.embed(text=query_text, model=settings.ollama_embedding_model),
            dtype=np.float32,
        )

        if query_vector.ndim != 1 or query_vector.size == 0:
            return []

        if embeddings.shape[1] != int(query_vector.shape[0]):
            await self.rebuild_index()
            embeddings = self.__class__._embeddings
            toy_ids = self.__class__._toy_ids
            norms = self.__class__._norms
            if (
                embeddings is None
                or toy_ids is None
                or norms is None
                or embeddings.shape[0] == 0
                or embeddings.shape[1] != int(query_vector.shape[0])
            ):
                return []

        scores = self._cosine_scores(embeddings, norms, query_vector)
        candidate_count = min(int(scores.shape[0]), max(top_k * 4, top_k))
        if candidate_count <= 0:
            return []

        candidate_indexes = np.argpartition(scores, -candidate_count)[-candidate_count:]
        ranked_indexes = candidate_indexes[np.argsort(scores[candidate_indexes])[::-1]]

        ordered_ids = [int(toy_ids[idx]) for idx in ranked_indexes]
        toy_lookup = self._fetch_toys(ordered_ids)

        hits: list[SearchHit] = []
        for idx in ranked_indexes:
            toy_id = int(toy_ids[idx])
            toy = toy_lookup.get(toy_id)
            if toy is None:
                continue
            if child_age_months is not None and not self.is_age_fit(toy, child_age_months):
                continue
            if require_safe and self.is_high_risk_for_toddler(toy, child_age_months):
                continue

            hits.append(SearchHit(toy=toy, score=float(scores[idx])))
            if len(hits) >= top_k:
                break

        return hits

    async def safe_alternatives(
        self,
        *,
        query_text: str,
        child_age_months: int | None,
        top_k: int = 3,
    ) -> list[SearchHit]:
        return await self.search(
            query_text=query_text,
            top_k=top_k,
            child_age_months=child_age_months,
            require_safe=True,
        )

    def lexical_fallback(
        self,
        *,
        query_text: str,
        top_k: int,
        child_age_months: int | None = None,
        require_safe: bool = False,
    ) -> list[SearchHit]:
        tokens = [token for token in query_text.lower().replace(",", " ").split() if len(token) >= 3]
        if not tokens and query_text.strip():
            tokens = [query_text.strip().lower()]

        toys = self._db.execute(
            select(Toy).where(Toy.availability_status != "retired").order_by(Toy.safety_rating.desc())
        ).scalars().all()

        scored: list[tuple[float, Toy]] = []
        for toy in toys:
            if child_age_months is not None and not self.is_age_fit(toy, child_age_months):
                continue
            if require_safe and self.is_high_risk_for_toddler(toy, child_age_months):
                continue

            haystack = (
                f"{toy.name} {toy.description} {toy.search_text} {' '.join(toy.skill_tags)}"
            ).lower()
            score = float(sum(haystack.count(token) for token in tokens))
            if score > 0:
                scored.append((score, toy))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [SearchHit(toy=toy, score=score) for score, toy in scored[:top_k]]

    def index_status(self) -> dict[str, int | bool]:
        embeddings = self.__class__._embeddings
        return {
            "loaded": self.__class__._loaded,
            "toy_count": int(embeddings.shape[0]) if embeddings is not None else 0,
            "dimensions": int(embeddings.shape[1]) if embeddings is not None and embeddings.size else 0,
            "artifacts_present": self._store.exists(),
        }

    @staticmethod
    def is_age_fit(toy: Toy, child_age_months: int) -> bool:
        if child_age_months < toy.age_min_months:
            return False
        if toy.age_max_months is not None and child_age_months > toy.age_max_months:
            return False
        return True

    @staticmethod
    def is_high_risk_for_toddler(toy: Toy, child_age_months: int | None) -> bool:
        if child_age_months is None or child_age_months > 36:
            return False
        return bool(toy.choking_risk or toy.sharp_edges)

    @staticmethod
    def _toy_search_text(toy: Toy) -> str:
        if toy.search_text.strip():
            return toy.search_text.strip()
        skills = ", ".join(toy.skill_tags)
        return (
            f"{toy.name}. {toy.description}. Skills: {skills}. "
            f"Age: {toy.age_min_months} to {toy.age_max_months or 'open'} months."
        )

    def _fetch_toys(self, ordered_ids: list[int]) -> dict[int, Toy]:
        if not ordered_ids:
            return {}
        toys = self._db.execute(select(Toy).where(Toy.id.in_(ordered_ids))).scalars().all()
        return {int(toy.id): toy for toy in toys}

    @staticmethod
    def _cosine_scores(
        embeddings: np.ndarray,
        norms: np.ndarray,
        query_vector: np.ndarray,
    ) -> np.ndarray:
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm == 0.0:
            return np.zeros((embeddings.shape[0],), dtype=np.float32)
        return (embeddings @ query_vector) / (norms * query_norm)

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_ollama_client
from app.core.config import settings
from app.db.session import get_db
from app.schemas.gift_finder import GiftFinderMatch, GiftFinderRequest, GiftFinderResponse, MatchReasoning
from app.services.ollama_client import OllamaClient, OllamaClientError
from app.services.reasoning_service import ReasoningService
from app.services.search_service import SearchService


router = APIRouter(prefix="/gift-finder", tags=["gift-finder"])


@router.post("/match", response_model=GiftFinderResponse)
async def gift_finder_match(
    payload: GiftFinderRequest,
    db: Session = Depends(get_db),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> GiftFinderResponse:
    search_service = SearchService(db=db, ollama_client=ollama_client)

    top_k = min(payload.top_k, max(1, settings.gift_finder_top_k))
    try:
        await search_service.ensure_index_loaded(rebuild_if_missing=True)
        hits = await search_service.safe_alternatives(
            query_text=payload.profile,
            child_age_months=payload.child_age_months,
            top_k=top_k,
        )

        if not hits:
            hits = await search_service.search(
                query_text=payload.profile,
                child_age_months=payload.child_age_months,
                top_k=top_k,
                require_safe=False,
            )

        if not hits:
            hits = search_service.lexical_fallback(
                query_text=payload.profile,
                child_age_months=payload.child_age_months,
                top_k=top_k,
                require_safe=True,
            )
        if not hits:
            hits = search_service.lexical_fallback(
                query_text=payload.profile,
                child_age_months=payload.child_age_months,
                top_k=top_k,
                require_safe=False,
            )
    except OllamaClientError:
        hits = search_service.lexical_fallback(
            query_text=payload.profile,
            child_age_months=payload.child_age_months,
            top_k=top_k,
            require_safe=True,
        )
        if not hits:
            hits = search_service.lexical_fallback(
                query_text=payload.profile,
                child_age_months=payload.child_age_months,
                top_k=top_k,
                require_safe=False,
            )

    reasoning_service = ReasoningService(ollama_client=ollama_client)
    reasoning_by_id = await reasoning_service.build_gift_reasoning(
        query=payload.profile,
        child_age_months=payload.child_age_months,
        toys=[hit.toy for hit in hits],
    )

    matches: list[GiftFinderMatch] = []
    for hit in hits:
        reason = reasoning_by_id.get(hit.toy.id)
        if reason is None:
            fallback_focus = hit.toy.skill_tags[:3] if hit.toy.skill_tags else ["general play"]
            reason = MatchReasoning(
                why_this_is_perfect=f"{hit.toy.name} supports {', '.join(fallback_focus)}.",
                developmental_focus=fallback_focus,
                safety_note="Use supervised play and verify age fit before purchase.",
            )
        else:
            reason = MatchReasoning(
                why_this_is_perfect=reason.why_this_is_perfect,
                developmental_focus=reason.developmental_focus,
                safety_note=reason.safety_note,
            )

        matches.append(
            GiftFinderMatch(
                toy_id=hit.toy.id,
                sku=hit.toy.sku,
                name=hit.toy.name,
                similarity=max(-1.0, min(1.0, round(hit.score, 4))),
                age_min_months=hit.toy.age_min_months,
                age_max_months=hit.toy.age_max_months,
                safety_rating=hit.toy.safety_rating,
                play_life_score=hit.toy.play_life_score,
                skill_tags=hit.toy.skill_tags,
                reasoning=reason,
            )
        )

    index_status = search_service.index_status()
    return GiftFinderResponse(
        query=payload.profile,
        matches=matches,
        index_loaded=bool(index_status["loaded"]),
        index_toy_count=int(index_status["toy_count"]),
    )

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_ollama_client
from app.db.session import get_db
from app.schemas.vision import VisionMatchItem, VisionMatchResponse
from app.services.ollama_client import OllamaClient, OllamaClientError
from app.services.search_service import SearchService
from app.services.vision_service import VisionService


router = APIRouter(prefix="/vision", tags=["vision"])


@router.post("/match-image", response_model=VisionMatchResponse)
async def match_toy_image(
    image: Annotated[UploadFile, File(description="Toy image file")],
    child_age_months: Annotated[int | None, Form(ge=0)] = None,
    top_k: Annotated[int, Form(ge=1, le=10)] = 3,
    db: Session = Depends(get_db),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> VisionMatchResponse:
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Only image uploads are supported")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    vision_service = VisionService(ollama_client=ollama_client)
    attributes, model_used = await vision_service.describe_image(image_bytes=image_bytes)
    query_text = vision_service.attributes_to_query(attributes)

    search_service = SearchService(db=db, ollama_client=ollama_client)

    try:
        await search_service.ensure_index_loaded(rebuild_if_missing=True)
        hits = await search_service.safe_alternatives(
            query_text=query_text,
            child_age_months=child_age_months,
            top_k=top_k,
        )
        if not hits:
            hits = await search_service.search(
                query_text=query_text,
                child_age_months=child_age_months,
                top_k=top_k,
                require_safe=False,
            )
        if not hits:
            hits = search_service.lexical_fallback(
                query_text=query_text,
                child_age_months=child_age_months,
                top_k=top_k,
                require_safe=True,
            )
    except OllamaClientError:
        hits = search_service.lexical_fallback(
            query_text=query_text,
            child_age_months=child_age_months,
            top_k=top_k,
            require_safe=True,
        )

    if not hits:
        hits = search_service.lexical_fallback(
            query_text=query_text,
            child_age_months=child_age_months,
            top_k=top_k,
            require_safe=False,
        )

    reason_terms = [attributes.toy_type, attributes.material, attributes.shape]
    compact_reason = ", ".join(term for term in reason_terms if term and term != "unknown")
    if not compact_reason:
        compact_reason = "broad toy attributes"

    matches = [
        VisionMatchItem(
            toy_id=hit.toy.id,
            sku=hit.toy.sku,
            name=hit.toy.name,
            similarity=max(-1.0, min(1.0, round(hit.score, 4))),
            safety_rating=hit.toy.safety_rating,
            age_min_months=hit.toy.age_min_months,
            age_max_months=hit.toy.age_max_months,
            match_reason=f"Matched using attributes: {compact_reason}.",
        )
        for hit in hits
    ]

    index_status = search_service.index_status()
    return VisionMatchResponse(
        attributes=attributes,
        matches=matches,
        index_loaded=bool(index_status["loaded"]),
        index_toy_count=int(index_status["toy_count"]),
        attribute_source_model=model_used,
    )

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_ollama_client
from app.db.session import get_db
from app.models.toy import Toy
from app.schemas.reasoning import ReasoningCardRequest, ReasoningCardResponse
from app.services.ollama_client import OllamaClient
from app.services.reasoning_card_service import ReasoningCardService


router = APIRouter(prefix="/reasoning", tags=["reasoning"])


@router.post("/card", response_model=ReasoningCardResponse)
async def reasoning_card(
    payload: ReasoningCardRequest,
    db: Session = Depends(get_db),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> ReasoningCardResponse:
    toy = db.execute(select(Toy).where(Toy.id == payload.toy_id)).scalar_one_or_none()
    if toy is None:
        raise HTTPException(status_code=404, detail=f"Toy id {payload.toy_id} was not found")

    service = ReasoningCardService(ollama_client=ollama_client)
    card = await service.build_card(
        toy=toy,
        child_age_months=payload.child_age_months,
        parent_context=payload.parent_context,
    )
    return ReasoningCardResponse(card=card)

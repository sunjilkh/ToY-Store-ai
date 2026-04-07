from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_ollama_client
from app.db.session import get_db
from app.models.toy import Toy
from app.schemas.compare import ComparisonRequest, ComparisonResponse
from app.services.comparison_service import ComparisonService
from app.services.ollama_client import OllamaClient


router = APIRouter(prefix="/compare", tags=["compare"])


@router.post("/toys", response_model=ComparisonResponse)
async def compare_toys(
    payload: ComparisonRequest,
    db: Session = Depends(get_db),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> ComparisonResponse:
    toys = db.execute(select(Toy).where(Toy.id.in_(payload.toy_ids))).scalars().all()
    toy_lookup = {toy.id: toy for toy in toys}

    missing_ids = [toy_id for toy_id in payload.toy_ids if toy_id not in toy_lookup]
    if missing_ids:
        raise HTTPException(status_code=404, detail={"missing_toy_ids": missing_ids})

    ordered_toys = [toy_lookup[toy_id] for toy_id in payload.toy_ids]

    service = ComparisonService(ollama_client=ollama_client)
    return await service.build_comparison(
        toys=ordered_toys,
        child_age_months=payload.child_age_months,
        parent_priority=payload.parent_priority,
    )

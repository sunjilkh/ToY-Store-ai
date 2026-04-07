from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_ollama_client
from app.core.config import settings
from app.db.session import get_db
from app.models.toy import Toy
from app.schemas.chat import ConsultantChatRequest
from app.services.ollama_client import OllamaClient, OllamaClientError
from app.services.safety_service import SafetyService
from app.services.search_service import SearchHit, SearchService


router = APIRouter(prefix="/chat", tags=["chat"])
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / "consultant_system_prompt.txt"


@lru_cache(maxsize=1)
def _get_system_prompt() -> str:
    if PROMPT_FILE.exists():
        return PROMPT_FILE.read_text(encoding="utf-8").strip()
    return "You are a developmental consultant who prioritizes child safety and developmental science."


def _build_messages(
    payload: ConsultantChatRequest,
    extra_system_messages: list[str] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": _get_system_prompt()}]

    if extra_system_messages:
        for note in extra_system_messages:
            if note.strip():
                messages.append({"role": "system", "content": note.strip()})

    if payload.child_age_months is not None:
        messages.append(
            {
                "role": "system",
                "content": (
                    "Child context: "
                    f"{payload.child_age_months} months old. "
                    "All toy suggestions must be age-appropriate and safety-checked."
                ),
            }
        )

    if payload.requested_product_name:
        messages.append(
            {
                "role": "system",
                "content": (
                    "Parent asked about this product name: "
                    f"{payload.requested_product_name}. "
                    "If unavailable or unsafe for age, offer safer developmental equivalents."
                ),
            }
        )

    if payload.desired_development_goals:
        goals = ", ".join(payload.desired_development_goals)
        messages.append(
            {
                "role": "system",
                "content": f"Development goals to prioritize: {goals}.",
            }
        )

    messages.extend(message.model_dump() for message in payload.messages)
    return messages


def _collect_user_text(payload: ConsultantChatRequest) -> str:
    return " ".join(message.content for message in payload.messages if message.role == "user").strip()


def _format_alternative_lines(hits: list[SearchHit]) -> str:
    lines: list[str] = []
    for hit in hits:
        toy = hit.toy
        age_max = toy.age_max_months if toy.age_max_months is not None else "open"
        focus = ", ".join(toy.skill_tags[:3]) if toy.skill_tags else "developmental play"
        lines.append(
            f"- {toy.name} (SKU {toy.sku}, ages {toy.age_min_months}-{age_max} months, "
            f"skills: {focus}, safety rating: {toy.safety_rating:.1f}/10)"
        )
    return "\n".join(lines)


@router.post("/consult/stream")
async def consultant_stream(
    payload: ConsultantChatRequest,
    ollama_client: OllamaClient = Depends(get_ollama_client),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    user_text = _collect_user_text(payload)
    safety_service = SafetyService()
    search_service = SearchService(db=db, ollama_client=ollama_client)

    requested_toy: Toy | None = None
    if payload.requested_product_name:
        requested_toy = db.execute(
            select(Toy)
            .where(Toy.name.ilike(f"%{payload.requested_product_name}%"))
            .order_by(Toy.safety_rating.desc())
            .limit(1)
        ).scalar_one_or_none()

    assessment = safety_service.assess(
        user_text=user_text,
        child_age_months=payload.child_age_months,
        requested_toy=requested_toy,
    )

    extra_system_messages: list[str] = []
    if assessment.warnings:
        warning_block = "\n".join(f"- {warning}" for warning in assessment.warnings)
        extra_system_messages.append(
            "Safety review findings:\n"
            f"{warning_block}\n"
            "Consultation policy: provide clear warning first, then suggest safer alternatives "
            "with similar developmental benefits."
        )

    if assessment.requires_alternatives:
        query_basis = payload.requested_product_name or user_text or "development-focused toy"
        alternatives: list[SearchHit] = []
        try:
            alternatives = await search_service.safe_alternatives(
                query_text=query_basis,
                child_age_months=payload.child_age_months,
                top_k=3,
            )
        except OllamaClientError:
            alternatives = search_service.lexical_fallback(
                query_text=query_basis,
                child_age_months=payload.child_age_months,
                top_k=3,
                require_safe=True,
            )

        if not alternatives:
            alternatives = search_service.lexical_fallback(
                query_text=query_basis,
                child_age_months=payload.child_age_months,
                top_k=3,
                require_safe=True,
            )

        if alternatives:
            extra_system_messages.append(
                "Preferred safer alternatives from local inventory:\n"
                f"{_format_alternative_lines(alternatives)}"
            )

    messages = _build_messages(payload, extra_system_messages=extra_system_messages)

    async def response_stream() -> Any:
        try:
            async for chunk in ollama_client.stream_chat(
                model=settings.ollama_chat_model,
                messages=messages,
            ):
                yield chunk
        except OllamaClientError as exc:
            yield f"\n[Service notice] {exc}"

    return StreamingResponse(response_stream(), media_type="text/plain; charset=utf-8")

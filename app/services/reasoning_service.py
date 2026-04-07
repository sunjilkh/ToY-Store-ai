from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from app.core.config import settings
from app.models.toy import Toy
from app.schemas.gift_finder import GiftReasoningItem, GiftReasoningOutput
from app.services.ollama_client import OllamaClient, OllamaClientError


class ReasoningService:
    def __init__(self, ollama_client: OllamaClient) -> None:
        self._ollama_client = ollama_client

    async def build_gift_reasoning(
        self,
        *,
        query: str,
        child_age_months: int | None,
        toys: list[Toy],
    ) -> dict[int, GiftReasoningItem]:
        if not toys:
            return {}

        try:
            response = await self._ollama_client.chat(
                model=settings.ollama_reasoning_model,
                messages=self._reasoning_messages(
                    query=query,
                    child_age_months=child_age_months,
                    toys=toys,
                ),
                format_schema=GiftReasoningOutput.model_json_schema(),
                options={"temperature": 0.2},
            )
            parsed = self._parse_reasoning_response(response)
            if parsed is not None and parsed.recommendations:
                return {item.toy_id: item for item in parsed.recommendations}
        except OllamaClientError:
            pass

        return self._fallback_reasoning(toys)

    def _parse_reasoning_response(self, response: dict[str, Any]) -> GiftReasoningOutput | None:
        message = response.get("message", {})
        content = message.get("content")

        if isinstance(content, str):
            raw = content.strip()
            if not raw:
                return None
            try:
                return GiftReasoningOutput.model_validate_json(raw)
            except ValidationError:
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    return None
                return self._validate_object(parsed)

        if isinstance(content, dict):
            return self._validate_object(content)

        return None

    @staticmethod
    def _validate_object(payload: Any) -> GiftReasoningOutput | None:
        try:
            return GiftReasoningOutput.model_validate(payload)
        except ValidationError:
            return None

    @staticmethod
    def _reasoning_messages(
        *,
        query: str,
        child_age_months: int | None,
        toys: list[Toy],
    ) -> list[dict[str, str]]:
        toy_lines: list[str] = []
        for toy in toys:
            toy_lines.append(
                (
                    f"toy_id={toy.id}; name={toy.name}; age={toy.age_min_months}-{toy.age_max_months or 'open'} months; "
                    f"safety_rating={toy.safety_rating}; play_life={toy.play_life_score}; "
                    f"skills={', '.join(toy.skill_tags)}; summary={toy.developmental_summary or toy.description}"
                )
            )

        child_context = (
            f"Child age in months: {child_age_months}. "
            if child_age_months is not None
            else "Child age in months: unknown. "
        )

        return [
            {
                "role": "system",
                "content": (
                    "You are a child development specialist. "
                    "Return strict JSON matching the provided schema. "
                    "Explain why each toy matches the child profile with safety-first language."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Parent profile: {query}\n"
                    f"{child_context}\n"
                    "Candidate toys:\n"
                    + "\n".join(toy_lines)
                ),
            },
        ]

    @staticmethod
    def _fallback_reasoning(toys: list[Toy]) -> dict[int, GiftReasoningItem]:
        reasoning: dict[int, GiftReasoningItem] = {}
        for toy in toys:
            focus = toy.skill_tags[:3] if toy.skill_tags else ["general play"]
            max_age = toy.age_max_months if toy.age_max_months is not None else "open"
            safety_note = (
                "Monitor small parts during play."
                if toy.choking_risk
                else "Age suitability appears aligned with supervised play."
            )
            reasoning[toy.id] = GiftReasoningItem(
                toy_id=toy.id,
                why_this_is_perfect=(
                    f"{toy.name} supports {', '.join(focus)} and has a play-life score of {toy.play_life_score:.1f}."
                ),
                developmental_focus=focus,
                safety_note=(
                    f"Recommended age window is {toy.age_min_months}-{max_age} months. {safety_note}"
                ),
            )
        return reasoning

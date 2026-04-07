from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from pydantic_core import from_json

from app.core.config import settings
from app.models.toy import Toy
from app.schemas.reasoning import ReasoningCard, ReasoningCardContent
from app.services.ollama_client import OllamaClient, OllamaClientError
from app.services.search_service import SearchService


class ReasoningCardService:
    def __init__(self, ollama_client: OllamaClient) -> None:
        self._ollama_client = ollama_client

    async def build_card(
        self,
        *,
        toy: Toy,
        child_age_months: int | None,
        parent_context: str | None,
    ) -> ReasoningCard:
        age_fit = True
        if child_age_months is not None:
            age_fit = SearchService.is_age_fit(toy, child_age_months)

        fallback_card = self._build_standard_card(toy=toy, age_fit=age_fit)

        try:
            response = await self._ollama_client.chat(
                model=settings.ollama_reasoning_model,
                messages=self._messages(
                    toy=toy,
                    child_age_months=child_age_months,
                    parent_context=parent_context,
                ),
                format_schema=ReasoningCardContent.model_json_schema(),
                options={"temperature": 0.2},
            )
            parsed = self._parse_content(response)
            if parsed is None:
                return fallback_card

            enforced_age_check = parsed.age_suitability_check and age_fit
            return ReasoningCard(
                toy_id=toy.id,
                toy_name=toy.name,
                skill_categories=parsed.skill_categories,
                developmental_milestones=parsed.developmental_milestones,
                safety_score=parsed.safety_score,
                safety_justification=parsed.safety_justification,
                age_suitability_check=enforced_age_check,
                standard_description_used=False,
            )
        except OllamaClientError:
            return fallback_card

    def _parse_content(self, response: dict[str, Any]) -> ReasoningCardContent | None:
        message = response.get("message", {})
        content = message.get("content")

        if isinstance(content, dict):
            return self._validate_payload(content)

        if isinstance(content, str):
            raw = content.strip()
            if not raw:
                return None
            try:
                parsed = from_json(raw.encode("utf-8"), allow_partial=False)
            except ValueError:
                return None
            return self._validate_payload(parsed)

        return None

    @staticmethod
    def _validate_payload(payload: Any) -> ReasoningCardContent | None:
        try:
            return ReasoningCardContent.model_validate(payload)
        except ValidationError:
            return None

    @staticmethod
    def _messages(
        *,
        toy: Toy,
        child_age_months: int | None,
        parent_context: str | None,
    ) -> list[dict[str, str]]:
        age_range = f"{toy.age_min_months}-{toy.age_max_months or 'open'}"
        context_line = parent_context.strip() if parent_context else "No extra parent context provided."
        child_line = str(child_age_months) if child_age_months is not None else "unknown"

        return [
            {
                "role": "system",
                "content": (
                    "You are a child development assessor. Return strict JSON only. "
                    "The response must match the schema exactly with safety-first phrasing."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"toy_id={toy.id}; name={toy.name}; age_range_months={age_range}; "
                    f"safety_rating={toy.safety_rating}; choking_risk={toy.choking_risk}; "
                    f"sharp_edges={toy.sharp_edges}; material_notes={toy.material_notes or 'n/a'}; "
                    f"skill_tags={', '.join(toy.skill_tags)}; "
                    f"developmental_summary={toy.developmental_summary or toy.description}; "
                    f"child_age_months={child_line}; parent_context={context_line}"
                ),
            },
        ]

    @staticmethod
    def _build_standard_card(*, toy: Toy, age_fit: bool) -> ReasoningCard:
        categories = toy.skill_tags[:4] if toy.skill_tags else ["General Play"]
        milestones = (
            toy.developmental_summary
            if toy.developmental_summary
            else f"{toy.name} supports age-appropriate exploratory and guided play milestones."
        )

        safety_score = int(round(toy.safety_rating))
        if toy.choking_risk:
            safety_score -= 2
        if toy.sharp_edges:
            safety_score -= 2
        safety_score = max(1, min(10, safety_score))

        max_age = toy.age_max_months if toy.age_max_months is not None else "open"
        safety_justification = (
            f"Rated around {toy.safety_rating:.1f}/10 with material notes: {toy.material_notes or 'not provided'}. "
            f"Age window is {toy.age_min_months}-{max_age} months; choking risk={toy.choking_risk}, sharp edges={toy.sharp_edges}."
        )

        return ReasoningCard(
            toy_id=toy.id,
            toy_name=toy.name,
            skill_categories=categories,
            developmental_milestones=milestones,
            safety_score=safety_score,
            safety_justification=safety_justification,
            age_suitability_check=age_fit,
            standard_description_used=True,
        )

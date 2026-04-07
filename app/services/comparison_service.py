from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from pydantic_core import from_json

from app.core.config import settings
from app.models.toy import Toy
from app.schemas.compare import ComparisonResponse, ComparisonWinners, ToyComparisonView
from app.services.ollama_client import OllamaClient, OllamaClientError


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class _ComputedMetrics:
    toy: Toy
    play_life_years: float
    play_life_note: str
    skill_acquisition_score: float
    skill_acquisition_note: str
    safety_durability_score: float
    safety_durability_note: str
    value_proposition_score: float


class _ComparisonSummaryPayload(BaseModel):
    advisor_summary: str = Field(min_length=1)


class ComparisonService:
    def __init__(self, ollama_client: OllamaClient) -> None:
        self._ollama_client = ollama_client

    async def build_comparison(
        self,
        *,
        toys: list[Toy],
        child_age_months: int | None,
        parent_priority: str | None,
    ) -> ComparisonResponse:
        metrics = [self._compute_metrics(toy=toy, child_age_months=child_age_months) for toy in toys]

        winners = ComparisonWinners(
            play_life_toy_id=max(metrics, key=lambda item: item.play_life_years).toy.id,
            skill_acquisition_toy_id=max(metrics, key=lambda item: item.skill_acquisition_score).toy.id,
            safety_durability_toy_id=max(metrics, key=lambda item: item.safety_durability_score).toy.id,
            overall_value_toy_id=max(metrics, key=lambda item: item.value_proposition_score).toy.id,
        )

        summary, model_enhanced = await self._build_advisor_summary(
            metrics=metrics,
            winners=winners,
            parent_priority=parent_priority,
        )

        compared_toys = [
            ToyComparisonView(
                toy_id=item.toy.id,
                sku=item.toy.sku,
                name=item.toy.name,
                play_life_years=item.play_life_years,
                play_life_note=item.play_life_note,
                skill_acquisition_score=item.skill_acquisition_score,
                skill_acquisition_note=item.skill_acquisition_note,
                safety_durability_score=item.safety_durability_score,
                safety_durability_note=item.safety_durability_note,
                value_proposition_score=item.value_proposition_score,
            )
            for item in metrics
        ]

        return ComparisonResponse(
            compared_toys=compared_toys,
            winners=winners,
            advisor_summary=summary,
            model_enhanced=model_enhanced,
        )

    @staticmethod
    def _compute_metrics(*, toy: Toy, child_age_months: int | None) -> _ComputedMetrics:
        if toy.age_max_months is not None and toy.age_max_months > toy.age_min_months:
            span_months = toy.age_max_months - toy.age_min_months
        else:
            span_months = 60
        span_months = max(12, span_months)

        play_life_years = round(span_months / 12, 1)
        max_age = toy.age_max_months if toy.age_max_months is not None else "open"
        play_life_note = (
            f"Age range {toy.age_min_months}-{max_age} months gives an estimated {play_life_years} years of relevance."
        )

        unique_skills = list(dict.fromkeys(toy.skill_tags))
        skill_acquisition_score = round(_clamp(2.5 + (len(unique_skills) * 1.7), 0.0, 10.0), 2)
        skill_focus = ", ".join(unique_skills[:4]) if unique_skills else "general play"
        skill_acquisition_note = (
            f"Targets {len(unique_skills) or 1} skill lane(s): {skill_focus}."
        )

        safety_score = toy.safety_rating
        if toy.choking_risk:
            safety_score -= 2.0
        if toy.sharp_edges:
            safety_score -= 1.5

        material_lower = (toy.material_notes or "").lower()
        if any(token in material_lower for token in ("solid", "beech", "wood", "hardwood", "non-slip")):
            safety_score += 0.4
        if any(token in material_lower for token in ("bpa-free", "non-toxic", "food-grade")):
            safety_score += 0.4
        if "small parts" in material_lower:
            safety_score -= 1.0

        safety_durability_score = round(_clamp(safety_score, 0.0, 10.0), 2)
        hazard_flags = []
        if toy.choking_risk:
            hazard_flags.append("choking risk")
        if toy.sharp_edges:
            hazard_flags.append("sharp-edge risk")
        hazard_text = ", ".join(hazard_flags) if hazard_flags else "no high-risk flags"
        safety_durability_note = (
            f"Material: {toy.material_notes or 'unspecified material'}. Safety markers: {hazard_text}."
        )

        play_component = _clamp((play_life_years / 5.0) * 10.0, 0.0, 10.0)
        value_score = round(
            _clamp(
                (0.4 * play_component) + (0.3 * skill_acquisition_score) + (0.3 * safety_durability_score),
                0.0,
                10.0,
            ),
            2,
        )

        if child_age_months is not None and child_age_months < toy.age_min_months:
            value_score = round(_clamp(value_score - 0.8, 0.0, 10.0), 2)
        if child_age_months is not None and toy.age_max_months is not None and child_age_months > toy.age_max_months:
            value_score = round(_clamp(value_score - 0.8, 0.0, 10.0), 2)

        return _ComputedMetrics(
            toy=toy,
            play_life_years=play_life_years,
            play_life_note=play_life_note,
            skill_acquisition_score=skill_acquisition_score,
            skill_acquisition_note=skill_acquisition_note,
            safety_durability_score=safety_durability_score,
            safety_durability_note=safety_durability_note,
            value_proposition_score=value_score,
        )

    async def _build_advisor_summary(
        self,
        *,
        metrics: list[_ComputedMetrics],
        winners: ComparisonWinners,
        parent_priority: str | None,
    ) -> tuple[str, bool]:
        metric_lines = []
        for item in metrics:
            metric_lines.append(
                (
                    f"toy_id={item.toy.id}; name={item.toy.name}; play_life_years={item.play_life_years}; "
                    f"skill_acquisition_score={item.skill_acquisition_score}; "
                    f"safety_durability_score={item.safety_durability_score}; "
                    f"value_proposition_score={item.value_proposition_score}; "
                    f"material={item.toy.material_notes or 'n/a'}"
                )
            )

        prompt_priority = parent_priority.strip() if parent_priority else "No explicit priority provided"

        try:
            response = await self._ollama_client.chat(
                model=settings.ollama_reasoning_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a toy value analyst. Build a concise summary from provided metrics only. "
                            "Do not invent facts and do not ignore safety context."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Parent priority: {prompt_priority}\n"
                            "Toy metrics:\n"
                            + "\n".join(metric_lines)
                        ),
                    },
                ],
                format_schema=_ComparisonSummaryPayload.model_json_schema(),
                options={"temperature": 0.1},
            )
            parsed = self._parse_summary_response(response)
            if parsed is not None:
                return parsed.advisor_summary, True
        except OllamaClientError:
            pass

        return self._fallback_summary(metrics=metrics, winners=winners), False

    def _parse_summary_response(self, response: dict[str, Any]) -> _ComparisonSummaryPayload | None:
        message = response.get("message", {})
        content = message.get("content")

        if isinstance(content, dict):
            return self._validate_summary(content)

        if isinstance(content, str):
            raw = content.strip()
            if not raw:
                return None
            try:
                parsed = from_json(raw.encode("utf-8"), allow_partial=False)
            except ValueError:
                return None
            return self._validate_summary(parsed)

        return None

    @staticmethod
    def _validate_summary(payload: Any) -> _ComparisonSummaryPayload | None:
        try:
            return _ComparisonSummaryPayload.model_validate(payload)
        except ValidationError:
            return None

    @staticmethod
    def _fallback_summary(*, metrics: list[_ComputedMetrics], winners: ComparisonWinners) -> str:
        by_id = {item.toy.id: item for item in metrics}
        play_winner = by_id[winners.play_life_toy_id].toy.name
        skill_winner = by_id[winners.skill_acquisition_toy_id].toy.name
        safety_winner = by_id[winners.safety_durability_toy_id].toy.name
        overall_winner = by_id[winners.overall_value_toy_id].toy.name

        return (
            f"Play life leader: {play_winner}. Skill breadth leader: {skill_winner}. "
            f"Safety and durability leader: {safety_winner}. Overall value pick: {overall_winner}. "
            "Use the metric table to balance budget, safety profile, and long-term developmental coverage."
        )

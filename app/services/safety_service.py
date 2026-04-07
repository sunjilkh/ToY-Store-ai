from __future__ import annotations

from dataclasses import dataclass

from app.core.config import settings
from app.models.toy import Toy
from app.services.search_service import SearchService


@dataclass(frozen=True)
class SafetyAssessment:
    warnings: list[str]
    matched_keywords: list[str]
    requires_alternatives: bool


class SafetyService:
    def __init__(self, keywords: tuple[str, ...] | None = None) -> None:
        source = keywords if keywords is not None else settings.safety_keywords
        self._keywords = tuple(keyword.lower() for keyword in source)

    def assess(
        self,
        *,
        user_text: str,
        child_age_months: int | None,
        requested_toy: Toy | None = None,
    ) -> SafetyAssessment:
        lowered = user_text.lower()
        matched = [keyword for keyword in self._keywords if keyword in lowered]

        warnings: list[str] = []
        requires_alternatives = False

        if matched:
            warnings.append(
                "Safety-sensitive terms detected in request: " + ", ".join(sorted(set(matched)))
            )

        if requested_toy is not None and child_age_months is not None:
            if not SearchService.is_age_fit(requested_toy, child_age_months):
                requires_alternatives = True
                max_age = requested_toy.age_max_months if requested_toy.age_max_months is not None else "open"
                warnings.append(
                    f"{requested_toy.name} is labeled for ages {requested_toy.age_min_months}-{max_age} months "
                    f"and may not match a child aged {child_age_months} months."
                )

            if SearchService.is_high_risk_for_toddler(requested_toy, child_age_months):
                requires_alternatives = True
                warnings.append(
                    f"{requested_toy.name} has choking or sharp-edge risk markers for toddlers."
                )

        if child_age_months is not None and child_age_months <= 36 and matched:
            requires_alternatives = True
            warnings.append(
                "Child appears to be in toddler range, so recommendations should prioritize low choking risk options."
            )

        return SafetyAssessment(
            warnings=warnings,
            matched_keywords=matched,
            requires_alternatives=requires_alternatives,
        )

from __future__ import annotations

from pydantic import BaseModel, Field


class ReasoningCardRequest(BaseModel):
    toy_id: int = Field(ge=1)
    child_age_months: int | None = Field(default=None, ge=0)
    parent_context: str | None = None


class ReasoningCardContent(BaseModel):
    skill_categories: list[str] = Field(min_length=1)
    developmental_milestones: str = Field(min_length=1)
    safety_score: int = Field(ge=1, le=10)
    safety_justification: str = Field(min_length=1)
    age_suitability_check: bool


class ReasoningCard(BaseModel):
    toy_id: int
    toy_name: str
    skill_categories: list[str] = Field(min_length=1)
    developmental_milestones: str = Field(min_length=1)
    safety_score: int = Field(ge=1, le=10)
    safety_justification: str = Field(min_length=1)
    age_suitability_check: bool
    standard_description_used: bool = False


class ReasoningCardResponse(BaseModel):
    card: ReasoningCard

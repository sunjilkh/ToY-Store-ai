from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ComparisonRequest(BaseModel):
    toy_ids: list[int] = Field(min_length=3, max_length=3)
    child_age_months: int | None = Field(default=None, ge=0)
    parent_priority: str | None = None

    @field_validator("toy_ids")
    @classmethod
    def validate_unique_ids(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("toy_ids must contain 3 unique product ids")
        return value


class ToyComparisonView(BaseModel):
    toy_id: int
    sku: str
    name: str
    play_life_years: float = Field(ge=0.0)
    play_life_note: str = Field(min_length=1)
    skill_acquisition_score: float = Field(ge=0.0, le=10.0)
    skill_acquisition_note: str = Field(min_length=1)
    safety_durability_score: float = Field(ge=0.0, le=10.0)
    safety_durability_note: str = Field(min_length=1)
    value_proposition_score: float = Field(ge=0.0, le=10.0)


class ComparisonWinners(BaseModel):
    play_life_toy_id: int
    skill_acquisition_toy_id: int
    safety_durability_toy_id: int
    overall_value_toy_id: int


class ComparisonResponse(BaseModel):
    compared_toys: list[ToyComparisonView] = Field(min_length=3, max_length=3)
    winners: ComparisonWinners
    advisor_summary: str = Field(min_length=1)
    model_enhanced: bool

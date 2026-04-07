from __future__ import annotations

from pydantic import BaseModel, Field


class GiftFinderRequest(BaseModel):
    profile: str = Field(min_length=3)
    child_age_months: int | None = Field(default=None, ge=0)
    top_k: int = Field(default=3, ge=1, le=10)


class MatchReasoning(BaseModel):
    why_this_is_perfect: str = Field(min_length=1)
    developmental_focus: list[str] = Field(default_factory=list)
    safety_note: str = Field(min_length=1)


class GiftFinderMatch(BaseModel):
    toy_id: int
    sku: str
    name: str
    similarity: float = Field(ge=-1.0, le=1.0)
    age_min_months: int
    age_max_months: int | None = None
    safety_rating: float
    play_life_score: float
    skill_tags: list[str] = Field(default_factory=list)
    reasoning: MatchReasoning


class GiftFinderResponse(BaseModel):
    query: str
    matches: list[GiftFinderMatch] = Field(default_factory=list)
    index_loaded: bool
    index_toy_count: int


class GiftReasoningItem(BaseModel):
    toy_id: int
    why_this_is_perfect: str = Field(min_length=1)
    developmental_focus: list[str] = Field(default_factory=list)
    safety_note: str = Field(min_length=1)


class GiftReasoningOutput(BaseModel):
    recommendations: list[GiftReasoningItem] = Field(default_factory=list)

from __future__ import annotations

from pydantic import BaseModel, Field


class VisionAttributes(BaseModel):
    toy_type: str = Field(min_length=1)
    primary_colors: list[str] = Field(default_factory=list)
    material: str = Field(min_length=1)
    shape: str = Field(min_length=1)
    hazards: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    description: str = Field(min_length=1)


class VisionMatchRequestMeta(BaseModel):
    child_age_months: int | None = Field(default=None, ge=0)
    top_k: int = Field(default=3, ge=1, le=10)


class VisionMatchItem(BaseModel):
    toy_id: int
    sku: str
    name: str
    similarity: float = Field(ge=-1.0, le=1.0)
    safety_rating: float
    age_min_months: int
    age_max_months: int | None = None
    match_reason: str = Field(min_length=1)


class VisionMatchResponse(BaseModel):
    attributes: VisionAttributes
    matches: list[VisionMatchItem] = Field(default_factory=list)
    index_loaded: bool
    index_toy_count: int
    attribute_source_model: bool

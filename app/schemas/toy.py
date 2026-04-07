from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ToyBase(BaseModel):
    sku: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    description: str = ""

    age_min_months: int = Field(ge=0)
    age_max_months: int | None = Field(default=None, ge=0)

    safety_rating: float = Field(default=0.0, ge=0.0, le=10.0)
    play_life_score: float = Field(default=0.0, ge=0.0, le=10.0)
    skill_tags: list[str] = Field(default_factory=list)

    choking_risk: bool = False
    sharp_edges: bool = False
    material_notes: str | None = None

    developmental_summary: str | None = None
    availability_status: str = "in_stock"
    search_text: str = ""


class ToyCreate(ToyBase):
    pass


class ToyRead(ToyBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime

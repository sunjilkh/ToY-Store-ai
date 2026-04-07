from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1)


class ConsultantChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    child_age_months: int | None = Field(default=None, ge=0)
    requested_product_name: str | None = None
    desired_development_goals: list[str] = Field(default_factory=list)

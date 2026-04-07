from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Toy(Base):
    __tablename__ = "toys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    sku: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")

    age_min_months: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    age_max_months: Mapped[int | None] = mapped_column(Integer, nullable=True)

    safety_rating: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    play_life_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    skill_tags: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)

    choking_risk: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    sharp_edges: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    material_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    developmental_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    availability_status: Mapped[str] = mapped_column(String(32), nullable=False, default="in_stock")

    search_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    embedding_blob: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

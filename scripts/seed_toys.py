from __future__ import annotations

from pathlib import Path
import sys

from sqlalchemy import select

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.models.toy import Toy


SAMPLE_TOYS: list[dict[str, object]] = [
    {
        "sku": "TS-BLOCKS-001",
        "name": "Soft Sensory Stacking Blocks",
        "description": "Soft textured blocks for early grasp and stacking.",
        "age_min_months": 12,
        "age_max_months": 36,
        "safety_rating": 9.6,
        "play_life_score": 8.1,
        "skill_tags": ["fine motor", "sensory", "problem solving"],
        "choking_risk": False,
        "sharp_edges": False,
        "material_notes": "BPA-free foam",
        "developmental_summary": "Supports hand strength, tactile exploration, and early sequencing.",
        "availability_status": "in_stock",
        "search_text": "soft stacking blocks sensory fine motor toddler safe toy",
    },
    {
        "sku": "TS-DUPLO-002",
        "name": "Large Connector Builder Set",
        "description": "Large interlocking pieces designed for toddler-safe construction play.",
        "age_min_months": 24,
        "age_max_months": 72,
        "safety_rating": 9.4,
        "play_life_score": 9.0,
        "skill_tags": ["spatial reasoning", "fine motor", "creative play"],
        "choking_risk": False,
        "sharp_edges": False,
        "material_notes": "Rounded ABS plastic",
        "developmental_summary": "Builds spatial planning and bilateral coordination.",
        "availability_status": "in_stock",
        "search_text": "large building blocks safe alternative for toddlers spatial reasoning",
    },
    {
        "sku": "TS-BALANCE-003",
        "name": "Junior Balance River Stones",
        "description": "Indoor stepping stones for movement pathways and balance games.",
        "age_min_months": 36,
        "age_max_months": 96,
        "safety_rating": 9.0,
        "play_life_score": 8.8,
        "skill_tags": ["gross motor", "balance", "body awareness"],
        "choking_risk": False,
        "sharp_edges": False,
        "material_notes": "Non-slip base",
        "developmental_summary": "Develops core stability, balance, and motor planning.",
        "availability_status": "in_stock",
        "search_text": "active toy gross motor balance preschool indoor play",
    },
    {
        "sku": "TS-PEG-004",
        "name": "Color Pattern Peg Board",
        "description": "Chunky pegs and pattern cards to train visual matching.",
        "age_min_months": 30,
        "age_max_months": 84,
        "safety_rating": 8.9,
        "play_life_score": 8.4,
        "skill_tags": ["fine motor", "visual discrimination", "focus"],
        "choking_risk": False,
        "sharp_edges": False,
        "material_notes": "Chunky pegs > 4 cm",
        "developmental_summary": "Encourages pincer grip control and pattern recognition.",
        "availability_status": "in_stock",
        "search_text": "pattern peg board fine motor visual skills preschool",
    },
    {
        "sku": "TS-PUZZLE-005",
        "name": "First Logic Wooden Puzzle",
        "description": "Large-knob puzzle introducing shape and sequence logic.",
        "age_min_months": 24,
        "age_max_months": 60,
        "safety_rating": 9.2,
        "play_life_score": 8.2,
        "skill_tags": ["problem solving", "shape recognition", "fine motor"],
        "choking_risk": False,
        "sharp_edges": False,
        "material_notes": "Rounded wood edges",
        "developmental_summary": "Builds visual-spatial matching and persistence.",
        "availability_status": "in_stock",
        "search_text": "wooden toddler puzzle problem solving safe toy",
    },
    {
        "sku": "TS-MINI-BRICKS-006",
        "name": "Mini Brick Engineering Kit",
        "description": "Detailed small-piece construction set for older children.",
        "age_min_months": 72,
        "age_max_months": 144,
        "safety_rating": 7.5,
        "play_life_score": 9.1,
        "skill_tags": ["engineering", "spatial reasoning", "patience"],
        "choking_risk": True,
        "sharp_edges": False,
        "material_notes": "Small parts",
        "developmental_summary": "Supports advanced planning and sequencing.",
        "availability_status": "in_stock",
        "search_text": "small brick engineering set older kids advanced spatial reasoning",
    },
]


def seed() -> None:
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        for payload in SAMPLE_TOYS:
            existing = db.execute(select(Toy).where(Toy.sku == payload["sku"])).scalar_one_or_none()
            if existing is None:
                db.add(Toy(**payload))
                continue

            for field_name, value in payload.items():
                setattr(existing, field_name, value)

        db.commit()


if __name__ == "__main__":
    seed()
    print(f"Seeded {len(SAMPLE_TOYS)} toy records.")

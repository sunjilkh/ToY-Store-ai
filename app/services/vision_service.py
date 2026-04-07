from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from pydantic_core import from_json

from app.core.config import settings
from app.schemas.vision import VisionAttributes
from app.services.ollama_client import OllamaClient, OllamaClientError


class VisionService:
    def __init__(self, ollama_client: OllamaClient) -> None:
        self._ollama_client = ollama_client

    async def describe_image(self, *, image_bytes: bytes) -> tuple[VisionAttributes, bool]:
        user_message = OllamaClient.attach_images(
            {
                "role": "user",
                "content": (
                    "Describe this toy image using strict JSON. "
                    "Include toy_type, primary_colors, material, shape, hazards, keywords, and description."
                ),
            },
            [image_bytes],
        )

        try:
            response = await self._ollama_client.chat(
                model=settings.ollama_chat_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a toy vision analyst for e-commerce matching. "
                            "Return strict JSON and focus on observable attributes only."
                        ),
                    },
                    user_message,
                ],
                format_schema=VisionAttributes.model_json_schema(),
                options={"temperature": 0.1},
            )

            parsed = self._parse_attributes(response)
            if parsed is not None:
                return parsed, True
        except OllamaClientError:
            pass

        return self._fallback_attributes(), False

    def _parse_attributes(self, response: dict[str, Any]) -> VisionAttributes | None:
        message = response.get("message", {})
        content = message.get("content")

        if isinstance(content, dict):
            return self._validate_attributes(content)

        if isinstance(content, str):
            raw = content.strip()
            if not raw:
                return None
            try:
                parsed = from_json(raw.encode("utf-8"), allow_partial=False)
            except ValueError:
                return None
            return self._validate_attributes(parsed)

        return None

    @staticmethod
    def _validate_attributes(payload: Any) -> VisionAttributes | None:
        try:
            return VisionAttributes.model_validate(payload)
        except ValidationError:
            return None

    @staticmethod
    def attributes_to_query(attributes: VisionAttributes) -> str:
        terms: list[str] = []
        terms.append(attributes.toy_type)
        terms.extend(attributes.primary_colors)
        terms.append(attributes.material)
        terms.append(attributes.shape)
        terms.extend(attributes.keywords)

        if attributes.hazards:
            terms.extend(["safe alternative", "age appropriate"])

        normalized = [term.strip() for term in terms if term and term.strip()]
        if not normalized:
            return "toy play developmental"
        return " ".join(normalized)

    @staticmethod
    def _fallback_attributes() -> VisionAttributes:
        return VisionAttributes(
            toy_type="toy",
            primary_colors=[],
            material="unknown",
            shape="unknown",
            hazards=[],
            keywords=["toy", "play"],
            description="Fallback attributes used because image analysis response was not parseable.",
        )

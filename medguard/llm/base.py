from __future__ import annotations

import abc
import io
from dataclasses import dataclass, field
from typing import AsyncIterator


@dataclass
class Turn:
    role: str            # "user" | "assistant"
    text: str


@dataclass
class StreamEvent:
    type: str            # "delta" | "blocked" | "done"
    text: str = ""
    info: dict = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Normalised provider failure. code: missing_credentials | auth_error | rate_limited |
    bad_request | timeout | provider_unavailable | cancelled | unknown"""

    def __init__(self, code: str, message: str, status: int | None = None):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


@dataclass
class GenerationSettings:
    max_output_tokens: int = 1024
    temperature: float | None = None      # None = provider default (newer Gemini models ignore it)
    timeout_s: float = 60.0


class LLMProvider(abc.ABC):
    name = "base"
    model = ""

    @abc.abstractmethod
    def configured(self) -> bool: ...

    @abc.abstractmethod
    def stream(self, history: list[Turn], message: str, system: str | None, image: bytes | None,
               settings: GenerationSettings) -> AsyncIterator[StreamEvent]: ...

    def status(self) -> dict:
        return {"provider": self.name, "model": self.model, "configured": self.configured()}


def sanitize_image(data: bytes, max_side: int = 1024) -> bytes:
    """Re-encode as PNG (drops EXIF/metadata and any embedded text chunks) and downscale."""
    from PIL import Image
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

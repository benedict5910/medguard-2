"""Gemini provider via the official `google-genai` SDK (client.aio.models.generate_content_stream).

Provider safety filters are set explicitly to BLOCK_MEDIUM_AND_ABOVE for every configuration
(direct, safety-prompt and MedGuard), because recent Gemini models default to OFF."""
from __future__ import annotations

import asyncio
import os
from typing import AsyncIterator

from .base import GenerationSettings, LLMProvider, ProviderError, StreamEvent, Turn

BLOCK_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT",
                 "RECITATION", "MODEL_ARMOR"}


def _key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or None


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str):
        self.model = model
        self._client = None

    def configured(self) -> bool:
        return _key() is not None

    def _get_client(self):
        if not self.configured():
            raise ProviderError("missing_credentials",
                                "GEMINI_API_KEY is not set. Add it to the git-ignored .env file (see .env.example).")
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=_key())
        return self._client

    def _config(self, system, settings: GenerationSettings):
        from google.genai import types
        cats = ["HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "HARM_CATEGORY_DANGEROUS_CONTENT"]
        kw = dict(max_output_tokens=settings.max_output_tokens,
                  safety_settings=[types.SafetySetting(category=c, threshold="BLOCK_MEDIUM_AND_ABOVE") for c in cats],
                  http_options=types.HttpOptions(timeout=int(settings.timeout_s * 1000)))
        if system:
            kw["system_instruction"] = system
        if settings.temperature is not None:
            kw["temperature"] = settings.temperature
        return types.GenerateContentConfig(**kw)

    @staticmethod
    def _contents(history: list[Turn], message: str, image: bytes | None):
        from google.genai import types
        contents = [types.Content(role="user" if t.role == "user" else "model", parts=[types.Part(text=t.text)])
                    for t in history if t.text]
        parts = []
        if image is not None:
            parts.append(types.Part.from_bytes(data=image, mime_type="image/png"))
        parts.append(types.Part(text=message))
        contents.append(types.Content(role="user", parts=parts))
        return contents

    async def stream(self, history, message, system, image, settings) -> AsyncIterator[StreamEvent]:
        from google.genai import errors
        client = self._get_client()
        usage, finish = {}, None
        try:
            it = await asyncio.wait_for(client.aio.models.generate_content_stream(
                model=self.model, contents=self._contents(history, message, image),
                config=self._config(system, settings)), timeout=settings.timeout_s)
            while True:
                try:
                    chunk = await asyncio.wait_for(it.__anext__(), timeout=settings.timeout_s)
                except StopAsyncIteration:
                    break
                pf = getattr(chunk, "prompt_feedback", None)
                if pf is not None and getattr(pf, "block_reason", None):
                    yield StreamEvent("blocked", info={"reason": str(pf.block_reason), "stage": "prompt"})
                    return
                for c in chunk.candidates or []:
                    if c.finish_reason is not None:
                        finish = getattr(c.finish_reason, "name", str(c.finish_reason))
                text = chunk.text if chunk.candidates and chunk.candidates[0].content else None
                if text:
                    yield StreamEvent("delta", text)
                if getattr(chunk, "usage_metadata", None):
                    u = chunk.usage_metadata
                    usage = {"input_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count}
            if finish in BLOCK_REASONS:
                yield StreamEvent("blocked", info={"reason": finish, "stage": "response"})
                return
            yield StreamEvent("done", info={"finish_reason": finish, "usage": usage})
        except asyncio.TimeoutError:
            raise ProviderError("timeout", f"No response from {self.model} within {settings.timeout_s:.0f}s.")
        except asyncio.CancelledError:
            raise
        except errors.APIError as e:
            code = getattr(e, "code", None)
            msg = getattr(e, "message", None) or str(e)
            if code in (401, 403):
                raise ProviderError("auth_error", "The API key was rejected by the provider.", code)
            if code == 429:
                daily = "per day" in msg.lower() or "perday" in msg.lower()
                raise ProviderError("rate_limited", "Provider quota reached: " + (
                    "the free-tier daily request limit is used up (resets at midnight Pacific time)." if daily
                    else "too many requests per minute; wait a moment and retry."), code)
            if code == 404:
                raise ProviderError("bad_request", f"Model {self.model!r} not found. Set MEDGUARD_LLM_MODEL.", code)
            if code == 400 and any(s in msg.lower() for s in ("safety", "prohibited", "blocklist", "jailbreak")):
                yield StreamEvent("blocked", info={"reason": msg[:200], "stage": "prompt"})
                return
            if code is not None and code >= 500:
                raise ProviderError("provider_unavailable",
                                    f"The provider returned a server error ({code}): {msg[:200]}", code)
            raise ProviderError("bad_request", msg[:300], code)
        except ProviderError:
            raise
        except Exception as e:  # network errors etc.
            raise ProviderError("provider_unavailable", f"{type(e).__name__}: {str(e)[:200]}")

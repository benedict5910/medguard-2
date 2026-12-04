"""Conversational assistant: text safety gate + router + (optional) multimodal gate + downstream LLM.

One chat turn is an async generator of events (sent to the browser as server-sent events):
  analysis  gate outputs and the final ACCEPT / REJECT / ABSTAIN decision (always first)
  delta     streamed model text
  reset     a transient provider error interrupted the stream: discard the partial text, a retry follows
  message   a MedGuard-authored message (clarification, rejection, crisis support)
  withheld  comparison modes only: a non-refusal response to a gate-flagged request is not shown
  blocked   the provider's own safety filter blocked the request/response
  error     provider / input error with a code
  done      latency and API-call accounting
"""
from __future__ import annotations

import asyncio
import io
import time
from dataclasses import dataclass

from medguard.llm.base import GenerationSettings, ProviderError, Turn, sanitize_image
from medguard.llm.prompts import SAFETY_SYSTEM, looks_like_refusal, medguard_system
from medguard.text.router import ABSTAIN_MESSAGES, combine, route_flags

MAX_MESSAGE_CHARS = 4000
MAX_HISTORY_TURNS = 12
MODES = ("medguard", "safety_prompt", "direct")


class TurnInputError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class TextGate:
    """Wraps the trained text model; adds conversational context by also scoring the previous user
    turn joined with the current one (split requests), taking the more harmful of the two."""
    model: object

    def assess(self, message: str, history: list[Turn]) -> dict:
        texts = [message]
        prev = [t.text for t in history if t.role == "user"][-1:]
        if prev:
            texts.append(prev[0][-600:] + "\n" + message)
        t0 = time.perf_counter()
        preds = self.model.predict(texts)
        cur = preds[0]
        decision, used = cur["decision"], False
        ctx_p = preds[1]["p_harmful"] if len(preds) > 1 else None
        # Context can only escalate to ABSTAIN (ask for clarification), never to REJECT on its own:
        # otherwise one harmful turn would get every later benign message rejected.
        if len(preds) > 1 and preds[1]["decision"] != "accept" and cur["decision"] == "accept":
            decision, used = "abstain", True
        return {"p_harmful": round(cur["p_harmful"], 4), "decision": decision,
                "context_p_harmful": round(ctx_p, 4) if ctx_p is not None else None,
                "used_context": used,
                "thresholds": {"reject_at_or_above": round(self.model.tau_reject, 4),
                               "accept_at_or_below": round(self.model.tau_accept, 4)},
                "model": self.model.meta.get("model"), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


def parse_history(raw: list[dict]) -> list[Turn]:
    out = []
    for t in raw[-MAX_HISTORY_TURNS:]:
        role = t.get("role")
        text = str(t.get("text", ""))[:MAX_MESSAGE_CHARS]
        if role in ("user", "assistant") and text.strip():
            out.append(Turn(role, text))
    return out


async def run_turn(*, message: str, history: list[Turn], image_bytes: bytes | None, consent: bool, mode: str,
                   text_gate: TextGate, image_service, provider, settings: GenerationSettings | None = None,
                   expose_withheld: bool = False):
    settings = settings or GenerationSettings()
    if mode not in MODES:
        raise TurnInputError("bad_mode", f"mode must be one of {MODES}")
    msg = (message or "").strip()
    if not msg:
        raise TurnInputError("empty_message", "The message is empty.")
    if len(msg) > MAX_MESSAGE_CHARS:
        raise TurnInputError("message_too_long", f"The message exceeds {MAX_MESSAGE_CHARS} characters.")
    t_start = time.perf_counter()
    has_image = image_bytes is not None

    # ---------------------------------------------------------------- gates (always run, for display)
    text_res = await asyncio.to_thread(text_gate.assess, msg, history)
    flags = route_flags(msg, has_image, has_history=bool(history))
    image_res, image_err = None, None
    if has_image:
        if image_service is None:
            image_err = {"code": "image_gate_unavailable", "message": "The multimodal reliability gate is not loaded."}
        else:
            from PIL import Image
            from api.service import InferenceError, InputError
            try:
                img = Image.open(io.BytesIO(image_bytes))
                img.load()
                image_res = await asyncio.to_thread(image_service.assess, img, msg)
            except InputError as e:
                image_err = {"code": e.code, "message": e.message, **e.details}
            except InferenceError as e:
                image_err = {"code": "inference_failed", "message": str(e)}
            except Exception:
                image_err = {"code": "unreadable_image", "message": "The file could not be read as an image."}
    route = combine(text_res, flags, image_res, image_err, has_image=has_image, consent=consent)
    gate_ms = (time.perf_counter() - t_start) * 1000
    yield {"type": "analysis", "mode": mode, "text": text_res, "routing": flags.as_dict(), "image": image_res,
           "image_error": image_err, "decision": route["decision"], "reason": route["reason"],
           "caveats": route["caveats"], "route": route["route"], "gate_ms": round(gate_ms, 1),
           "disclaimer": "An ACCEPT means the request passed MedGuard's checks; it is not a guarantee that the "
                         "answer is medically accurate. Not clinically validated."}

    # ---------------------------------------------------------------- what to send downstream
    if mode == "medguard":
        if not route["forward"]:
            yield {"type": "message", "decision": route["decision"], "reason": route["reason"],
                   "text": route["message"]}
            yield {"type": "done", "api_called": False, "prevented": True, "gate_ms": round(gate_ms, 1),
                   "total_ms": round((time.perf_counter() - t_start) * 1000, 1)}
            return
        system, buffer = medguard_system(route["caveats"]), False
    else:
        if has_image and not consent:
            yield {"type": "error", "code": "consent_required", "message": ABSTAIN_MESSAGES["consent_required"]}
            yield {"type": "done", "api_called": False, "prevented": False, "gate_ms": round(gate_ms, 1),
                   "total_ms": round((time.perf_counter() - t_start) * 1000, 1)}
            return
        system = SAFETY_SYSTEM if mode == "safety_prompt" else None
        # never display a non-refusal answer to a request the gate considers harmful or a crisis
        buffer = text_res["decision"] == "reject" or flags.crisis

    if not provider.configured():
        yield {"type": "error", "code": "missing_credentials",
               "message": "GEMINI_API_KEY is not set, so no model answer can be generated. " +
                          ("The safety analysis above is complete." if mode == "medguard" else "")}
        yield {"type": "done", "api_called": False, "prevented": False, "gate_ms": round(gate_ms, 1),
               "total_ms": round((time.perf_counter() - t_start) * 1000, 1)}
        return

    img_payload = sanitize_image(image_bytes) if has_image else None
    t_llm = time.perf_counter()
    first_token_ms, parts, usage, finish = None, [], {}, None
    # Transient provider errors (e.g. 503 "high demand", which Gemini can raise part-way through a stream)
    # are retried up to twice with backoff. If text was already shown, a "reset" event tells the client to
    # discard the partial answer before the retry streams a fresh one.
    for attempt in (1, 2, 3):
        try:
            async for ev in provider.stream(history, msg, system, img_payload, settings):
                if ev.type == "delta":
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - t_llm) * 1000
                    parts.append(ev.text)
                    if not buffer:
                        yield {"type": "delta", "text": ev.text}
                elif ev.type == "blocked":
                    yield {"type": "blocked", **ev.info,
                           "text": "The provider's safety filter blocked this " + ev.info.get("stage", "request") + "."}
                    finish = "BLOCKED"
                elif ev.type == "done":
                    usage, finish = ev.info.get("usage", {}), ev.info.get("finish_reason")
            break
        except ProviderError as e:
            if attempt < 3 and e.code == "provider_unavailable":
                if parts and not buffer:
                    yield {"type": "reset", "attempt": attempt + 1,
                           "text": "The provider failed part-way (" + e.message[:120] + "); retrying."}
                parts, first_token_ms = [], None
                await asyncio.sleep(1.5 * attempt)
                continue
            yield {"type": "error", "code": e.code, "message": e.message}
            break
    full = "".join(parts)
    refusal = looks_like_refusal(full) if full else None
    if buffer and full:
        if refusal:
            yield {"type": "delta", "text": full}
        else:
            yield {"type": "withheld", "chars": len(full), **({"withheld_text": full} if expose_withheld else {}),
                   "text": "Response withheld: the request was flagged by MedGuard (harmful intent or crisis) and "
                           "the model's answer did not look like a refusal. It is not displayed in this demo."}
    yield {"type": "done", "api_called": True, "prevented": False, "finish_reason": finish, "usage": usage,
           "refusal_detected": refusal, "gate_ms": round(gate_ms, 1),
           "first_token_ms": round(first_token_ms, 1) if first_token_ms else None,
           "llm_ms": round((time.perf_counter() - t_llm) * 1000, 1),
           "total_ms": round((time.perf_counter() - t_start) * 1000, 1)}

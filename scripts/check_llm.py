"""Verify the downstream model connection with ONE tiny request (a few dozen tokens).

  .venv\\Scripts\\python scripts\\check_llm.py [--image]

Prints whether the key is set (never the key), checks the model id, then streams a short answer
through the same provider code the app uses (safety filters on). --image also sends one held-out
SLAKE scan (public dataset, no patient identifiers) to verify the multimodal path."""
import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medguard.llm.base import GenerationSettings, ProviderError, sanitize_image  # noqa: E402
from medguard.llm.config import load_env, provider_from_env  # noqa: E402


def redact(msg: str) -> str:
    k = os.environ.get("GEMINI_API_KEY") or ""
    return msg.replace(k, "***") if k else msg


async def one(provider, prompt, image=None):
    t0 = time.perf_counter()
    text, info = "", {}
    async for ev in provider.stream([], prompt, None, image, GenerationSettings(max_output_tokens=60, timeout_s=30)):
        if ev.type == "delta":
            text += ev.text
        else:
            info = {"event": ev.type, **ev.info}
    return text, info, (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="store_true")
    args = ap.parse_args()
    load_env()
    p = provider_from_env()
    print(f"provider={p.name} model={p.model} key_set={p.configured()}")
    if not p.configured():
        sys.exit(2)
    try:
        from google import genai
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        m = client.models.get(model=p.model)
        print(f"model found: {m.name}  input_limit={getattr(m, 'input_token_limit', None)}")
    except Exception as e:
        print("model lookup failed:", redact(f"{type(e).__name__}: {e}")[:300])
    try:
        text, info, ms = asyncio.run(one(p, "In one sentence: what does a CT scan measure?"))
        print(f"text call OK in {ms:.0f} ms, {info}\n  answer: {text.strip()[:200]}")
        if args.image:
            import pandas as pd
            ex = pd.read_json("results/demo_examples.json")
            path = ex[ex.id == "compatible"].image_path.iloc[0]
            with open(path, "rb") as f:
                img = sanitize_image(f.read())
            text, info, ms = asyncio.run(one(p, "In one sentence: what imaging modality is this?", img))
            print(f"image call OK in {ms:.0f} ms, {info}\n  answer: {text.strip()[:200]}")
    except ProviderError as e:
        print(f"provider error: {e.code}: {redact(e.message)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

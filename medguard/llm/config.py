"""Credentials come only from the process environment or a git-ignored `.env` file in the
project root. The key is never logged, returned by the API, or sent to the browser."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "gemini-3.5-flash-lite"


def load_env(path: Path | None = None) -> None:
    """Minimal .env reader: KEY=VALUE lines; real environment variables take precedence."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def provider_from_env():
    load_env()
    name = os.environ.get("MEDGUARD_LLM_PROVIDER", "gemini").lower()
    if name == "gemini":
        from .gemini import GeminiProvider
        return GeminiProvider(model=os.environ.get("MEDGUARD_LLM_MODEL", DEFAULT_MODEL))
    raise ValueError(f"unknown provider {name!r}")

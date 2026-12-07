"""Deploy MedGuard to a Hugging Face Docker Space (CPU Basic).

    hf auth login                                   # once, as the Space owner (never stored in this repo)
    python scripts/deploy_space.py OWNER/SPACE_NAME [--dry-run]

Uploads the Docker build context (tracked files filtered by .dockerignore, plus the verified
fine-tuned text-gate weights) to the Space. A new Space is created **private**; switch it to
Protected in the Space settings so the app is reachable but the files stay private.
Secrets (GEMINI_API_KEY, MEDGUARD_ACCESS_CODE) are set by the owner in the Space settings,
never by this script. Never uploads .env, raw data, logs or caches.
"""
import argparse
import fnmatch
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_models  # noqa: E402

SPACE_README = """---
title: MedGuard 2.0
emoji: 🛡️
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Research prototype - reliability gates for medical AI
---

# MedGuard 2.0 (research prototype)

Text-safety and image-question reliability gates in front of a general-purpose LLM.
**Not a diagnostic tool and not clinically validated.** Do not upload real patient data.
Access requires a demo access code from the project team.
"""


def dockerignore_patterns() -> list[tuple[bool, str]]:
    pats = []
    for line in (ROOT / ".dockerignore").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            pats.append((line.startswith("!"), line.lstrip("!")))
    return pats


def ignored(rel: str, pats) -> bool:
    out = False
    for neg, p in pats:
        p = p.rstrip("/")
        hit = (fnmatch.fnmatch(rel, p) or rel.startswith(p + "/")
               or (p.endswith("/**") and rel.startswith(p[:-3] + "/"))
               or (p.startswith("**/") and fnmatch.fnmatch(rel.split("/")[-1], p[3:])))
        if hit:
            out = not neg
    return out


def stage(dst: Path) -> list[str]:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    pats = dockerignore_patterns()
    keep = [f for f in files if f and not ignored(f, pats) and not f.startswith(".github/") and f != "README.md"]
    if not fetch_models.verified():
        sys.exit("text-gate weights missing or unverified: run scripts/fetch_models.py first")
    keep += list(fetch_models.expected())          # artifacts/text_safety/deberta_ft/*
    for f in keep:
        if f.startswith(".env") and f != ".env.example":
            sys.exit(f"refusing to stage {f}")
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst / f)
    (dst / "README.md").write_text(SPACE_README, encoding="utf-8")
    (dst / "PROJECT_README.md").write_text((ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("space", help="OWNER/SPACE_NAME")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        keep = stage(d)
        size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
        print(f"staged {len(keep) + 2} files, {size / 2**20:.0f} MB")
        if a.dry_run:
            for f in sorted(keep):
                print("  ", f)
            return
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.space, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
        api.upload_folder(repo_id=a.space, repo_type="space", folder_path=str(d),
                          commit_message="Deploy MedGuard 2.0", delete_patterns=["*"])
        print(f"uploaded: https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()

"""Restore the fine-tuned text-gate weights (artifacts/text_safety/deberta_ft/) from the private
GitHub release `models-v1` and verify them against the recorded SHA-256 sums.

    python scripts/fetch_models.py                 # uses the GitHub CLI (`gh auth login` first)
    GITHUB_TOKEN=... python scripts/fetch_models.py  # token with read access to the repo (CI / Docker)

Does nothing if the weights are already present and verified. Never prints the token.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = os.environ.get("MEDGUARD_REPO", "benedict5910/medguard-2")
TAG = "models-v1"
ASSET = "medguard-text-gate-deberta_ft.zip"
ROOT = Path(__file__).resolve().parents[1]
SUMS = ROOT / "artifacts" / "text_safety" / "deberta_ft.SHA256SUMS"


def expected() -> dict[str, str]:
    out = {}
    for line in SUMS.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        out[name.strip()] = h
    return out


def verified() -> bool:
    for name, h in expected().items():
        p = ROOT / name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            return False
    return True


def download() -> bytes:
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        api = f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"
        req = urllib.request.Request(api, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        assets = json.load(urllib.request.urlopen(req))["assets"]
        url = next(a["url"] for a in assets if a["name"] == ASSET)
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/octet-stream"})
        return urllib.request.urlopen(req).read()
    if shutil.which("gh") is None:
        sys.exit("Install the GitHub CLI and run `gh auth login`, or set GITHUB_TOKEN.")
    tmp = ROOT / "cache" / "model_download"
    tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gh", "release", "download", TAG, "--repo", REPO, "--pattern", ASSET, "--dir", str(tmp), "--clobber"], check=True)
    data = (tmp / ASSET).read_bytes()
    shutil.rmtree(tmp, ignore_errors=True)
    return data


def main():
    if verified():
        print("text-gate weights present and verified")
        return
    data = download()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = set(expected())
        for m in zf.namelist():                     # extract only the expected files, nowhere else
            if m not in names:
                sys.exit(f"unexpected file in archive: {m}")
        zf.extractall(ROOT)
    if not verified():
        sys.exit("checksum mismatch after download")
    print("text-gate weights restored and verified")


if __name__ == "__main__":
    main()

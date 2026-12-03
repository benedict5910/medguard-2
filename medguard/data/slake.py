"""SLAKE loading and normalisation.

Layout of the HF release `BoKelvin/SLAKE`:
    <root>/train.json, validation.json, test.json
    <root>/imgs/xmlabNNN/{source.jpg, detection.json, mask.png, question.json}
Each record: qid, img_id, img_name, question, answer, q_lang, location, modality,
answer_type, base_type, content_type, triple.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .question_parse import MODALITIES, REGIONS, existence_organ, find_organs  # noqa: F401

OFFICIAL_FILES = {"train": ["train.json"], "val": ["validation.json", "validate.json"], "test": ["test.json"]}

# SLAKE `location` -> coarse region
LOCATION_TO_REGION = {
    "abdomen": "abdomen", "lung": "chest", "chest_lung": "chest", "chest_heart": "chest",
    "chest_mediastinal": "chest", "brain": "head", "brain_tissue": "head", "brain_face": "head",
    "neck": "neck", "pelvic cavity": "pelvis",
}


def location_to_region(location: str) -> str | None:
    return LOCATION_TO_REGION.get((location or "").strip().lower())


def normalise_modality(m: str) -> str | None:
    m = (m or "").strip().lower()
    if m.startswith("ct"):
        return "CT"
    if m.startswith("mr"):
        return "MRI"
    if "x" in m and "ray" in m:
        return "X-Ray"
    return None


def _find(root: Path, names):
    for n in names:
        if (root / n).exists():
            return root / n
    raise FileNotFoundError(f"none of {names} in {root} - run scripts/01_prepare_slake.py first")


def load_slake(root: str | Path, lang: str = "en") -> pd.DataFrame:
    root = Path(root)
    frames = []
    for split, names in OFFICIAL_FILES.items():
        df = pd.DataFrame(json.loads(_find(root, names).read_text(encoding="utf-8")))
        df["official_split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if lang:
        df = df[df["q_lang"] == lang].copy()
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    df["modality_n"] = df["modality"].map(normalise_modality)
    df["region"] = df["location"].map(location_to_region)
    df["img_key"] = df["img_name"].astype(str).str.split("/").str[0]
    df["img_path"] = df["img_name"].map(lambda n: str(root / "imgs" / n))
    return df.reset_index(drop=True)


def organ_presence(df: pd.DataFrame, root: str | Path) -> dict:
    """Per-image organ presence from SLAKE's own labels.

    present: organ in detection.json, or an existence question answered "yes".
    absent : an existence question about that single organ answered "no".
    Conflicting evidence -> organ dropped (unknown). Returns {img_key: {organ: bool}}.
    """
    root = Path(root)
    ev: dict = {}
    for k in df["img_key"].unique():
        det = root / "imgs" / k / "detection.json"
        if det.exists():
            try:
                for obj in json.loads(det.read_text(encoding="utf-8")):
                    for name in obj:
                        for o in find_organs(name.lower())[0]:
                            ev.setdefault(k, {}).setdefault(o, set()).add(True)
            except (json.JSONDecodeError, TypeError):
                pass
    for k, q, a in df[["img_key", "question", "answer"]].itertuples(index=False):
        o = existence_organ(q)
        a = a.lower()
        if o and a in ("yes", "no"):
            ev.setdefault(k, {}).setdefault(o, set()).add(a == "yes")
    return {k: {o: next(iter(v)) for o, v in d.items() if len(v) == 1} for k, d in ev.items()}


def dhash(path: str, size: int = 8) -> int:
    from PIL import Image
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def official_split_overlap(df: pd.DataFrame) -> dict:
    s = {k: set(g["img_key"]) for k, g in df.groupby("official_split")}
    keys = sorted(s)
    return {f"{a}&{b}": len(s[a] & s[b]) for i, a in enumerate(keys) for b in keys[i + 1:]}


def img_index(name: str) -> int:
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1

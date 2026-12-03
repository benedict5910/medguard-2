"""One call that turns prepared SLAKE + cached embeddings into split, leakage-checked
pairs for a given seed (the seed controls the split, the folds and the negatives)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..encoder import cache_path, load_cache
from .pairs import build_all
from .splits import assert_no_leakage, grouped_split, near_duplicate_groups


def load_prepared(processed="data/processed", cache="cache"):
    q = pd.read_csv(Path(processed) / "questions.csv", keep_default_na=False)
    q["specific"] = q["specific"].astype(str) == "True"
    q["own_consistent"] = q["own_consistent"].astype(str) == "True"
    imgs = pd.read_csv(Path(processed) / "images.csv", keep_default_na=False)
    presence = json.loads((Path(processed) / "organ_presence.json").read_text())
    I = load_cache(cache_path(cache, "slake_images"))
    qc = load_cache(cache_path(cache, "slake_questions"))
    Q = np.stack([qc[i] for i in range(len(qc))])
    return q, imgs, presence, I, Q


def make_dataset(q, imgs, presence, I, seed=0, n_folds=5):
    imgs = imgs.copy()
    imgs["stratum"] = imgs["modality"] + "|" + imgs["region"]
    imgs["group"] = imgs["img_key"].map(near_duplicate_groups(imgs, I))
    assign = grouped_split(imgs, n_folds=n_folds, seed=seed)
    leak = assert_no_leakage(assign)
    pairs, generic, stats = build_all(q, imgs, assign, presence, seed=seed)
    # pair-level leakage audit: both images of every pair belong to the pair's own unit
    a = assign.set_index("img_key")
    for col in ("img_key", "q_img_key"):
        assert (pairs[col].map(a["split"]) == pairs["split"]).all(), "cross-split pair"
        tr = pairs["split"] == "train"
        assert (pairs.loc[tr, col].map(a["fold"]) == pairs.loc[tr, "fold"]).all(), "cross-fold pair"
    return dict(assign=assign, pairs=pairs, generic=generic, stats=stats, leakage=leak,
                images=imgs.merge(assign[["img_key", "split", "fold"]], on="img_key"))

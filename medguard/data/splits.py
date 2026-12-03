"""Leakage-controlled splitting.

SLAKE ships no patient identifiers. As a proxy, images are merged into groups when
they are near-duplicates (BiomedCLIP cosine > `dup_cos`) or when they are consecutive
SLAKE ids with the same modality/location and cosine > `seq_cos` (consecutive ids are
frequently slices of the same scan). Whole groups go to one split; training groups
are further assigned to K folds used for out-of-fold detector predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .slake import img_index


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def near_duplicate_groups(imgs: pd.DataFrame, I: dict, dup_cos: float = 0.97, seq_cos: float = 0.93) -> pd.Series:
    keys = imgs["img_key"].tolist()
    X = np.stack([I[k] for k in keys])
    S = X @ X.T
    uf = _UF(len(keys))
    for i, j in zip(*np.where(np.triu(S > dup_cos, 1))):
        uf.union(i, j)
    order = np.argsort([img_index(k) for k in keys])
    loc = (imgs["modality"].astype(str) + "|" + imgs["location"].astype(str)).to_numpy()
    for a, b in zip(order[:-1], order[1:]):
        if loc[a] == loc[b] and S[a, b] > seq_cos:
            uf.union(a, b)
    roots = [uf.find(i) for i in range(len(keys))]
    return pd.Series([f"g{r}" for r in roots], index=keys, name="group")


def grouped_split(imgs: pd.DataFrame, fractions=(0.6, 0.2, 0.2), n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Assign every group to train/val/test (stratified by its majority modality|region
    stratum, balanced by image count), then train groups to folds 0..K-1."""
    rng = np.random.default_rng(seed)
    g = imgs.groupby("group").agg(stratum=("stratum", lambda s: s.mode().iloc[0]), n=("img_key", "size")).reset_index()
    split_of, fold_of = {}, {}
    for _, gs in g.groupby("stratum"):
        gs = gs.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        total = gs["n"].sum()
        counts = {"train": 0, "val": 0, "test": 0}
        for grp, n in zip(gs["group"], gs["n"]):
            # greedily give the group to the split furthest below its target share
            deficit = {s: f * total - counts[s] for s, f in zip(["train", "val", "test"], fractions)}
            if total >= 3 and counts["val"] == 0 and counts["train"] > 0:
                deficit["val"] += total
            if total >= 3 and counts["test"] == 0 and counts["val"] > 0:
                deficit["test"] += total
            s = max(deficit, key=deficit.get)
            split_of[grp] = s
            counts[s] += n
    tr = g[g["group"].map(split_of) == "train"].sample(frac=1.0, random_state=seed)
    load = np.zeros(n_folds)
    for grp, n in zip(tr["group"], tr["n"]):
        f = int(np.argmin(load))
        fold_of[grp] = f
        load[f] += n
    out = imgs[["img_key", "group"]].copy()
    out["split"] = out["group"].map(split_of)
    out["fold"] = out["group"].map(fold_of).fillna(-1).astype(int)
    return out


def assert_no_leakage(assign: pd.DataFrame) -> dict:
    """Raise if any image or near-duplicate group spans more than one split."""
    by_img = assign.groupby("img_key")["split"].nunique()
    by_grp = assign.groupby("group")["split"].nunique()
    if (by_img > 1).any() or (by_grp > 1).any():
        raise AssertionError("image/group leakage across splits")
    tr = assign[assign["split"] == "train"]
    if (tr.groupby("group")["fold"].nunique() > 1).any():
        raise AssertionError("group spans several training folds")
    return {"images_in_multiple_splits": 0, "groups_in_multiple_splits": 0}

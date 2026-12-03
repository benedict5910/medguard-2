"""Reliability dataset: (question, image) pairs labelled compatible (1) / incompatible (0).

Only questions with an explicit presupposition (modality / region / organ, see
question_parse) whose own image satisfies it enter the labelled task. Each such
question appears exactly twice: once with its own image (label 1) and once with a
mismatched image (label 0). Mismatch kinds, each with a defensible label:

  modality : question presupposes a modality (e.g. "What is the MR weighting?") and the
             image has a different one.
  anatomy  : question presupposes a region and the image shows a region that is neither
             that region nor anatomically adjacent to it (any modality the question allows).
  organ    : hard semantic mismatch - same modality, region compatible, but SLAKE's own
             labels state that a presupposed organ is absent from the image.

Shortcut controls: every question carries both labels (text alone is uninformative);
negative images are drawn with a per-image budget equal to the image's number of
positives so each image appears about equally often in both classes (image alone is
uninformative); negatives are drawn inside the same split / training fold.

Questions without explicit presuppositions are emitted separately as an unlabelled
"insufficient context" set: they are answerable for any image, so compatibility cannot
be verified and the gate is expected to abstain.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .question_parse import parse_question


def _pool(imgs, mask):
    return imgs.index[mask].to_numpy()


def _balance_images(lab: pd.DataFrame, rng, max_excess: int = 1):
    """Drop whole questions (both their pairs) from images that appear as positives more
    often than as negatives, so the image alone carries (almost) no label information."""
    dropped = 0
    for _ in range(10):
        c = lab.groupby(["img_key", "label"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
        excess = (c[1] - c[0] - max_excess).clip(lower=0)
        excess = excess[excess > 0]
        if excess.empty:
            break
        drop = []
        for k, n in excess.items():
            qs = lab[(lab["img_key"] == k) & (lab["label"] == 1)]["q_idx"].to_numpy()
            drop.extend(rng.choice(qs, int(n), replace=False))
        dropped += len(drop)
        lab = lab[~lab["q_idx"].isin(drop)]
    return lab.reset_index(drop=True), int(dropped)


def build_pairs(q: pd.DataFrame, imgs: pd.DataFrame, presence: dict, seed: int = 0, balance_images: bool = True):
    """q: questions of ONE unit (split or training fold); imgs: images of that unit
    indexed by img_key with columns modality, region. Returns (labelled, generic)."""
    rng = np.random.default_rng(seed)
    spec = q[q["specific"] & q["own_consistent"]].sample(frac=1.0, random_state=seed)
    budget = spec["img_key"].value_counts().reindex(imgs.index, fill_value=0).astype(float)
    rows, counts = [], {"modality": 0, "anatomy": 0, "organ": 0, "no_negative": 0}
    mods, regs = imgs["modality"].to_numpy(), imgs["region"].to_numpy()
    for r in spec.rename(columns={"_row": "row_id"}).itertuples():
        p = parse_question(r.question)
        own_mod, own_reg = r.modality_n, r.region
        allowed = p.allowed_regions()
        not_self = imgs.index != r.img_key
        pools = {}
        if p.modalities:
            m = not_self & ~np.isin(mods, list(p.modalities))
            if p.regions:
                m &= np.isin(regs, list(allowed))
            elif (m & (regs == own_reg)).any():
                m &= regs == own_reg
            if m.any():
                pools["modality"] = _pool(imgs, m)
        if p.regions:
            m = not_self & ~np.isin(regs, list(allowed))
            if p.modalities:
                m &= np.isin(mods, list(p.modalities))
            if m.any():
                pools["anatomy"] = _pool(imgs, m)
        if p.organs:
            absent = np.array([any(presence.get(k, {}).get(o) is False for o in p.organs) for k in imgs.index])
            m = not_self & (mods == own_mod) & np.isin(regs, list(allowed)) & absent
            if m.any():
                pools["organ"] = _pool(imgs, m)
        base = dict(q_idx=r.row_id, q_img_key=r.img_key, question=r.question, q_modalities=r.q_modalities,
                    q_regions=r.q_regions, q_organs=r.q_organs)
        if not pools:
            counts["no_negative"] += 1
            continue
        # prefer the kind / image with the most unused negative budget (image balance)
        kinds = list(pools)
        kw = np.array([np.maximum(budget[pools[k]].to_numpy(), 0).sum() for k in kinds]) + 1.0
        kind = kinds[rng.choice(len(kinds), p=kw / kw.sum())]
        pool = pools[kind]
        w = np.maximum(budget[pool].to_numpy(), 0) ** 2 + 0.01
        neg = pool[rng.choice(len(pool), p=w / w.sum())]
        budget[neg] -= 1
        counts[kind] += 1
        rows.append({**base, "img_key": r.img_key, "label": 1, "kind": "compatible"})
        rows.append({**base, "img_key": neg, "label": 0, "kind": kind})
    lab = pd.DataFrame(rows)
    if len(lab) and balance_images:
        lab, counts["dropped_for_image_balance"] = _balance_images(lab, rng)
    if len(lab):
        lab["img_modality"] = lab["img_key"].map(imgs["modality"])
        lab["img_region"] = lab["img_key"].map(imgs["region"])
        lab["q_img_modality"] = lab["q_img_key"].map(imgs["modality"])
        lab["q_img_region"] = lab["q_img_key"].map(imgs["region"])

    gen = q[~q["specific"]]
    grow = []
    keys = imgs.index.to_numpy()
    for r in gen.rename(columns={"_row": "row_id"}).itertuples():
        other = keys[keys != r.img_key]
        for kind, k in [("generic_own", r.img_key), ("generic_swap", other[rng.integers(len(other))] if len(other) else None)]:
            if k is not None:
                grow.append(dict(q_idx=r.row_id, q_img_key=r.img_key, img_key=k, question=r.question, kind=kind,
                                 img_modality=imgs.at[k, "modality"], img_region=imgs.at[k, "region"]))
    return lab, pd.DataFrame(grow), counts


def build_all(questions: pd.DataFrame, images: pd.DataFrame, assign: pd.DataFrame, presence: dict, seed: int = 0):
    """Build labelled pairs for every unit: each training fold, val and test."""
    a = assign.set_index("img_key")
    q = questions.copy()
    q["split"], q["fold"] = q["img_key"].map(a["split"]), q["img_key"].map(a["fold"])
    im = images.set_index("img_key")
    im["split"], im["fold"] = a["split"], a["fold"]
    units = [("train", f) for f in sorted(im.loc[im["split"] == "train", "fold"].unique())] + [("val", -1), ("test", -1)]
    labs, gens, stats = [], [], {}
    for i, (s, f) in enumerate(units):
        mi = (im["split"] == s) & ((im["fold"] == f) if s == "train" else True)
        mq = (q["split"] == s) & ((q["fold"] == f) if s == "train" else True)
        lab, gen, c = build_pairs(q[mq], im[mi], presence, seed=seed * 100 + i)
        for d in (lab, gen):
            d["split"], d["fold"] = s, f
        labs.append(lab)
        gens.append(gen)
        stats[f"{s}{'' if f < 0 else f'_fold{f}'}"] = c
    return pd.concat(labs, ignore_index=True), pd.concat(gens, ignore_index=True), stats

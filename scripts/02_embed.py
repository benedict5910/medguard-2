"""Encode every SLAKE image and question once with BiomedCLIP; cache to .npz.

    python scripts/02_embed.py --processed data/processed --cache cache
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medguard.encoder import BiomedCLIPEncoder, cache_path, load_cache, save_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    df = pd.read_csv(Path(a.processed) / "questions.csv")
    imgs = pd.read_csv(Path(a.processed) / "images.csv")
    enc = BiomedCLIPEncoder(device=a.device)
    print(f"device={enc.device}  logit_scale={enc.logit_scale:.2f}")
    stats = {"device": enc.device, "model": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"}

    p = cache_path(a.cache, "slake_images")
    if not p.exists():
        t = time.time()
        E = enc.encode_images(imgs["img_path"].tolist())
        save_cache(p, imgs["img_key"].tolist(), E)
        stats["image_seconds"] = round(time.time() - t, 1)
        print(f"images: {E.shape} in {time.time() - t:.1f}s")
    p = cache_path(a.cache, "slake_questions")
    if not p.exists():
        t = time.time()
        d = df.sort_values("_row")
        E = enc.encode_texts(d["question"].tolist())
        save_cache(p, d["_row"].tolist(), E)
        stats["question_seconds"] = round(time.time() - t, 1)
        print(f"questions: {E.shape} in {time.time() - t:.1f}s")

    I = load_cache(cache_path(a.cache, "slake_images"))
    qc = load_cache(cache_path(a.cache, "slake_questions"))
    Q = np.stack([qc[i] for i in range(len(qc))])
    Xi = np.stack([I[k] for k in df["img_key"]])
    rng = np.random.default_rng(0)
    stats["mean_cosine_matched"] = float(np.mean((Xi * Q).sum(1)))
    stats["mean_cosine_shuffled"] = float(np.mean((Xi[rng.permutation(len(Xi))] * Q).sum(1)))
    stats["n_images"], stats["n_questions"] = len(I), len(Q)
    print(stats)
    (Path(a.cache) / "embed_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

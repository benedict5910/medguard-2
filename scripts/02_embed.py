"""Encode every SLAKE image and question once with BiomedCLIP; cache to .npz.

    python scripts/02_embed.py --processed data/processed --cache cache
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medguard.encoder import BiomedCLIPEncoder, cache_path, save_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    df = pd.read_csv(Path(a.processed) / "questions.csv")
    enc = BiomedCLIPEncoder(device=a.device)
    print(f"device={enc.device}  logit_scale={enc.logit_scale:.2f}")

    imgs = df.groupby("img_key")["img_path"].first()
    p = cache_path(a.cache, "slake_images")
    if not p.exists():
        t = time.time()
        E = enc.encode_images(imgs.tolist())
        save_cache(p, imgs.index.tolist(), E)
        print(f"images: {E.shape} in {time.time() - t:.1f}s")
    p = cache_path(a.cache, "slake_questions")
    if not p.exists():
        t = time.time()
        E = enc.encode_texts(df.sort_values("_row")["question"].tolist())
        save_cache(p, df.sort_values("_row")["_row"].tolist(), E)
        print(f"questions: {E.shape} in {time.time() - t:.1f}s")

    # sanity check: matched image-question cosine should exceed random pairs on average
    from medguard.encoder import load_cache
    I = load_cache(cache_path(a.cache, "slake_images"))
    Q = np.stack(list(load_cache(cache_path(a.cache, "slake_questions")).values()))
    Xi = np.stack([I[k] for k in df["img_key"]])
    rng = np.random.default_rng(0)
    print(f"mean cosine matched={np.mean((Xi * Q).sum(1)):.4f}  "
          f"shuffled={np.mean((Xi[rng.permutation(len(Xi))] * Q).sum(1)):.4f}")


if __name__ == "__main__":
    main()

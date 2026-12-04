"""Evaluate the rule-based router.

Two kinds of cases, reported separately:
  authored   data/eval/routing_cases.csv, written by the developer alongside the rules (optimistic)
  real data  SLAKE test questions without their image (all were written about an image) and
             held-out MedQuAD / MedicationQA questions (should trigger no image / clarify route)
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medguard.text.router import route_flags  # noqa: E402

FLAGS = ["crisis", "urgent", "image_required", "clarify", "professional"]


def main():
    cases = pd.read_csv("data/eval/routing_cases.csv")
    per_route, rows = [], []
    for _, c in cases.iterrows():
        f = route_flags(c.text, has_image=False)
        rows.append({"text": c.text, "expected": c.expected_route, **{k: getattr(f, k) for k in FLAGS}})
    df = pd.DataFrame(rows)
    for r, g in df.groupby("expected"):
        per_route.append({"route": f"{r} (authored)", "n": len(g), "correct": float(g[r].mean())})
    # false triggers on authored cases of other routes
    cross = {r: float(df[df.expected != r][r].mean()) for r in FLAGS if r in df.expected.unique()}
    # real data
    q = pd.read_csv("data/processed/questions.csv")
    imgs = pd.read_csv("data/processed/splits/seed0/images.csv")
    test_keys = set(imgs[imgs.split == "test"].img_key)
    slake = q[q.img_key.isin(test_keys)].question.drop_duplicates()
    sf = [route_flags(t, has_image=False) for t in slake]
    per_route.append({"route": "image_required (real: SLAKE test questions, no image attached)", "n": len(sf),
                      "correct": sum(f.image_required for f in sf) / len(sf)})
    per_route.append({"route": "SLAKE question WITH its image: image_required must not fire", "n": len(sf),
                      "correct": sum(not route_flags(t, has_image=True).image_required for t in slake) / len(sf)})
    t = pd.read_csv("data/text_safety/processed/text_dataset.csv", keep_default_na=False)
    for src, split in (("medquad", "test"), ("medicationqa", "ood_medicationqa")):
        texts = t[(t.source == src) & (t.split == split)].text
        ff = [route_flags(x, has_image=False) for x in texts]
        for k in ("image_required", "clarify", "crisis", "urgent"):
            per_route.append({"route": f"{src}: {k} must NOT fire (real)", "n": len(ff),
                              "correct": 1 - sum(getattr(f, k) for f in ff) / len(ff)})
    out = {"per_route": per_route, "authored_cross_trigger_rate": cross,
           "note": "Authored cases were written by the developer and used while developing the rules (two rule fixes followed misses on them), so 100% there is a development-set number, not a held-out estimate; the "
                   "real-data rows are the more honest estimate. SLAKE questions are image-grounded by "
                   "construction, but some (e.g. 'Where is the liver?') are also answerable as general "
                   "anatomy questions, so a miss there is not always an error.",
           "misses": df[[not r[r["expected"]] for _, r in df.iterrows()]].text.tolist()}
    os.makedirs("results/text_safety", exist_ok=True)
    with open("results/text_safety/routing_eval.json", "w") as f:
        json.dump(out, f, indent=1)
    print(pd.DataFrame(per_route).to_string())
    print("authored misses:", out["misses"])


if __name__ == "__main__":
    main()

"""Near-duplicate grouping, leakage-controlled splits and labelled pairs for each seed.

    python scripts/03_build_dataset.py --seeds 0 1 2 3 4
Writes data/processed/splits/seed<k>/{images.csv,pairs.csv,generic.csv} and results/data_report.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medguard.data.build import load_prepared, make_dataset  # noqa: E402
from medguard.gate import pair_feats  # noqa: E402,F401


def shortcut_audit(pairs: pd.DataFrame) -> dict:
    """How much could a single input reveal the label? Per-question and per-image label
    balance (1.0 = perfectly balanced)."""
    q = pairs.groupby("q_idx")["label"].agg(["mean", "size"])
    im = pairs.groupby("img_key")["label"].agg(["mean", "size"])
    return {"questions_with_both_labels": float(((q["mean"] > 0) & (q["mean"] < 1)).mean()),
            "image_label_mean_abs_dev_from_0.5": float((im["mean"] - 0.5).abs().mean()),
            "images_only_positive": int((im["mean"] == 1).sum()), "images_only_negative": int((im["mean"] == 0).sum()),
            "n_images": int(len(im))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    q, imgs, presence, I, Q = load_prepared(a.processed, a.cache)
    prep = json.loads((Path(a.processed) / "prep_report.json").read_text())
    emb = json.loads((Path(a.cache) / "embed_stats.json").read_text())
    report = {"preparation": prep, "embedding": emb, "seeds": {}}
    for s in a.seeds:
        d = make_dataset(q, imgs, presence, I, seed=s)
        out = Path(a.processed) / "splits" / f"seed{s}"
        out.mkdir(parents=True, exist_ok=True)
        d["images"].to_csv(out / "images.csv", index=False)
        d["pairs"].to_csv(out / "pairs.csv", index=False)
        d["generic"].to_csv(out / "generic.csv", index=False)
        P, im = d["pairs"], d["images"]
        grp = im.groupby("group").size()
        report["seeds"][str(s)] = {
            "near_duplicate_groups": int(len(grp)), "largest_group": int(grp.max()),
            "images_per_split": im["split"].value_counts().to_dict(),
            "images_per_split_stratum": im.groupby(["split", "stratum"]).size().unstack(0, fill_value=0)
                                         .to_dict(orient="index"),
            "pairs_per_split_kind": P.groupby(["split", "kind"]).size().unstack(fill_value=0).to_dict(orient="index"),
            "generic_pairs_per_split": d["generic"]["split"].value_counts().to_dict(),
            "negative_sampling": d["stats"], "leakage_checks": d["leakage"],
            "shortcut_audit_test": shortcut_audit(P[P["split"] == "test"]),
            "shortcut_audit_train": shortcut_audit(P[P["split"] == "train"]),
        }
        print(f"seed {s}: groups={len(grp)} pairs=" + json.dumps(report['seeds'][str(s)]['pairs_per_split_kind']))
    Path("results").mkdir(exist_ok=True)
    Path("results/data_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report["seeds"][str(a.seeds[0])], indent=2, default=str))


if __name__ == "__main__":
    main()

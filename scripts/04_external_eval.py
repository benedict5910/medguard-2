"""External evaluation on a manifest of (image, question, label) pairs.

MedVH: its "wrongful image" style items (question not answerable from the image)
map to label=0, matched items to label=1. Convert MedVH (or any other set) into
a CSV manifest with columns:  image_path,question,label
then run
    python scripts/04_external_eval.py --manifest data/medvh/manifest.csv --name medvh

The gate is NOT re-fitted or re-thresholded on external data.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medguard.encoder import BiomedCLIPEncoder  # noqa: E402
from medguard.metrics import binary_report, decision_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", default="external")
    ap.add_argument("--gate", default="artifacts/gate.joblib")
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    gate = joblib.load(a.gate)
    enc = BiomedCLIPEncoder()
    I = enc.encode_images(m["image_path"].tolist())
    T = enc.encode_texts(m["question"].tolist())
    feats = pd.concat([gate.detector_outputs(i, t, q)[1] for i, t, q in zip(I, T, m["question"])],
                      ignore_index=True)
    p = gate.predict_proba(feats)
    d = gate.decide(p)
    m["p_reliable"], m["decision"] = p, d
    out = Path("results") / f"external_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "predictions.csv", index=False)
    rep = {**binary_report(p, m["label"].to_numpy()), **decision_report(d, m["label"].to_numpy())}
    (out / "metrics.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

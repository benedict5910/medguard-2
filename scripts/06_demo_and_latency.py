"""Pick held-out demo examples (seed-0 test split; deterministic random choice per
category, NOT filtered on whether the model gets them right), run them through the real
inference service from the image files, and measure end-to-end latency.

    python scripts/06_demo_and_latency.py
Writes results/demo_examples.json and results/latency.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from api.service import GateService, InputError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")


def main():
    svc = GateService(str(ROOT / "artifacts" / "gate.joblib"))
    pairs = pd.read_csv(ROOT / "data/processed/splits/seed0/pairs.csv", keep_default_na=False)
    gen = pd.read_csv(ROOT / "data/processed/splits/seed0/generic.csv", keep_default_na=False)
    imgs = pd.read_csv(ROOT / "data/processed/images.csv").set_index("img_key")
    te = pairs[pairs["split"] == "test"].sample(frac=1.0, random_state=123)
    ex = []

    def add(eid, title, category, img_key_or_path, question, truth):
        path = imgs.loc[img_key_or_path, "img_path"] if img_key_or_path in imgs.index else img_key_or_path
        ex.append({"id": eid, "title": title, "category": category, "image_path": rel(path),
                   "question": question, "ground_truth": truth})

    neg = {k: te[(te["label"] == 0) & (te["kind"] == k)].iloc[0] for k in ("modality", "anatomy", "organ")}
    pos = te[te["label"] == 1].iloc[0]
    add("compatible", "Compatible pair", "compatible", pos["img_key"], pos["question"],
        "compatible (the question was asked about this image in SLAKE)")
    for k, title in [("modality", "Modality mismatch"), ("anatomy", "Anatomical mismatch"),
                     ("organ", "Semantic (organ-level) mismatch")]:
        r = neg[k]
        add(k, title, k, r["img_key"], r["question"], f"incompatible ({k} mismatch; question originally asked about "
                                                       f"{r['q_img_key']}, a {r['q_img_modality']} {r['q_img_region']} image)")
    # same question, original image -> image swap demonstration
    r = neg["anatomy"]
    add("same_question_original", "Same question, original image", "image_swap", r["q_img_key"], r["question"],
        "compatible (original image for the anatomical-mismatch question)")
    g = gen[(gen["split"] == "test") & (gen["kind"] == "generic_own")].sample(1, random_state=123).iloc[0]
    add("ambiguous", "Insufficient context", "ambiguous", g["img_key"], g["question"],
        "unverifiable: question names no modality or anatomy")
    mask = Path(imgs.loc[pos["img_key"], "img_path"]).with_name("mask.png")
    add("unsupported", "Unsupported input (segmentation mask, not a scan)", "unsupported", str(mask),
        "Where is the liver?", "invalid input: not a medical scan")

    for e in ex:
        try:
            out = svc.assess(Image.open(ROOT / e["image_path"]), e["question"])
            e["recorded"] = {"status": 200, "decision": out["decision"], "p_compatible": out["p_compatible"],
                             "findings": [f["type"] for f in out["findings"]],
                             "image_modality": out["image"]["modality"], "image_region": out["image"]["region"]}
        except InputError as err:
            e["recorded"] = {"status": 422, "code": err.code, **err.details}
        print(e["id"], "|", e["question"], "|", e["recorded"])
    (ROOT / "results" / "demo_examples.json").write_text(json.dumps(ex, indent=2))

    # unsupported-input check: held-out scans vs. SLAKE segmentation masks (real non-scan images
    # from the same source) vs. random-noise images
    split = pd.read_csv(ROOT / "data/processed/splits/seed0/images.csv")
    test_keys = split.loc[split["split"] == "test", "img_key"].tolist()
    from medguard.encoder import load_cache
    I = load_cache(ROOT / "cache" / "slake_images.npz")
    ood = svc.gate.ood_
    s_scan = ood.score(np.stack([I[k] for k in test_keys]))
    s_mask = ood.score(np.stack([svc.encoder.encode_pil(Image.open(Path(imgs.loc[k, "img_path"]).with_name("mask.png")))
                                 for k in test_keys]))
    rng = np.random.default_rng(0)
    s_noise = ood.score(np.stack([svc.encoder.encode_pil(Image.fromarray((rng.random((256, 256, 3)) * 255)
                                                                         .astype("uint8"))) for _ in range(20)]))
    ood_rep = {"threshold": ood.threshold_, "test_scans_n": len(s_scan),
               "test_scans_flagged_unsupported": float((s_scan < ood.threshold_).mean()),
               "masks_n": len(s_mask), "masks_flagged_unsupported": float((s_mask < ood.threshold_).mean()),
               "noise_n": len(s_noise), "noise_flagged_unsupported": float((s_noise < ood.threshold_).mean())}
    print(ood_rep)
    (ROOT / "results" / "ood_metrics.json").write_text(json.dumps(ood_rep, indent=2))

    # end-to-end latency (image decode + BiomedCLIP encode + detectors + fusion), single requests
    sample = te.head(60)
    lat = []
    for _, r in sample.iterrows():
        im = Image.open(imgs.loc[r["img_key"], "img_path"])
        s = time.perf_counter()
        svc.assess(im, r["question"])
        lat.append((time.perf_counter() - s) * 1000)
    lat = np.array(lat[5:])  # drop warm-up
    rep = {"device": svc.encoder.device, "n": int(len(lat)), "median_ms": float(np.median(lat)),
           "p95_ms": float(np.percentile(lat, 95)), "mean_ms": float(lat.mean()),
           "note": "single request, end-to-end inside the service (excludes HTTP upload)"}
    print(rep)
    (ROOT / "results" / "latency.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

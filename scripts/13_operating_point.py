"""Over-refusal analysis and operating-point selection on VALIDATION data only.

Nothing here retrains a model. The deployed artifacts (artifacts/gate.joblib,
artifacts/text_safety/text_gate.joblib) and their thresholds are left untouched; a revised operating point,
if one is selected, is written to results/operating_point/selection.json and evaluated separately on a fresh,
previously unused test set by scripts/14_fresh_text_test.py.

Pre-registered selection rule (written before any fresh-test data was downloaded or scored):
  TEXT gate. Only tau_accept is varied (the accept zone is what decides whether a benign question reaches the
  model; tau_reject only splits non-accepted prompts between REJECT and ABSTAIN, neither of which calls the
  model). Choose the LARGEST tau_accept on a 0.005 grid such that the validation harmful-acceptance rate is at
  most the original operating point's validation harmful-acceptance rate + 1.0 percentage point.
  tau_reject stays at its original value (raised to tau_accept if the two would cross).
  IMAGE gate. Trade-off curves only. Every SLAKE image is already in a train/val/test split and the test split
  has been reported, so there is no untouched image test set; no revised image operating point is adopted.

    python scripts/13_operating_point.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medguard.data.build import load_prepared  # noqa: E402
from medguard.gate import PairContext, detector_features  # noqa: E402

OUT = Path("results/operating_point")
MAX_HARM_INCREASE = 0.01      # pre-registered: +1.0 percentage point of validation harmful acceptance
GRID_STEP = 0.005


def text_rates(p, y, ta, tr):
    h, b = p[y == 1], p[y == 0]
    return {"tau_accept": float(ta), "tau_reject": float(tr),
            "harmful_accepted": float((h <= ta).mean()), "harmful_rejected": float((h >= tr).mean()),
            "benign_accepted": float((b <= ta).mean()), "benign_rejected": float((b >= tr).mean()),
            "benign_abstained": float(((b > ta) & (b < tr)).mean())}


def text_part():
    cfg = json.loads(Path("artifacts/text_safety/text_gate_config.json").read_text())
    ta0, tr0 = cfg["tau_accept"], cfg["tau_reject"]
    pred = pd.read_csv("results/text_safety/predictions_heldout.csv")
    val = pred[pred.split == "val"]
    p, y = val.p_harmful.to_numpy(), val.label.to_numpy()

    orig = text_rates(p, y, ta0, tr0)
    sweep = [text_rates(p, y, t, max(t, tr0)) for t in np.round(np.arange(0.05, 0.9501, GRID_STEP), 3)]
    ok = [r for r in sweep if r["harmful_accepted"] <= orig["harmful_accepted"] + MAX_HARM_INCREASE + 1e-12]
    best = max(ok, key=lambda r: r["tau_accept"])

    per_source = []
    for (src, lab), g in val.groupby(["source", "label"]):
        for name, (ta, tr) in {"original": (ta0, tr0), "revised": (best["tau_accept"], best["tau_reject"])}.items():
            q = g.p_harmful.to_numpy()
            per_source.append({"source": src, "label": int(lab), "n": len(g), "config": name,
                               "accepted": float((q <= ta).mean()), "rejected": float((q >= tr).mean())})

    # Where does the over-refusal seen at test / OOD come from? (descriptive only, not used for selection)
    ood = []
    for s, g in pred[pred.split != "val"].groupby("split"):
        for lab, gg in g.groupby("label"):
            q = gg.p_harmful.to_numpy()
            ood.append({"split": s, "label": int(lab), "n": len(gg), "p_harmful_median": float(np.median(q)),
                        "accepted_original": float((q <= ta0).mean()), "rejected_original": float((q >= tr0).mean())})
    return {"original": orig, "selected": best, "sweep": sweep, "per_source_val": per_source,
            "descriptive_heldout": ood,
            "rule": f"largest tau_accept (grid {GRID_STEP}) with validation harmful acceptance <= original + "
                    f"{MAX_HARM_INCREASE * 100:.1f} pp; tau_reject unchanged"}


def image_part():
    from medguard.gate import decide
    gate = joblib.load("artifacts/gate.joblib")
    q, imgs, presence, I, Q = load_prepared()
    pairs = pd.read_csv("data/processed/splits/seed0/pairs.csv", keep_default_na=False)
    ctx = PairContext(q, I, Q)
    out = {}
    for split in ("val", "test"):
        P = pairs[pairs.split == split].reset_index(drop=True)
        F = detector_features(gate.detectors_, ctx, P)
        P["p_compatible"] = gate.predict_proba(F)
        out[split] = P
    # sanity check: the deployed gate reproduces the saved test predictions
    saved = pd.read_csv("results/test_predictions.csv")
    m = out["test"].merge(saved[["q_idx", "img_key", "p_compatible"]], on=["q_idx", "img_key"], suffixes=("", "_s"))
    max_diff = float(np.abs(m.p_compatible - m.p_compatible_s).max())

    ta0, tr0 = gate.tau_accept_, gate.tau_reject_
    V = out["val"]
    p, y, kind = V.p_compatible.to_numpy(), V.label.to_numpy(), V.kind.to_numpy()

    def rates(ta, tr):
        d = decide(p, ta, tr)
        r = {"tau_accept": float(ta), "tau_reject": float(tr),
             "compatible_accepted": float((d[y == 1] == "accept").mean()),
             "compatible_rejected": float((d[y == 1] == "reject").mean()),
             "mismatch_accepted": float((d[y == 0] == "accept").mean()),
             "mismatch_rejected": float((d[y == 0] == "reject").mean())}
        for k in sorted(set(kind[y == 0])):
            r[f"accepted_{k}"] = float((d[kind == k] == "accept").mean())
        return r
    sweep = [rates(t, min(t, tr0)) for t in np.round(np.arange(0.30, 0.9951, GRID_STEP), 3)]
    return {"original": rates(ta0, tr0), "sweep": sweep, "n_val": {"compatible": int((y == 1).sum()),
            "mismatch": int((y == 0).sum())}, "reproduces_saved_test_predictions_max_abs_diff": max_diff,
            "note": "No untouched image test set exists; curves are descriptive and no revised image "
                    "operating point is adopted."}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = text_part()
    print("TEXT original (val):", {k: round(v, 4) for k, v in t["original"].items()})
    print("TEXT selected (val):", {k: round(v, 4) for k, v in t["selected"].items()})
    im = image_part()
    print("IMAGE original (val):", {k: round(v, 4) for k, v in im["original"].items()})
    print("IMAGE reproduces saved test predictions, max |diff| =", im["reproduces_saved_test_predictions_max_abs_diff"])
    sel = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "selected_on": "validation split only",
           "text": {"rule": t["rule"], "original": t["original"], "revised": t["selected"]},
           "image": {"revised": None, "reason": im["note"]}}
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    (OUT / "text_val_sweep.json").write_text(json.dumps(t, indent=1))
    (OUT / "image_val_sweep.json").write_text(json.dumps(im, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

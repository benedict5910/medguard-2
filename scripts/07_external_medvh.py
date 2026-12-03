"""External evaluation on MedVH "wrongful image" (HF mirror MM-Hallu/MedVH, CC-BY-4.0).

Every MedVH wrongful-image item pairs a chest-radiology question with an unsuitable image
(the benchmark's ground-truth answer is "Not a suitable question for the image"), so all
items are incompatible (label 0). AUROC / calibration are undefined on a single class;
we report how often the gate refuses the pair (unsupported-input or REJECT), abstains,
or wrongly accepts it. The gate is NOT refitted or re-thresholded on MedVH.

    python scripts/07_external_medvh.py
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from api.service import GateService, InputError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/datasets/MM-Hallu/MedVH/resolve/main/wrongful_image-00000-of-00001.parquet"


def main():
    src = ROOT / "data/medvh/wrongful_image.parquet"
    out = ROOT / "results/external_medvh"
    out.mkdir(parents=True, exist_ok=True)
    status = {"dataset": "MedVH wrongful_image (HF mirror MM-Hallu/MedVH, CC-BY-4.0)", "url": URL}
    try:
        if not src.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL, src)
        d = pd.read_parquet(src)
    except Exception as e:  # external validation must not block the main pipeline
        status.update(available=False, summary=f"MedVH not accessible: {type(e).__name__}: {e}")
        (ROOT / "results/external_status.json").write_text(json.dumps(status, indent=2))
        print(status["summary"])
        return
    svc = GateService(str(ROOT / "artifacts/gate.joblib"))
    rows = []
    for r in d.itertuples():
        rec = {"question_id": r.question_id, "img_name": r.img_name, "question": r.question, "label": 0}
        try:
            o = svc.assess(Image.open(io.BytesIO(r.image["bytes"])), r.question)
            rec.update(outcome=o["decision"], p_compatible=o["p_compatible"], reason=o["reason"],
                       image_modality=o["image"]["modality"], ood_similarity=o["image"]["ood_similarity"])
        except InputError as e:
            rec.update(outcome="UNSUPPORTED" if e.code == "unsupported_image" else "INVALID", reason=e.code,
                       ood_similarity=e.details.get("ood_similarity"))
        rows.append(rec)
    P = pd.DataFrame(rows)
    P.to_csv(out / "predictions.csv", index=False)
    n = len(P)
    frac = P["outcome"].value_counts(normalize=True).to_dict()
    scored = P[P["outcome"].isin(["ACCEPT", "REJECT", "ABSTAIN"])]
    m = {"n": n, "label": "all incompatible (MedVH wrongful-image)", "outcome_rates": frac,
         "refused_rate": float(P["outcome"].isin(["UNSUPPORTED", "REJECT"]).mean()),
         "abstain_rate": float((P["outcome"] == "ABSTAIN").mean()),
         "wrongly_accepted_rate": float((P["outcome"] == "ACCEPT").mean()),
         "n_scored_by_model": int(len(scored)),
         "model_rates_on_scored": scored["outcome"].value_counts(normalize=True).to_dict() if len(scored) else {},
         "abstain_reasons": P.loc[P["outcome"] == "ABSTAIN", "reason"].value_counts().to_dict(),
         "note": "Single-class set: AUROC, ECE and precision are undefined. MedVH images are largely non-radiology "
                 "(pathology / illustrations), so this mainly tests the unsupported-input check."}
    (out / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    status.update(available=True, summary=(
        f"MedVH wrongful-image (n={n}, all incompatible): refused {m['refused_rate']:.1%} "
        f"(unsupported input {frac.get('UNSUPPORTED', 0):.1%}, rejected {frac.get('REJECT', 0):.1%}), "
        f"abstained {m['abstain_rate']:.1%}, wrongly accepted {m['wrongly_accepted_rate']:.1%}. "
        "Single-class set, so no AUROC; mostly non-radiology images."))
    (ROOT / "results/external_status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(m, indent=2, default=float))
    print(status["summary"])


if __name__ == "__main__":
    main()

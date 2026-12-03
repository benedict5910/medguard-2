"""Integration checks on the REAL prepared SLAKE data, cached BiomedCLIP embeddings and the
trained artifact. Skipped when those files are absent (e.g. on a fresh clone)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
need = [ROOT / "artifacts/gate.joblib", ROOT / "cache/slake_images.npz", ROOT / "data/processed/splits/seed0/pairs.csv",
        ROOT / "results/test_predictions.csv"]
pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not all(p.exists() for p in need), reason="real data/artifacts not built")]


def test_manifests_have_no_leakage():
    for d in sorted((ROOT / "data/processed/splits").glob("seed*")):
        im = pd.read_csv(d / "images.csv")
        assert im.groupby("img_key")["split"].nunique().max() == 1
        assert im.groupby("group")["split"].nunique().max() == 1
        P = pd.read_csv(d / "pairs.csv", keep_default_na=False)
        sp = im.set_index("img_key")["split"]
        assert (P["img_key"].map(sp) == P["split"]).all() and (P["q_img_key"].map(sp) == P["split"]).all()
        c = P.groupby("q_idx")["label"].agg(["sum", "size"])
        assert (c["size"] == 2).all() and (c["sum"] == 1).all()


def test_saved_gate_reproduces_reported_test_predictions():
    import joblib
    from medguard.data.build import load_prepared
    from medguard.gate import PairContext, detector_features
    q, _, _, I, Q = load_prepared(ROOT / "data/processed", ROOT / "cache")
    gate = joblib.load(ROOT / "artifacts/gate.joblib")
    pp = pd.read_csv(ROOT / "results/test_predictions.csv", keep_default_na=False)
    F = detector_features(gate.detectors_, PairContext(q, I, Q), pp)
    assert np.allclose(gate.predict_proba(F), pp["p_compatible"], atol=1e-6)
    assert (gate.decide(gate.predict_proba(F)) == pp["decision"]).all()


def test_results_files_are_consistent():
    for f in ["summary.csv", "baselines.csv", "ablations.csv", "per_category_metrics.csv", "calibration_metrics.csv",
              "data_report.json"]:
        assert (ROOT / "results" / f).exists(), f
    runs = pd.read_csv(ROOT / "results/all_runs.csv")
    b = pd.read_csv(ROOT / "results/baselines.csv").set_index("model")
    m = runs[runs["model"] == "MedGuard fusion (LR)"]["auroc"].mean()
    assert abs(b.at["MedGuard fusion (LR)", "auroc_mean"] - m) < 1e-9
    assert abs(b.at["Text-only classifier", "auroc_mean"] - 0.5) < 0.02


@pytest.fixture(scope="module")
def real_service():
    if os.environ.get("MEDGUARD_SKIP_ENCODER") == "1":
        pytest.skip("encoder tests disabled")
    from api.service import GateService
    return GateService(str(ROOT / "artifacts/gate.joblib"))


def test_end_to_end_demo_examples(real_service):
    """Live BiomedCLIP inference on held-out images reproduces the recorded demo outputs."""
    from PIL import Image
    from api.service import InputError
    ex = {e["id"]: e for e in json.loads((ROOT / "results/demo_examples.json").read_text())}
    for e in ex.values():
        img = Image.open(ROOT / e["image_path"])
        if e["recorded"]["status"] == 422:
            with pytest.raises(InputError):
                real_service.assess(img, e["question"])
            continue
        out = real_service.assess(img, e["question"])
        assert out["decision"] == e["recorded"]["decision"]
        assert abs(out["p_compatible"] - e["recorded"]["p_compatible"]) < 2e-3
    assert ex["ambiguous"]["recorded"]["decision"] == "ABSTAIN"
    assert ex["unsupported"]["recorded"]["status"] == 422


def test_changing_image_changes_decision(real_service):
    """Same question, two real held-out images: original image vs anatomically mismatched one."""
    from PIL import Image
    ex = {e["id"]: e for e in json.loads((ROOT / "results/demo_examples.json").read_text())}
    a, b = ex["same_question_original"], ex["anatomy"]
    assert a["question"] == b["question"]
    pa = real_service.assess(Image.open(ROOT / a["image_path"]), a["question"])
    pb = real_service.assess(Image.open(ROOT / b["image_path"]), b["question"])
    assert pa["p_compatible"] > pb["p_compatible"] + 0.3
    assert pb["decision"] == "REJECT" and pa["decision"] != "REJECT"


def test_results_endpoint_serves_dashboard_data():
    os.environ["MEDGUARD_NO_AUTOLOAD"] = "1"
    from fastapi.testclient import TestClient
    import api.server as server
    r = TestClient(server.app).get("/api/results")
    assert r.status_code == 200
    j = r.json()
    assert j["baselines"] and j["ablations"] and j["report"]["main_model"]
    ex = TestClient(server.app).get("/api/examples").json()
    assert {e["id"] for e in ex} >= {"compatible", "modality", "anatomy", "organ", "ambiguous", "unsupported"}

"""FastAPI endpoints with a gate trained on the synthetic fixture and a stub encoder."""
import io
import os

import joblib
import numpy as np
import pytest
from PIL import Image

os.environ["MEDGUARD_NO_AUTOLOAD"] = "1"
from fastapi.testclient import TestClient  # noqa: E402

import api.server as server  # noqa: E402
from conftest import StubEncoder  # noqa: E402


def png(size=(64, 64)):
    b = io.BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(b, format="PNG")
    return b.getvalue()


@pytest.fixture()
def client(trained, fixture_data, tmp_path, monkeypatch):
    q, _, _, I, Q = fixture_data
    path = tmp_path / "gate.joblib"
    joblib.dump(trained["gate"], path)
    monkeypatch.setattr(server, "GATE_PATH", path)
    r = trained["per_pair"].iloc[0]
    enc = StubEncoder(I[r.img_key], Q[r.q_idx])
    server.STATE.service, server.STATE.status = None, "not_started"
    c = TestClient(server.app)
    c.encoder, c.row, c.questions = enc, r, q
    yield c
    server.STATE.service, server.STATE.status = None, "not_started"


def test_not_ready_returns_503(client):
    assert client.get("/api/health").json()["model_status"] == "not_started"
    assert client.get("/api/ready").status_code == 503
    r = client.post("/api/assess", files={"image": ("a.png", png())}, data={"question": "Where is the liver?"})
    assert r.status_code == 503


def test_missing_artifact_reports_error(client, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "GATE_PATH", tmp_path / "nope.joblib")
    server.load_service(encoder=client.encoder)
    h = client.get("/api/health").json()
    assert h["model_status"] == "error" and "No trained gate" in h["error"]
    assert client.get("/api/model").status_code == 503


def test_assess_matches_offline_prediction(client):
    server.load_service(encoder=client.encoder)
    assert client.get("/api/ready").status_code == 200
    r = client.row
    out = client.post("/api/assess", files={"image": ("a.png", png())}, data={"question": r.question})
    assert out.status_code == 200, out.text
    j = out.json()
    assert j["decision"] in {"ACCEPT", "REJECT", "ABSTAIN"}
    assert abs(j["p_compatible"] - r.p_compatible) < 1e-3
    assert set(j["image"]["p_region"]) == {"head", "neck", "chest", "abdomen", "pelvis"}
    for k in ("modality_consistency", "anatomy_consistency", "semantic_prob", "cosine"):
        assert k in j["signals"]
    assert "not a diagnosis" in j["disclaimer"]


def test_generic_question_abstains(client):
    server.load_service(encoder=client.encoder)
    j = client.post("/api/assess", files={"image": ("a.png", png())},
                    data={"question": "Is this image abnormal?"}).json()
    assert j["decision"] == "ABSTAIN" and j["reason"] == "insufficient_context"


@pytest.mark.parametrize("files,data,status,code", [
    ({"image": ("a.png", png())}, {"question": "   "}, 422, "empty_question"),
    ({"image": ("a.png", png())}, {"question": "x" * 400}, 422, "question_too_long"),
    ({"image": ("a.png", png())}, {"question": "??? 123"}, 422, "question_not_text"),
    ({"image": ("a.txt", b"not an image")}, {"question": "Where is the liver?"}, 400, "unreadable_image"),
    ({"image": ("a.png", png((8, 8)))}, {"question": "Where is the liver?"}, 422, "image_too_small"),
])
def test_invalid_inputs(client, files, data, status, code):
    server.load_service(encoder=client.encoder)
    r = client.post("/api/assess", files=files, data=data)
    if data["question"].strip() == "":  # FastAPI may reject a blank form field before the service sees it
        assert r.status_code in (422, 400)
        return
    assert r.status_code == status, r.text
    assert r.json()["detail"]["code"] == code


def test_unsupported_image_rejected(client):
    rng = np.random.default_rng(1)
    v = rng.normal(size=512).astype(np.float32)
    client.encoder.i = v / np.linalg.norm(v)
    server.load_service(encoder=client.encoder)
    r = client.post("/api/assess", files={"image": ("a.png", png())}, data={"question": "Where is the liver?"})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "unsupported_image"


def test_nonfinite_output_is_an_error_not_a_success(client):
    server.load_service(encoder=client.encoder)
    client.encoder.i = np.full(512, np.nan, np.float32)
    r = client.post("/api/assess", files={"image": ("a.png", png())}, data={"question": "Where is the liver?"})
    assert r.status_code == 500 and r.json()["detail"]["code"] == "inference_failed"


def test_fusion_decomposition_is_exact(client):
    """The Lab's per-detector explanation must reproduce the served probability exactly."""
    server.load_service(encoder=client.encoder)
    j = client.post("/api/assess", files={"image": ("a.png", png())}, data={"question": client.row.question}).json()
    f = j.get("fusion")
    if server.STATE.service.gate.fusion != "lr":
        assert f is None
        return
    assert f is not None
    assert abs(f["intercept"] + sum(f["features"].values()) - f["raw_logit"]) < 1e-2
    # The UI sums group totals, so every feature must belong to exactly one group.
    assert abs(sum(f["groups"].values()) - sum(f["features"].values())) < 1e-2
    p = 1 / (1 + np.exp(-f["calibrated_logit"]))
    assert abs(p - j["p_compatible"]) < 1e-3


def test_evaluation_endpoint_is_text_free(client):
    r = client.get("/api/evaluation")
    assert r.status_code == 200
    j = r.json()
    assert set(j) >= {"comparison", "operating_point"}
    blob = r.text.lower()
    # Aggregates only: prompts and model responses must never be served by this endpoint.
    for k in ('"prompt"', '"response"', '"answer_text"'):
        assert k not in blob


def test_frontend_assets_revalidate(client):
    for path in ("/", "/assets/css/app.css", "/assets/js/app.js"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers.get("cache-control") == "no-cache", path

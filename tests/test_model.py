"""Gate, thresholds, metrics and the experiment protocol (synthetic fixture)."""
import numpy as np
import pytest

from medguard.gate import ALL_FEATURES, OODDetector, choose_thresholds, decide
from medguard.metrics import binary_report, bootstrap_ci, decision_report, ece, risk_coverage


def test_thresholds_use_given_data_and_order():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 2000), 0, 1)
    ta, tr = choose_thresholds(p, y, 0.95, 0.95)
    assert tr < ta
    assert y[p >= ta].mean() >= 0.95 and (1 - y[p <= tr]).mean() >= 0.95
    d = decide(p, ta, tr)
    assert set(np.unique(d)) <= {"accept", "reject", "abstain"}


def test_unreachable_target_never_accepts():
    y = np.array([0, 1] * 50)
    p = np.full(100, 0.5)
    ta, tr = choose_thresholds(p, y, 0.95, 0.95)
    assert (decide(p, ta, tr) == "abstain").all()


def test_metrics_known_values():
    y = np.array([1, 1, 0, 0])
    r = binary_report(np.array([0.9, 0.8, 0.3, 0.6]), y)
    assert r["auroc"] == 1.0 and r["fp"] == 1 and r["tp"] == 2 and r["fpr"] == 0.5 and r["fnr"] == 0.0
    assert ece(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    d = decision_report(np.array(["accept", "reject", "abstain", "accept"]), np.array([1, 0, 1, 0]))
    assert d["coverage"] == 0.75 and d["unsafe_accept_rate"] == 0.5 and d["accept_precision"] == 0.5
    cov, risk = risk_coverage(np.array([0.99, 0.6, 0.1]), np.array([1, 0, 0]))
    assert cov[-1] == 1.0 and risk[0] == 0.0
    ci = bootstrap_ci(np.array([0.9, 0.1] * 20), np.array([1, 0] * 20), np.repeat(np.arange(20), 2), n_boot=50)
    assert ci["auroc"][0] <= ci["auroc"][1]


def test_protocol_runs_and_is_honest(trained):
    res = trained["res"]
    models = set(res["model"])
    for m in ["Majority class", "Text-only classifier", "Image-only classifier", "Raw BiomedCLIP cosine",
              "Rule: modality+anatomy (hard)", "Detector: semantic head only", "MedGuard fusion (LR)",
              "MedGuard fusion (GBM)", "Ablation: - calibration", "Ablation: - uncertainty"]:
        assert m in models
    # the text-only classifier cannot beat chance: every question appears with both labels
    assert abs(res.set_index("model").at["Text-only classifier", "auroc"] - 0.5) < 0.05
    gate = trained["gate"]
    assert gate.tau_reject_ <= gate.tau_accept_
    assert list(gate.features) == ALL_FEATURES
    pp = trained["per_pair"]
    assert pp["p_compatible"].between(0, 1).all()
    # generic (insufficient-context) questions are abstained on by policy
    assert (trained["gen"]["decision"] == "abstain").all()


def test_oof_features_differ_from_in_sample(trained, fixture_data):
    """Fusion training features must come from detectors that did not see those pairs."""
    from medguard.gate import Detectors, PairContext, detector_features, oof_features
    q, _, presence, I, Q = fixture_data
    data = trained["data"]
    P = data["pairs"]
    P_tr = P[P["split"] == "train"].reset_index(drop=True)
    imgs = data["images"]
    F_oof = oof_features(q, imgs, P_tr, I, Q, presence)
    tr_imgs = imgs[imgs["split"] == "train"]
    dets = Detectors().fit(tr_imgs, q[q["img_key"].isin(set(tr_imgs["img_key"]))], P_tr, I, Q, presence)
    F_in = detector_features(dets, PairContext(q, I, Q), P_tr)
    assert not np.allclose(F_oof["sem_logit"], F_in["sem_logit"])


def test_ood_detector():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 64))
    X = base + 0.1 * rng.normal(size=(50, 64))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    o = OODDetector().fit(X[:40], X[40:])
    far = rng.normal(size=(3, 64))
    far /= np.linalg.norm(far, axis=1, keepdims=True)
    assert not o.is_ood(X[40:]).any() and o.is_ood(far).all()

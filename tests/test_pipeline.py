"""Code-path tests on a SYNTHETIC fixture (random embeddings with planted structure).
Numbers produced here are not experimental results."""
import numpy as np
import pandas as pd
import pytest

from medguard.data.pairs import build_pairs
from medguard.data.question_parse import is_specific, question_modality, question_region
from medguard.data.slake import (MODALITIES, REGIONS, assert_no_leakage, grouped_split, location_to_region,
                                 normalise_modality)
from medguard.experiments import breakdown, run_all
from medguard.gate import ReliabilityGate, choose_thresholds, decide
from medguard.metrics import aurc, binary_report, decision_report, ece

QT = {
    "head": ["Is the brain healthy?", "Where is the skull fracture?", "Which part of the cerebrum is abnormal?"],
    "chest": ["Does the lung look normal?", "Is the heart enlarged?", "Where is the pleural effusion?"],
    "abdomen": ["Is the liver abnormal?", "Where is the kidney?", "Does the spleen exist?"],
    "neck": ["Is the thyroid enlarged?"], "pelvis": ["Is the bladder full?"],
}
GENERIC = ["What modality is used?", "Is this image abnormal?", "Which organ is abnormal?"]


def make_fixture(n_img=90, seed=0, d=32):
    rng = np.random.default_rng(seed)
    mod_dir = {m: rng.normal(size=d) for m in MODALITIES}
    reg_dir = {r: rng.normal(size=d) for r in REGIONS}
    combos = [("CT", "abdomen"), ("CT", "chest"), ("MRI", "head"), ("X-Ray", "chest"), ("CT", "head"),
              ("MRI", "abdomen")]
    rows, I = [], {}
    for k in range(n_img):
        m, r = combos[k % len(combos)]
        key = f"xmlab{k}/source.jpg"
        v = mod_dir[m] + reg_dir[r] + 0.8 * rng.normal(size=d)
        I[key] = (v / np.linalg.norm(v)).astype(np.float32)
        qs = list(QT[r]) + list(rng.choice(GENERIC, 2, replace=False))
        if m == "CT":
            qs.append("Was this CT scan taken with contrast?")
        for q in qs:
            rows.append(dict(img_key=key, modality_n=m, region=r, question=q))
    df = pd.DataFrame(rows)
    df["_row"] = df.index
    Q = []
    for _, r in df.iterrows():
        v = 0.6 * reg_dir[r["region"]] * (r["question"] not in GENERIC) + rng.normal(size=d)
        Q.append(v / np.linalg.norm(v))
    return df, I, np.asarray(Q, np.float32)


def test_label_normalisation():
    assert normalise_modality("CT") == "CT" and normalise_modality("MRI") == "MRI"
    assert normalise_modality("X-Ray") == "X-Ray"
    assert location_to_region("Chest_heart") == "chest" and location_to_region("Brain_Tissue") == "head"
    assert location_to_region("Pelvic Cavity") == "pelvis"


def test_question_parsing():
    assert question_region("Is the liver abnormal?")[REGIONS.index("abdomen")] == 1
    assert question_modality("Is this an MRI?")[MODALITIES.index("MRI")] == 1
    assert not is_specific("Is this image abnormal?")


def test_grouped_split_has_no_leakage_and_covers_strata():
    df, _, _ = make_fixture()
    df["split"] = grouped_split(df)
    assert_no_leakage(df)
    assert set(df["split"]) == {"train", "val", "test"}
    for s in ["train", "val", "test"]:
        assert df[df.split == s].groupby(["modality_n", "region"]).ngroups == 6


def test_pairs_negatives_are_true_mismatches():
    df, _, _ = make_fixture()
    df["split"] = grouped_split(df)
    p = build_pairs(df, "train", seed=1)
    img = df.groupby("img_key")[["modality_n", "region"]].first()
    q = df.set_index("_row")
    for _, r in p[p.label == 0].iterrows():
        qi = q.loc[r.q_idx]
        im = img.loc[r.img_key]
        assert im.modality_n != qi.modality_n or im.region != qi.region
        assert df.loc[df.img_key == r.img_key, "split"].iloc[0] == "train"  # same split only
    assert set(p.kind) == {"original", "modality", "anatomy"}


def test_metrics_sane():
    y = np.array([1, 1, 0, 0])
    assert ece(np.array([1.0, 1.0, 0.0, 0.0]), y) == 0
    assert aurc(np.array([0.9, 0.8, 0.1, 0.2]), y) == 0
    r = binary_report(np.array([0.9, 0.8, 0.1, 0.2]), y)
    assert r["auroc"] == 1.0
    d = decision_report(np.array(["accept", "abstain", "reject", "accept"]), y)
    assert d["coverage"] == 0.75 and d["unsafe_accept_rate"] == 0.5


def test_thresholds_and_decisions():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.5 + (y - 0.5) * 0.6 + rng.normal(0, 0.2, 2000), 0, 1)
    ta, tr = choose_thresholds(p, y, 0.95, 0.95)
    assert tr <= ta
    d = decide(p, ta, tr)
    assert (y[d == "accept"]).mean() >= 0.93
    assert set(np.unique(d)) <= {"accept", "reject", "abstain"}


@pytest.fixture(scope="module")
def run():
    df, I, Q = make_fixture()
    df["split"] = grouped_split(df)
    pairs = {s: build_pairs(df, s, seed=i) for i, s in enumerate(["train", "val", "test"])}
    return df, I, Q, pairs, run_all(df, I, Q, pairs, log=lambda *_: None)


def test_full_experiment_runs(run):
    *_, (res, per_pair, gate) = run
    assert {"baseline", "full", "ablation"} <= set(res["family"])
    assert res["auroc"].between(0, 1).all()
    assert gate.temperature_ > 0
    full = res.set_index("model").loc["MedGuard fusion (GBM)"]
    assert full["auroc"] > 0.7  # planted structure must be learnable
    b = breakdown(per_pair)
    assert set(b["kind"]) == {"original", "modality", "anatomy"}


def test_single_pair_inference_matches_batch(run):
    df, I, Q, pairs, (res, per_pair, gate) = run
    r = per_pair.iloc[0]
    q = df.set_index("_row").loc[r.q_idx, "question"]
    det, feats = gate.detector_outputs(I[r.img_key], Q[r.q_idx], q)
    p = gate.predict_proba(feats)[0]
    assert abs(p - r.p_reliable) < 1e-6
    assert abs(sum(det["p_img_mod"].values()) - 1) < 1e-3

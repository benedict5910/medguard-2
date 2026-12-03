"""Baselines, full model and ablations under one protocol.

Protocol (identical for every model):
  * scores are trained on the training split only (detector features out-of-fold);
  * every model's logit is temperature-scaled on validation (except "no calibration");
  * accept/reject thresholds are chosen on validation for a precision target;
  * all reported numbers come from the held-out test split.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .gate import (ALL_FEATURES, FEATURE_GROUPS, Detectors, OODDetector, PairContext, ReliabilityGate,
                   choose_thresholds, decide, detector_features, logit, oof_features, pair_feats, sigmoid)
from .metrics import binary_report, decision_report, nll

MAIN_CANDIDATES = ("lr", "gbm")


def _temperature(z_val, y_val):
    g = ReliabilityGate()
    g.raw_logit = lambda F: F  # reuse the temperature fit on raw logits
    g.calibrate(z_val, y_val)
    return g.temperature_


def _platt(s_tr, y_tr):
    m = LogisticRegression().fit(np.asarray(s_tr, float).reshape(-1, 1), y_tr)
    return lambda s: m.decision_function(np.asarray(s, float).reshape(-1, 1))


class Recorder:
    def __init__(self, y_val, y_te, target):
        self.y_val, self.y_te, self.target = y_val, y_te, target
        self.rows, self.scores = [], {}

    def add(self, name, family, z_val, z_te, calibrate=True, group=None):
        T = _temperature(z_val, self.y_val) if calibrate else 1.0
        p_val, p_te = sigmoid(np.asarray(z_val) / T), sigmoid(np.asarray(z_te) / T)
        ta, tr = choose_thresholds(p_val, self.y_val, self.target, self.target)
        dec = decide(p_te, ta, tr)
        r = {"model": name, "family": family, "group": group or "", **binary_report(p_te, self.y_te),
             **decision_report(dec, self.y_te), "temperature": T, "tau_accept": ta, "tau_reject": tr,
             "val_nll": nll(p_val, self.y_val)}
        self.rows.append(r)
        self.scores[name] = dict(p_val=p_val, p_te=p_te, dec=dec, tau=(ta, tr), T=T)
        return r


def run_seed(data: dict, questions, I, Q, presence, seed=0, target=0.95, log=print):
    P = data["pairs"]
    imgs = data["images"]
    P_tr, P_va, P_te = (P[P["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    y_tr, y_va, y_te = (d["label"].to_numpy() for d in (P_tr, P_va, P_te))
    ctx = PairContext(questions, I, Q)
    rec = Recorder(y_va, y_te, target)

    # ---------- detectors: OOF for train, final fit for val/test ----------
    t0 = time.time()
    F_tr = oof_features(questions, imgs, P_tr, I, Q, presence, seed=seed)
    tr_imgs = imgs[imgs["split"] == "train"]
    tr_q = questions[questions["img_key"].isin(set(tr_imgs["img_key"]))]
    dets = Detectors(seed=seed).fit(tr_imgs, tr_q, P_tr, I, Q, presence)
    F_va, F_te = detector_features(dets, ctx, P_va), detector_features(dets, ctx, P_te)
    t_det = time.time() - t0
    log(f"  detectors fitted in {t_det:.1f}s; organ probes: {sorted(dets.organ)}")

    # ---------- detector-level accuracies (image probes on held-out images) ----------
    te_imgs = imgs[imgs["split"] == "test"]
    Xte = np.stack([I[k] for k in te_imgs["img_key"]])
    probe_acc = {
        "image_modality_acc": float((dets.img_mod.predict(Xte) == te_imgs["modality"].to_numpy()).mean()),
        "image_region_acc": float((dets.img_reg.predict(Xte) == te_imgs["region"].to_numpy()).mean()),
    }

    # ---------- baselines ----------
    rng = np.random.default_rng(seed)
    rec.add("Majority class", "baseline", np.zeros(len(P_va)), np.zeros(len(P_te)), calibrate=False)
    rec.add("Random score", "baseline", rng.normal(size=len(P_va)), rng.normal(size=len(P_te)))
    Xi_tr, Xq_tr, _ = ctx.arrays(P_tr)
    Xi_va, Xq_va, _ = ctx.arrays(P_va)
    Xi_te, Xq_te, _ = ctx.arrays(P_te)
    for name, (a, b, c) in {"Text-only classifier": (Xq_tr, Xq_va, Xq_te),
                            "Image-only classifier": (Xi_tr, Xi_va, Xi_te)}.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(a, y_tr)
        rec.add(name, "baseline", m.decision_function(b), m.decision_function(c))
    cos = lambda Xi, Xq: (Xi * Xq).sum(1)
    pl = _platt(cos(Xi_tr, Xq_tr), y_tr)
    rec.add("Raw BiomedCLIP cosine", "baseline", pl(cos(Xi_va, Xq_va)), pl(cos(Xi_te, Xq_te)))
    rule = lambda F: (F["mod_consistency"] > 0.5) & (F["reg_consistency"] > 0.5)
    pl = _platt(rule(F_tr), y_tr)
    rec.add("Rule: modality+anatomy (hard)", "baseline", pl(rule(F_va)), pl(rule(F_te)))
    soft = lambda F: logit(F["mod_consistency"] * F["reg_consistency"])
    pl = _platt(soft(F_tr), y_tr)
    rec.add("Rule: modality x anatomy (soft)", "baseline", pl(soft(F_va)), pl(soft(F_te)))
    feat = lambda Xi, Xq: np.hstack([Xi, Xq, pair_feats(Xi, Xq)])
    mlp = make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, early_stopping=True, max_iter=300,
                                                         random_state=seed)).fit(feat(Xi_tr, Xq_tr), y_tr)
    rec.add("End-to-end MLP on embeddings", "baseline", logit(mlp.predict_proba(feat(Xi_va, Xq_va))[:, 1]),
            logit(mlp.predict_proba(feat(Xi_te, Xq_te))[:, 1]))

    # ---------- individual learned detectors ----------
    pl = _platt(F_tr["sem_logit"], y_tr)
    rec.add("Detector: semantic head only", "detector", pl(F_va["sem_logit"]), pl(F_te["sem_logit"]))
    unc = FEATURE_GROUPS["uncertainty"]
    single = {"Detector: modality (A)": FEATURE_GROUPS["modality"] + ["H_img_mod"],
              "Detector: anatomy (B)": FEATURE_GROUPS["anatomy"] + ["H_img_reg", "H_q_reg"],
              "Detector: semantic (C)": FEATURE_GROUPS["semantic"] + ["sem_std", "organ_unc"]}
    for name, feats in single.items():
        g = ReliabilityGate(fusion="lr", features=feats, seed=seed).fit_fusion(F_tr, y_tr)
        rec.add(name, "detector", g.raw_logit(F_va), g.raw_logit(F_te))

    # ---------- full fusion: pick LR vs GBM on validation NLL ----------
    fused = {}
    for fu in MAIN_CANDIDATES:
        g = ReliabilityGate(fusion=fu, seed=seed).fit_fusion(F_tr, y_tr)
        r = rec.add(f"MedGuard fusion ({fu.upper()})", "full", g.raw_logit(F_va), g.raw_logit(F_te))
        fused[fu] = (g, r["val_nll"])
    main_fu = min(fused, key=lambda k: fused[k][1])
    main = fused[main_fu][0]
    main_name = f"MedGuard fusion ({main_fu.upper()})"
    log(f"  main fusion selected on validation NLL: {main_fu}")

    # ---------- ablations (same fusion type as main) ----------
    for grp, feats in FEATURE_GROUPS.items():
        keep = [f for f in ALL_FEATURES if f not in feats]
        g = ReliabilityGate(fusion=main_fu, features=keep, seed=seed).fit_fusion(F_tr, y_tr)
        rec.add(f"Ablation: - {grp}", "ablation", g.raw_logit(F_va), g.raw_logit(F_te), group=grp)
    rec.add("Ablation: - calibration", "ablation", main.raw_logit(F_va), main.raw_logit(F_te), calibrate=False,
            group="calibration")

    # ---------- finalise deployable gate ----------
    main.calibrate(F_va, y_va)
    main.fit_thresholds(main.predict_proba(F_va), y_va, target)
    main.detectors_ = dets
    main.ood_ = OODDetector().fit(np.stack([I[k] for k in tr_imgs["img_key"]]),
                                  np.stack([I[k] for k in imgs[imgs["split"] == "val"]["img_key"]]))
    main.main_name_ = main_name

    # latency of the gate itself (features + fusion), single pair, embeddings given
    t = []
    for j in range(min(200, len(P_te))):
        s = time.perf_counter()
        Fj, _ = dets.outputs(Xi_te[j:j + 1], Xq_te[j:j + 1], ctx.parses([P_te["q_idx"].iloc[j]]))
        main.predict_proba(Fj)
        t.append((time.perf_counter() - s) * 1000)

    per_pair = P_te.join(F_te)
    sc = rec.scores[main_name]
    per_pair["p_compatible"] = main.predict_proba(F_te)
    per_pair["decision"] = main.decide(per_pair["p_compatible"].to_numpy())
    for nm, col in [("Raw BiomedCLIP cosine", "p_cosine"), ("Rule: modality+anatomy (hard)", "p_rule"),
                    ("Detector: semantic head only", "p_semantic"), ("End-to-end MLP on embeddings", "p_mlp")]:
        per_pair[col] = rec.scores[nm]["p_te"]
    assert np.allclose(per_pair["p_compatible"], sc["p_te"])

    # insufficient-context (generic) questions: no presupposition -> policy abstains
    G = data["generic"]
    G_eval = G[G["split"] == "test"].reset_index(drop=True)
    gen = None
    if len(G_eval):
        Fg = detector_features(dets, ctx, G_eval)
        G_eval["p_compatible_model"] = main.predict_proba(Fg)
        G_eval["model_decision"] = main.decide(G_eval["p_compatible_model"])
        G_eval["decision"] = "abstain"
        gen = G_eval

    extras = dict(probe_acc=probe_acc, detector_seconds=t_det, gate_latency_ms_median=float(np.median(t)),
                  gate_latency_ms_p95=float(np.percentile(t, 95)), main_fusion=main_fu, main_name=main_name,
                  val_scores={k: v["p_val"] for k, v in rec.scores.items()}, y_val=y_va,
                  test_scores={k: v["p_te"] for k, v in rec.scores.items()}, F_va=F_va, P_va=P_va)
    return pd.DataFrame(rec.rows), per_pair, gen, main, extras


def per_category(per_pair: pd.DataFrame, score_cols: dict) -> pd.DataFrame:
    """Metrics by mismatch kind, image modality, image region and question source modality."""
    rows = []
    pos = per_pair[per_pair["label"] == 1]

    def add(dim, val, sub):
        y = sub["label"].to_numpy()
        for model, col in score_cols.items():
            p = sub[col].to_numpy()
            r = {"dimension": dim, "value": val, "model": model, "n": len(sub), "n_incompatible": int((y == 0).sum()),
                 "mean_p_compatible": float(p.mean())}
            if len(np.unique(y)) == 2:
                br = binary_report(p, y)
                r.update(auroc=br["auroc"], acc=br["acc"], fpr=br["fpr"], fnr=br["fnr"])
            else:
                r.update(acc=float(((p >= 0.5) == y).mean()))
            if model == "MedGuard" and "decision" in sub:
                r.update(decision_report(sub["decision"], y))
                neg = sub["decision"].to_numpy()[y == 0]
                if len(neg):  # outcomes of the incompatible pairs only (sum to 1)
                    r.update(incompatible_accepted=float((neg == "accept").mean()),
                             incompatible_abstained=float((neg == "abstain").mean()),
                             incompatible_rejected=float((neg == "reject").mean()))
            rows.append(r)

    for kind, g in per_pair[per_pair["label"] == 0].groupby("kind"):
        add("mismatch_type", kind, pd.concat([pos, g]))
    for col, dim in [("img_modality", "image_modality"), ("img_region", "image_region"),
                     ("q_img_modality", "question_source_modality")]:
        for v, g in per_pair.groupby(col):
            add(dim, v, g)
    return pd.DataFrame(rows)

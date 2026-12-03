"""Baselines, full model, ablations and error analysis on cached embeddings."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .gate import ALL_FEATURES, FEATURE_GROUPS, ReliabilityGate, pair_feats
from .metrics import binary_report, decision_report


def _xy(pairs, I, Q):
    Xi = np.stack([I[k] for k in pairs["img_key"]])
    Xq = Q[pairs["q_idx"].to_numpy()]
    return Xi, Xq, pairs["label"].to_numpy()


def _platt(s_val, y_val):
    return LogisticRegression().fit(np.asarray(s_val).reshape(-1, 1), y_val)


def run_all(df, I, Q, pairs, seed=0, target=0.95, log=print):
    """pairs: dict split -> pair frame. Returns (results_table, per_pair_test_frame, fitted_gate)."""
    P_tr, P_va, P_te = pairs["train"], pairs["val"], pairs["test"]
    _, _, y_va = _xy(P_va, I, Q)
    _, _, y_te = _xy(P_te, I, Q)
    rows, test_scores = [], {}

    def record(name, p_va, p_te, family):
        tau_a, tau_r = _thresholds(p_va, y_va, target)
        dec = np.where(p_te >= tau_a, "accept", np.where(p_te <= tau_r, "reject", "abstain"))
        r = {"model": name, "family": family, **binary_report(p_te, y_te), **decision_report(dec, y_te),
             "tau_accept": tau_a, "tau_reject": tau_r}
        rows.append(r)
        test_scores[name] = p_te
        log(f"  {name:32s} AUROC={r.get('auroc', float('nan')):.3f}  ECE={r['ece']:.3f}  "
            f"cov={r['coverage']:.2f}  sel_acc={r['selective_accuracy']:.3f}")

    # --- B0: zero-shot cosine similarity, Platt-scaled on val
    cos = lambda P: (np.stack([I[k] for k in P["img_key"]]) * Q[P["q_idx"].to_numpy()]).sum(1)
    pl = _platt(cos(P_va), y_va)
    record("B0 zero-shot cosine", pl.predict_proba(cos(P_va)[:, None])[:, 1],
           pl.predict_proba(cos(P_te)[:, None])[:, 1], "baseline")

    # --- B4: concat-embedding MLP (end-to-end, no explicit detectors)
    Xi, Xq, y_tr = _xy(P_tr, I, Q)
    mlp = make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-3, early_stopping=True,
                                                         max_iter=200, random_state=seed))
    feat = lambda P: np.hstack([*_xy(P, I, Q)[:2], pair_feats(*_xy(P, I, Q)[:2])])
    mlp.fit(feat(P_tr), y_tr)
    record("B4 concat-embedding MLP", mlp.predict_proba(feat(P_va))[:, 1], mlp.predict_proba(feat(P_te))[:, 1],
           "baseline")

    # --- detector-only baselines + full fusion + ablations (one gate fit per feature set)
    configs = [
        ("B1 modality detector only", FEATURE_GROUPS["modality"], "gbm", "baseline"),
        ("B2 anatomy detector only", FEATURE_GROUPS["anatomy"], "gbm", "baseline"),
        ("B3 semantic detector only", FEATURE_GROUPS["semantic"], "gbm", "baseline"),
        ("MedGuard fusion (LR)", ALL_FEATURES, "lr", "full"),
        ("MedGuard fusion (GBM)", ALL_FEATURES, "gbm", "full"),
    ]
    for g in FEATURE_GROUPS:
        configs.append((f"Ablation: - {g}", [f for f in ALL_FEATURES if f not in FEATURE_GROUPS[g]], "gbm", "ablation"))
    configs.append(("Ablation: - entropies", [f for f in ALL_FEATURES if not f.startswith("H_")], "gbm", "ablation"))

    base = ReliabilityGate(fusion="gbm", seed=seed).fit(df, I, Q, P_tr)
    F_va, F_te = base.compute_features(df, I, Q, P_va), base.compute_features(df, I, Q, P_te)
    main_gate = None
    for name, feats, fusion, fam in configs:
        g = ReliabilityGate(fusion=fusion, features=feats, seed=seed)
        g.detectors_ = base.detectors_
        g.fusion_model_ = g._make_fusion().fit(_oof_features(base)[feats], P_tr["label"])
        g.temperature_ = 1.0
        g.calibrate(F_va, y_va)
        record(name, g.predict_proba(F_va), g.predict_proba(F_te), fam)
        if name == "MedGuard fusion (GBM)":
            main_gate = g
            main_gate.fit_thresholds(g.predict_proba(F_va), y_va, target, target)
            # uncalibrated reference for the calibration ablation
            raw = ReliabilityGate(fusion=fusion, features=feats, seed=seed)
            raw.detectors_, raw.fusion_model_, raw.temperature_ = base.detectors_, g.fusion_model_, 1.0
            record("Ablation: no calibration", raw.predict_proba(F_va), raw.predict_proba(F_te), "ablation")

    res = pd.DataFrame(rows)
    per_pair = P_te.copy()
    per_pair = per_pair.join(F_te)
    per_pair["p_reliable"] = test_scores["MedGuard fusion (GBM)"]
    per_pair["decision"] = main_gate.decide(per_pair["p_reliable"].to_numpy())
    return res, per_pair, main_gate


def _oof_features(gate):
    return gate._oof_train_features_


def _thresholds(p, y, target):
    from .gate import choose_thresholds
    return choose_thresholds(p, y, target, target)


def breakdown(per_pair: pd.DataFrame) -> pd.DataFrame:
    """Error analysis by mismatch kind and question specificity."""
    out = []
    for keys, g in per_pair.groupby(["kind", "specific"]):
        y = g["label"].to_numpy()
        d = g["decision"].to_numpy()
        correct = ((d == "accept") & (y == 1)) | ((d == "reject") & (y == 0))
        out.append({"kind": keys[0], "specific": keys[1], "n": len(g),
                    "mean_p_reliable": g["p_reliable"].mean(),
                    "accept": (d == "accept").mean(), "reject": (d == "reject").mean(),
                    "abstain": (d == "abstain").mean(),
                    "decided_correct": correct[d != "abstain"].mean() if (d != "abstain").any() else np.nan})
    return pd.DataFrame(out)

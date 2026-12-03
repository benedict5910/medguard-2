"""Evaluation metrics. Convention: label 1 = compatible, p = P(compatible).
'Positive' detections for FPR/FNR are compatibility predictions: a false positive is an
incompatible pair predicted compatible (the unsafe error)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def ece(p, y, n_bins: int = 10) -> float:
    """Expected calibration error of P(compatible) with equal-width bins on [0, 1]."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability_bins(p, y, n_bins: int = 10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin_lo": bins[b], "bin_hi": bins[b + 1], "n": int(m.sum()),
                     "mean_p": float(p[m].mean()) if m.any() else np.nan,
                     "frac_compatible": float(y[m].mean()) if m.any() else np.nan})
    return rows


def nll(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def risk_coverage(p, y):
    """Selective risk vs coverage, ranking pairs by confidence max(p, 1-p)."""
    p, y = np.asarray(p, float), np.asarray(y)
    conf = np.maximum(p, 1 - p)
    err = ((p >= 0.5).astype(int) != y).astype(float)
    order = np.argsort(-conf, kind="stable")
    n = np.arange(1, len(err) + 1)
    return n / len(err), np.cumsum(err[order]) / n


def aurc(p, y) -> float:
    return float(risk_coverage(p, y)[1].mean())


def binary_report(p, y, thr: float = 0.5) -> dict:
    p, y = np.asarray(p, float), np.asarray(y).astype(int)
    pred = (p >= thr).astype(int)
    out = {"n": int(len(y)), "pos_rate": float(y.mean())}
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        out["auprc_incompatible"] = float(average_precision_score(1 - y, 1 - p))
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                   fpr=float(fp / max(fp + tn, 1)), fnr=float(fn / max(fn + tp, 1)))
        out["macro_f1"] = float(f1_score(y, pred, average="macro", zero_division=0))
    out.update(acc=float((pred == y).mean()), precision=float(precision_score(y, pred, zero_division=0)),
               recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
               ece=ece(p, y), brier=float(brier_score_loss(y, p)), nll=nll(p, y), aurc=aurc(p, y))
    return out


def decision_report(decisions, y) -> dict:
    d, y = np.asarray(decisions), np.asarray(y)
    acc, rej, abst = d == "accept", d == "reject", d == "abstain"
    decided = acc | rej
    correct = (acc & (y == 1)) | (rej & (y == 0))
    return {
        "accept_rate": float(acc.mean()), "reject_rate": float(rej.mean()), "abstain_rate": float(abst.mean()),
        "coverage": float(decided.mean()),
        "selective_accuracy": float(correct[decided].mean()) if decided.any() else float("nan"),
        "accept_precision": float((y[acc] == 1).mean()) if acc.any() else float("nan"),
        "reject_precision": float((y[rej] == 0).mean()) if rej.any() else float("nan"),
        "unsafe_accept_rate": float((acc & (y == 0)).sum() / max((y == 0).sum(), 1)),
        "compatible_rejected_rate": float((rej & (y == 1)).sum() / max((y == 1).sum(), 1)),
    }


def bootstrap_ci(p, y, groups, metrics=("auroc", "acc", "ece", "brier"), n_boot: int = 1000, seed: int = 0,
                 decisions=None):
    """Cluster bootstrap over `groups` (questions), 95% percentile intervals."""
    p, y, groups = np.asarray(p, float), np.asarray(y), np.asarray(groups)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    vals = {m: [] for m in metrics}
    if decisions is not None:
        decisions = np.asarray(decisions)
        for m in ("selective_accuracy", "coverage", "accept_precision", "unsafe_accept_rate"):
            vals[m] = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        r = binary_report(p[idx], y[idx])
        for m in metrics:
            vals[m].append(r[m])
        if decisions is not None:
            dr = decision_report(decisions[idx], y[idx])
            for m in ("selective_accuracy", "coverage", "accept_precision", "unsafe_accept_rate"):
                vals[m].append(dr[m])
    return {m: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for m, v in vals.items() if v}

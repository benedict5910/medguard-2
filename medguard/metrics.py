from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def ece(p, y, n_bins: int = 15) -> float:
    p, y = np.asarray(p), np.asarray(y)
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def nll(p, y) -> float:
    p = np.clip(np.asarray(p), 1e-7, 1 - 1e-7)
    y = np.asarray(y)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def aurc(p, y) -> float:
    """Area under the risk-coverage curve (lower is better), confidence = max(p,1-p)."""
    p, y = np.asarray(p), np.asarray(y)
    conf = np.maximum(p, 1 - p)
    err = ((p >= 0.5).astype(int) != y).astype(float)
    order = np.argsort(-conf)
    risks = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    return float(risks.mean())


def binary_report(p, y) -> dict:
    p, y = np.asarray(p), np.asarray(y)
    out = {"n": int(len(y)), "pos_rate": float(y.mean())}
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc_incompatible"] = float(average_precision_score(1 - y, 1 - p))
    out.update(acc=float(((p >= 0.5) == y).mean()), f1=float(f1_score(y, p >= 0.5, zero_division=0)),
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
    }

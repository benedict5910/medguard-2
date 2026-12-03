"""Uncertainty-aware cross-modal reliability gate.

Detectors (all on frozen BiomedCLIP embeddings, trained on training-split data only):
  A. modality : image probe p(modality | image) x modality presupposed by the question
  B. anatomy  : image probe p(region | image) x regions presupposed by the question
                (+ a learned text probe p(region | question) for paraphrases)
  C. semantic : supervised pair head on [i*t, |i-t|] (bootstrap ensemble -> mean, std),
                raw cosine, and per-organ presence probes p(organ present | image)
Uncertainty features: entropies of the probes, ensemble std, organ-probe variance.
D. Fusion   : logistic regression or gradient boosting on the detector features. The
              training features are out-of-fold: detectors for fold k are fitted on the
              other folds' images and pairs (negatives never cross folds).
E. Calibration (temperature scaling on validation) and a three-way decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data.question_parse import ADJACENT, MODALITIES, ORGANS, REGIONS, Parse, parse_question

FEATURE_GROUPS = {
    "modality": ["mod_mentioned", "mod_consistency"],
    "anatomy": ["reg_mentioned", "reg_consistency", "reg_strict", "reg_learned"],
    "semantic": ["sem_logit", "cosine", "organ_checked", "organ_consistency"],
    "uncertainty": ["H_img_mod", "H_img_reg", "H_q_reg", "sem_std", "organ_unc"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
ORGAN_REGIONS = {name: regs for name, _, regs in ORGANS}


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1)
    return -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def _probe(C: float = 1.0, seed: int = 0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=seed))


def _full_proba(model, X, classes):
    P = np.zeros((len(X), len(classes)))
    pr = model.predict_proba(X)
    for j, c in enumerate(model.classes_):
        P[:, classes.index(c)] = pr[:, j]
    return P


def pair_feats(i_emb: np.ndarray, t_emb: np.ndarray) -> np.ndarray:
    return np.hstack([i_emb * t_emb, np.abs(i_emb - t_emb)])


def organ_labels(imgs: pd.DataFrame, presence: dict) -> pd.DataFrame:
    """Image x organ label matrix: 1 present, 0 absent, NaN unknown. Absence comes from
    SLAKE's explicit 'no' answers or from the image region being anatomically far from
    every region the organ can appear in."""
    out = pd.DataFrame(np.nan, index=imgs["img_key"], columns=list(ORGAN_REGIONS))
    for k, reg in zip(imgs["img_key"], imgs["region"]):
        for o, regs in ORGAN_REGIONS.items():
            near = set(regs) | {a for r in regs for a in ADJACENT[r]}
            if reg not in near:
                out.at[k, o] = 0.0
        for o, v in presence.get(k, {}).items():
            out.at[k, o] = float(v)
    return out


@dataclass
class Detectors:
    seed: int = 0
    n_boot: int = 5
    min_organ_labels: int = 8

    def fit(self, imgs: pd.DataFrame, questions: pd.DataFrame, pairs: pd.DataFrame, I: dict, Q: np.ndarray,
            presence: dict):
        Xi = np.stack([I[k] for k in imgs["img_key"]])
        self.img_mod = _probe(1.0, self.seed).fit(Xi, imgs["modality"])
        self.img_reg = _probe(1.0, self.seed).fit(Xi, imgs["region"])
        # organ presence probes
        L = organ_labels(imgs, presence)
        self.organ = {}
        for o in L.columns:
            y = L[o].dropna()
            if (y == 1).sum() >= self.min_organ_labels and (y == 0).sum() >= self.min_organ_labels:
                self.organ[o] = _probe(0.5, self.seed).fit(np.stack([I[k] for k in y.index]), y.astype(int))
        # question region text probe (paraphrase-robust reading of the question)
        qs = questions[questions["q_regions"].astype(str).str.len() > 0]
        qs = qs[~qs["q_regions"].astype(str).str.contains(r"\|")]
        self.q_reg = _probe(0.5, self.seed).fit(Q[qs["_row"].to_numpy()], qs["q_regions"]) if len(qs) else None
        # semantic compatibility head (bootstrap ensemble over questions)
        Xp = pair_feats(np.stack([I[k] for k in pairs["img_key"]]), Q[pairs["q_idx"].to_numpy()])
        y = pairs["label"].to_numpy()
        rng = np.random.default_rng(self.seed)
        uq = pairs["q_idx"].unique()
        self.sem = []
        for b in range(self.n_boot):
            pick = rng.choice(uq, len(uq), replace=True)
            idx = np.concatenate([np.flatnonzero(pairs["q_idx"].to_numpy() == u) for u in pick])
            self.sem.append(_probe(0.05, self.seed + b).fit(Xp[idx], y[idx]))
        return self

    def outputs(self, Xi: np.ndarray, Xq: np.ndarray, parses: list) -> tuple[pd.DataFrame, dict]:
        n = len(Xi)
        p_im = _full_proba(self.img_mod, Xi, MODALITIES)
        p_ir = _full_proba(self.img_reg, Xi, REGIONS)
        p_qr = _full_proba(self.q_reg, Xq, REGIONS) if self.q_reg is not None else np.full((n, 5), 0.2)
        organ_p = {o: m.predict_proba(Xi)[:, 1] for o, m in self.organ.items()}
        sem = np.stack([m.predict_proba(pair_feats(Xi, Xq))[:, 1] for m in self.sem])
        f = {k: np.zeros(n) for k in ALL_FEATURES}
        organ_min = np.full(n, np.nan)
        for j, p in enumerate(parses):
            if p.modalities:
                f["mod_mentioned"][j] = 1
                f["mod_consistency"][j] = sum(p_im[j, MODALITIES.index(m)] for m in p.modalities)
            else:
                f["mod_consistency"][j] = 1.0
            if p.regions:
                f["reg_mentioned"][j] = 1
                f["reg_consistency"][j] = sum(p_ir[j, REGIONS.index(r)] for r in p.allowed_regions())
                f["reg_strict"][j] = sum(p_ir[j, REGIONS.index(r)] for r in p.regions)
            else:
                f["reg_consistency"][j] = f["reg_strict"][j] = 1.0
            checked = [organ_p[o][j] for o in p.organs if o in organ_p]
            if checked:
                organ_min[j] = min(checked)
        f["reg_learned"] = (p_ir * p_qr).sum(1)
        f["sem_logit"] = logit(sem.mean(0))
        f["cosine"] = (Xi * Xq).sum(1)
        f["organ_checked"] = (~np.isnan(organ_min)).astype(float)
        f["organ_consistency"] = np.where(np.isnan(organ_min), 1.0, organ_min)
        f["H_img_mod"], f["H_img_reg"], f["H_q_reg"] = entropy(p_im), entropy(p_ir), entropy(p_qr)
        f["sem_std"] = sem.std(0)
        f["organ_unc"] = np.where(np.isnan(organ_min), 0.0, organ_min * (1 - np.nan_to_num(organ_min)))
        details = dict(p_img_mod=p_im, p_img_reg=p_ir, p_q_reg=p_qr, sem_prob=sem.mean(0), organ_p=organ_p)
        return pd.DataFrame(f)[ALL_FEATURES], details


class PairContext:
    """Looks up embeddings / parses for pair frames (q_idx, img_key)."""

    def __init__(self, questions: pd.DataFrame, I: dict, Q: np.ndarray):
        self.text = questions.set_index("_row")["question"]
        self.I, self.Q = I, Q
        self._parse = {}

    def parses(self, q_idx):
        out = []
        for i in q_idx:
            if i not in self._parse:
                self._parse[i] = parse_question(self.text[i])
            out.append(self._parse[i])
        return out

    def arrays(self, pairs: pd.DataFrame):
        Xi = np.stack([self.I[k] for k in pairs["img_key"]])
        Xq = self.Q[pairs["q_idx"].to_numpy()]
        return Xi, Xq, self.parses(pairs["q_idx"].tolist())


def detector_features(dets: Detectors, ctx: PairContext, pairs: pd.DataFrame) -> pd.DataFrame:
    Xi, Xq, ps = ctx.arrays(pairs)
    F, _ = dets.outputs(Xi, Xq, ps)
    F.index = pairs.index
    return F


def oof_features(questions, images, pairs_train, I, Q, presence, seed=0):
    """Out-of-fold detector features for the training pairs."""
    ctx = PairContext(questions, I, Q)
    out = []
    for f in sorted(pairs_train["fold"].unique()):
        tr_imgs = images[(images["split"] == "train") & (images["fold"] != f)]
        tr_q = questions[questions["img_key"].isin(set(tr_imgs["img_key"]))]
        tr_p = pairs_train[pairs_train["fold"] != f]
        dets = Detectors(seed=seed).fit(tr_imgs, tr_q, tr_p, I, Q, presence)
        out.append(detector_features(dets, ctx, pairs_train[pairs_train["fold"] == f]))
    return pd.concat(out).loc[pairs_train.index]


@dataclass
class ReliabilityGate:
    fusion: str = "lr"                       # "lr" | "gbm"
    features: list = field(default_factory=lambda: list(ALL_FEATURES))
    seed: int = 0
    temperature_: float = 1.0
    tau_accept_: float = 0.5
    tau_reject_: float = 0.5

    def make_fusion(self):
        if self.fusion == "lr":
            return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=20, l2_regularization=1.0, random_state=self.seed)

    def fit_fusion(self, F_train: pd.DataFrame, y_train):
        self.fusion_model_ = self.make_fusion().fit(F_train[self.features], y_train)
        return self

    def raw_logit(self, F: pd.DataFrame) -> np.ndarray:
        return logit(self.fusion_model_.predict_proba(F[self.features])[:, 1])

    def predict_proba(self, F: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        return sigmoid(self.raw_logit(F) / (self.temperature_ if calibrated else 1.0))

    def calibrate(self, F_val: pd.DataFrame, y_val):
        z, y = self.raw_logit(F_val), np.asarray(y_val)

        def nll(T):
            p = np.clip(sigmoid(z / T), 1e-7, 1 - 1e-7)
            return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        self.temperature_ = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
        return self

    def fit_thresholds(self, p_val, y_val, target=0.95):
        self.tau_accept_, self.tau_reject_ = choose_thresholds(p_val, y_val, target, target)
        self.target_precision_ = target
        return self

    def decide(self, p) -> np.ndarray:
        return decide(p, self.tau_accept_, self.tau_reject_)


def choose_thresholds(p, y, target_accept=0.95, target_reject=0.95, min_n=10):
    """Smallest accept threshold whose validation precision for 'compatible' reaches the
    target and largest reject threshold whose validation precision for 'incompatible'
    does. Uses validation data only. Between them: abstain."""
    p, y = np.asarray(p, float), np.asarray(y)
    cand = np.unique(p)
    tau_a = float(np.nextafter(1.0, 2))          # nothing accepted if the target is unreachable
    for t in cand:
        sel = p >= t
        if sel.sum() >= min_n and y[sel].mean() >= target_accept:
            tau_a = float(t)
            break
    tau_r = -1.0                                 # nothing rejected if unreachable
    for t in cand[::-1]:
        sel = p <= t
        if sel.sum() >= min_n and (1 - y[sel]).mean() >= target_reject:
            tau_r = float(t)
            break
    if tau_r >= tau_a:                           # zones overlap: single cut, no abstention band
        tau_r = tau_a = float((tau_r + tau_a) / 2)
        tau_r = float(np.nextafter(tau_r, -1))
    return tau_a, tau_r


def decide(p, tau_a, tau_r):
    p = np.asarray(p)
    return np.where(p >= tau_a, "accept", np.where(p <= tau_r, "reject", "abstain"))


@dataclass
class OODDetector:
    """Flags images unlike anything in training: max cosine to training images below
    (lowest validation-image score - margin). Validation scans include strata that are
    rare in training, so the margin keeps genuine scans from being refused."""
    margin: float = 0.04

    def fit(self, X_train: np.ndarray, X_val: np.ndarray):
        self.X_ = X_train.astype(np.float32)
        s = self.score(X_val)
        self.threshold_ = float(s.min() - self.margin)
        return self

    def score(self, X):
        return (np.atleast_2d(X) @ self.X_.T).max(1)

    def is_ood(self, X):
        return self.score(X) < self.threshold_


def parse_to_dict(p: Parse) -> dict:
    return {"modalities": sorted(p.modalities), "regions": sorted(p.regions), "organs": sorted(p.organs),
            "existence_check": p.existence, "specific": p.specific}

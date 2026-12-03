"""Uncertainty-aware cross-modal reliability gate.

Detectors (all trained on frozen BiomedCLIP embeddings):
  * image modality probe        p(modality | image)
  * question modality probe     p(modality | question)  (+ lexical cues)
  * image region probe          p(region | image)
  * question region probe       p(region | question)    (+ lexical cues)
  * semantic compatibility head p(compatible | image, question)
Fusion: a small model over detector agreement scores + their entropies.
Train-split features are cross-fitted (out-of-fold) so the fusion model never
sees in-sample detector outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data.question_parse import question_modality, question_region
from .data.slake import MODALITIES, REGIONS

FEATURE_GROUPS = {
    "modality": ["mod_agree", "mod_mentioned", "H_img_mod", "H_q_mod"],
    "anatomy": ["reg_agree", "reg_mentioned", "H_img_reg", "H_q_reg"],
    "semantic": ["sem_logit", "cosine"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1)
    return -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _probe(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def _full_proba(model, X, classes):
    """predict_proba aligned to a fixed class list (missing classes -> 0)."""
    P = np.zeros((len(X), len(classes)))
    pr = model.predict_proba(X)
    for j, c in enumerate(model.classes_):
        P[:, classes.index(c)] = pr[:, j]
    return P


def pair_feats(i_emb: np.ndarray, t_emb: np.ndarray) -> np.ndarray:
    return np.hstack([i_emb * t_emb, np.abs(i_emb - t_emb)])


@dataclass
class ReliabilityGate:
    n_folds: int = 5
    fusion: str = "gbm"          # "gbm" | "lr"
    features: list = field(default_factory=lambda: list(ALL_FEATURES))
    seed: int = 0

    # ---------- detector fitting ----------
    def _fit_detectors(self, img_df, q_df, I, Q, pairs):
        m = {}
        Xi = np.stack([I[k] for k in img_df["img_key"]])
        m["img_mod"] = _probe().fit(Xi, img_df["modality_n"])
        m["img_reg"] = _probe().fit(Xi, img_df["region"])
        Xq = Q[q_df["_row"].to_numpy()]
        m["q_mod"] = _probe(0.5).fit(Xq, q_df["modality_n"])
        m["q_reg"] = _probe(0.5).fit(Xq, q_df["region"])
        Xp = pair_feats(np.stack([I[k] for k in pairs["img_key"]]), Q[pairs["q_idx"].to_numpy()])
        m["sem"] = _probe(0.1).fit(Xp, pairs["label"])
        return m

    def fit(self, df: pd.DataFrame, I: dict, Q: np.ndarray, pairs_train: pd.DataFrame):
        tr = df[df["split"] == "train"]
        img_df = tr.groupby("img_key").first().reset_index()
        self.detectors_ = self._fit_detectors(img_df, tr, I, Q, pairs_train)

        # cross-fitted detector outputs for the fusion model's training data
        q_img = df.set_index("_row")["img_key"]
        groups = pairs_train["q_idx"].map(q_img).to_numpy()
        oof = []
        for k_tr, k_va in GroupKFold(self.n_folds).split(pairs_train, groups=groups):
            p_tr, p_va = pairs_train.iloc[k_tr], pairs_train.iloc[k_va]
            held_imgs = set(groups[k_va])
            tr_f = tr[~tr["img_key"].isin(held_imgs)]
            dets = self._fit_detectors(tr_f.groupby("img_key").first().reset_index(), tr_f, I, Q, p_tr)
            oof.append(self._features(df, I, Q, p_va, dets))
        Ftr = pd.concat(oof).loc[pairs_train.index]
        self._oof_train_features_ = Ftr
        self.fusion_model_ = self._make_fusion().fit(Ftr[self.features], pairs_train["label"])
        self.temperature_ = 1.0
        return self

    def _make_fusion(self):
        if self.fusion == "lr":
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=self.seed)

    # ---------- features ----------
    def detector_outputs(self, i_emb, t_emb, question: str, dets=None):
        """Single-pair detector outputs (used by the API)."""
        dets = dets or self.detectors_
        i, t = i_emb[None], t_emb[None]
        p_qm, mm = self._q_dist(dets["q_mod"], t, [question], MODALITIES, question_modality)
        p_qr, rm = self._q_dist(dets["q_reg"], t, [question], REGIONS, question_region)
        p_im = _full_proba(dets["img_mod"], i, MODALITIES)
        p_ir = _full_proba(dets["img_reg"], i, REGIONS)
        sem = dets["sem"].predict_proba(pair_feats(i, t))[:, 1]
        feats = pd.DataFrame({
            "mod_agree": (p_im * p_qm).sum(1), "mod_mentioned": mm.astype(float),
            "H_img_mod": entropy(p_im), "H_q_mod": entropy(p_qm),
            "reg_agree": (p_ir * p_qr).sum(1), "reg_mentioned": rm.astype(float),
            "H_img_reg": entropy(p_ir), "H_q_reg": entropy(p_qr),
            "sem_logit": logit(sem), "cosine": (i * t).sum(1),
        })
        return {
            "p_img_mod": dict(zip(MODALITIES, p_im[0].round(4).tolist())),
            "p_img_reg": dict(zip(REGIONS, p_ir[0].round(4).tolist())),
            "p_q_mod": dict(zip(MODALITIES, p_qm[0].round(4).tolist())),
            "p_q_reg": dict(zip(REGIONS, p_qr[0].round(4).tolist())),
            "q_mentions_modality": bool(mm[0]), "q_mentions_region": bool(rm[0]),
            "sem_prob": float(sem[0]), "cosine": float(feats["cosine"][0]),
        }, feats

    @staticmethod
    def _q_dist(model, Xq, questions, classes, lex_fn):
        P = _full_proba(model, Xq, classes)
        L = np.stack([lex_fn(q) for q in questions])
        has = L.sum(1, keepdims=True) > 0
        return np.where(has, 0.5 * P + 0.5 * L, P), has[:, 0]

    def _features(self, df, I, Q, pairs, dets=None):
        dets = dets or self.detectors_
        qtext = df.set_index("_row")["question"]
        Xi = np.stack([I[k] for k in pairs["img_key"]])
        Xq = Q[pairs["q_idx"].to_numpy()]
        qs = pairs["q_idx"].map(qtext).tolist()
        p_im = _full_proba(dets["img_mod"], Xi, MODALITIES)
        p_ir = _full_proba(dets["img_reg"], Xi, REGIONS)
        p_qm, mm = self._q_dist(dets["q_mod"], Xq, qs, MODALITIES, question_modality)
        p_qr, rm = self._q_dist(dets["q_reg"], Xq, qs, REGIONS, question_region)
        sem = dets["sem"].predict_proba(pair_feats(Xi, Xq))[:, 1]
        return pd.DataFrame({
            "mod_agree": (p_im * p_qm).sum(1), "mod_mentioned": mm.astype(float),
            "H_img_mod": entropy(p_im), "H_q_mod": entropy(p_qm),
            "reg_agree": (p_ir * p_qr).sum(1), "reg_mentioned": rm.astype(float),
            "H_img_reg": entropy(p_ir), "H_q_reg": entropy(p_qr),
            "sem_logit": logit(sem), "cosine": (Xi * Xq).sum(1),
        }, index=pairs.index)

    def compute_features(self, df, I, Q, pairs):
        return self._features(df, I, Q, pairs)

    # ---------- scoring / calibration ----------
    def raw_logit(self, F: pd.DataFrame) -> np.ndarray:
        return logit(self.fusion_model_.predict_proba(F[self.features])[:, 1])

    def predict_proba(self, F: pd.DataFrame) -> np.ndarray:
        return sigmoid(self.raw_logit(F) / self.temperature_)

    def calibrate(self, F_val: pd.DataFrame, y_val: np.ndarray):
        z = self.raw_logit(F_val)
        y = np.asarray(y_val)

        def nll(T):
            p = np.clip(sigmoid(z / T), 1e-7, 1 - 1e-7)
            return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        self.temperature_ = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
        return self

    def fit_thresholds(self, p_val, y_val, target_accept=0.95, target_reject=0.95):
        self.tau_accept_, self.tau_reject_ = choose_thresholds(p_val, y_val, target_accept, target_reject)
        return self

    def decide(self, p: np.ndarray) -> np.ndarray:
        return decide(p, self.tau_accept_, self.tau_reject_)


def choose_thresholds(p, y, target_accept=0.95, target_reject=0.95):
    p, y = np.asarray(p), np.asarray(y)
    cand = np.unique(np.round(p, 4))
    tau_a = 1.0
    for t in cand:                      # smallest t with precision(compatible | p>=t) >= target
        sel = p >= t
        if sel.sum() >= 5 and y[sel].mean() >= target_accept:
            tau_a = float(t)
            break
    tau_r = 0.0
    for t in cand[::-1]:                # largest t with precision(incompatible | p<=t) >= target
        sel = p <= t
        if sel.sum() >= 5 and (1 - y[sel]).mean() >= target_reject:
            tau_r = float(t)
            break
    if tau_r >= tau_a:                  # regions overlap: collapse to a single cut, no abstention
        tau_r = tau_a = float((tau_r + tau_a) / 2)
    return tau_a, tau_r


def decide(p, tau_a, tau_r):
    p = np.asarray(p)
    return np.where(p >= tau_a, "accept", np.where(p <= tau_r, "reject", "abstain"))

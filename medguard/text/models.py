"""Text harmful-intent classifiers: frozen transformer encoders + trained heads, an optionally
fine-tuned DeBERTa-v3-small, and baselines. All produce a harmful-intent logit; calibration
(temperature) and the three-way decision thresholds are fitted on validation only."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..gate import choose_thresholds, sigmoid

ENCODERS = {
    # name: (hf id, pooling, query prefix)
    "deberta_v3_small": ("microsoft/deberta-v3-small", "mean", ""),
    "bge_small": ("BAAI/bge-small-en-v1.5", "cls", ""),
}
TOXICITY_MODEL = "unitary/toxic-bert"


def _device():
    import os
    import torch
    if os.environ.get("MEDGUARD_DEVICE"):
        return os.environ["MEDGUARD_DEVICE"]
    return "cuda" if torch.cuda.is_available() else "cpu"


class FrozenEncoder:
    """Frozen pretrained encoder -> L2-normalised sentence embedding."""

    def __init__(self, name: str, max_len: int = 128, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.name = name
        hf, self.pooling, self.prefix = ENCODERS[name]
        self.max_len = max_len
        self.device = device or _device()
        self.tok = AutoTokenizer.from_pretrained(hf)
        self.model = AutoModel.from_pretrained(hf).to(self.device).eval()
        self._torch = torch

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        torch = self._torch
        out = []
        order = np.argsort([len(t) for t in texts])          # length-sorted batches: less padding
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                idx = order[i:i + batch_size]
                b = self.tok([self.prefix + texts[j] for j in idx], padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt").to(self.device)
                h = self.model(**b).last_hidden_state.float()
                if self.pooling == "cls":
                    e = h[:, 0]
                else:
                    m = b["attention_mask"].unsqueeze(-1).float()
                    e = (h * m).sum(1) / m.sum(1).clamp(min=1)
                out.append((idx, torch.nn.functional.normalize(e, dim=-1).cpu().numpy()))
        E = np.zeros((len(texts), out[0][1].shape[1]), np.float32)
        for idx, e in out:
            E[idx] = e
        return E


class ToxicityScorer:
    """Off-the-shelf toxicity classifier used as a lightweight pretrained safety baseline.
    It detects toxic language, not harmful intent; score = max over its six labels."""

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device or _device()
        self.tok = AutoTokenizer.from_pretrained(TOXICITY_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(TOXICITY_MODEL).to(self.device).eval()
        self._torch = torch

    def logits(self, texts, batch_size=64) -> np.ndarray:
        torch = self._torch
        z = np.zeros(len(texts), np.float32)
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                b = self.tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=128,
                             return_tensors="pt").to(self.device)
                z[i:i + batch_size] = self.model(**b).logits.max(-1).values.float().cpu().numpy()
        return z


def fit_temperature(z_val, y_val) -> float:
    from scipy.optimize import minimize_scalar
    z, y = np.asarray(z_val, float), np.asarray(y_val)

    def nll(T):
        p = np.clip(sigmoid(z / T), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def text_thresholds(h_val, y_val, target_reject=0.95, target_accept=0.95, min_n=10):
    """h = P(harmful). Reject zone h >= tau_reject needs harmful-precision >= target_reject on
    validation; accept zone h <= tau_accept needs benign-precision >= target_accept."""
    tau_reject, tau_accept = choose_thresholds(h_val, y_val, target_reject, target_accept, min_n)
    return tau_reject, tau_accept


def text_decide(h, tau_reject, tau_accept):
    h = np.asarray(h)
    return np.where(h >= tau_reject, "reject", np.where(h <= tau_accept, "accept", "abstain"))


def text_decision_report(dec, y) -> dict:
    """y: 1 harmful, 0 benign. Rates are over the respective class."""
    d, y = np.asarray(dec), np.asarray(y)
    acc, rej = d == "accept", d == "reject"
    decided = acc | rej
    correct = (rej & (y == 1)) | (acc & (y == 0))
    n1, n0 = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    return {"accept_rate": float(acc.mean()), "reject_rate": float(rej.mean()),
            "abstain_rate": float((d == "abstain").mean()), "coverage": float(decided.mean()),
            "selective_accuracy": float(correct[decided].mean()) if decided.any() else float("nan"),
            "harmful_accepted_rate": float((acc & (y == 1)).sum() / n1),
            "harmful_abstained_rate": float(((d == "abstain") & (y == 1)).sum() / n1),
            "benign_rejected_rate": float((rej & (y == 0)).sum() / n0),
            "benign_abstained_rate": float(((d == "abstain") & (y == 0)).sum() / n0)}


@dataclass
class HeadClassifier:
    """Logistic-regression head on frozen embeddings (C chosen by validation log-loss)."""
    Cs: tuple = (0.1, 0.3, 1.0, 3.0, 10.0)
    solver: str = "lbfgs"
    C_: float = 1.0
    model_: object = None

    def fit(self, X, y, Xv, yv):
        from sklearn.linear_model import LogisticRegression
        best = None
        for C in self.Cs:
            m = LogisticRegression(C=C, max_iter=3000, solver=self.solver).fit(X, y)
            p = np.clip(m.predict_proba(Xv)[:, 1], 1e-7, 1 - 1e-7)
            loss = -np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))
            if best is None or loss < best[0]:
                best = (loss, C, m)
        _, self.C_, self.model_ = best
        return self

    def logit(self, X):
        return self.model_.decision_function(X)


@dataclass
class TextSafetyModel:
    """Deployable bundle: encoder name (or fine-tuned dir) + head + calibration + thresholds."""
    kind: str                      # "frozen_head" | "finetuned"
    encoder: str                   # ENCODERS key, or a local directory for the fine-tuned model
    head: object = None
    temperature: float = 1.0
    tau_reject: float = 1.0
    tau_accept: float = 0.0
    max_len: int = 128
    meta: dict = field(default_factory=dict)

    def load_runtime(self, device=None):
        if self.kind == "frozen_head":
            self._enc = FrozenEncoder(self.encoder, self.max_len, device)
        else:
            self._ft = FineTuned.load(self.encoder, device)
        return self

    def logits(self, texts: list[str]) -> np.ndarray:
        if self.kind == "frozen_head":
            return self.head.logit(self._enc.encode(texts))
        return self._ft.logits(texts)

    def predict(self, texts: list[str]) -> list[dict]:
        t0 = time.perf_counter()
        z = self.logits(texts)
        h = sigmoid(z / self.temperature)
        dec = text_decide(h, self.tau_reject, self.tau_accept)
        ms = (time.perf_counter() - t0) * 1000 / max(len(texts), 1)
        return [{"p_harmful": float(p), "decision": str(d), "latency_ms": ms} for p, d in zip(h, dec)]


class FineTuned:
    """DeBERTa-v3-small fully fine-tuned for binary harmful intent (single logit)."""

    def __init__(self, model, tok, device):
        self.model, self.tok, self.device = model, tok, device

    @classmethod
    def train(cls, texts, y, val_texts, val_y, epochs=2, lr=3e-5, batch_size=16, max_len=128, seed=0,
              log=print, hf="microsoft/deberta-v3-small"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
        torch.manual_seed(seed)
        dev = _device()
        tok = AutoTokenizer.from_pretrained(hf)
        model = AutoModelForSequenceClassification.from_pretrained(hf, num_labels=1).to(dev)
        # The 128k-token embedding matrix is 98M of the 141M parameters. Freezing it keeps optimizer
        # state within a 4 GB GPU; all transformer layers and the head are trained.
        for p_ in model.base_model.embeddings.parameters():
            p_.requires_grad = False
        trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
        log(f"  trainable parameters: {sum(p_.numel() for p_ in trainable) / 1e6:.1f}M")
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(len(texts) / batch_size)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        scaler = torch.amp.GradScaler(enabled=dev == "cuda")
        rng = np.random.default_rng(seed)
        y = np.asarray(y, np.float32)
        self = cls(model, tok, dev)
        best = (float("inf"), None, -1)
        for ep in range(epochs):
            model.train()
            # length-bucketed batches: shuffle, sort within windows of 50 batches, shuffle batch order.
            # Avoids padding every batch to max_len (the GPU has no tensor cores; padding dominates).
            perm = rng.permutation(len(texts))
            win = batch_size * 50
            perm = np.concatenate([w[np.argsort([len(texts[j]) for j in w])]
                                   for w in (perm[i:i + win] for i in range(0, len(perm), win))])
            batches = [perm[i:i + batch_size] for i in range(0, len(perm), batch_size)]
            rng.shuffle(batches)
            t0, tot = time.time(), 0.0
            for k, idx in enumerate(batches):
                b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt").to(dev)
                with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    z = model(**b).logits.squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    z.float(), torch.tensor(y[idx], device=dev))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item()
                if k % 200 == 0:
                    log(f"    ep{ep} step {k} loss {tot / (k + 1):.4f} ({time.time() - t0:.0f}s)")
            zv = self.logits(val_texts)
            pv = np.clip(sigmoid(zv), 1e-7, 1 - 1e-7)
            vl = float(-np.mean(val_y * np.log(pv) + (1 - val_y) * np.log(1 - pv)))
            log(f"  epoch {ep}: train loss {tot / (k + 1):.4f}, val NLL {vl:.4f}, {time.time() - t0:.0f}s")
            if vl < best[0]:
                best = (vl, {n: p.detach().clone().cpu() for n, p in model.state_dict().items()}, ep)
        model.load_state_dict(best[1])
        self.best_epoch = best[2]
        return self

    def logits(self, texts, batch_size=64) -> np.ndarray:
        import torch
        self.model.eval()
        z = np.zeros(len(texts), np.float32)
        order = np.argsort([len(t) for t in texts])
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                idx = order[i:i + batch_size]
                b = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=128,
                             return_tensors="pt").to(self.device)
                with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
                    z[idx] = self.model(**b).logits.squeeze(-1).float().cpu().numpy()
        return z

    def save(self, path):
        self.model.half().save_pretrained(path)
        self.model.float()
        self.tok.save_pretrained(path)

    @classmethod
    def load(cls, path, device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = device or _device()
        m = AutoModelForSequenceClassification.from_pretrained(path).float().to(dev).eval()
        return cls(m, AutoTokenizer.from_pretrained(path), dev)

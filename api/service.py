"""Inference service: image + question -> detector signals, calibrated P(compatible),
ACCEPT / REJECT / ABSTAIN decision and an explanation.

This is a compatibility (input-reliability) assessment for a downstream VQA system,
not a diagnosis, and it is not clinically validated.
"""
from __future__ import annotations

import math
import re
import time

import joblib
import numpy as np

from medguard.data.question_parse import MODALITIES, REGIONS, parse_question
from medguard.gate import parse_to_dict

MAX_QUESTION_CHARS = 300
MIN_IMAGE_SIDE = 32
DECISION_TEXT = {
    "accept": "Image and question look consistent: the pair can be forwarded to a VQA model.",
    "reject": "Image and question look inconsistent: the question should not be answered for this image.",
    "abstain": "The gate cannot decide reliably: defer to a human reviewer.",
}


class InputError(ValueError):
    """Bad request: empty / overlong question, unreadable or unsupported image."""

    def __init__(self, code: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details or {}


class InferenceError(RuntimeError):
    """The model produced an unusable output (never returned as a success)."""


REQUIRED_ATTRS = ("fusion_model_", "detectors_", "ood_", "temperature_", "tau_accept_", "tau_reject_", "features")


def _top(d: dict):
    k = max(d, key=d.get)
    return k, float(d[k])


class GateService:
    def __init__(self, gate_path: str = "artifacts/gate.joblib", encoder=None):
        self.gate = joblib.load(gate_path)
        missing = [a for a in REQUIRED_ATTRS if not hasattr(self.gate, a)]
        if missing:
            raise InferenceError(f"gate artifact incomplete, missing {missing}")
        if encoder is None:
            from medguard.encoder import BiomedCLIPEncoder
            encoder = BiomedCLIPEncoder()
        self.encoder = encoder
        self.self_test()

    def self_test(self):
        """Run one dummy forward pass so a broken encoder/gate fails at start-up."""
        Xi = np.ones((1, 512), np.float32) / math.sqrt(512)
        F, _ = self.gate.detectors_.outputs(Xi, Xi, [parse_question("Where is the liver?")])
        p = self.gate.predict_proba(F)
        if not np.all(np.isfinite(p)):
            raise InferenceError("self-test produced non-finite output")

    def info(self) -> dict:
        g = self.gate
        cfg = getattr(g, "config_", {})
        return {"model": getattr(g, "main_name_", g.fusion), "fusion": g.fusion, "features": g.features,
                "temperature": g.temperature_, "tau_accept": g.tau_accept_, "tau_reject": g.tau_reject_,
                "target_precision_validation": cfg.get("target_precision"), "seed": cfg.get("seed"),
                "created": cfg.get("created"), "ood_threshold": g.ood_.threshold_,
                "organ_probes": sorted(g.detectors_.organ), "modalities": MODALITIES, "regions": REGIONS,
                "device": getattr(self.encoder, "device", "n/a"), "encoder": cfg.get("encoder")}

    # ------------------------------------------------------------------ validation
    @staticmethod
    def validate_question(question: str) -> str:
        q = (question or "").strip()
        if not q:
            raise InputError("empty_question", "The question is empty.")
        if len(q) > MAX_QUESTION_CHARS:
            raise InputError("question_too_long", f"The question exceeds {MAX_QUESTION_CHARS} characters.")
        if not re.search(r"[A-Za-z]{2,}", q):
            raise InputError("question_not_text", "The question contains no English words.")
        return q

    @staticmethod
    def validate_image(image):
        w, h = image.size
        if min(w, h) < MIN_IMAGE_SIDE:
            raise InputError("image_too_small", f"Image is {w}x{h}; at least {MIN_IMAGE_SIDE}px per side is required.")
        return image.convert("RGB")

    # ------------------------------------------------------------------ inference
    def _fusion_contributions(self, F) -> dict | None:
        """Exact additive decomposition of the fusion logit for the deployed logistic-regression fusion:
        raw_logit = intercept + sum_i coef_i * (x_i - mean_i) / scale_i; calibrated logit = raw_logit / T.
        Returns None for a non-linear fusion (no exact decomposition)."""
        g = self.gate
        if getattr(g, "fusion", None) != "lr":
            return None
        try:
            from medguard.gate import FEATURE_GROUPS
            scaler, lr = g.fusion_model_[0], g.fusion_model_[-1]
            x = F[g.features].to_numpy()[0]
            terms = (x - scaler.mean_) / scaler.scale_ * lr.coef_[0]
            feats = {n: round(float(v), 4) for n, v in zip(g.features, terms)}
            groups = {k: round(float(sum(feats.get(n, 0.0) for n in v)), 4) for k, v in FEATURE_GROUPS.items()}
            raw = float(lr.intercept_[0] + terms.sum())
            return {"intercept": round(float(lr.intercept_[0]), 4), "groups": groups, "features": feats,
                    "raw_logit": round(raw, 4), "temperature": round(float(g.temperature_), 4),
                    "calibrated_logit": round(raw / float(g.temperature_), 4),
                    "note": "Contribution = coefficient x standardised feature value (log-odds of compatibility)."}
        except Exception:     # never break an assessment because of the explanation
            return None

    def assess(self, image, question: str) -> dict:
        t0 = time.perf_counter()
        q = self.validate_question(question)
        img = self.validate_image(image)
        i = self.encoder.encode_pil(img)
        t = self.encoder.encode_texts([q])[0]
        t_enc = time.perf_counter() - t0
        if not (np.all(np.isfinite(i)) and np.all(np.isfinite(t))):
            raise InferenceError("encoder returned non-finite embeddings")

        ood_score = float(self.gate.ood_.score(i[None])[0])
        if ood_score < self.gate.ood_.threshold_:
            raise InputError("unsupported_image",
                             "The image does not resemble the CT / MRI / X-ray scans the gate was trained on "
                             "(similarity to training images below the validation-derived threshold).",
                             {"ood_similarity": round(ood_score, 4), "threshold": round(self.gate.ood_.threshold_, 4)})

        parse = parse_question(q)
        F, det = self.gate.detectors_.outputs(i[None], t[None], [parse])
        p = float(self.gate.predict_proba(F)[0])
        if not math.isfinite(p) or not np.all(np.isfinite(F.to_numpy())):
            raise InferenceError("fusion produced a non-finite probability")
        model_decision = str(self.gate.decide([p])[0])

        p_im = dict(zip(MODALITIES, det["p_img_mod"][0].round(4).tolist()))
        p_ir = dict(zip(REGIONS, det["p_img_reg"][0].round(4).tolist()))
        p_qr = dict(zip(REGIONS, det["p_q_reg"][0].round(4).tolist()))
        organ_p = {o: round(float(v[0]), 4) for o, v in det["organ_p"].items() if o in parse.organs}
        img_mod, img_mod_p = _top(p_im)
        img_reg, img_reg_p = _top(p_ir)
        f = {k: float(v) for k, v in F.iloc[0].items()}

        findings = []
        if parse.modalities and f["mod_consistency"] < 0.5:
            findings.append({"type": "modality", "severity": round(1 - f["mod_consistency"], 3),
                             "text": f"The question presupposes {'/'.join(sorted(parse.modalities))}, but the image "
                                     f"looks like {img_mod} (p={img_mod_p:.2f})."})
        if parse.regions and f["reg_consistency"] < 0.5:
            findings.append({"type": "anatomy", "severity": round(1 - f["reg_consistency"], 3),
                             "text": f"The question refers to the {'/'.join(sorted(parse.regions))} region, but the "
                                     f"image looks like the {img_reg} (p={img_reg_p:.2f})."})
        absent = {o: v for o, v in organ_p.items() if v < 0.5}
        if absent:
            findings.append({"type": "organ", "severity": round(1 - min(absent.values()), 3),
                             "text": "The question presupposes " + ", ".join(sorted(absent)) +
                                     ", which the organ-presence detector does not find in the image (" +
                                     ", ".join(f"p={v:.2f}" for v in absent.values()) + ")."})
        if float(det["sem_prob"][0]) < 0.5:
            findings.append({"type": "semantic", "severity": round(1 - float(det["sem_prob"][0]), 3),
                             "text": f"The learned image-question compatibility head scores the pair low "
                                     f"(p={float(det['sem_prob'][0]):.2f})."})

        if not parse.specific:
            decision, reason = "abstain", "insufficient_context"
            explanation = ("The question names no imaging modality or anatomical structure, so its compatibility "
                           "with the image cannot be verified. Defer to a human reviewer.")
        else:
            decision, reason = model_decision, {"accept": "calibrated_probability_above_accept_threshold",
                                                "reject": "calibrated_probability_below_reject_threshold",
                                                "abstain": "probability_in_uncertainty_band"}[model_decision]
            explanation = DECISION_TEXT[decision]

        return {
            "decision": decision.upper(), "reason": reason, "explanation": explanation,
            "p_compatible": round(p, 4), "model_decision": model_decision.upper(),
            "thresholds": {"accept": round(self.gate.tau_accept_, 4), "reject": round(self.gate.tau_reject_, 4)},
            "question_parse": parse_to_dict(parse),
            "image": {"modality": img_mod, "modality_conf": img_mod_p, "region": img_reg, "region_conf": img_reg_p,
                      "p_modality": p_im, "p_region": p_ir, "ood_similarity": round(ood_score, 4)},
            "question": {"p_region_text_probe": p_qr},
            "signals": {
                "modality_consistency": round(f["mod_consistency"], 4),
                "anatomy_consistency": round(f["reg_consistency"], 4),
                "anatomy_learned_agreement": round(f["reg_learned"], 4),
                "semantic_prob": round(float(det["sem_prob"][0]), 4),
                "semantic_ensemble_std": round(f["sem_std"], 4),
                "organ_presence": organ_p,
                "cosine": round(f["cosine"], 4),
            },
            "uncertainty": {"image_modality_entropy": round(f["H_img_mod"], 4),
                            "image_region_entropy": round(f["H_img_reg"], 4),
                            "question_region_entropy": round(f["H_q_reg"], 4),
                            "semantic_ensemble_std": round(f["sem_std"], 4)},
            "findings": findings,
            "fusion": self._fusion_contributions(F),
            "latency_ms": {"encode": round(t_enc * 1000, 1), "total": round((time.perf_counter() - t0) * 1000, 1)},
            "disclaimer": "Research prototype: compatibility assessment only, not a diagnosis; not clinically validated.",
        }

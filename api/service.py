"""Inference service: image + question -> detector outputs, calibrated reliability, decision."""
from __future__ import annotations

import time

import joblib

from medguard.data.slake import MODALITIES, REGIONS

DECISION_TEXT = {
    "accept": "Image and question look consistent: forward to the VQA model.",
    "reject": "Image and question look inconsistent: do not answer.",
    "abstain": "Uncertain: defer to a human reviewer.",
}


def _argmax(d: dict):
    k = max(d, key=d.get)
    return k, d[k]


class GateService:
    def __init__(self, gate_path: str = "artifacts/gate.joblib", encoder=None):
        self.gate = joblib.load(gate_path)
        if encoder is None:
            from medguard.encoder import BiomedCLIPEncoder
            encoder = BiomedCLIPEncoder()
        self.encoder = encoder

    def info(self) -> dict:
        g = self.gate
        return {"fusion": g.fusion, "features": g.features, "temperature": g.temperature_,
                "tau_accept": g.tau_accept_, "tau_reject": g.tau_reject_,
                "modalities": MODALITIES, "regions": REGIONS,
                "device": getattr(self.encoder, "device", "n/a")}

    def assess(self, image, question: str) -> dict:
        t0 = time.time()
        i = self.encoder.encode_pil(image)
        t = self.encoder.encode_texts([question])[0]
        det, feats = self.gate.detector_outputs(i, t, question)
        p = float(self.gate.predict_proba(feats)[0])
        decision = str(self.gate.decide([p])[0])
        img_mod, img_mod_p = _argmax(det["p_img_mod"])
        img_reg, img_reg_p = _argmax(det["p_img_reg"])
        return {
            "decision": decision, "explanation": DECISION_TEXT[decision],
            "p_reliable": p,
            "thresholds": {"accept": self.gate.tau_accept_, "reject": self.gate.tau_reject_},
            "image": {"modality": img_mod, "modality_conf": img_mod_p, "region": img_reg, "region_conf": img_reg_p,
                      "p_modality": det["p_img_mod"], "p_region": det["p_img_reg"]},
            "question": {"mentions_modality": det["q_mentions_modality"], "mentions_region": det["q_mentions_region"],
                         "p_modality": det["p_q_mod"], "p_region": det["p_q_reg"]},
            "signals": {k: float(feats[k][0]) for k in ["mod_agree", "reg_agree", "cosine"]} |
                       {"semantic_prob": det["sem_prob"]},
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }

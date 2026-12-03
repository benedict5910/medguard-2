"""Service-layer test with a stub encoder over the synthetic fixture (no torch needed)."""
import joblib
import numpy as np
from PIL import Image

from api.service import GateService
from medguard.data.pairs import build_pairs
from medguard.data.slake import grouped_split
from medguard.experiments import run_all
from test_pipeline import make_fixture


class StubEncoder:
    device = "stub"

    def __init__(self, img_vec, txt_vec):
        self.i, self.t = img_vec, txt_vec

    def encode_pil(self, image):
        return self.i

    def encode_texts(self, texts):
        return np.stack([self.t] * len(texts))


def test_service_assess(tmp_path):
    df, I, Q = make_fixture()
    df["split"] = grouped_split(df)
    pairs = {s: build_pairs(df, s, seed=i) for i, s in enumerate(["train", "val", "test"])}
    _, per_pair, gate = run_all(df, I, Q, pairs, log=lambda *_: None)
    joblib.dump(gate, tmp_path / "gate.joblib")
    r = per_pair.iloc[0]
    svc = GateService(str(tmp_path / "gate.joblib"), encoder=StubEncoder(I[r.img_key], Q[r.q_idx]))
    q = df.set_index("_row").loc[r.q_idx, "question"]
    out = svc.assess(Image.new("RGB", (8, 8)), q)
    assert out["decision"] in {"accept", "reject", "abstain"}
    assert abs(out["p_reliable"] - r.p_reliable) < 1e-6
    assert set(out["image"]["p_region"]) == {"head", "neck", "chest", "abdomen", "pelvis"}
    assert svc.info()["tau_reject"] <= svc.info()["tau_accept"]

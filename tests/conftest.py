"""Shared SYNTHETIC fixture (random embeddings with planted modality/region structure).
Numbers produced from it are code-path checks, never experimental results."""
import numpy as np
import pandas as pd
import pytest

from medguard.data.question_parse import MODALITIES, REGIONS, parse_question

QT = {
    "head": ["Is the brain healthy?", "Where is the brain tumor?", "What color is the left eye?"],
    "chest": ["Does the lung look normal?", "Is the heart enlarged?", "Where is the pneumonia in the lung?"],
    "abdomen": ["Is the liver abnormal?", "Where is the kidney?", "What color is the spleen?"],
    "pelvis": ["Where is the bladder?", "Where is the rectum?"],
}
GENERIC = ["What modality is used?", "Is this image abnormal?", "Which organ is abnormal?"]
COMBOS = [("CT", "abdomen"), ("CT", "chest"), ("MRI", "head"), ("X-Ray", "chest"), ("CT", "head"),
          ("MRI", "abdomen"), ("CT", "pelvis")]


class StubEncoder:
    """Deterministic encoder: looks the image/question up in fixture embeddings."""
    device = "stub"

    def __init__(self, img_vec, txt_vec):
        self.i, self.t = img_vec, txt_vec

    def encode_pil(self, image):
        return self.i

    def encode_texts(self, texts):
        return np.stack([self.t] * len(texts))


def _fixture(n_img=140, seed=0, d=512):
    rng = np.random.default_rng(seed)
    mod_dir = {m: rng.normal(size=d) for m in MODALITIES}
    reg_dir = {r: rng.normal(size=d) for r in REGIONS}
    rows, I, imgs, presence = [], {}, [], {}
    for k in range(n_img):
        m, r = COMBOS[k % len(COMBOS)]
        key = f"xmlab{k}"
        v = 2 * mod_dir[m] + 2 * reg_dir[r] + 1.0 * rng.normal(size=d)
        I[key] = (v / np.linalg.norm(v)).astype(np.float32)
        imgs.append(dict(img_key=key, img_path=f"{key}.jpg", modality=m, region=r, location=r, n_questions=0))
        if r == "abdomen":
            presence[key] = {"kidney": bool(k % 3), "spleen": bool(k % 2), "liver": True}
        for q in list(QT[r]) + list(rng.choice(GENERIC, 2, replace=False)):
            if r == "abdomen" and ("kidney" in q and not k % 3 or "spleen" in q and not k % 2):
                continue  # do not ask about organs that are absent
            rows.append(dict(img_key=key, modality_n=m, region=r, question=q))
    q = pd.DataFrame(rows)
    q["_row"] = q.index
    ps = q["question"].map(parse_question)
    q["q_modalities"] = ps.map(lambda p: "|".join(sorted(p.modalities)))
    q["q_regions"] = ps.map(lambda p: "|".join(sorted(p.regions)))
    q["q_organs"] = ps.map(lambda p: "|".join(sorted(p.organs)))
    q["specific"] = ps.map(lambda p: p.specific)
    q["own_consistent"] = True
    Q = []
    for _, r in q.iterrows():
        p = parse_question(r["question"])
        v = rng.normal(size=d) + sum(1.5 * reg_dir[x] for x in p.regions)
        Q.append(v / np.linalg.norm(v))
    return q, pd.DataFrame(imgs), presence, I, np.asarray(Q, np.float32)


@pytest.fixture(scope="session")
def fixture_data():
    return _fixture()


@pytest.fixture(scope="session")
def trained(fixture_data):
    """Run the full experiment protocol once on the synthetic fixture."""
    from medguard.data.build import make_dataset
    from medguard.experiments import run_seed
    q, imgs, presence, I, Q = fixture_data
    data = make_dataset(q, imgs, presence, I, seed=0)
    res, per_pair, gen, gate, ex = run_seed(data, q, I, Q, presence, seed=0, log=lambda *_: None)
    return dict(data=data, res=res, per_pair=per_pair, gen=gen, gate=gate, ex=ex)

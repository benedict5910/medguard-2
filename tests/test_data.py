"""Question parsing, labels, splits and pair construction."""
import numpy as np
import pandas as pd
import pytest

from medguard.data.question_parse import ADJACENT, existence_organ, parse_question
from medguard.data.slake import location_to_region, normalise_modality
from medguard.data.splits import assert_no_leakage


def test_label_normalisation():
    assert normalise_modality("CT") == "CT" and normalise_modality("MRI") == "MRI"
    assert normalise_modality("X-Ray") == "X-Ray" and normalise_modality("PET") is None
    assert location_to_region("Chest_heart") == "chest" and location_to_region("Brain_Tissue") == "head"
    assert location_to_region("Pelvic Cavity") == "pelvis" and location_to_region("Unknown") is None


@pytest.mark.parametrize("q,mods,regs,organs", [
    ("Where is the liver?", set(), {"abdomen"}, {"liver"}),
    ("What is the mr weighting in this image?", {"MRI"}, set(), set()),
    ("Is this a T1 weighted or T2 weighted MRI image?", {"MRI"}, set(), set()),
    ("What color does the left femoral head show in the picture?", set(), {"pelvis"}, {"femoral head"}),
    ("Which is bigger in this image, heart or liver?", set(), {"chest", "abdomen"}, {"heart", "liver"}),
    ("Can pneumonia be observed on the lower right lung in this picture?", set(), {"chest"}, {"lung"}),
    ("In this CT, where is the spleen?", {"CT"}, {"abdomen"}, {"spleen"}),
])
def test_presuppositions(q, mods, regs, organs):
    p = parse_question(q)
    assert p.modalities == mods and p.regions == regs and p.organs == organs


@pytest.mark.parametrize("q", ["Does the picture contain liver?", "Is this a CT?", "Is this an MRI scan?",
                               "Is this a study of the chest?", "Do the organs in the image exist in the neck?",
                               "What modality is used to take this image?", "Which organ is abnormal?",
                               "Can cardiomegaly be observed in this picture?"])
def test_existence_and_generic_questions_presuppose_nothing(q):
    assert not parse_question(q).specific


def test_existence_organ_extraction():
    assert existence_organ("Does the picture contain liver?") == "liver"
    assert existence_organ("Does the spleen appear in the image?") == "spleen"
    assert existence_organ("Is/Are there abnormalities in the patient's left lung?") is None
    assert existence_organ("Does the picture contain the organ which has the effect of digesting food?") is None


def test_split_has_no_leakage(trained):
    a = trained["data"]["assign"]
    assert_no_leakage(a)
    assert a.groupby("group")["split"].nunique().max() == 1
    bad = a.copy()
    bad.loc[bad.index[0], "split"] = "test" if bad.loc[bad.index[0], "split"] != "test" else "train"
    bad2 = pd.concat([a, bad.iloc[[0]]])
    with pytest.raises(AssertionError):
        assert_no_leakage(bad2)


def test_pairs_are_balanced_and_defensible(trained, fixture_data):
    _, imgs, presence, _, _ = fixture_data
    P = trained["data"]["pairs"]
    im = imgs.set_index("img_key")
    # every question carries both labels exactly once -> text alone is uninformative
    c = P.groupby("q_idx")["label"].agg(["sum", "size"])
    assert (c["size"] == 2).all() and (c["sum"] == 1).all()
    # negatives stay in their own split / fold
    a = trained["data"]["assign"].set_index("img_key")
    assert (P["img_key"].map(a["split"]) == P["split"]).all()
    for r in P[P["label"] == 0].itertuples():
        p = parse_question(r.question)
        reg = im.at[r.img_key, "region"]
        if r.kind == "anatomy":
            assert reg not in p.allowed_regions()
        elif r.kind == "organ":
            assert reg in p.allowed_regions()
            assert any(presence.get(r.img_key, {}).get(o) is False for o in p.organs)
        elif r.kind == "modality":
            assert im.at[r.img_key, "modality"] not in p.modalities
    assert {"anatomy", "organ"} <= set(P["kind"])


def test_adjacency_symmetric():
    for a, bs in ADJACENT.items():
        for b in bs:
            assert a in ADJACENT[b]

"""Download SLAKE (HF: BoKelvin/SLAKE, CC-BY-4.0), normalise labels, parse question
presuppositions, collect organ-presence evidence and image hashes.

    python scripts/01_prepare_slake.py --root data/slake --out data/processed
Outputs: questions.csv, images.csv, organ_presence.json, prep_report.json
"""
import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from medguard.data.question_parse import parse_question  # noqa: E402
from medguard.data.slake import dhash, load_slake, official_split_overlap, organ_presence  # noqa: E402

HF = "https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/"


def download(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for f in ["train.json", "validation.json", "test.json", "imgs.zip"]:
        if not (root / f).exists() and not (f == "imgs.zip" and (root / "imgs").exists()):
            print("downloading", f)
            urllib.request.urlretrieve(HF + f, root / f)
    if not (root / "imgs").exists():
        with zipfile.ZipFile(root / "imgs.zip") as z:
            for m in z.namelist():  # safe extraction: refuse absolute / parent paths
                if m.startswith("imgs/") and ".." not in m and not m.startswith("/"):
                    z.extract(m, root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/slake")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    download(root)

    df = load_slake(root)
    n0 = len(df)
    ok = df["img_path"].map(lambda p: Path(p).exists()) & df["modality_n"].notna() & df["region"].notna()
    dropped = df[~ok]
    df = df[ok].reset_index(drop=True)
    df["_row"] = df.index

    parses = df["question"].map(parse_question)
    df["q_modalities"] = parses.map(lambda p: "|".join(sorted(p.modalities)))
    df["q_regions"] = parses.map(lambda p: "|".join(sorted(p.regions)))
    df["q_organs"] = parses.map(lambda p: "|".join(sorted(p.organs)))
    df["q_existence"] = parses.map(lambda p: p.existence)
    df["specific"] = parses.map(lambda p: p.specific)
    # a positive pair is only usable if its own image satisfies the question's presuppositions
    df["own_consistent"] = [
        (not p.modalities or m in p.modalities) and (not p.regions or r in p.allowed_regions())
        for p, m, r in zip(parses, df["modality_n"], df["region"])
    ]

    imgs = df.groupby("img_key").agg(img_path=("img_path", "first"), modality=("modality_n", "first"),
                                     region=("region", "first"), location=("location", "first"),
                                     n_questions=("question", "size")).reset_index()
    imgs["dhash"] = imgs["img_path"].map(lambda p: format(dhash(p), "016x"))
    pres = organ_presence(df, root)

    rep = {
        "source": "HuggingFace BoKelvin/SLAKE (CC-BY-4.0), English questions only",
        "english_questions_loaded": int(n0), "dropped_missing_image_or_unmapped_label": int(len(dropped)),
        "questions": int(len(df)), "unique_question_texts": int(df["question"].nunique()),
        "images": int(len(imgs)),
        "images_by_modality": imgs["modality"].value_counts().to_dict(),
        "images_by_region": imgs["region"].value_counts().to_dict(),
        "images_by_modality_region": imgs.groupby(["modality", "region"]).size().rename("n").reset_index()
                                         .to_dict(orient="records"),
        "raw_location_values": df.groupby("img_key")["location"].first().value_counts().to_dict(),
        "official_split_image_overlap": official_split_overlap(df),
        "specific_questions": int(df["specific"].sum()),
        "specific_questions_inconsistent_with_own_image": int((df["specific"] & ~df["own_consistent"]).sum()),
        "questions_presupposing_modality": int((df["q_modalities"] != "").sum()),
        "questions_presupposing_region": int((df["q_regions"] != "").sum()),
        "questions_presupposing_organ": int((df["q_organs"] != "").sum()),
        "organ_presence_labels": {"images_with_labels": len(pres),
                                  "present": sum(v for d in pres.values() for v in d.values()),
                                  "absent": sum(not v for d in pres.values() for v in d.values())},
    }
    bad = df[df["specific"] & ~df["own_consistent"]]
    rep["inconsistent_examples"] = bad[["img_key", "modality_n", "region", "question"]].head(15).to_dict(orient="records")
    df.to_csv(out / "questions.csv", index=False)
    imgs.to_csv(out / "images.csv", index=False)
    (out / "organ_presence.json").write_text(json.dumps(pres, indent=1))
    (out / "prep_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()

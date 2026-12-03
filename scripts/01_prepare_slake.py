"""Download SLAKE, inspect it, build leakage-controlled splits and reliability pairs.

    python scripts/01_prepare_slake.py --root data/slake --out data/processed
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from medguard.data.pairs import build_pairs  # noqa: E402
from medguard.data.slake import assert_no_leakage, grouped_split, load_slake, official_split_overlap  # noqa: E402


def download(root: Path):
    if (root / "train.json").exists() and (root / "imgs").exists():
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id="BoKelvin/SLAKE", repo_type="dataset", local_dir=str(root))
    z = root / "imgs.zip"
    if z.exists() and not (root / "imgs").exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/slake")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--split", choices=["grouped", "official"], default="grouped")
    ap.add_argument("--neg-per-pos", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    download(root)

    df = load_slake(root)
    n0 = len(df)
    missing = ~df["img_path"].map(lambda p: Path(p).exists())
    df = df[~missing & df["modality_n"].notna() & df["region"].notna()].reset_index(drop=True)
    df["_row"] = df.index

    report = {
        "english_questions_loaded": n0,
        "dropped_missing_image_or_unmapped_label": int(n0 - len(df)),
        "questions": len(df), "images": int(df["img_key"].nunique()),
        "modality_counts_by_image": df.groupby("img_key")["modality_n"].first().value_counts().to_dict(),
        "region_counts_by_image": df.groupby("img_key")["region"].first().value_counts().to_dict(),
        "raw_location_values": df["location"].value_counts().to_dict(),
        "official_split_image_overlap": official_split_overlap(df),
        "split_strategy": a.split,
    }
    df["split"] = df["official_split"] if a.split == "official" else grouped_split(df, seed=a.seed)
    assert_no_leakage(df)
    report["split_sizes_questions"] = df["split"].value_counts().to_dict()
    report["split_sizes_images"] = df.groupby("split")["img_key"].nunique().to_dict()

    pairs = pd.concat([build_pairs(df, s, a.neg_per_pos, seed=a.seed + i)
                       for i, s in enumerate(["train", "val", "test"])], ignore_index=True)
    report["pairs"] = pairs.groupby(["split", "kind"]).size().unstack(fill_value=0).to_dict(orient="index")
    report["specific_question_fraction"] = float(df["question"].map(
        __import__("medguard.data.question_parse", fromlist=["is_specific"]).is_specific).mean())

    df.to_csv(out / "questions.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    (out / "data_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print("\nSample rows:\n", df[["img_key", "modality_n", "region", "question", "answer"]].sample(8, random_state=0))


if __name__ == "__main__":
    main()

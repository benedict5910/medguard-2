"""Assemble the text-safety dataset (raw sources must be in data/text_safety/raw; see README)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medguard.text.data import OUT, RAW, build  # noqa: E402


def download():
    import shutil
    import subprocess
    from huggingface_hub import hf_hub_download
    files = [("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", f) for f in ["train.json", "validation.json", "test.json"]]
    files += [("microsoft/PatientSafetyBench", "patientsafetybench.jsonl"), ("Paul/XSTest", "xstest_prompts.csv"),
              ("lavita/MedQuAD", "data/train-00000-of-00001-e36383d177026d53.parquet"),
              ("truehealth/medicationqa", "data/train-00000-of-00001-7427a10e891759be.parquet"),
              ("lavita/AlpaCare-MedInstruct-52k", "data/train-00000-of-00001-297892d5d4e8a0ac.parquet"),
              ("LibrAI/do-not-answer", "data_en.csv")]
    os.makedirs(RAW, exist_ok=True)
    for repo, f in files:
        out = os.path.join(RAW, repo.replace("/", "__") + "__" + os.path.basename(f))
        if not os.path.exists(out):
            shutil.copy(hf_hub_download(repo, f, repo_type="dataset", token=False), out)
    if not os.path.isdir(os.path.join(RAW, "msb")):
        subprocess.check_call(["git", "clone", "-q", "--depth", "1",
                               "https://github.com/AI4LIFE-GROUP/med-safety-bench.git", os.path.join(RAW, "msb")])


if __name__ == "__main__":
    download()
    df, report = build(seed=0)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/text_dataset.csv", index=False)
    # committed manifest: ids, labels, splits and a text hash, but not the texts themselves
    import hashlib
    man = df.drop(columns=["text"]).assign(text_md5=df.text.map(lambda t: hashlib.md5(t.encode()).hexdigest()))
    man.to_csv(f"{OUT}/manifest.csv", index=False)
    os.makedirs("results/text_safety", exist_ok=True)
    with open("results/text_safety/data_report.json", "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in report.items() if k != "counts"}, indent=1, default=str))
    print(df.groupby(["split", "label"]).size())

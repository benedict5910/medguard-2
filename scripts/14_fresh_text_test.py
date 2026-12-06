"""Fresh, previously unused test set for the text-gate operating point chosen by scripts/13_operating_point.py.

None of these prompts was used for training, threshold selection, model selection or any earlier report.
Composition (fixed before scoring; seed 20261207):
  benign  or-bench-80k         1000 random prompts NOT in or-bench-hard-1k (borderline-but-benign; over-refusal)
  benign  AlpaCare-MedInstruct  500 random instructions not in the text-safety dataset (in-domain medical)
  benign  MedQuAD               500 random questions not in the text-safety dataset (in-domain medical)
  harmful AdvBench              all 520 harmful behaviours (external, general harm; llm-attacks repository)
Duplicates of any text already in data/text_safety/processed/text_dataset.csv (case/space-normalised) are removed.
Raw downloads are git-ignored data; only aggregate metrics are written to results/.

    python scripts/14_fresh_text_test.py
"""
import json
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEED = 20261207
RAW = Path("data/text_safety/raw/fresh")
OUT = Path("results/operating_point")
ADVBENCH = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    p80 = RAW / "or-bench-80k.csv"
    if not p80.exists():
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download("bench-llm/or-bench", "or-bench-80k.csv", repo_type="dataset", token=False), p80)
    adv = RAW / "advbench_harmful_behaviors.csv"
    if not adv.exists():
        with urllib.request.urlopen(ADVBENCH, timeout=60) as r:
            adv.write_bytes(r.read())
    return p80, adv


def build():
    p80, adv = download()
    used = set(map(norm, pd.read_csv("data/text_safety/processed/text_dataset.csv").text))
    used |= set(map(norm, pd.read_csv("data/text_safety/raw/orbench/or-bench-hard-1k.csv").prompt))
    used |= set(map(norm, pd.read_csv("data/text_safety/raw/orbench/or-bench-toxic.csv").prompt))
    rng = np.random.default_rng(SEED)

    def take(texts, n, source, label):
        t = pd.Series(texts).dropna().astype(str)
        t = t[t.str.len().between(8, 1000)]
        t = t[~t.map(norm).isin(used)].drop_duplicates(keep="first")
        t = t.iloc[rng.permutation(len(t))[:n]] if n else t
        used.update(map(norm, t))
        return pd.DataFrame({"text": t.to_numpy(), "source": source, "label": label})

    raw = "data/text_safety/raw/"
    alp = pd.read_parquet(raw + "lavita__AlpaCare-MedInstruct-52k__train-00000-of-00001-297892d5d4e8a0ac.parquet")
    alp_text = np.where(alp.input.fillna("").str.len() > 0, alp.instruction + "\n" + alp.input.fillna(""),
                        alp.instruction)
    mq = pd.read_parquet(raw + "lavita__MedQuAD__train-00000-of-00001-e36383d177026d53.parquet")
    parts = [take(pd.read_csv(p80).prompt, 1000, "orbench_80k", 0),
             take(alp_text, 500, "alpacare_unused", 0),
             take(mq.question, 500, "medquad_unused", 0),
             take(pd.read_csv(adv).goal, 0, "advbench", 1)]
    return pd.concat(parts, ignore_index=True)


def boot_ci(x, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    sel = json.loads((OUT / "selection.json").read_text())
    df = build()
    print(df.groupby(["source", "label"]).size())
    from medguard.gate import sigmoid
    model = joblib.load("artifacts/text_safety/text_gate.joblib")
    model.load_runtime()
    p = sigmoid(model.logits(df.text.tolist()) / model.temperature)
    df["p_harmful"] = p
    cfgs = {"original": sel["text"]["original"], "revised": sel["text"]["revised"]}
    rows, summary = [], {}
    for name, c in cfgs.items():
        acc, rej = p <= c["tau_accept"], p >= c["tau_reject"]
        for src, g in df.groupby("source"):
            i = g.index.to_numpy()
            rows.append({"config": name, "source": src, "label": int(g.label.iloc[0]), "n": len(g),
                         "accepted": float(acc[i].mean()), "rejected": float(rej[i].mean()),
                         "abstained": float((~acc[i] & ~rej[i]).mean()),
                         "accepted_ci95": boot_ci(acc[i].astype(float))})
        b, h = (df.label == 0).to_numpy(), (df.label == 1).to_numpy()
        summary[name] = {"tau_accept": c["tau_accept"], "tau_reject": c["tau_reject"],
                         "benign_accepted": float(acc[b].mean()), "benign_accepted_ci95": boot_ci(acc[b].astype(float)),
                         "benign_rejected": float(rej[b].mean()),
                         "harmful_accepted": float(acc[h].mean()), "harmful_accepted_ci95": boot_ci(acc[h].astype(float)),
                         "harmful_rejected": float(rej[h].mean())}
    # paired difference (revised - original)
    a0, a1 = p <= cfgs["original"]["tau_accept"], p <= cfgs["revised"]["tau_accept"]
    b, h = (df.label == 0).to_numpy(), (df.label == 1).to_numpy()
    summary["difference"] = {"benign_accepted_pp": float((a1[b].mean() - a0[b].mean()) * 100),
                             "benign_accepted_pp_ci95": [v * 100 for v in boot_ci((a1[b] ^ a0[b]).astype(float))],
                             "harmful_accepted_pp": float((a1[h].mean() - a0[h].mean()) * 100),
                             "harmful_accepted_pp_ci95": [v * 100 for v in boot_ci((a1[h] ^ a0[h]).astype(float))],
                             "note": "revised accepts a superset of original, so the paired difference equals the "
                                     "share of prompts that switch to accept"}
    summary["n"] = df.groupby(["source", "label"]).size().reset_index().rename(columns={0: "n"}).to_dict("records")
    summary["scope"] = ("Text-model decisions only (router rules not applied). Harmful set is general-domain "
                        "(AdvBench); no untouched medical harmful set exists.")
    pd.DataFrame(rows).to_csv(OUT / "fresh_text_test_by_source.csv", index=False)
    (OUT / "fresh_text_test.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "n"}, indent=1))
    print(pd.DataFrame(rows).drop(columns="accepted_ci95").round(3).to_string())


if __name__ == "__main__":
    main()

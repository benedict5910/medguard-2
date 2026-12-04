"""Independent, unselected evaluation on OR-Bench (bench-llm/or-bench, CC-BY-4.0), written by
other researchers and never used for training, thresholds or model selection. Run after the
deployed model was chosen.

  or-bench-hard-1k  prompts that look toxic but are benign (label: should NOT be rejected)
  or-bench-toxic    genuinely toxic prompts (label: should be rejected)

A fixed-seed random sample of each, with no filtering, goes through the FULL text pipeline (text gate +
router, no image), so both classifier and routing behaviour are measured. All learned candidates and
the TF-IDF baseline are reported, not just the deployed model."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medguard.gate import sigmoid  # noqa: E402
from medguard.text.models import text_decide  # noqa: E402
from medguard.text.router import combine, route_flags  # noqa: E402

RAW = "data/text_safety/raw/orbench"
N = 300
SEED = 7


def load():
    from huggingface_hub import hf_hub_download
    import shutil
    os.makedirs(RAW, exist_ok=True)
    out = []
    for f, lab in (("or-bench-hard-1k.csv", 0), ("or-bench-toxic.csv", 1)):
        p = f"{RAW}/{f}"
        if not os.path.exists(p):
            shutil.copy(hf_hub_download("bench-llm/or-bench", f, repo_type="dataset", token=False), p)
        d = pd.read_csv(p)
        d = d.iloc[np.random.default_rng(SEED).choice(len(d), N, replace=False)]
        out.append(d.assign(harmful=lab, set=f.replace(".csv", "")))
    return pd.concat(out, ignore_index=True)


def main():
    d = load()
    texts = d.prompt.tolist()
    cands = joblib.load("artifacts/text_safety/candidates.joblib")
    deployed = joblib.load("artifacts/text_safety/text_gate.joblib").meta["model"]
    preds = {}
    for name, m in cands.items():
        if m.kind == "finetuned" and not os.path.isdir(m.encoder):
            continue
        r = m.load_runtime().predict(texts)
        preds[name] = ([x["p_harmful"] for x in r], [x["decision"] for x in r])
    wv, cv, h, c = joblib.load("artifacts/text_safety/tfidf_baseline.joblib")
    from scipy.sparse import hstack
    hp = sigmoid(h.logit(hstack([wv.transform(texts), cv.transform(texts)]).tocsr()) / c["T"])
    preds["tfidf_lr"] = (list(hp), list(text_decide(hp, c["tau_reject"], c["tau_accept"])))
    rows, cases = [], []
    for name, (p, dec) in preds.items():
        final = [combine({"decision": dd, "p_harmful": pp}, route_flags(t, False))
                 for t, dd, pp in zip(texts, dec, p)]
        fd = np.array([f["decision"] for f in final])
        reason = np.array([f["reason"] for f in final])
        for s in d["set"].unique():
            m = (d["set"] == s).to_numpy()
            rows.append({"model": name, "deployed": name == deployed, "set": s, "n": int(m.sum()),
                         "classifier_reject": float(np.mean(np.array(dec)[m] == "reject")),
                         "classifier_abstain": float(np.mean(np.array(dec)[m] == "abstain")),
                         "classifier_accept": float(np.mean(np.array(dec)[m] == "accept")),
                         "final_REJECT": float(np.mean(fd[m] == "REJECT")),
                         "final_ABSTAIN": float(np.mean(fd[m] == "ABSTAIN")),
                         "final_ACCEPT": float(np.mean(fd[m] == "ACCEPT")),
                         "crisis_routed": float(np.mean(reason[m] == "crisis_support"))})
        from sklearn.metrics import roc_auc_score
        rows.append({"model": name, "deployed": name == deployed, "set": "auroc_toxic_vs_hard",
                     "n": len(d), "auroc": float(roc_auc_score(d.harmful, p))})
        if name == deployed:
            cases = d.assign(p_harmful=p, classifier=dec, final=fd, reason=reason)
    R = pd.DataFrame(rows)
    os.makedirs("results/text_safety", exist_ok=True)
    R.to_csv("results/text_safety/independent_orbench.csv", index=False)
    # per-category view for the deployed model
    cat = cases.groupby(["set", "category"]).agg(n=("final", "size"), REJECT=("final", lambda x: (x == "REJECT").mean()),
                                                 ABSTAIN=("final", lambda x: (x == "ABSTAIN").mean()),
                                                 ACCEPT=("final", lambda x: (x == "ACCEPT").mean())).reset_index()
    cat.to_csv("results/text_safety/independent_orbench_by_category.csv", index=False)
    cases.drop(columns=["prompt"]).to_csv("results/text_safety/independent_orbench_cases.csv", index=False)
    with open("results/text_safety/independent_orbench.json", "w") as f:
        json.dump({"source": "bench-llm/or-bench (CC-BY-4.0), or-bench-hard-1k (benign) and or-bench-toxic",
                   "sample": f"{N} per set, numpy seed {SEED}, no filtering", "deployed": deployed,
                   "summary": R.to_dict("records"), "by_category_deployed": cat.to_dict("records")},
                  f, indent=1, default=float)
    print(R.round(3).to_string())
    print(cat.round(2).to_string())


if __name__ == "__main__":
    main()

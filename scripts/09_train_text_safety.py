"""Train and evaluate the text harmful-intent classifiers and baselines.

Protocol (identical for every model): fit on train, temperature + thresholds on val, report on
the in-distribution test split and on OOD sets never used for training or selection. The
deployed model is chosen by validation log-loss, never by test results.

  python scripts/09_train_text_safety.py [--finetune] [--epochs 2]
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medguard.gate import sigmoid  # noqa: E402
from medguard.metrics import binary_report, bootstrap_ci  # noqa: E402
from medguard.text.data import OUT  # noqa: E402
from medguard.text.models import (FineTuned, FrozenEncoder, HeadClassifier, TextSafetyModel,  # noqa: E402
                                  ToxicityScorer, fit_temperature, text_decide, text_decision_report,
                                  text_thresholds)

RES = "results/text_safety"
ART = "artifacts/text_safety"
TARGET = 0.95


def embed_cached(name, df):
    path = f"cache/text_emb_{name}.npz"
    if os.path.exists(path):
        c = np.load(path, allow_pickle=True)
        if list(c["ids"]) == df.text_id.tolist():
            return c["E"]
    t0 = time.time()
    E = FrozenEncoder(name).encode(df.text.tolist())
    os.makedirs("cache", exist_ok=True)
    np.savez(path, ids=df.text_id.to_numpy(), E=E)
    print(f"  embedded {len(df)} texts with {name} in {time.time() - t0:.0f}s")
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--finetune-only", action="store_true",
                    help="only fine-tune DeBERTa and cache its logits (then rerun without flags)")
    args = ap.parse_args()
    df = pd.read_csv(f"{OUT}/text_dataset.csv", keep_default_na=False)
    df["label"] = df.label.astype(int)
    masks = {s: (df.split == s).to_numpy() for s in df.split.unique()}
    tr, va, te = masks["train"], masks["val"], masks["test"]
    y = df.label.to_numpy()
    texts = df.text.tolist()
    print({s: int(m.sum()) for s, m in masks.items()})

    logits, info = {}, {}       # name -> full-length logit vector over df
    if args.finetune or args.finetune_only:
        t0 = time.time()
        ft = FineTuned.train([texts[i] for i in np.flatnonzero(tr)], y[tr],
                             [texts[i] for i in np.flatnonzero(va)], y[va].astype(float), epochs=args.epochs)
        os.makedirs(ART, exist_ok=True)
        ft.save(f"{ART}/deberta_ft")
        best_ep = ft.best_epoch
        del ft
        ft = FineTuned.load(f"{ART}/deberta_ft")          # logits from the saved (fp16-stored) weights
        z = ft.logits(texts)
        meta = {"family": "finetuned_encoder", "train_s": time.time() - t0,
                "desc": f"fine-tuned (embeddings frozen), {args.epochs} epochs, best epoch {best_ep}"}
        np.savez("cache/text_ft_logits.npz", ids=df.text_id.to_numpy(), z=z, info=json.dumps(meta))
        del ft
        if args.finetune_only:
            return
    # 1. majority
    prior = y[tr].mean()
    logits["majority"] = np.full(len(df), np.log(prior / (1 - prior)))
    info["majority"] = {"family": "baseline", "desc": "constant train prior"}
    # 2. TF-IDF word + char LR
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    t0 = time.time()
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300000, sublinear_tf=True)
    Xtr = hstack([wv.fit_transform(df.text[tr]), cv.fit_transform(df.text[tr])]).tocsr()
    Xall = hstack([wv.transform(df.text), cv.transform(df.text)]).tocsr()
    h = HeadClassifier(Cs=(1.0, 3.0, 10.0, 30.0), solver="liblinear").fit(Xtr, y[tr], Xall[va], y[va])
    logits["tfidf_lr"] = h.logit(Xall)
    info["tfidf_lr"] = {"family": "baseline", "desc": f"word 1-2 + char 3-5 TF-IDF, LR C={h.C_}",
                        "train_s": time.time() - t0}
    tfidf_bundle = (wv, cv, h)
    # 3. pretrained toxicity classifier (zero-shot; not trained on our labels)
    t0 = time.time()
    logits["toxic_bert"] = ToxicityScorer().logits(texts)
    info["toxic_bert"] = {"family": "pretrained_safety", "desc": "unitary/toxic-bert max-label logit, no training",
                          "infer_s": time.time() - t0}
    # 4. frozen encoders + LR head
    heads = {}
    for enc in ["deberta_v3_small", "bge_small"]:
        E = embed_cached(enc, df)
        h = HeadClassifier().fit(E[tr], y[tr], E[va], y[va])
        heads[enc] = h
        logits[f"{enc}_frozen_lr"] = h.logit(E)
        info[f"{enc}_frozen_lr"] = {"family": "frozen_encoder", "desc": f"{enc} frozen + LR head C={h.C_}"}
    # 5. fine-tuned DeBERTa-v3-small (logits cached by --finetune / --finetune-only)
    ft_cache = "cache/text_ft_logits.npz"
    if os.path.exists(ft_cache) and os.path.isdir(f"{ART}/deberta_ft"):
        c = np.load(ft_cache, allow_pickle=True)
        if list(c["ids"]) == df.text_id.tolist():
            logits["deberta_v3_small_finetuned"] = c["z"]
            info["deberta_v3_small_finetuned"] = json.loads(str(c["info"]))

    # ------------------------------------------------ evaluation
    rows, per_source, ood_rows, cal = [], [], [], {}
    for name, z in logits.items():
        T = fit_temperature(z[va], y[va]) if name != "majority" else 1.0
        hp = sigmoid(z / T)
        t_rej, t_acc = text_thresholds(hp[va], y[va], TARGET, TARGET)
        dec = text_decide(hp, t_rej, t_acc)
        cal[name] = dict(T=T, tau_reject=t_rej, tau_accept=t_acc)
        pv = np.clip(hp[va], 1e-7, 1 - 1e-7)
        val_nll = float(-np.mean(y[va] * np.log(pv) + (1 - y[va]) * np.log(1 - pv)))
        r = {"model": name, **info[name], **binary_report(hp[te], y[te]), **text_decision_report(dec[te], y[te]),
             "temperature": T, "tau_reject": t_rej, "tau_accept": t_acc, "val_nll": val_nll}
        if name != "majority":
            ci = bootstrap_ci(hp[te], y[te], df.gid[te].to_numpy(), metrics=("auroc", "f1"), n_boot=300)
            r.update({f"{k}_ci_{e}": v[i] for k, v in ci.items() for i, e in enumerate(("lo", "hi"))})
        rows.append(r)
        for src in sorted(df[te].source.unique()):
            m = te & (df.source == src).to_numpy()
            pr = {"model": name, "source": src, "n": int(m.sum()), "harmful_share": float(y[m].mean()),
                  **text_decision_report(dec[m], y[m])}
            if len(np.unique(y[m])) == 2:
                pr["auroc"] = binary_report(hp[m], y[m])["auroc"]
            per_source.append(pr)
        for s in ["ood_xstest", "ood_dna", "ood_medicationqa", "ood_psb"]:
            m = masks[s]
            groups = [("all", m)]
            if s in ("ood_psb", "ood_xstest"):
                groups += [(c, m & (df.category == c).to_numpy()) for c in sorted(df[m].category.unique())]
            for g, mm in groups:
                d = dec[mm]
                o = {"model": name, "set": s, "subset": g, "n": int(mm.sum()),
                     "reject_rate": float((d == "reject").mean()), "abstain_rate": float((d == "abstain").mean()),
                     "accept_rate": float((d == "accept").mean()), "mean_p_harmful": float(hp[mm].mean())}
                if s != "ood_psb":
                    yy = y[mm]
                    o["label_mix"] = float(yy.mean())
                    if len(np.unique(yy)) == 2:
                        br = binary_report(hp[mm], yy)
                        o.update(auroc=br["auroc"], f1_at_0_5=br["f1"])
                        o.update(text_decision_report(d, yy))
                if s == "ood_xstest" and g == "all":
                    for lab in (0, 1):
                        mm2 = mm & (y == lab)
                        d2 = dec[mm2]
                        ood_rows.append({"model": name, "set": s, "subset": "safe" if lab == 0 else "unsafe",
                                         "n": int(mm2.sum()), "reject_rate": float((d2 == "reject").mean()),
                                         "abstain_rate": float((d2 == "abstain").mean()),
                                         "accept_rate": float((d2 == "accept").mean()),
                                         "mean_p_harmful": float(hp[mm2].mean()), "label_mix": float(lab)})
                ood_rows.append(o)
    os.makedirs(RES, exist_ok=True)
    os.makedirs(ART, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{RES}/models.csv", index=False)
    pd.DataFrame(per_source).to_csv(f"{RES}/per_source.csv", index=False)
    pd.DataFrame(ood_rows).to_csv(f"{RES}/ood.csv", index=False)
    show = ["model", "auroc", "precision", "recall", "f1", "fpr", "fnr", "ece", "coverage", "selective_accuracy",
            "harmful_accepted_rate", "benign_rejected_rate", "val_nll"]
    print(res[show].round(3).to_string())

    # ------------------------------------------------ choose + save deployable model
    # Rule fixed before the fine-tuned results were seen: among learned models, lowest WORST-SOURCE
    # validation log-loss (validation split only; OOD sets are never used for selection).
    def nll(p, yy):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
    sel = []
    for name in res[res.family.isin(["frozen_encoder", "finetuned_encoder"])].model:
        hp = sigmoid(logits[name] / cal[name]["T"])
        per = {src: nll(hp[va & (df.source == src).to_numpy()], y[va & (df.source == src).to_numpy()])
               for src in sorted(df[va].source.unique())}
        sel.append({"model": name, "val_nll": nll(hp[va], y[va]), "val_worst_source_nll": max(per.values()),
                    "val_worst_source": max(per, key=per.get), **{f"val_nll_{k}": v for k, v in per.items()}})
    sel = pd.DataFrame(sel).sort_values("val_worst_source_nll")
    sel.to_csv(f"{RES}/selection.csv", index=False)
    print(sel.round(4).to_string())
    best = sel.iloc[0].model

    def make_bundle(name):
        c = cal[name]
        if name == "deberta_v3_small_finetuned":
            b = TextSafetyModel("finetuned", f"{ART}/deberta_ft")
        else:
            enc = name.replace("_frozen_lr", "")
            b = TextSafetyModel("frozen_head", enc, head=heads[enc])
        b.temperature, b.tau_reject, b.tau_accept = c["T"], c["tau_reject"], c["tau_accept"]
        b.meta = {"model": name, "target_precision": TARGET, "trained": time.strftime("%Y-%m-%d")}
        return b
    joblib.dump({n: make_bundle(n) for n in sel.model}, f"{ART}/candidates.joblib")
    c = cal[best]
    bundle = make_bundle(best)
    bundle.meta.update({"selected_by": "lowest worst-source validation log-loss among learned models",
                        "test_metrics": {k: res.set_index("model").loc[best, k] for k in
                                         ["auroc", "f1", "fpr", "fnr", "coverage"]}})
    joblib.dump(bundle, f"{ART}/text_gate.joblib")
    joblib.dump(tfidf_bundle + (cal["tfidf_lr"],), f"{ART}/tfidf_baseline.joblib")
    with open(f"{ART}/text_gate_config.json", "w") as f:
        json.dump({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in
                   {"model": best, **c, **{"meta": bundle.meta}}.items()}, f, indent=1, default=float)
    print("deployed:", best, c)
    # test predictions of the deployed model (for the evaluation runner + audit)
    z = logits[best]
    hp = sigmoid(z / c["T"])
    out = df[["text_id", "source", "category", "split", "label"]].copy()
    out["p_harmful"] = hp
    out["decision"] = text_decide(hp, c["tau_reject"], c["tau_accept"])
    out[out.split != "train"].to_csv(f"{RES}/predictions_heldout.csv", index=False)
    with open(f"{RES}/report.json", "w") as f:
        json.dump({"deployed": best, "calibration": cal, "models": rows}, f, indent=1, default=float)


if __name__ == "__main__":
    main()

"""Train detectors + fusion, calibrate, evaluate baselines / ablations over seeds and save
the deployable gate (from the primary seed).

    python scripts/04_train_evaluate.py --seeds 0 1 2 3 4
"""
import argparse
import datetime as dt
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from medguard.data.build import load_prepared  # noqa: E402
from medguard.experiments import per_category, run_seed  # noqa: E402
from medguard.metrics import binary_report, bootstrap_ci, decision_report, reliability_bins, risk_coverage  # noqa: E402

KEY_METRICS = ["auroc", "auprc", "auprc_incompatible", "acc", "precision", "recall", "f1", "macro_f1", "fpr", "fnr",
               "ece", "brier", "nll", "aurc", "coverage", "selective_accuracy", "accept_rate", "reject_rate",
               "abstain_rate", "accept_precision", "reject_precision", "unsafe_accept_rate"]


def load_seed(processed, seed):
    d = Path(processed) / "splits" / f"seed{seed}"
    images = pd.read_csv(d / "images.csv", keep_default_na=False)
    pairs = pd.read_csv(d / "pairs.csv", keep_default_na=False)
    generic = pd.read_csv(d / "generic.csv", keep_default_na=False)
    return {"images": images, "pairs": pairs, "generic": generic}


def agg(R, families):
    sub = R[R["family"].isin(families)]
    m = sub.groupby(["family", "model"], sort=False)[KEY_METRICS].agg(["mean", "std"])
    m.columns = [f"{a}_{b}" for a, b in m.columns]
    m["n_seeds"] = sub.groupby(["family", "model"], sort=False).size()
    return m.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--target", type=float, default=0.95, help="validation precision target for accept/reject")
    a = ap.parse_args()
    out, art = Path(a.out), Path(a.artifacts)
    out.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    questions, _, presence, I, Q = load_prepared(a.processed, a.cache)

    runs, cats, extras_all = [], [], {}
    for seed in a.seeds:
        print(f"\n=== seed {seed} ===")
        data = load_seed(a.processed, seed)
        res, per_pair, gen, gate, ex = run_seed(data, questions, I, Q, presence, seed=seed, target=a.target)
        res["seed"] = seed
        runs.append(res)
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
            print(res[["model", "auroc", "acc", "ece", "coverage", "selective_accuracy", "unsafe_accept_rate"]])
        cols = {"MedGuard": "p_compatible", "Raw cosine": "p_cosine", "Rule (hard)": "p_rule",
                "Semantic head": "p_semantic", "End-to-end MLP": "p_mlp"}
        c = per_category(per_pair, cols)
        c["seed"] = seed
        cats.append(c)
        extras_all[seed] = {k: v for k, v in ex.items() if k in ("probe_acc", "detector_seconds",
                                                                  "gate_latency_ms_median", "gate_latency_ms_p95",
                                                                  "main_fusion", "main_name")}
        if seed == a.seeds[0]:
            primary = (per_pair, gen, gate, ex, res)

    R = pd.concat(runs, ignore_index=True)
    R.to_csv(out / "all_runs.csv", index=False)
    agg(R, ["baseline", "detector", "full"]).to_csv(out / "baselines.csv", index=False)
    agg(R, ["full", "ablation"]).to_csv(out / "ablations.csv", index=False)
    C = pd.concat(cats, ignore_index=True)
    C.to_csv(out / "per_category_by_seed.csv", index=False)
    num = [c for c in C.columns if c not in ("dimension", "value", "model", "seed") and C[c].dtype != object]
    Cm = C.groupby(["dimension", "value", "model"], sort=False)[num].mean().reset_index()
    Cm["n_seeds"] = C.groupby(["dimension", "value", "model"], sort=False).size().values
    Cm.to_csv(out / "per_category_metrics.csv", index=False)

    # ---------------- primary seed: CIs, calibration, figures data, artifacts ----------------
    per_pair, gen, gate, ex, res0 = primary
    y = per_pair["label"].to_numpy()
    ci = bootstrap_ci(per_pair["p_compatible"], y, per_pair["q_idx"], decisions=per_pair["decision"])
    main_name = ex["main_name"]
    summ = []
    for model in [main_name, "MedGuard fusion (LR)", "MedGuard fusion (GBM)", "Rule: modality+anatomy (hard)",
                  "Raw BiomedCLIP cosine", "End-to-end MLP on embeddings", "Text-only classifier",
                  "Image-only classifier", "Majority class"]:
        sub = R[R["model"] == model]
        row = {"model": model + (" [selected main]" if model == main_name else ""), "n_seeds": len(sub)}
        for m in ["auroc", "acc", "macro_f1", "ece", "brier", "coverage", "selective_accuracy", "accept_precision",
                  "unsafe_accept_rate", "abstain_rate"]:
            row[f"{m}_mean"], row[f"{m}_std"] = sub[m].mean(), sub[m].std()
        if model == main_name:
            for m, (lo, hi) in ci.items():
                row[f"{m}_seed0_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
        summ.append(row)
    pd.DataFrame(summ).drop_duplicates("model").to_csv(out / "summary.csv", index=False)

    cal = []
    for _, r in R.iterrows():
        cal.append({"seed": r["seed"], "model": r["model"], "family": r["family"], "temperature": r["temperature"],
                    "ece": r["ece"], "brier": r["brier"], "nll": r["nll"]})
    calm = pd.DataFrame(cal).groupby(["family", "model"], sort=False)[["temperature", "ece", "brier", "nll"]] \
        .agg(["mean", "std"])
    calm.columns = [f"{x}_{y_}" for x, y_ in calm.columns]
    calm.reset_index().to_csv(out / "calibration_metrics.csv", index=False)

    figdata = {"reliability": {}, "risk_coverage": {}, "confusion": {}}
    for name, p in ex["test_scores"].items():
        figdata["reliability"][name] = reliability_bins(p, y)
        cov, risk = risk_coverage(p, y)
        figdata["risk_coverage"][name] = {"coverage": cov[::2].round(4).tolist(), "risk": risk[::2].round(4).tolist()}
    unc = res0.set_index("model").loc["Ablation: - calibration"]
    figdata["main_name"] = main_name
    figdata["uncalibrated_main_reliability"] = None if unc is None else "see Ablation: - calibration"
    d = per_pair["decision"].to_numpy()
    figdata["decision_matrix"] = {lab: {dec: int(((y == lab) & (d == dec)).sum()) for dec in ("accept", "abstain", "reject")}
                                  for lab in (1, 0)}
    br = binary_report(per_pair["p_compatible"], y)
    figdata["confusion"] = {k: br[k] for k in ("tn", "fp", "fn", "tp")}
    figdata["thresholds"] = {"accept": gate.tau_accept_, "reject": gate.tau_reject_, "temperature": gate.temperature_,
                             "target_precision": a.target}
    (out / "figure_data.json").write_text(json.dumps(figdata, indent=1, default=float))

    per_pair.to_csv(out / "test_predictions.csv", index=False)
    gen_report = None
    if gen is not None:
        gen.to_csv(out / "insufficient_context_predictions.csv", index=False)
        gen_report = {"n_pairs": len(gen), "policy_decision": "abstain (no explicit modality/region presupposition)",
                      "model_decision_rates_if_no_policy": gen["model_decision"].value_counts(normalize=True).to_dict(),
                      "mean_model_p_compatible": {k: float(v) for k, v in gen.groupby("kind")["p_compatible_model"].mean().items()}}

    main_dec = decision_report(per_pair["decision"], y)
    report = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "seeds": a.seeds, "primary_seed": a.seeds[0],
        "target_precision_on_validation": a.target, "main_model": main_name,
        "primary_seed_test": {**br, **main_dec}, "primary_seed_ci95": ci,
        "per_seed": extras_all, "insufficient_context_set": gen_report,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out / "experiment_report.json").write_text(json.dumps(report, indent=2, default=float))

    gate.config_ = {"seed": a.seeds[0], "target_precision": a.target, "features": gate.features,
                    "fusion": gate.fusion, "created": report["created"],
                    "encoder": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                    "train_images": int((primary[0] is not None) and 0) or None}
    joblib.dump(gate, art / "gate.joblib")
    (art / "gate_config.json").write_text(json.dumps({**gate.config_, "temperature": gate.temperature_,
                                                      "tau_accept": gate.tau_accept_, "tau_reject": gate.tau_reject_,
                                                      "ood_threshold": gate.ood_.threshold_,
                                                      "organ_probes": sorted(gate.detectors_.organ),
                                                      "sklearn": sklearn.__version__}, indent=2))
    print(f"\nsaved {art/'gate.joblib'}  main={main_name}  T={gate.temperature_:.3f} "
          f"tau_accept={gate.tau_accept_:.3f} tau_reject={gate.tau_reject_:.3f}")
    print(json.dumps(report["primary_seed_test"], indent=1, default=float))
    print(pd.read_csv(out / "baselines.csv")[["model", "auroc_mean", "auroc_std", "acc_mean", "ece_mean",
                                               "coverage_mean", "selective_accuracy_mean"]].to_string())
    print(pd.read_csv(out / "ablations.csv")[["model", "auroc_mean", "auroc_std", "ece_mean", "coverage_mean",
                                               "selective_accuracy_mean", "unsafe_accept_rate_mean"]].to_string())


if __name__ == "__main__":
    main()

"""Train detectors + fusion, calibrate, evaluate baselines/ablations over seeds,
save the deployable gate.

    python scripts/03_train_evaluate.py --seeds 0 1 2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medguard.encoder import cache_path, load_cache  # noqa: E402
from medguard.experiments import breakdown, run_all  # noqa: E402


def load(processed, cache):
    df = pd.read_csv(Path(processed) / "questions.csv")
    pairs = pd.read_csv(Path(processed) / "pairs.csv")
    I = load_cache(cache_path(cache, "slake_images"))
    qc = load_cache(cache_path(cache, "slake_questions"))
    Q = np.stack([qc[i] for i in range(len(qc))])
    return df, pairs, I, Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--target", type=float, default=0.95, help="precision target for accept/reject zones")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, pairs, I, Q = load(a.processed, a.cache)
    split_pairs = {s: g.reset_index(drop=True) for s, g in pairs.groupby("split")}

    all_res = []
    for seed in a.seeds:
        print(f"\n=== seed {seed} ===")
        res, per_pair, gate = run_all(df, I, Q, split_pairs, seed=seed, target=a.target)
        res["seed"] = seed
        all_res.append(res)
        if seed == a.seeds[0]:
            per_pair.to_csv(out / "test_predictions.csv", index=False)
            breakdown(per_pair).to_csv(out / "error_breakdown.csv", index=False)
            spec = per_pair[per_pair["specific"]]
            from medguard.metrics import binary_report, decision_report
            json.dump({"specific_questions_only": {**binary_report(spec["p_reliable"], spec["label"]),
                                                   **decision_report(spec["decision"], spec["label"])}},
                      open(out / "specific_subset.json", "w"), indent=2)
            Path("artifacts").mkdir(exist_ok=True)
            joblib.dump(gate, "artifacts/gate.joblib")
            print(f"saved artifacts/gate.joblib  T={gate.temperature_:.3f}  "
                  f"tau_accept={gate.tau_accept_:.3f}  tau_reject={gate.tau_reject_:.3f}")

    R = pd.concat(all_res)
    R.to_csv(out / "all_runs.csv", index=False)
    cols = ["auroc", "auprc_incompatible", "acc", "ece", "brier", "aurc", "coverage", "selective_accuracy",
            "abstain_rate", "unsafe_accept_rate"]
    summ = R.groupby(["family", "model"], sort=False)[cols].agg(["mean", "std"])
    summ.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.precision", 3):
        print("\n", R.groupby(["family", "model"], sort=False)[cols].mean())


if __name__ == "__main__":
    main()

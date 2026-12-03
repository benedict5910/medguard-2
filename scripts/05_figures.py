"""Static figures from saved experiment outputs (no re-training).

    python scripts/05_figures.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("results")
OUT = R / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b4b4b4", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True})


def hbar(df, metric, title, fname, highlight=("full",), xlim=None):
    df = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(df) + 1.2))
    colors = [BLUE if f in highlight else GRAY for f in df["family"]]
    if xlim:
        ax.set_xlim(*xlim)
    ax.barh(df["model"], df[f"{metric}_mean"], xerr=df[f"{metric}_std"].fillna(0), color=colors, height=0.62,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    for y, (v, sd) in enumerate(zip(df[f"{metric}_mean"], df[f"{metric}_std"].fillna(0))):
        ax.text(v + sd + 0.008 * (ax.get_xlim()[1] - ax.get_xlim()[0]) / 0.6, y, f"{v:.3f}", va="center", fontsize=8,
                color=INK)
    ax.set_xlabel(f"{metric.upper()} on held-out test (mean ± sd over seeds)")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


def main():
    fd = json.loads((R / "figure_data.json").read_text())
    main_name = fd["main_name"]
    b = pd.read_csv(R / "baselines.csv")
    hbar(b, "auroc", "Baselines vs. MedGuard: compatibility AUROC", "baselines_auroc.png", xlim=(0.4, 1.06))
    hbar(b, "selective_accuracy", "Selective accuracy at the validation-chosen thresholds", "baselines_selective_acc.png",
         xlim=(0.4, 1.06))
    a = pd.read_csv(R / "ablations.csv")
    hbar(a, "auroc", "Ablations: AUROC", "ablations_auroc.png", xlim=(0.8, 1.02))
    hbar(a, "ece", "Ablations: expected calibration error (lower is better)", "ablations_ece.png")

    # reliability diagram: main model vs. raw cosine vs. MLP
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=1)
    for name, c, lab in [(main_name, BLUE, "MedGuard (calibrated)"), ("Ablation: - calibration", ORANGE,
                                                                         "MedGuard (uncalibrated)"),
                         ("Raw BiomedCLIP cosine", AQUA, "Raw cosine (Platt+T)")]:
        rb = [r for r in fd["reliability"][name] if r["n"] > 0]
        ax.plot([r["mean_p"] for r in rb], [r["frac_compatible"] for r in rb], marker="o", ms=5, lw=2, color=c,
                label=lab)
    ax.set_xlabel("Predicted P(compatible)")
    ax.set_ylabel("Observed fraction compatible")
    ax.set_title("Reliability diagram (test, seed 0)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "reliability_diagram.png", dpi=150)
    plt.close(fig)

    # risk-coverage
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for name, c, lab in [(main_name, BLUE, "MedGuard"), ("End-to-end MLP on embeddings", ORANGE, "End-to-end MLP"),
                         ("Raw BiomedCLIP cosine", AQUA, "Raw cosine")]:
        rc = fd["risk_coverage"][name]
        ax.plot(rc["coverage"], rc["risk"], lw=2, color=c, label=lab)
    ax.set_xlabel("Coverage (fraction of pairs decided)")
    ax.set_ylabel("Selective risk (error rate)")
    ax.set_title("Risk–coverage (test, seed 0)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png", dpi=150)
    plt.close(fig)

    # confusion matrix at 0.5 and decision matrix at calibrated thresholds
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [2, 3]})
    c = fd["confusion"]
    M = np.array([[c["tp"], c["fn"]], [c["fp"], c["tn"]]])
    D = np.array([[fd["decision_matrix"][k][d] for d in ("accept", "abstain", "reject")] for k in ("1", "0")])
    for ax, mat, xl, title in [(axes[0], M, ["pred. compatible", "pred. incompatible"], "Confusion at p = 0.5"),
                               (axes[1], D, ["ACCEPT", "ABSTAIN", "REJECT"], "Three-way decisions")]:
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() * 1.15)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > mat.max() * 0.6 else INK, fontsize=11)
        ax.set_xticks(range(mat.shape[1]), xl, fontsize=8)
        ax.set_yticks([0, 1], ["compatible", "incompatible"], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # per mismatch type: fraction of incompatible pairs rejected / accepted
    pc = pd.read_csv(R / "per_category_metrics.csv")
    k = pc[(pc["dimension"] == "mismatch_type") & (pc["model"] == "MedGuard")].set_index("value")
    if len(k):
        fig, ax = plt.subplots(figsize=(6, 2.8))
        kinds = list(k.index)
        ax.barh(kinds, k["auroc"], color=BLUE, height=0.55)
        for y, v in enumerate(k["auroc"]):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8)
        ax.set_xlim(0.5, 1.05)
        ax.set_xlabel("AUROC: mismatch type vs. all compatible pairs (mean over seeds)")
        ax.set_title("Detection by mismatch type", loc="left", fontsize=11)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(OUT / "per_mismatch_type.png", dpi=150)
        plt.close(fig)
    print("figures:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

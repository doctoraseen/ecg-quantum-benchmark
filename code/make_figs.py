import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = json.load(open("../results/clean_results_v3c.json"))
M = R["models"]; OUT = "../results/figures"
SUPER = ["AFIB", "GSVT", "SB", "SR"]

# ---------------- Fig 1: accuracy vs trainable parameters (matched subset) ----------------
fig, ax = plt.subplots(figsize=(7.6, 5.2))
col = {"classical": "#1f77b4", "quantum": "#d62728"}
mk  = {"classical": "o", "quantum": "s"}
# plot each parameter-matched model once; label placement tuned to avoid overlap
pts = [("LogReg","classical",(10,10)), ("LinearSVM","classical",(10,-20)),
       ("MLP~38p","classical",(10,6)), ("MLP~55p","classical",(12,6)),
       ("VQC","quantum",(12,10)), ("QCNN","quantum",(12,-6))]
for name, grp, off in pts:
    m = M[name]
    ax.errorbar(m["params"], m["acc"], yerr=m["sd"], fmt=mk[grp], color=col[grp],
                ms=9, capsize=4, elinewidth=1.3, zorder=3)
    ax.annotate(f"{name} {m['acc']:.1f}%", (m["params"], m["acc"]),
                textcoords="offset points", xytext=off, fontsize=8.5, zorder=4)
# reference lines (models without a comparable parameter count), labels kept apart
ax.axhline(M["RandForest"]["acc"], ls="--", c="#2ca02c", lw=1.3, alpha=0.85)
ax.axhline(M["GradBoost"]["acc"], ls=":", c="#2ca02c", lw=1.3, alpha=0.85)
ax.text(0.015, 0.955, f"Ensemble ref.: RandForest {M['RandForest']['acc']:.1f}%, "
        f"GradBoost {M['GradBoost']['acc']:.1f}%", transform=ax.transAxes,
        fontsize=8, color="#2ca02c", va="top")
ax.axhline(M["QSVM"]["acc"], ls="-.", c="#d62728", lw=1.3, alpha=0.85)
ax.text(0.015, M["QSVM"]["acc"]-1.6, f"QSVM {M['QSVM']['acc']:.1f}% (quantum-kernel ref.)",
        transform=ax.get_yaxis_transform(), fontsize=8, color="#d62728")
ax.axhline(R["majority_rate"], ls="--", c="grey", lw=1.1, alpha=0.7)
ax.text(0.015, R["majority_rate"]+0.5, f"majority class {R['majority_rate']:.1f}%",
        transform=ax.get_yaxis_transform(), fontsize=8, color="grey")
ax.set_xscale("log"); ax.set_xlabel("Trainable parameters (log scale)")
ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(35, 96); ax.set_xlim(20, 75)
ax.set_title("Accuracy vs trainable parameters (matched 3,000-record subset, 5 seeds)", fontsize=10)
ax.grid(True, which="both", ls=":", alpha=0.4)
leg = [Line2D([0],[0], marker="o", color="w", markerfacecolor=col["classical"], ms=9, label="classical (feature-based)"),
       Line2D([0],[0], marker="s", color="w", markerfacecolor=col["quantum"], ms=9, label="quantum (VQC / QCNN)")]
ax.legend(handles=leg, loc="center left", fontsize=8.5, framealpha=0.95)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_frontier.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig_frontier.svg", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 2: confusion matrices (LogReg, GradBoost, VQC) ----------------
panels = [("LogReg", 87.3), ("GradBoost", 91.3), ("VQC", 72.7)]
fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.1))
for ax, (name, acc) in zip(axs, panels):
    cm = np.array(R["confusion_headline"][name])
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(SUPER, fontsize=9); ax.set_yticklabels(SUPER, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=9); ax.set_ylabel("True", fontsize=9)
    ax.set_title(f"{name}  (acc {acc:.1f}%)", fontsize=10)
    thr = cm.max()*0.55
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > thr else "black")
fig.suptitle("Confusion matrices on the fixed 600-record test set (rows = true class)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(f"{OUT}/fig_confusion.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig_confusion.svg", bbox_inches="tight"); plt.close(fig)
print("wrote fig_frontier and fig_confusion (png+svg)")
# quick sanity: VQC SR row
print("VQC SR row (true SR):", R["confusion_headline"]["VQC"][3], "-> SR recall", round(55/132,3), "; SR->SB =", 53)

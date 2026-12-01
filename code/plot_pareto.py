import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
Bs = [1024, 2048, 4096, 8192, 16384]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURF)
for ax, (ds, title) in zip(axes, [("c100", "CIFAR-100 (10 tasks)"), ("imr", "ImageNet-R (10 tasks)")]):
    A = json.load(open(f"results/v3_{ds}/_agg.json"))
    ax.set_facecolor(SURF)
    series = [("ufill_base", "Uniform low-rank (plain quant.)", ORANGE, "o"),
              ("drd_base", "Proposal D-RD allocation", YELLOW, "D"),
              ("ufill_qrot", "Uniform + quant.-rotation (ours)", BLUE, "s"),
              ("drd_qrot", "D-RD + quant.-rotation", AQUA, "^")]
    for key, lab, col, mk in series:
        xs = [A[f"{key}_B{B}"]["bytes"] / 1024 for B in Bs]; ys = [A[f"{key}_B{B}"]["lin"] for B in Bs]
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=8, mec=SURF, mew=1.5, label=lab, zorder=3)
    full = A["full"]["lin"]
    ax.axhline(full, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(16.5, full + 0.15, f"full cov. (515 KB/cls) {full:.1f}", color=INK2, fontsize=8, ha="right", va="bottom")
    for key, lab in [("diag", "diag"), ("mean_base", "mean only"), ("shared", "shared cov.")]:
        ax.plot(A[key]["bytes"] / 1024, A[key]["lin"], marker="x", color=INK2, ms=8, mew=1.5, ls="none", zorder=2)
        ax.annotate(f"{lab} {A[key]['lin']:.1f}", (A[key]["bytes"] / 1024, A[key]["lin"]), textcoords="offset points",
                    xytext=(6, -10), fontsize=8, color=INK2)
    ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
    ax.set_xlim(0.45, 18)
    ax.set_xlabel("Storage per class (KB)", color=INK2); ax.set_ylabel("Final accuracy (%)", color=INK2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8); ax.tick_params(colors=INK2)
    for s in ax.spines.values(): s.set_color(GRID)
    lo = min(A["mean_base"]["lin"], A["diag"]["lin"]) - 1; ax.set_ylim(lo, full + 1.2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False, labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Byte–accuracy trade-off of compressed class statistics (frozen CLIP ViT-B/16, linear head, mean of 3 seeds)",
             color=INK, fontsize=10, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("figs/pareto_frozen.png", dpi=160, facecolor=SURF)

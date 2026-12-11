"""Convergence figures of the JBCS manuscript (conv_main.png, conv_appendix.png).

Usage: python paper/scripts/jbcs_convergence.py RESULTS_DIR OUT_DIR

Each run's history gives the best fitness after each evaluation that consumed
budget (cache hits excluded). Methods that stop before 300 evaluations keep
their last value; curves are the mean over seeds; Default is a horizontal line.
Colour = search engine, dashed = feature mask searched jointly.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B = 300
STY = {
 "default":             dict(label="Default (no search)", color="#000000", ls=":",  lw=1.0),
 "grid_search":         dict(label="Grid",                color="#a6a6a6", ls="-",  lw=1.0),
 "sequential_fs_hpo":   dict(label="Sequential",          color="#a6761d", ls="-",  lw=1.0),
 "random_search":       dict(label="Random search (RS)",  color="#6e6e6e", ls="-",  lw=1.2),
 "random_search_joint": dict(label="Joint RS (RS-J)",     color="#6e6e6e", ls="--", lw=1.2),
 "tpe":                 dict(label="TPE",                 color="#2166ac", ls="-",  lw=1.4),
 "tpe_joint":           dict(label="TPE-J",               color="#2166ac", ls="--", lw=1.4),
 "ga_pso":              dict(label="GA-PSO",              color="#1b7837", ls="--", lw=1.6),
}
NAMES = {"adult": "Adult", "blood-transfusion-service-center": "blood-transfusion",
         "breast_cancer": "breast_cancer", "climate-model-simulation-crashes": "climate-crashes",
         "credit-card-fraud": "credit-card-fraud", "credit-g": "credit-g", "kc1": "kc1",
         "phoneme": "phoneme", "qsar-biodeg": "qsar-biodeg", "spambase": "spambase"}


def curve(results, ds, m):
    cs = []
    for f in sorted(results.glob(f"{ds}__cash__{m}__seed*.json")):
        y = np.full(B, np.nan)
        for e in json.loads(f.read_text())["history"]:
            y[e["evaluation"] - 1] = e["best_so_far"]
        last = np.nan
        for i in range(B):
            if np.isnan(y[i]):
                y[i] = last
            else:
                last = y[i]
        cs.append(y)
    return np.mean(cs, axis=0)


def panel(results, ax, ds, ylabel):
    x = np.arange(1, B + 1)
    lo, hi = [], []
    for m, st in STY.items():
        y = curve(results, ds, m)
        if m == "default":
            ax.axhline(y[0], color=st["color"], ls=st["ls"], lw=st["lw"]); lo.append(y[0])
        else:
            ax.plot(x, y, color=st["color"], ls=st["ls"], lw=st["lw"])
            lo.append(np.nanmin(y[9:])); hi.append(np.nanmax(y))
    f, t = min(lo), max(hi)
    ax.set_ylim(f - 0.04 * (t - f), t + 0.06 * (t - f)); ax.set_xlim(0, B)
    ax.set_xticks([0, 100, 200, 300]); ax.set_title(NAMES[ds], loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    if ylabel:
        ax.set_ylabel("Best fitness so far")


def main(results, out):
    results, out = Path(results), Path(out)
    plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
    handles = [Line2D([], [], color=s["color"], ls=s["ls"], lw=s["lw"]) for s in STY.values()]
    labels = [s["label"] for s in STY.values()]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, ds in zip(axs, ["breast_cancer", "spambase"]):
        panel(results, ax, ds, ax is axs[0]); ax.set_xlabel("Evaluations consumed")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig(out / "conv_main.png", dpi=400, bbox_inches="tight")
    rest = ["adult", "blood-transfusion-service-center", "climate-model-simulation-crashes", "credit-card-fraud",
            "credit-g", "kc1", "phoneme", "qsar-biodeg"]
    fig, axs = plt.subplots(4, 2, figsize=(7.2, 8.6))
    for i, (ax, ds) in enumerate(zip(axs.flat, rest)):
        panel(results, ax, ds, i % 2 == 0)
        if i >= 6:
            ax.set_xlabel("Evaluations consumed")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005), frameon=False)
    fig.tight_layout(rect=(0, 0.055, 1, 1)); fig.savefig(out / "conv_appendix.png", dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Charts for the improved Q51 experiment, from results/target4.json and results/target3.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
INK, MUTED, GRID = "#1d2b36", "#5b6b76", "#e3e8ec"
MAIN, BASE, ALT = "#2a6f97", "#9aa5ad", "#c97b2a"


def ladder(target, title, destination):
    payload = json.loads((RESULTS / f"{target}.json").read_text())
    steps = payload["steps"]
    names = [f"{s['id']}  {s['name']}" for s in steps]
    test = np.array([s["test"]["macro_f1"] for s in steps])
    cv = np.array([s["cv"]["selected"]["mean_macro_f1"] for s in steps])
    colours = [BASE if s["id"] == "S0" else ALT if s["id"][0] in "RX" else MAIN for s in steps]
    y = np.arange(len(steps))[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(steps) + 1.6), facecolor="white")
    ax.barh(y, test, color=colours, height=0.62)
    ax.scatter(cv, y, color=INK, s=14, zorder=3, label="Cross-validated (training folds)")
    for yi, value in zip(y, test):
        ax.text(value + 0.004, yi, f"{value:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, names, fontsize=8.5, color=INK)
    ax.set_xlim(0, max(test.max(), cv.max()) * 1.15)
    ax.set_xlabel("Macro-F1 on the 19,341 held-out respondents (bars)", fontsize=9, color=MUTED)
    ax.axvline(test[0], color=BASE, linewidth=1, linestyle="--")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.02, 0.005, "Grey: Matthias's model. Blue: improvements kept in logistic regression. "
             "Orange: reference or sensitivity only.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def confusion_pair(target, best, destination):
    payload = json.loads((RESULTS / f"{target}.json").read_text())
    steps = {s["id"]: s for s in payload["steps"]}
    labels = payload["classes"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), facecolor="white")
    for ax, key in zip(axes, ["S0", best]):
        matrix = np.array(steps[key]["confusion_actual_by_predicted"])
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, f"{matrix[i, j]:,}\n{rates[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if rates[i, j] > 0.6 else INK)
        ax.set_xticks(range(len(labels)), labels, fontsize=8, rotation=15)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)
        ax.set_title(f"{key}: {steps[key]['name']}\nmacro-F1 {steps[key]['test']['macro_f1']:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(destination, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    best = dict(arg.split("=") for arg in sys.argv[1:]) or {"target4": "S5", "target3": "S5"}
    ladder("target4", "Four answers: what each change adds", RESULTS / "ladder_target4.png")
    ladder("target3", "Three answers: what each change adds", RESULTS / "ladder_target3.png")
    confusion_pair("target4", best["target4"], RESULTS / "confusion_target4.png")
    confusion_pair("target3", best["target3"], RESULTS / "confusion_target3.png")
    print("Saved charts to", RESULTS)

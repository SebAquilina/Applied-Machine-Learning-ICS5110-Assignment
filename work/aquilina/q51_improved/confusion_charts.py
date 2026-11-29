"""Confusion matrices for every model and target, in the style of Matthias's charts.

Writes results/confusion/<target>_<step>.png for every step, plus one overview grid
per target (results/confusion/overview_<target>.png). Reads only the aggregate
confusion matrices in results/*.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "confusion"
TARGETS = {"target4": "four answers", "target3": "three answers",
           "binary_any": "any shortage vs never", "binary_recurring": "sometimes or often vs rarely or never"}
INK, MUTED = "#1f3442", "#3d5260"
PALETTE = LinearSegmentedColormap.from_list("q51", ["#eef7ec", "#a9d8b8", "#5fb0b4", "#2c6fa8"])
ORDER = ["S0", "S1", "S2", "S3", "S4", "S5", "R2-1", "R2-2", "R2-3", "H1", "O1", "O2", "G1", "R1", "R2", "X1"]


def steps_for(target):
    found = {}
    for prefix in ("", "round2_"):
        path = RESULTS / f"{prefix}{target}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        for step in payload["steps"]:
            if prefix and step["id"] == "S0":
                continue  # identical to round 1 S0
            found[step["id"]] = (payload["classes"], step)
    return [(sid, *found[sid]) for sid in ORDER if sid in found]


def wrap(label):
    return label.replace(" or ", "\nor ") if len(label) > 10 else label


def draw(ax, matrix, labels, size=10.5):
    matrix = np.asarray(matrix)
    rates = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(rates, cmap=PALETTE, vmin=0, vmax=0.9, aspect="auto")
    for i, j in np.ndindex(matrix.shape):
        dark = rates[i, j] > 0.6
        ax.text(j, i, f"{matrix[i, j]:,}\n{rates[i, j]:.1%}", ha="center", va="center", fontsize=size,
                color="white" if dark else INK, fontweight="bold" if i == j else "normal", linespacing=1.15)
    for edge in np.arange(0.5, len(labels) - 0.5):
        ax.axhline(edge, color="white", linewidth=2)
        ax.axvline(edge, color="white", linewidth=2)
    ax.set_xticks(range(len(labels)), [wrap(l) for l in labels], fontsize=size - 0.5, color=INK)
    ax.set_yticks(range(len(labels)), [wrap(l) for l in labels], fontsize=size - 0.5, color=INK)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def single(target, sid, labels, step):
    fig = plt.figure(figsize=(8.4, 5.6), facecolor="white")
    fig.text(0.06, 0.95, "Which food-shortage answers did the model recognise?", fontsize=15,
             fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.885, f"{sid}: {step['name']}  ·  target: {TARGETS[target]}", fontsize=9.5, color=MUTED, va="top")
    fig.text(0.06, 0.845, f"Read across each reported answer. Test macro-F1 {step['test']['macro_f1']:.3f}, "
             f"accuracy {step['test']['accuracy']:.1%}.", fontsize=9.5, color=MUTED, va="top")
    ax = fig.add_axes([0.25, 0.17, 0.7, 0.6])
    draw(ax, step["confusion_actual_by_predicted"], labels)
    ax.set_xlabel("Predicted answer", fontsize=10, fontweight="bold", color=INK, labelpad=8)
    ax.set_ylabel("Reported answer", fontsize=10, fontweight="bold", color=INK, labelpad=8)
    fig.text(0.06, 0.03, "World Values Survey Wave 7  ·  19,341 test respondents  ·  Unweighted results",
             fontsize=8.5, color=MUTED)
    fig.savefig(OUT / f"{target}_{sid}.png", dpi=200, facecolor="white")
    plt.close(fig)


def overview(target, items):
    cols = 4
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.0 * rows + 0.9), facecolor="white")
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    for ax, (sid, labels, step) in zip(axes.flat, items):
        draw(ax, step["confusion_actual_by_predicted"], labels, size=8 if len(labels) > 2 else 9.5)
        ax.set_title(f"{sid}  {step['name']}\nmacro-F1 {step['test']['macro_f1']:.3f}", fontsize=9, color=INK)
    fig.suptitle(f"Confusion matrices, every model: {TARGETS[target]}  "
                 "(rows = reported answer, columns = predicted; % of each row)",
                 fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f"overview_{target}.png", dpi=150, facecolor="white")
    plt.close(fig)


def best_three(sid="R2-2"):
    """The recommended model on four, three and two answers, side by side, with its tuned settings."""
    panels = [("target4", "Four answers"), ("target3", "Three answers"), ("binary_any", "Two answers: any shortage vs never")]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.6), facecolor="white", gridspec_kw={"width_ratios": [4, 3, 2.2]})
    for ax, (target, title) in zip(axes, panels):
        labels, step = next((l, s) for i, l, s in steps_for(target) if i == sid)
        draw(ax, step["confusion_actual_by_predicted"], labels, size=10 if len(labels) > 3 else 11)
        params = step["cv"]["selected"]["params"]
        mult = step["cv"].get("multipliers")
        rule = "" if not mult or all(abs(m - 1) < 1e-9 for m in mult) else \
            "\nclass multipliers " + ", ".join(f"{m:.2f}" for m in mult)
        ax.set_title(f"{title}\nmacro-F1 {step['test']['macro_f1']:.3f} · accuracy {step['test']['accuracy']:.1%}\n"
                     f"C = {params['C']}, class-weight strength {params['strength']}{rule}",
                     fontsize=10.5, color=INK, pad=10)
        ax.set_xlabel("Predicted answer", fontsize=10, fontweight="bold", color=INK)
    axes[0].set_ylabel("Reported answer", fontsize=10, fontweight="bold", color=INK)
    fig.suptitle("Which food-shortage answers did the best model recognise?", x=0.01, ha="left",
                 fontsize=16, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, "Recommended logistic regression (R2-2): Matthias's 18 inputs + 9 survey items + country + region "
             "and town size + economic worries and neighbourhood security. Settings chosen on training folds only. "
             "Read across each reported answer.", fontsize=9.5, color=MUTED)
    fig.text(0.01, 0.015, "World Values Survey Wave 7  ·  19,341 test respondents  ·  Unweighted results  ·  "
             "macro-F1 is not comparable across panels", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(OUT / "best_three_targets.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for target in TARGETS:
        items = steps_for(target)
        for sid, labels, step in items:
            single(target, sid, labels, step)
        overview(target, items)
        print(target, len(items), "models")
    best_three()

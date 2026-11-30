"""Presentation figures using aggregate counts and scores only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

from clean import LABELS

INK = "#173647"
MUTED = "#475e68"
TEAL = "#107873"
OCHRE = "#ad5520"
GRID = "#d6e0df"
SHORT = ["Never", "Rarely", "Sometimes\nor often"]


def canvas(title, subtitle):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=.22, right=.96, top=.77, bottom=.18)
    fig.text(.065, .94, title, fontsize=19, color=INK, weight="bold", va="top")
    fig.text(.065, .85, subtitle, fontsize=11, color=MUTED, va="top")
    ax.tick_params(length=0, labelsize=11, colors=INK)
    ax.spines[:].set_visible(False)
    return fig, ax


def save(fig, directory, name, footer):
    fig.text(.065, .035, footer, fontsize=9, color=MUTED)
    fig.savefig(directory / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def make_figures(out, counts, result):
    fig, ax = canvas("How often did households report going without food?",
                     "World Values Survey Wave 7  ·  Q51  ·  Previous 12 months")
    for i, row in counts.iterrows():
        ax.barh(i, row.share, height=.56, color=[MUTED, "#57998f", TEAL][i])
        ax.text(row.share + .015, i, f"{row.share:.1%}   ({row.total:,})", va="center", color=INK, size=12)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlim(0, .96)
    ax.set_xticks([])
    ax.invert_yaxis()
    save(fig, out, "class_distribution",
         f"Unweighted responses across 66 survey samples. Base: {counts.total.sum():,} valid answers. 516 missing Q51 responses excluded.")

    matrix = np.asarray(result["confusion_actual_by_predicted"])
    rates = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = canvas("Where did the three-class model make errors?",
                     "Read across each actual answer. Each cell gives the respondent count and share of that row.")
    fig.subplots_adjust(left=.28, right=.94, bottom=.27, top=.75)
    cmap = LinearSegmentedColormap.from_list("sea", ["#f3f7f6", "#85c3b9", "#1e6867"])
    ax.imshow(rates, aspect="auto", vmin=0, vmax=1, cmap=cmap)
    for (i, j), val in np.ndenumerate(matrix):
        ax.text(j, i, f"{val:,}\n{rates[i,j]:.1%}", va="center", ha="center",
                fontsize=13, color="white" if rates[i,j]>.74 else INK, weight="bold" if i == j else "normal")
    ax.set_xticks(range(3), SHORT)
    ax.set_yticks(range(3), SHORT)
    ax.set_xlabel("Predicted answer", color=INK, weight="bold")
    ax.set_ylabel("Actual answer", color=INK, weight="bold")
    for edge in [.5, 1.5]:
        ax.axhline(edge, color="white", lw=2)
        ax.axvline(edge, color="white", lw=2)
    save(fig, out, "confusion_matrix", f"Test respondents: {matrix.sum():,}. Diagonal cells are correct predictions. Percentages are unweighted.")

    fig, ax = canvas("Does retraining help beyond merging the old labels?",
                     "Both models and the majority baseline are scored against the same three answers.")
    measures = ["macro_f1", "macro_recall", "accuracy"]
    x = np.arange(3)
    series = [("three_class_refit", "Three-class refit", TEAL),
              ("four_class_recoded_predictions", "Old predictions regrouped", OCHRE), ("always_never", "Always never", "#81939f")]
    fig.subplots_adjust(left=.12, bottom=.23, top=.72)
    for i, (key, name, color) in enumerate(series):
        y = [result["test"][key][m] for m in measures]
        bars = ax.bar(x+(i-1)*.26, y, width=.235, label=name, color=color)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in y], padding=3, fontsize=10, color=INK)
    ax.set_xticks(x, ["Macro-F1", "Average recall", "Accuracy"])
    ax.set_ylim(0,1)
    ax.set_yticks([0,.25,.5,.75,1])
    ax.grid(axis="y", color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.15), ncol=3, frameon=False, fontsize=10)
    save(fig, out, "model_comparison", f"Exploratory evaluation on the same {matrix.sum():,} test respondents. All scores range from zero to one.")

    fig, ax = canvas("What changes when the alert threshold rises?",
                     "Training-fold predictions  ·  Alert for a household reporting shortages sometimes or often")
    rows = result["recurring_alert"]["training_oof"]
    ts = [r["threshold"] for r in rows]
    misses = [r["misses"] / (r["misses"] + r["hits"]) for r in rows]
    alarms = [r["false_alarms"] / (r["false_alarms"] + r["correct_negatives"]) for r in rows]
    ax.plot(ts, misses, label="Recurring cases missed", lw=3, color=OCHRE)
    ax.plot(ts, alarms, label="Non-recurring cases flagged", lw=3, ls="--", color=TEAL)
    cutoff = result["recurring_alert"]["chosen_cutoff"]
    ax.axvline(cutoff, lw=1.5, ls=":", color=INK, label=f"Selected cutoff {cutoff:.2f}")
    fig.subplots_adjust(left=.14, right=.95, top=.72, bottom=.29)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.33), ncol=3, frameon=False, fontsize=9.5)
    ax.set(ylim=(-.02,1.02), xlim=(0,1), xlabel="Recurring-shortage score threshold")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color=GRID, linewidth=.6)
    save(fig, out, "alert_threshold", "Cutoff minimises an illustrative cost of two units per miss and one per false alarm, using training predictions only.")

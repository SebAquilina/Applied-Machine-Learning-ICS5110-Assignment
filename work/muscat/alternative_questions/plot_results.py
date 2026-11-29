"""Generate the presentation figures directly from the aggregate results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

from questions import RESULTS

NAMES = {"Q51": "Food shortage frequency", "Q54": "Cash shortage frequency", "Q273": "Marital status",
         "Q279": "Employment status", "Q51_binary": "Any food shortage (yes/no)"}
INK, TEAL, ORANGE = "#1e3544", "#006f69", "#a75c24"


def page():
    fig = plt.figure(figsize=(11, 6.8), facecolor="white")
    return fig


def heading(fig, title, subtitle):
    fig.text(.075, .92, title, fontsize=21, fontweight="bold", color=INK)
    fig.text(.075, .865, subtitle, fontsize=11.5, color=INK)


def style(ax, axis):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c0c9cd")
    ax.grid(axis=axis, color="#dce3e5", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=INK)


def comparison(lock, metrics):
    fig = page()
    heading(fig, "Which survey question is most predictable?",
            f"Same {metrics['test_n']:,} test respondents and 12 available inputs. Macro-F1 weights each answer equally.")
    ax = fig.add_axes([.32, .24, .61, .54])
    order = ["Q273", "Q279", "Q54", "Q51", "Q51_binary"]
    ys = [4, 3, 2, 1, -.35]
    for y, name in zip(ys, order):
        row = metrics["questions"][name]
        ax.plot([row["majority_macro_f1"], row["macro_f1"]], [y, y], color="#c0c9cd", lw=2)
        ax.scatter(row["majority_macro_f1"], y, s=48, c="#758995", zorder=3)
        ax.scatter(row["macro_f1"], y, s=85, c=TEAL, zorder=3)
        ax.text(row["macro_f1"] + .017, y, f"{row['macro_f1']:.3f}", va="center", color=INK, weight="bold")
    ax.axvline(.70, color=ORANGE, ls="--", lw=1.3)
    ax.axhline(.37, color="#cbd5d7", ls=":")
    ax.set(yticks=ys, yticklabels=[f"{k.replace('_binary', '')}   {NAMES[k]}" for k in order],
           xlim=(0, .99), ylim=(-.8, 4.55), xlabel="Test macro-F1")
    style(ax, "x")
    ax.scatter([], [], s=48, c="#758995", label="Always choose most frequent training answer")
    ax.scatter([], [], s=65, c=TEAL, label="Selected model")
    ax.plot([], [], color=ORANGE, ls="--", label="0.70 target")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.50,.075),
               frameon=False, ncol=3, fontsize=9.5)
    fig.text(.075, .042, "The first four tasks use three classes. The final row tests a two-class food question.", color=INK, fontsize=10)
    return fig


def details(lock, metrics):
    name = lock["leading_new_three_class"]
    fig = page()
    heading(fig, f"{name}   {NAMES[name]}",
            "How answers vary by age in training, and how often the model recognises each answer in testing.")
    row = metrics["questions"][name]
    short = {"Divorced, separated or widowed": "Divorced / separated / widowed",
             "Married or cohabiting": "Married / cohabiting"}
    labels = [short.get(v, v) for v in row["labels"]]
    age = metrics["winner_train_age_counts"]
    tab = np.asarray(list(age.values()))
    shares = tab / tab.sum(axis=1, keepdims=True)
    colors = [INK, ORANGE, TEAL]
    ax = fig.add_axes([.075,.26,.39,.50])
    for i, label in enumerate(labels):
        ax.plot(range(len(age)), shares[:,i], "o-", color=colors[i], lw=2.5, label=label)
    ax.set(xticks=range(len(age)), xticklabels=list(age), ylim=(0,1), xlabel="Age in years", title="Answer share by age")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    style(ax,"y")
    heat = fig.add_axes([.64,.29,.27,.44])
    counts = np.asarray(row["confusion"])
    rates = counts / counts.sum(axis=1, keepdims=True)
    heat.imshow(rates, vmin=0,vmax=1, cmap="Blues", aspect="auto")
    for i in range(3):
        for j in range(3):
            heat.text(j, i, f"{rates[i,j]:.0%}", ha="center", va="center", fontsize=14,
                      color="white" if rates[i,j] > .50 else INK)
    heat.set(xticks=range(3), yticks=range(3), xticklabels=["A","B","C"], yticklabels=["A","B","C"],
             xlabel="Predicted answer", ylabel="Actual answer", title="Test confusion matrix")
    heat.tick_params(length=0)
    for s in heat.spines.values():
        s.set_visible(False)
    handles, _ = ax.get_legend_handles_labels()
    fig.legend(handles, [f"{chr(65+i)}   {label}" for i,label in enumerate(labels)],
               ncol=3, loc="lower center", bbox_to_anchor=(.5,.12), frameon=False, fontsize=10)
    fig.text(.075,.055, f"Age shares use observed ages only. Each matrix row sums to 100% before rounding. Source: WVS Wave 7 v6.0.", color=INK, fontsize=9.5)
    return fig


def logistic_comparison(lock, metrics):
    fig = page()
    heading(fig, "Which questions work with logistic regression?",
            "Held-out macro-F1 on the common cohort. The orange line marks the 0.70 goal.")
    ax = fig.add_axes([.085,.26,.84,.49])
    order = ["Q273", "Q279", "Q54", "Q51", "Q51_binary"]
    names = ["Marital status", "Employment", "Cash shortage\nfrequency", "Food shortage\nfrequency", "Any food shortage\n(yes/no)"]
    xs = np.arange(len(order))
    for offset, label, shade in [(-.18, "Logistic regression", INK), (.18, "LightGBM", TEAL)]:
        scores = [metrics["questions"][k]["logistic"]["macro_f1"] if offset < 0
                  else metrics["questions"][k]["macro_f1"] for k in order]
        bars = ax.bar(xs + offset, scores, .34, color=shade, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=INK)
    ax.axhline(.7, ls="--", color=ORANGE, lw=1.2)
    ax.set(xticks=xs, xticklabels=names, ylim=(0,.88), ylabel="Test macro-F1")
    style(ax, "y")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.095),
               frameon=False, ncol=2)
    fig.text(.075,.055,"Both techniques used the same 12 fields. Logistic regression includes a spline for age.", color=INK, fontsize=10)
    return fig


def main():
    lock = json.loads((RESULTS / "selection.json").read_text())
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    with PdfPages(RESULTS / "question_comparison.pdf", metadata={"Title": "WVS alternative classification questions"}) as pdf:
        for name, draw in [("question_comparison", comparison), ("leading_question", details),
                           ("logistic_comparison", logistic_comparison)]:
            fig = draw(lock, metrics)
            fig.savefig(RESULTS / f"{name}.png", dpi=170)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()

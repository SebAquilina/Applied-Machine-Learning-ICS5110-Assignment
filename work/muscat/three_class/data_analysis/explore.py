"""Create descriptive training figures and a diagnostic using out-of-fold predictions."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from study import LABELS, RESULTS, TARGET, load_data, reference_scores

INK, MUTED = "#193848", "#48626c"
PALETTE = ["#40657b", "#c16c39", "#087d72"]


def layout(title, detail, columns=1):
    fig, axes = plt.subplots(1, columns, figsize=(10.2, 5.85), squeeze=False)
    fig.subplots_adjust(left=.11, right=.95, bottom=.22, top=.73, wspace=.25)
    fig.text(.055, .93, title, fontsize=20, color=INK, weight="bold")
    fig.text(.055, .845, detail, fontsize=11.5, color=MUTED)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, colors=INK, labelsize=10)
        ax.grid(axis="y", color="#dbe5e5", linewidth=.7)
        ax.set_axisbelow(True)
    return fig, axes.ravel()


def save(fig, name, note):
    fig.text(.055, .035, note, color=MUTED, size=9.4)
    fig.savefig(RESULTS / f"{name}.png", dpi=180)
    plt.close(fig)


def main():
    x, base, train, _, _, hashes = load_data()
    scores, _ = reference_scores(hashes)
    data = x.loc[train].copy()
    data["y"] = base.loc[train, TARGET]
    y = data.y.to_numpy()
    RESULTS.mkdir(exist_ok=True)
    summary = {"base": "Unweighted training respondents", "n": len(y),
               "class_counts": np.bincount(y).tolist()}
    fig, axes = layout("How do household finances relate to food shortages?",
        "Share reporting each answer at each point on the two survey scales.", 2)
    for ax, field, title in zip(axes, ["x_financial_satisfaction", "x_income"],
                              ["Satisfaction with household finances", "Household income step"]):
        valid = data[field + "_missing"].eq(0)
        counts = pd.crosstab(data.loc[valid, field], data.loc[valid, "y"]).reindex(columns=range(3), fill_value=0)
        rates = counts.div(counts.sum(axis=1), axis=0)
        for c, label in enumerate(LABELS):
            ax.plot(rates.index, rates[c], color=PALETTE[c], label=label, marker="o", markersize=4, lw=2.4)
        ax.set_title(title, fontsize=12.5, weight="bold", color=INK, pad=10)
        ax.set(xticks=[1, 3, 5, 7, 10], ylim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Survey scale (1 = lowest, 10 = highest)")
        summary[field] = {"missing": int((~valid).sum()), "n": int(valid.sum()),
                          "counts": {str(int(k)):row.tolist() for k,row in counts.iterrows()}}
    axes[0].set_ylabel("Share of respondents")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5,.072), ncol=3, frameon=False)
    save(fig, "household_finances", "Training rows only. Each panel excludes respondents missing that answer. Percentages are unweighted.")
    by = pd.crosstab(data.B_COUNTRY_ALPHA, data.y).reindex(columns=range(3), fill_value=0)
    by.columns = ["never", "rarely", "recurring"]
    by["n"] = by.sum(axis=1)
    any_rate = (by.rarely + by.recurring) / by.n
    cond_rate = by.recurring / (by.rarely + by.recurring)
    by.assign(any_share=any_rate, recurring_among_shortages=cond_rate).to_csv(RESULTS / "survey_samples.csv")
    fig, (ax,) = layout("How much do shortage patterns vary by survey sample?",
        "Each dot represents a survey sample. Recurring means “sometimes” or “often”.")
    ax.scatter(any_rate, cond_rate, s=42, color=PALETTE[0], alpha=.72, edgecolor="white", linewidth=.5)
    ax.set(xlim=(0,1), ylim=(0,1), xlabel="Share reporting any shortage",
           ylabel="Recurring share among shortage cases")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.axvline(any_rate.median(), color=PALETTE[1], lw=1.2, ls="--")
    ax.axhline(cond_rate.median(), color=PALETTE[1], lw=1.2, ls="--")
    summary["countries"] = {"n": len(by), "any_range": [any_rate.min(),any_rate.max()],
        "any_iqr": any_rate.quantile([.25,.75]).tolist(), "any_median": any_rate.median(),
        "conditional_range": [cond_rate.min(),cond_rate.max()], "conditional_median": cond_rate.median()}
    save(fig, "survey_samples", "Dashed lines mark medians across the 66 training samples. These unweighted sample shares are descriptive.")
    fig, (ax,) = layout("Which shortage distinction is harder to predict?",
        "Each curve uses the previous ensemble’s predictions for rows left out of its training fold.")
    cases = y > 0
    any_score = scores[:,1:].sum(axis=1)
    conditional = scores[cases,2] / any_score[cases]
    tasks = [("Any shortage vs never", cases, any_score, PALETTE[0]),
             ("Recurring vs rarely, among shortages", y[cases]==2, conditional, PALETTE[2])]
    summary["boundaries"] = []
    for label, outcome, pred, color in tasks:
        auc = roc_auc_score(outcome, pred)
        fpr,tpr,_ = roc_curve(outcome,pred)
        ax.plot(fpr,tpr,color=color,lw=2.8,label=f"{label}   AUC {auc:.3f}")
        summary["boundaries"].append({"label":label,"n":len(pred),"positives":int(outcome.sum()),"auc":auc})
    ax.plot([0,1],[0,1],color="#879ba1",ls=":",lw=1.3)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="False-positive rate",ylabel="True-positive rate")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="lower right",frameon=False)
    save(fig, "frequency_boundaries", "AUC measures ranking within each stated comparison. Model selection still uses three-class macro-F1.")
    (RESULTS / "exploration.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("Financial satisfaction endpoints:",summary["x_financial_satisfaction"]["counts"]["1"],summary["x_financial_satisfaction"]["counts"]["10"])
    print(summary["countries"], summary["boundaries"])


if __name__ == "__main__":
    main()

"""Build assignment figures from public aggregates; private rows are not read."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from dataset import ORIGINAL, RESULTS
from methods import NAMES

COLORS = ["#25516b", "#b66529", "#148078"]
TEXT = "#153346"
GRAY = "#637582"
SHORT = ["Paid work", "Retired", "Other status"]


def page(title, sub):
    fig = plt.figure(figsize=(11.5, 7))
    fig.text(.07, .92, title, color=TEXT, fontsize=21, weight="bold")
    fig.text(.07, .867, sub, color=TEXT, fontsize=11.5)
    return fig


def footer(fig, note):
    fig.text(.07, .055, note, color=GRAY, fontsize=10)


def style(ax, axis="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c6d2d5")
    ax.tick_params(length=0, labelcolor=TEXT)
    ax.grid(axis=axis, color="#dce4e5", linewidth=.8)
    ax.set_axisbelow(True)


def population():
    counts = pd.read_csv(RESULTS / "answer_counts.csv")
    age = pd.read_csv(RESULTS / "training_age.csv", index_col=0)
    fig = page("Who is in the employment study?",
               "The eight reported answers form three classes. Their proportions change substantially across ages.")
    left = fig.add_axes([.17,.23,.29,.52])
    left.barh(range(8), counts["total"], color=[COLORS[i] for i in [0,0,0,1,2,2,2,2]])
    left.set(yticks=range(8), yticklabels=ORIGINAL, xlabel="Respondents", title="All valid Q279 answers")
    left.invert_yaxis()
    left.xaxis.set_major_formatter(lambda v,p: f"{v/1000:.0f}k")
    style(left, "x")
    right = fig.add_axes([.55,.23,.39,.52])
    shares = age.div(age.sum(axis=1), axis=0)
    for i, col in enumerate(age):
        right.plot(range(len(age)), shares[col], marker="o", lw=2.4, color=COLORS[i], label=SHORT[i])
    right.set(xticks=range(len(age)), xticklabels=age.index, ylim=(0,1), title="Employment share by age in training",
              xlabel="Age in years")
    right.tick_params(axis="x", labelsize=9)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    style(right)
    fig.legend(*right.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.53,.10), ncol=3, frameon=False)
    footer(fig, f"World Values Survey Wave 7 v6.0. Left: {counts.total.sum():,} respondents. Right: {age.sum().sum():,} training respondents with an observed age.")
    return fig


def comparison(selection, metrics):
    families = sorted(NAMES, key=lambda k: selection["families"][k]["selected"]["cv_macro_f1"], reverse=True)
    fig = page("Which method predicts employment best?",
               f"Five-fold validation chose each model. All methods were tested on the same {metrics['test_n']:,} respondents.")
    left = fig.add_axes([.23,.23,.36,.50])
    ypos = np.arange(5)[::-1]
    for y, k in zip(ypos, families):
        m = metrics["families"][k]
        cv = selection["families"][k]["selected"]["cv_macro_f1"]
        lo, hi = m["macro_f1_95_interval"]
        left.plot([lo,hi], [y+.10,y+.10], color=COLORS[2], lw=2)
        left.scatter(m["macro_f1"], y+.10, s=50, color=COLORS[2], zorder=3)
        left.scatter(cv, y-.14, s=30, marker="D", color=COLORS[0])
        left.text(hi+.008, y+.06, f"{m['macro_f1']:.2%}", fontsize=9, color=TEXT)
    left.set(xlim=(.40,.79), ylim=(-.6,4.6), yticks=ypos, yticklabels=[NAMES[k] for k in families],
             xlabel="Macro-F1", title="Class-balanced performance")
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    style(left,"x")
    right = fig.add_axes([.68,.23,.24,.50])
    values = [metrics["families"][k]["accuracy"] for k in families]
    bars = right.barh(ypos,values,color=COLORS[0],height=.48)
    right.bar_label(bars, labels=[f"{v:.1%}" for v in values],padding=3,fontsize=9)
    right.axvline(metrics["majority"]["accuracy"],color=GRAY,ls=":",lw=1.7)
    right.set(yticks=[],xlim=(0,.9),ylim=(-.6,4.6),title="Test accuracy")
    right.xaxis.set_major_formatter(PercentFormatter(1))
    style(right,"x")
    left.scatter([],[],marker="D",s=28,color=COLORS[0],label="Validation mean")
    left.plot([],[],marker="o",color=COLORS[2],label="Test score and 95% interval")
    right.plot([],[],ls=":",color=GRAY,label="Majority accuracy")
    h,l=left.get_legend_handles_labels()
    hh,ll=right.get_legend_handles_labels()
    fig.legend(h+hh,l+ll,ncol=3,loc="lower center",bbox_to_anchor=(.51,.10),frameon=False,fontsize=9)
    footer(fig,f"Always predicting paid work scores {metrics['majority']['macro_f1']:.2%} macro-F1. Intervals use 5,000 bootstrap draws within actual class.")
    return fig


def diagnostic(family, metrics, subgroups):
    m = metrics["families"][family]
    counts = np.asarray(m["confusion"])
    shares = counts/counts.sum(axis=1,keepdims=True)
    fig = page(f"{NAMES[family]}   /   Employment errors",
               f"Test macro-F1 {m['macro_f1']:.2%}     •     Accuracy {m['accuracy']:.1%}     •     Mean recall {m['macro_recall']:.1%}")
    ax = fig.add_axes([.125,.25,.33,.46])
    ax.imshow(shares, vmin=0,vmax=1,cmap="Blues",aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f"{shares[i,j]:.0%}\n{counts[i,j]:,}",ha="center",va="center",
                    color="white" if shares[i,j]>.48 else TEXT,fontsize=11)
    ax.set(xticks=range(3),xticklabels=SHORT,yticks=range(3),yticklabels=SHORT,xlabel="Predicted class",
           ylabel="Reported class",title="Predictions within each actual class")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    right = fig.add_axes([.64,.23,.27,.50])
    d = subgroups.loc[subgroups.family == family].sort_values("original_code")
    bars = right.barh(range(8),d.correct_group_rate, color=[COLORS[i] for i in [0,0,0,1,2,2,2,2]])
    right.bar_label(bars, labels=[f"{p:.0%}" for p in d.correct_group_rate],padding=3,fontsize=9)
    right.set(yticks=range(8),yticklabels=ORIGINAL,xlim=(0,1.15),title="Correct group by original answer")
    right.invert_yaxis()
    right.set_xticks([0,.5,1])
    right.xaxis.set_major_formatter(PercentFormatter(1))
    style(right,"x")
    footer(fig,"Matrix percentages use each actual class as denominator. Bars measure correct assignment to the three groups for each original answer.")
    return fig


def importance():
    data = pd.read_csv(RESULTS/"permutation.csv")
    matrix = data.pivot(index="group",columns="family",values="mean_macro_f1_drop")
    matrix = matrix.loc[matrix.mean(axis=1).sort_values(ascending=False).index, list(NAMES)]
    fig = page("Which inputs do the fitted models rely on?",
               "The cells show the drop in test macro-F1 after shuffling a field. Large positive values indicate stronger reliance.")
    ax = fig.add_axes([.24,.19,.62,.59])
    image = ax.imshow(matrix,cmap="YlGnBu",vmin=0,vmax=matrix.to_numpy().max(),aspect="auto")
    for i, row in enumerate(matrix.to_numpy()):
        for j,value in enumerate(row):
            ax.text(j,i,f"{value:.3f}",ha="center",va="center",fontsize=9,
                    color="white" if value > .55*matrix.to_numpy().max() else TEXT)
    ax.set(xticks=range(len(NAMES)), xticklabels=["SVM","Least squares","Logistic","Tree","K-means"],
           yticks=range(len(matrix)),yticklabels=matrix.index)
    ax.tick_params(length=0)
    bar=fig.add_axes([.88,.19,.015,.59])
    fig.colorbar(image,cax=bar)
    footer(fig,"Mean of three shuffles. Country and region move together. Correlated inputs can share signal. Negative values mean the score rose.")
    return fig


def clustering(selection, metrics):
    data = pd.read_csv(RESULTS/"clusters.csv")
    totals = data[["paid","retired","other"]].sum(axis=1)
    shares = data[["paid","retired","other"]].div(totals,axis=0)
    order = shares.sort_values(["paid","retired"],ascending=False).index
    fig = page("Do the K-means clusters match employment status?",
               "K-means groups similar survey inputs. A cluster can contain respondents from all three employment classes.")
    ax = fig.add_axes([.08,.25,.52,.50])
    left = np.zeros(len(shares))
    for i,col in enumerate(shares):
        values=shares.loc[order,col].to_numpy()
        ax.bar(range(len(shares)),values,bottom=left,width=.94,color=COLORS[i],label=SHORT[i])
        left+=values
    ax.set(xlim=(-1,len(shares)),ylim=(0,1),xticks=[],xlabel="Training clusters, sorted by paid-work share",
           title="Employment mix within each selected cluster")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    style(ax)
    right=fig.add_axes([.68,.25,.24,.50])
    rows=selection["families"]["kmeans"]["candidates"]
    bars=right.bar([str(r["setting"]) for r in rows],[r["cv_macro_f1"] for r in rows],color=COLORS[0],width=.55)
    right.bar_label(bars,labels=[f"{r['cv_macro_f1']:.1%}" for r in rows],padding=3)
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set(ylim=(0,.8),xlabel="Number of clusters",title="Validation macro-F1")
    style(right)
    fig.legend(*ax.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.37,.11),ncol=3,frameon=False)
    footer(fig,"Each left-hand bar is one cluster. Employment labels are used only after fitting the centres, to map clusters to predicted classes.")
    return fig


def main():
    selection=json.loads((RESULTS/"selection.json").read_text())
    metrics=json.loads((RESULTS/"metrics.json").read_text())
    subs=pd.read_csv(RESULTS/"original_answer_errors.csv")
    def charts():
        yield "cohort", population()
        yield "comparison", comparison(selection,metrics)
        yield "input_reliance", importance()
        for family in NAMES:
            yield f"errors_{family}", diagnostic(family,metrics,subs)
        yield "clusters", clustering(selection,metrics)
    with PdfPages(RESULTS/"Q279_figures.pdf",metadata={"Title":"Q279 employment status / five algorithms"}) as pdf:
        for name,fig in charts():
            fig.savefig(RESULTS/f"{name}.png",dpi=145)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()

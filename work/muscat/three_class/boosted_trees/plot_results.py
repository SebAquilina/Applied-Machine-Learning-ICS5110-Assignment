"""Generate presentation figures from aggregate test results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK = "#16394b"
MUTED = "#455e68"
TEAL = "#147670"
AMBER = "#99512d"


def draw(out, result):
    test = result["test"]
    models = [("published_logistic", "Original logistic", "#83939d"),
              ("adjusted_logistic", "Adjusted logistic", AMBER), ("adjusted_trees", "Boosted trees", TEAL)]
    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    fig.subplots_adjust(left=.09, right=.98, top=.74, bottom=.28)
    fig.text(.055,.93,"Which answers benefit from boosted trees?",fontsize=19,weight="bold",color=INK)
    fig.text(.055,.85,"F1 balances missed cases and false predictions. Higher is better.",size=11,color=MUTED)
    for i,(key, name, color) in enumerate(models):
        vals=[test[key]["scores"]["macro_f1"], *[r["f1"] for r in test[key]["classes"]]]
        bars=ax.bar(np.arange(4)+(i-1)*.245, vals,.22,color=color,label=name)
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in vals],padding=3,fontsize=10,color=INK)
    ax.set_xticks(range(4),["Macro-F1","Never","Rarely","Sometimes or often"])
    ax.set_ylim(0,1); ax.set_yticks(np.arange(0,1.01,.25))
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.grid(axis="y",lw=.6,color="#dce3e6"); ax.set_axisbelow(True)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3,frameon=False)
    fig.text(.055,.045,f"Same {result['test_n']:,} test respondents and 18 inputs. The decision adjustments were chosen on training folds.",size=9,color=MUTED)
    fig.savefig(out/"model_comparison.png",dpi=185);plt.close(fig)

    cm=np.asarray(test["adjusted_trees"]["confusion"]); shares=cm/cm.sum(axis=1,keepdims=True)
    fig, ax=plt.subplots(figsize=(8.6,5.1))
    fig.subplots_adjust(left=.25,right=.96,top=.76,bottom=.23)
    fig.text(.055,.93,"Where do boosted trees still make errors?",size=18,weight="bold",color=INK)
    fig.text(.055,.85,"Read across each reported answer. Cells show counts and the percentage of that row.",size=10.5,color=MUTED)
    ax.imshow(shares,aspect="auto",vmin=0,vmax=1,cmap=LinearSegmentedColormap.from_list("sea",["#f3f7f6","#91c8bd","#225f60"]))
    labels=["Never","Rarely","Sometimes\nor often"]
    ax.set_xticks(range(3),labels); ax.set_yticks(range(3),labels)
    ax.set_xlabel("Predicted answer",weight="bold");ax.set_ylabel("Reported answer",weight="bold")
    ax.tick_params(length=0);ax.spines[:].set_visible(False)
    for (i,j),n in np.ndenumerate(cm):
        ax.text(j,i,f"{n:,}\n{shares[i,j]:.1%}",ha="center",va="center",size=12,
                color="white" if shares[i,j]>.70 else INK,weight="bold" if i==j else "normal")
    for edge in [.5,1.5]:
        ax.axvline(edge,color="white",lw=2);ax.axhline(edge,color="white",lw=2)
    fig.text(.055,.035,f"World Values Survey Wave 7  ·  Q51  ·  {cm.sum():,} test respondents, unweighted.",size=9,color=MUTED)
    fig.savefig(out/"confusion_matrix.png",dpi=185);plt.close(fig)

"""Draw the held-out performance comparison from saved aggregate scores."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    records = json.loads((RESULTS / "metrics.json").read_text())["test"]
    groups = ["prior", "best_pure_two_stage", "selected"]
    names = ["Prior ensemble", "Two-stage trees only", "Selected blend"]
    palette = ["#80949d", "#bf713d", "#0b796d"]
    fig, ax = plt.subplots(figsize=(10.2, 5.85))
    fig.subplots_adjust(left=.1, right=.96, top=.73, bottom=.25)
    fig.text(.055,.93,"Did the two-stage model improve three-class prediction?",size=19,weight="bold",color="#193848")
    fig.text(.055,.845,"Macro-F1 weights the three answers equally. The class scores show where the models differ.",
             size=11,color="#48626c")
    for i,(key,name,color) in enumerate(zip(groups,names,palette)):
        entry = records[key]
        values = [entry["metrics"]["macro_f1"], *[row["f1"] for row in entry["classes"]]]
        bars = ax.bar(np.arange(4) + (i-1)*.25, values, width=.225, color=color, label=name)
        ax.bar_label(bars,labels=[f"{val:.3f}" for val in values],padding=3,fontsize=9.5)
    ax.set_xticks(range(4),["Macro-F1", "Never", "Rarely", "Sometimes or often"])
    ax.set(ylim=(0,1), ylabel="F1 score")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y",color="#dbe5e5",linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,frameon=False)
    fig.text(.055,.04,"Same 19,341 test respondents and 32 raw predictors. Five training folds determined the chosen blend.",size=9.5,color="#48626c")
    fig.savefig(RESULTS / "model_comparison.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()

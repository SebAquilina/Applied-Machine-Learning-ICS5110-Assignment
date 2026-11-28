"""Plot each method's best training-fold result alongside the requested target."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"


def method(row):
    if len(row["parts"]) > 1:
        return "Probability blend"
    family = row["parts"][0].split(":")[0]
    if family.startswith("cat"):
        return "CatBoost"
    if family.startswith("lgb"):
        return "Multiclass LightGBM"
    return {"ordinal": "Ordinal LightGBM", "logistic": "Logistic regression"}[family]


def main():
    doc = json.loads((RESULTS / "selection.json").read_text())
    best = {}
    for row in doc["candidates"]:
        family = method(row)
        best[family] = max(best.get(family, 0), row["cv_macro_f1"])
    ranked = sorted(best, key=best.get, reverse=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    fig.subplots_adjust(left=.28, right=.95, top=.76, bottom=.17)
    fig.text(.055,.91,"How close did each method get to 0.70?",size=19,weight="bold",color="#153945")
    fig.text(.055,.82,"Mean macro-F1 across the same five training folds, best configuration within each method.",size=10.3)
    for i, family in enumerate(ranked):
        score = best[family]
        ax.barh(i, score, height=.53, color="#157972" if i == 0 else "#7594a0")
        ax.text(score + .008, i, f"{score:.3f}", va="center", color="#153945", size=11)
    ax.axvline(.7, color="#a95728", ls="--", lw=1.6)
    ax.set_yticks(range(len(ranked)), ranked)
    ax.set_xlim(0,.75)
    ax.set_xticks([0,.1,.2,.3,.4,.5,.6,.7])
    ax.set_ylim(len(ranked)-.5,-.5)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Macro-F1")
    fig.savefig(RESULTS / "validation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Refit the validation winner and evaluate the locked decision rule on the original test rows."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import catboost
import joblib
import lightgbm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from models import INPUTS, LABELS, fit
from predict import classify
from validate import PRIVATE, RESULTS, TARGET, THREE, load_data, provenance
from experiment import scores


def test_summary(y, pred, weights):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {"metrics": scores(y, pred), "survey_weighted": scores(y, pred, weights),
            "classes": [{"label": l, "n": int(n), "precision": float(a), "recall": float(b), "f1": float(c)}
                        for l, a, b, c, n in zip(LABELS, p, r, f, s)],
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def chart(out, cm):
    matrix = np.asarray(cm)
    rates = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    fig.subplots_adjust(left=.27, right=.95, top=.74, bottom=.22)
    fig.text(.06, .92, "Which food-shortage answers did the model recognise?", size=17, weight="bold", color="#153945")
    fig.text(.06, .835, "Read across each reported answer. Each cell gives the count and share of that row.", size=10.5)
    ax.imshow(rates, vmin=0, vmax=1, cmap="GnBu", aspect="auto")
    labels = ["Never", "Rarely", "Sometimes\nor often"]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted answer", weight="bold")
    ax.set_ylabel("Reported answer", weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, f"{n:,}\n{rates[i,j]:.1%}", ha="center", va="center", size=12,
                color="white" if rates[i,j] >= .63 else "#10313f", weight="bold" if i == j else "normal")
    for dep in [.5, 1.5]:
        ax.axhline(dep, color="white", lw=2)
        ax.axvline(dep, color="white", lw=2)
    fig.text(.06,.04, f"World Values Survey Wave 7  ·  {matrix.sum():,} test respondents  ·  Unweighted results", size=9)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    selection = json.loads((RESULTS / "selection.json").read_text())
    x, base, train, test, _, hashes = load_data()
    if selection["source"] != provenance(hashes):
        raise ValueError("Data or model fitting code differs from training-only selection.")
    rule = selection["selected"]
    x_train, y_train = x.loc[train], base.loc[train, TARGET].to_numpy()
    parts = []
    for name in rule["parts"]:
        family, capacity = name.split(":")
        bundle = fit(family, int(capacity), x_train, y_train)
        parts.append({"model": bundle, "rounds": int(capacity)})
    artifact = {"parts": parts, "multipliers": rule["multipliers"], "labels": LABELS, "inputs": INPUTS,
                "versions": {"catboost": catboost.__version__, "lightgbm": lightgbm.__version__,
                             "scikit_learn": sklearn.__version__}}
    x_test, y = x.loc[test], base.loc[test, TARGET].to_numpy()
    weights = base.loc[test, ["meta_W_WEIGHT", "meta_S018"]].prod(axis=1).to_numpy()
    pred, prob = classify(artifact, x_test)
    report = test_summary(y, pred, weights)
    plain = test_summary(y, prob.argmax(axis=1), weights)
    cm = np.asarray(report["confusion"])
    rng = np.random.default_rng(42)
    # Conditional on each observed class count, resample its predicted-class frequencies.
    boot = np.stack([rng.multinomial(row.sum(), row / row.sum(), size=4000) for row in cm], axis=1)
    f1 = 2*boot.diagonal(axis1=1, axis2=2) / np.maximum(1, boot.sum(axis=1) + boot.sum(axis=2))
    old = json.loads((THREE / "boosted_trees/results/metrics.json").read_text())["test"]["adjusted_trees"]["scores"]
    results = {"selected": rule, "source": selection["source"], "versions": artifact["versions"],
               "train_n": int(train.sum()), "test_n": len(y), "input_fields": INPUTS, "encoded_count": x.shape[1],
               "test": report, "plain_argmax_same_model": plain, "prior_18_input_model": old,
               "macro_f1_bootstrap_95": np.quantile(f1.mean(axis=1), [.025,.975]).tolist(),
               "target_macro_f1": .70, "reached_target": bool(report["metrics"]["macro_f1"] >= .70)}
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        stage = Path(tmp)
        packed = stage / "q51_expanded.joblib"
        joblib.dump(artifact, packed, compress=3)
        reloaded, checked_probs = classify(joblib.load(packed), x_test)
        np.testing.assert_allclose(checked_probs, prob, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(reloaded, pred)
        (stage / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        chart(stage / "confusion.png", report["confusion"])
        packed.replace(PRIVATE / packed.name)
        for filename in ["metrics.json", "confusion.png"]:
            (stage / filename).replace(RESULTS / filename)
    print(json.dumps(results["test"], indent=2))
    print("Macro-F1 interval", results["macro_f1_bootstrap_95"], flush=True)


if __name__ == "__main__":
    main()

"""Fit and compare boosted trees on Muscat's existing three-class Q51 experiment."""
import json
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
THREE = HERE.parent
sys.path.insert(0, str(THREE))
from experiment import CODES, FEATURES, LABELS, TARGET, portable_probabilities, prepare_data, scores
from q51_performance import alert_counts, choose_alert, save_json
from predict import MODEL, export_parameters, predict_answers, probabilities

LEAVES = [7, 31]
ROUNDS = [80, 180]
POWERS = [0, 0.25, 0.5, 0.75, 1]
RARE_FACTORS = [0.85, 1, 1.15]
LR = "logistic"
TREES = "boosting"


def tree(leaves, rounds):
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves, max_iter=rounds,
        learning_rate=0.075, l2_regularization=2, min_samples_leaf=40,
        early_stopping=False, random_state=42)


def multipliers(prevalence, power, rare_factor, family):
    # The reference logistic estimator was already trained with balanced class weights.
    exponent = (1 - power) if family == LR else -power
    weights = prevalence ** exponent * np.array([1, rare_factor, 1])
    return weights / weights[0]


def select_on_training(x, y, folds, reference):
    """Compute fold-local predictions and select by mean unweighted validation macro-F1."""
    settings = [(LR, 0, 0)] + [(TREES, leaves, rounds) for leaves, rounds in product(LEAVES, ROUNDS)]
    fold_scores = {(*s, a, b): [] for s in settings for a, b in product(POWERS, RARE_FACTORS)}
    oof = {s: np.zeros((len(y), 3)) for s in settings}
    for i, (fit, val) in enumerate(folds, 1):
        train_x, valid_x = x.iloc[fit], x.iloc[val]
        train_y, valid_y = y[fit], y[val]
        prevalence = np.bincount(train_y, minlength=3) / len(fit)
        linear = make_pipeline(StandardScaler(), LogisticRegression(C=reference["C"],
            class_weight=reference["class_weight"], solver="lbfgs", max_iter=1000))
        linear.fit(train_x, train_y)
        outputs = {(LR, 0, 0): linear.predict_proba(valid_x)}
        # Earlier stages are exactly the corresponding shorter fit with early stopping disabled.
        for leaves in LEAVES:
            model = tree(leaves, max(ROUNDS)).fit(train_x, train_y)
            for stage, probs in enumerate(model.staged_predict_proba(valid_x), 1):
                if stage in ROUNDS:
                    outputs[TREES, leaves, stage] = probs
        for (family, leaves, rounds), probs in outputs.items():
            oof[family, leaves, rounds][val] = probs
            for power, factor in product(POWERS, RARE_FACTORS):
                weights = multipliers(prevalence, power, factor, family)
                pred = (probs * weights).argmax(axis=1)
                f1 = f1_score(valid_y, pred, labels=CODES, average="macro", zero_division=0)
                fold_scores[family, leaves, rounds, power, factor].append(f1)
        print(f"Completed training fold {i}/{len(folds)}", flush=True)
    rows = []
    for (family, leaves, rounds, power, factor), values in fold_scores.items():
        rows.append(dict(family=family, leaves=leaves, rounds=rounds, power=power,
                         rare_factor=factor, cv_macro_f1=float(np.mean(values)), folds=values))
    best = {family: max((r for r in rows if r["family"] == family), key=lambda r:r["cv_macro_f1"])
            for family in [LR, TREES]}
    return best, rows, oof


def summarize(y, pred, weights):
    cm = confusion_matrix(y, pred, labels=CODES)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=CODES, zero_division=0)
    classes = [{"label": label, "n": int(n), "precision": p, "recall": r, "f1": f}
               for label, n, p, r, f in zip(LABELS, support, precision, recall, f1)]
    return {"scores": scores(y, pred), "survey_weighted": scores(y, pred, weights),
            "confusion": cm.tolist(), "classes": classes}


def run():
    data, _, train, test, folds, hashes = prepare_data()
    old_model = json.loads((THREE / "results/model.json").read_text())
    old_metrics = json.loads((THREE / "results/metrics.json").read_text())
    for key in hashes:
        if hashes[key] != old_metrics[key]:
            raise ValueError("Input or partition differs from the published three-class run.")
    x, y = data.loc[train, FEATURES], data.loc[train, TARGET].to_numpy()
    with threadpool_limits(limits=2):
        best, grid, oof = select_on_training(x, y, folds, old_model)
        winner = max(best, key=lambda name:best[name]["cv_macro_f1"])
        s = best[TREES]
        alert_curve, cutoff = choose_alert(y, oof[TREES, s["leaves"], s["rounds"]][:, 2])
        model = tree(s["leaves"], s["rounds"]).fit(x, y)
        prevalence = np.bincount(y, minlength=3) / len(y)
        rules = {k:multipliers(prevalence, v["power"], v["rare_factor"], k)
                 for k, v in best.items()}
        # All model settings and decision rules have been fixed before scoring these rows.
        x_test, observed = data.loc[test, FEATURES], data.loc[test, TARGET].to_numpy()
        tree_p = model.predict_proba(x_test)
    log_p = portable_probabilities(old_model, x_test)
    pred = {"published_logistic": log_p.argmax(axis=1),
            "adjusted_logistic": (log_p * rules[LR]).argmax(axis=1),
            "unadjusted_trees": tree_p.argmax(axis=1), "adjusted_trees": (tree_p * rules[TREES]).argmax(axis=1),
            "always_never": np.full(len(observed), np.bincount(y).argmax())}
    weights = data.loc[test, ["meta_W_WEIGHT", "meta_S018"]].prod(axis=1).to_numpy()
    test_results = {name:summarize(observed, values, weights) for name, values in pred.items()}
    np.testing.assert_array_equal(test_results["published_logistic"]["confusion"], old_metrics["confusion_actual_by_predicted"])
    age65 = (x_test.x_age.ge(65) & x_test.x_age_missing.eq(0)).to_numpy()
    alerts = {name:[alert_counts(observed[group], tree_p[group, 2], t) for t in sorted({0.5, cutoff})]
              for name, group in [("all", np.ones(len(observed), bool)), ("age65plus", age65)]}
    miss_mask = (observed == 2) & (pred["adjusted_trees"] == 0)
    example = None
    if miss_mask.any():
        index = np.flatnonzero(miss_mask)[tree_p[miss_mask, 0].argmax()]
        example = {"reported": LABELS[2], "predicted": LABELS[0],
                   "unadjusted_scores_rounded": tree_p[index].round(3).tolist()}
    results = {**hashes, "train_n": len(y), "test_n": len(observed), "labels": LABELS,
               "selection_metric": "mean training-fold macro-F1", "best": best, "selected_family": winner,
               "test": test_results, "multipliers": {k:v.tolist() for k,v in rules.items()},
               "recurring_alert": {"chosen_cutoff": cutoff, "training_curve": alert_curve, **alerts},
               "confident_recurring_miss": example, "sklearn": sklearn.__version__}
    destination = HERE / "results"
    destination.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODEL.parent) as temp:
        tmp = Path(temp)
        artifact = export_parameters(model, rules[TREES], FEATURES, LABELS)
        model_path = tmp / "model.json"
        model_path.write_text(json.dumps(artifact, separators=(",", ":"), allow_nan=False) + "\n")
        reloaded = json.loads(model_path.read_text())
        np.testing.assert_allclose(probabilities(x_test, reloaded), tree_p, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(predict_answers(x_test, reloaded)["class"], pred["adjusted_trees"])
        save_json(tmp / "metrics.json", results)
        pd.DataFrame(grid).drop(columns="folds").assign(
            **{f"fold_{i+1}":[r["folds"][i] for r in grid] for i in range(len(folds))}
        ).to_csv(tmp / "validation.csv", index=False)
        from plot_results import draw
        draw(tmp, results)
        model_path.replace(MODEL)
        for path in tmp.iterdir():
            path.replace(destination / path.name)
    print(json.dumps(best, indent=2))
    print(pd.DataFrame({k:v["scores"] for k,v in test_results.items()}).T.round(4).to_string())
    return results


if __name__ == "__main__":
    run()

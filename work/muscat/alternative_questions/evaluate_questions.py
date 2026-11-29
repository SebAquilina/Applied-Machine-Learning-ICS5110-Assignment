"""Refit the locked choices and evaluate each prespecified target on the common test sample."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from estimators import fit, predict
from questions import INPUTS, PRIVATE, QUESTIONS, RESULTS, cohort, write_json


def macro_interval(counts, seed=42):
    """Percentile interval conditional on the observed number of test answers per class."""
    rng = np.random.default_rng(seed)
    draws = np.stack([rng.multinomial(row.sum(), row / row.sum(), size=5000) for row in counts], axis=1)
    denominator = draws.sum(axis=1) + draws.sum(axis=2)
    scores = (2 * draws.diagonal(axis1=1, axis2=2) / np.maximum(denominator, 1)).mean(axis=1)
    return np.quantile(scores, [.025, .975]).tolist()


def save_model(name, model, labels, rule, x, predicted, suffix=""):
    bundle = {"question": name, "input_fields": INPUTS, "labels": labels, "rule": rule, "estimator": model}
    with TemporaryDirectory(dir=PRIVATE) as temp:
        path = Path(temp) / f"{name}{suffix}_model.joblib"
        joblib.dump(bundle, path, compress=3)
        saved = joblib.load(path)
        np.testing.assert_array_equal(predict(saved["estimator"], x, saved["rule"]), predicted)
        path.replace(PRIVATE / path.name)


def main():
    lock = json.loads((RESULTS / "selection.json").read_text())
    x, outcomes, partition, source = cohort()
    if source != lock["source"]:
        raise ValueError("Data changed after model selection.")
    train, test = partition >= 0, partition == -1
    PRIVATE.mkdir(exist_ok=True)
    reports = {}
    for name, (_, labels, _) in QUESTIONS.items():
        rule = lock["questions"][name]["selected"]
        y_train = outcomes.loc[train, name].to_numpy()
        observed = outcomes.loc[test, name].to_numpy()
        majority = int(np.bincount(y_train).argmax())
        baseline = np.full(len(observed), majority)
        model = fit(rule["family"], x.loc[train], y_train, rule["rounds"])
        predicted = predict(model, x.loc[test], rule)
        counts = confusion_matrix(observed, predicted, labels=range(len(labels)))
        class_report = classification_report(observed, predicted, labels=range(len(labels)),
                                             target_names=labels, output_dict=True, zero_division=0)
        reports[name] = {
            "labels": labels, "test_counts": counts.sum(axis=1).tolist(), "confusion": counts.tolist(),
            "majority_label": labels[majority], "majority_macro_f1": float(f1_score(observed, baseline, average="macro")),
            "majority_accuracy": float(accuracy_score(observed, baseline)),
            "accuracy": float(accuracy_score(observed, predicted)), "macro_f1": float(class_report["macro avg"]["f1-score"]),
            "macro_f1_interval": macro_interval(counts), "classes": {label: class_report[label] for label in labels},
        }
        logistic_rule = next(r for r in lock["questions"][name]["candidates"] if r["family"] == "logistic")
        logistic = fit("logistic", x.loc[train], y_train)
        logistic_pred = predict(logistic, x.loc[test], logistic_rule)
        reports[name]["logistic"] = {
            "cv_macro_f1": logistic_rule["cv_macro_f1"],
            "macro_f1": float(f1_score(observed, logistic_pred, average="macro")),
            "accuracy": float(accuracy_score(observed, logistic_pred)),
            "confusion": confusion_matrix(observed, logistic_pred).tolist(),
        }
        if name in [lock["leading_new_three_class"], "Q51_binary"]:
            save_model(name, model, labels, rule, x.loc[test], predicted)
        if name == "Q279":
            save_model(name, logistic, labels, logistic_rule, x.loc[test], logistic_pred, suffix="_logistic")
        print(name, reports[name]["macro_f1"], reports[name]["accuracy"], flush=True)
    winner = lock["leading_new_three_class"]
    ages = x.loc[train, "Q262"].to_numpy()
    y = outcomes.loc[train, winner].to_numpy()
    age_pattern = {}
    for lower, upper, label in [(0, 30, "Under 30"), (30, 45, "30–44"), (45, 60, "45–59"), (60, np.inf, "60+")]:
        age_pattern[label] = np.bincount(y[(ages >= lower) & (ages < upper)], minlength=3).tolist()
    write_json(RESULTS / "metrics.json", {"test_n": int(test.sum()), "leading_new_three_class": winner,
               "questions": reports, "winner_train_age_counts": age_pattern,
               "unknown_train_age_n": int(np.isnan(ages).sum())})


if __name__ == "__main__":
    main()

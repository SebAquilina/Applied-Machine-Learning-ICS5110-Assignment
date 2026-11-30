"""Refit Muscat's multinomial logistic regression on the three Q51 labels."""
import json
import platform
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, make_scorer
from sklearn.metrics import accuracy_score, mean_absolute_error, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from clean import HERE, MEMBER, RECORD, TARGET, LABELS, MAPPING, REFERENCE, digest, prepare
from q51_model_data import FEATURES, KEY, load_survey, proposed_split, align_split
from q51_performance import alert_counts, assignment_digest, choose_alert, save_json

CODES = list(range(len(LABELS)))
OLD = MEMBER / "results/logistic_regression"
RESULTS = HERE / "results"


def prepare_data():
    path = prepare()
    data = pd.read_csv(path).sort_values(KEY).reset_index(drop=True)
    four = load_survey(REFERENCE).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(data.drop(columns=TARGET), four.drop(columns=RECORD["target"]))
    original = four[RECORD["target"]]
    if not np.array_equal(data[TARGET], original.map(MAPPING)):
        raise ValueError("The grouped target is misaligned with the reference labels.")
    assignments = proposed_split(four)
    group = align_split(four, assignments)
    train, test = group.eq("train"), group.eq("test")
    # Stratify on the ORIGINAL answers to retain the four-class experiment's exact folds.
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(data.loc[train, FEATURES], original[train]))
    fold_ids = np.zeros(train.sum(), dtype=int)
    for number, (_, validation) in enumerate(folds, start=1):
        fold_ids[validation] = number
    hashes = {
        "csv_sha256": digest(path), "four_class_csv_sha256": RECORD["sha256"],
        "split_sha256": assignment_digest(assignments[[KEY, "split"]].sort_values(KEY)),
        "folds_sha256": assignment_digest(pd.DataFrame({KEY: data.loc[train, KEY], "fold": fold_ids})),
    }
    reference = json.loads((OLD / "metrics.json").read_text())
    if (hashes["split_sha256"], hashes["folds_sha256"]) != (
        reference["split"]["sha256"], reference["validation"]["sha256"]
    ):
        raise ValueError("The original split and fold fingerprints must match.")
    return data, original, train, test, folds, hashes


def fit_model(x_train, y_train, folds):
    estimator = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=1000))
    grid = [{"logisticregression__C": [0.01, 0.1, 1.0, 10.0],
             "logisticregression__class_weight": [weight]} for weight in [None, "balanced"]]
    scorer = make_scorer(f1_score, labels=CODES, average="macro", zero_division=0)
    search = GridSearchCV(estimator, grid, scoring=scorer, cv=folds, error_score="raise", n_jobs=1)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        search.fit(x_train, y_train)
        model = search.best_estimator_
        oof = cross_val_predict(model, x_train, y_train, cv=folds, method="predict_proba", n_jobs=1)
    if model.classes_.tolist() != CODES:
        raise ValueError("Unexpected class order.")
    validation = []
    for i, params in enumerate(search.cv_results_["params"]):
        validation.append({"C": params["logisticregression__C"],
                           "class_weight": params["logisticregression__class_weight"],
                           "macro_f1_mean": search.cv_results_["mean_test_score"][i],
                           "macro_f1_sd": search.cv_results_["std_test_score"][i],
                           "fold_scores": [search.cv_results_[f"split{k}_test_score"][i] for k in range(len(folds))]})
    cost_curve, cutoff = choose_alert(y_train, oof[:, 2])
    return model, validation, validation[search.best_index_], cost_curve, cutoff


def scores(y, pred, weights=None):
    return {"macro_f1": f1_score(y, pred, labels=CODES, average="macro", sample_weight=weights, zero_division=0),
            "accuracy": accuracy_score(y, pred, sample_weight=weights),
            "macro_recall": recall_score(y, pred, labels=CODES, average="macro", sample_weight=weights, zero_division=0),
            "mean_absolute_class_error": mean_absolute_error(y, pred, sample_weight=weights)}


def portable_probabilities(record, x):
    scaled = (x[record["features"]].to_numpy() - record["scaler_mean"]) / record["scaler_scale"]
    return softmax(scaled @ np.asarray(record["coefficients"]).T + record["intercepts"], axis=1)


def run():
    data, original, train, test, folds, hashes = prepare_data()
    x_train, y_train = data.loc[train, FEATURES], data.loc[train, TARGET]
    model, validation, selected, training_costs, cutoff = fit_model(x_train, y_train, folds)
    x_test, y_test = data.loc[test, FEATURES], data.loc[test, TARGET]
    probabilities = model.predict_proba(x_test)
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    artifact = {**hashes, "type": "StandardScaler + multinomial LogisticRegression (L2, lbfgs)",
                "features": FEATURES, "classes": CODES, "class_labels": LABELS,
                "C": classifier.C, "class_weight": classifier.class_weight,
                "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                "coefficients": classifier.coef_.tolist(), "intercepts": classifier.intercept_.tolist()}
    np.testing.assert_allclose(portable_probabilities(artifact, x_test), probabilities, atol=1e-12, rtol=0)
    old_model = json.loads((OLD / "model.json").read_text())
    old_p = portable_probabilities(old_model, x_test)
    old_hard = old_p.argmax(axis=1)
    old_metrics = json.loads((OLD / "metrics.json").read_text())
    np.testing.assert_array_equal(confusion_matrix(original[test], old_hard), old_metrics["test"]["confusion_actual_by_predicted"])
    prior_grouped = np.column_stack([old_p[:, 0], old_p[:, 1], old_p[:, 2:].sum(axis=1)])
    pred = model.predict(x_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train).predict(x_test)
    predictions = {"three_class_refit": pred, "four_class_pooled_scores": prior_grouped.argmax(axis=1),
                   "four_class_recoded_predictions": np.minimum(old_hard, 2), "always_never": baseline}
    weights = data.loc[test, ["meta_W_WEIGHT", "meta_S018"]].prod(axis=1)
    per_class = classification_report(y_test, pred, labels=CODES, target_names=LABELS,
                                      output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, pred, labels=CODES)
    older = (x_test["x_age"].ge(65) & x_test["x_age_missing"].eq(0)).to_numpy()
    thresholds = sorted({cutoff, 0.5, 0.25, 0.75})
    alert = {"chosen_cutoff": cutoff, "training_oof": training_costs, "miss_cost": 2, "false_alarm_cost": 1,
             "test": [alert_counts(y_test, probabilities[:, 2], t) for t in thresholds],
             "test_age_65_plus": [alert_counts(y_test[older], probabilities[older, 2], t) for t in thresholds]}
    counts = pd.crosstab(data[TARGET], pd.Series(np.where(train, "train", "test"), index=data.index))
    counts = counts.reindex(CODES)[["train", "test"]]
    counts["total"] = counts.sum(axis=1)
    counts["share"] = counts["total"] / len(data)
    counts.insert(0, "answer", LABELS)
    counts.index.name = "class"
    results = {"source": RECORD["source"], **hashes, "features": FEATURES, "class_order": LABELS,
               "rows": len(data), "train_n": int(train.sum()), "test_n": int(test.sum()),
               "validation": validation, "selected": selected,
               "test": {k: scores(y_test, p) for k, p in predictions.items()},
               "survey_weighted_test": {k: scores(y_test, p, weights) for k, p in predictions.items()},
               "confusion_actual_by_predicted": matrix.tolist(),
               "per_class": {k: per_class[k] for k in LABELS},
               "recurring_alert": alert,
               "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                            "matplotlib": matplotlib.__version__}}
    RESULTS.mkdir(exist_ok=True)
    from figures import make_figures
    with TemporaryDirectory(dir=RESULTS) as tmp:
        staging = Path(tmp)
        counts.to_csv(staging / "class_counts.csv")
        save_json(staging / "metrics.json", results)
        save_json(staging / "model.json", artifact)
        make_figures(staging, counts, results)
        for entry in staging.iterdir():
            entry.replace(RESULTS / entry.name)
    print(counts.to_string())
    print(f"Training CV selected C={selected['C']}, weights={selected['class_weight']}, macro-F1={selected['macro_f1_mean']:.5f}")
    print(pd.DataFrame(results["test"]).T.round(4).to_string())
    print("Test confusion matrix (rows = actual, columns = predicted):")
    print(matrix)
    return results


if __name__ == "__main__":
    run()

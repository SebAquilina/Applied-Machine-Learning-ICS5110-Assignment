"""Improve on Matthias Muscat's Q51 logistic regression, step by step, with his split and tests.

Every step uses the same 96,704 respondents, the same 80/20 train-test split and
the same five training folds as work/muscat (checked by SHA-256 against the
fingerprints in his results). Each step is chosen on mean cross-validated
macro-F1 over the training folds only, as Matthias did. The test set is scored
once per step at the end, for reporting.

Run from this folder after prepare.py:  python experiment.py [--quick]
"""
import argparse
import hashlib
import itertools
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, mean_absolute_error, precision_recall_fscore_support, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE / "private/q51_improved.csv"
RESULTS = HERE / "results"
KEY = "meta_source_row"
# Fingerprints of Matthias's split and folds, from work/muscat/results/logistic_regression/metrics.json.
SPLIT_SHA256 = "7d807fe1cb8217757fd8af4ed7ec86f56056aedd0f2b0934c5d77ecbd77fb0cf"
FOLDS_SHA256 = "c574cff340599c48a56166cb77e9aca6cba4a404dfb7f5302f89343b607789b2"
LABELS = {"target4": ["Never", "Rarely", "Sometimes", "Often"],
          "target3": ["Never", "Rarely", "Sometimes or often"],
          "binary_any": ["Never", "Any shortage"],
          "binary_recurring": ["Never or rarely", "Sometimes or often"]}
# Lowest class counted as a positive in the cost-weighted alert: recurring shortage for 3 and 4 answers.
FIRST_POSITIVE = {"target4": 2, "target3": 2, "binary_any": 1, "binary_recurring": 1}
TARGETS = list(LABELS)
MATTHIAS_TEST_MACRO_F1 = {"target4": 0.30434226452004676, "target3": 0.4318}  # his reported results


# ---------------------------------------------------------------- data and split
def assignment_digest(frame):
    """Same hashing rule as work/muscat/q51_performance.py."""
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def load():
    data = pd.read_csv(DATA).sort_values(KEY).reset_index(drop=True)
    data["binary_any"] = (data["target4"] > 0).astype(int)  # often, sometimes or rarely vs never
    data["binary_recurring"] = (data["target4"] >= 2).astype(int)  # sometimes or often vs rarely or never
    # Matthias's proposed_split: sort by key, stratify on the four answers, 80/20, seed 42.
    _, test_keys = train_test_split(data[KEY], test_size=0.20, random_state=42, stratify=data["target4"])
    split = np.where(data[KEY].isin(test_keys), "test", "train")
    if assignment_digest(pd.DataFrame({KEY: data[KEY], "split": split})) != SPLIT_SHA256:
        raise ValueError("Train-test split differs from Matthias's.")
    train = split == "train"
    tr = data[train].reset_index(drop=True)
    te = data[~train].reset_index(drop=True)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(tr, tr["target4"]))
    fold_id = np.zeros(len(tr), dtype=int)
    for number, (_, validation) in enumerate(folds, start=1):
        fold_id[validation] = number
    if assignment_digest(pd.DataFrame({KEY: tr[KEY], "fold": fold_id})) != FOLDS_SHA256:
        raise ValueError("Validation folds differ from Matthias's.")
    return tr, te, folds


def columns(data, prefix):
    return [c for c in data.columns if c.startswith(prefix)]


# ---------------------------------------------------------------- feature blocks
class CountryInteraction(BaseEstimator, TransformerMixin):
    """Country-specific slopes: country indicator times a standardised input.

    Means and spreads come from the rows the pipeline is fitted on. A missing
    answer (flag = 1) is set to the mean, so it contributes nothing.
    """

    def __init__(self, inputs=()):
        self.inputs = inputs

    def fit(self, X, y=None):
        self.countries_ = np.sort(X["meta_country"].unique())
        self.stats_ = {}
        for name in self.inputs:
            observed = X.loc[X[f"{name}_missing"].eq(0), name]
            self.stats_[name] = (observed.mean(), observed.std() or 1.0)
        return self

    def transform(self, X):
        onehot = (X["meta_country"].to_numpy()[:, None] == self.countries_[None, :]).astype(float)
        blocks = []
        for name in self.inputs:
            mean, sd = self.stats_[name]
            z = np.where(X[f"{name}_missing"].eq(1), 0.0, (X[name].to_numpy(float) - mean) / sd)
            blocks.append(onehot * z[:, None])
        return np.hstack(blocks)


class ImputedSpline(BaseEstimator, TransformerMixin):
    """Cubic spline basis for one input, with missing answers set to the training median."""

    def __init__(self, name="x_age", n_knots=5):
        self.name = name
        self.n_knots = n_knots

    def fit(self, X, y=None):
        observed = X.loc[X[f"{self.name}_missing"].eq(0), self.name]
        self.median_ = float(observed.median())
        self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                         extrapolation="constant").fit(self._values(X))
        return self

    def _values(self, X):
        return np.where(X[f"{self.name}_missing"].eq(1), self.median_, X[self.name]).reshape(-1, 1)

    def transform(self, X):
        return self.spline_.transform(self._values(X))


def design(data, features):
    """features: dict with 'numeric' columns, plus optional 'country', 'interact', 'spline'."""
    parts = [("numeric", StandardScaler(), features["numeric"])]
    if features.get("country"):
        parts.append(("country", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["meta_country"]))
    needed = ["meta_country"]
    for name in [*features.get("interact", ()), *features.get("spline", ())]:
        needed += [name, f"{name}_missing"]
    if features.get("interact"):
        parts.append(("interact", make_pipeline(CountryInteraction(tuple(features["interact"])), StandardScaler()),
                      sorted(set(needed))))
    for name in features.get("spline", ()):
        parts.append((f"spline_{name}", ImputedSpline(name), [name, f"{name}_missing"]))
    return ColumnTransformer(parts, remainder="drop")


# ---------------------------------------------------------------- models
def class_weights(y, strength):
    """strength 0 = unweighted, 1 = sklearn 'balanced', in between = partial correction."""
    classes, counts = np.unique(y, return_counts=True)
    balanced = len(y) / (len(classes) * counts)
    lookup = dict(zip(classes, balanced ** strength))
    return np.array([lookup[v] for v in y])


class WeightedLogistic(BaseEstimator, ClassifierMixin):
    """Multinomial L2 logistic regression with class weights of adjustable strength."""

    def __init__(self, C=1.0, strength=1.0):
        self.C = C
        self.strength = strength

    def fit(self, X, y):
        self.model_ = LogisticRegression(C=self.C, solver="lbfgs", max_iter=5000)
        self.model_.fit(X, y, sample_weight=class_weights(y, self.strength))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class WeightedOrdinal(BaseEstimator, ClassifierMixin):
    """Ordinal (all-threshold) logistic regression from the mord package, with class weights."""

    def __init__(self, alpha=1.0, strength=1.0):
        self.alpha = alpha
        self.strength = strength

    def fit(self, X, y):
        import mord
        self.model_ = mord.LogisticAT(alpha=self.alpha, max_iter=5000)
        self.model_.fit(np.asarray(X), np.asarray(y), sample_weight=class_weights(y, self.strength))
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X))


class WeightedBoosting(BaseEstimator, ClassifierMixin):
    """Reference only: gradient-boosted trees with country as a categorical input."""

    def __init__(self, learning_rate=0.1, max_leaf_nodes=31, max_iter=300, strength=1.0):
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_iter = max_iter
        self.strength = strength

    def fit(self, X, y):
        self.model_ = HistGradientBoostingClassifier(
            learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes, max_iter=self.max_iter,
            categorical_features=[0], l2_regularization=1.0, early_stopping=False, random_state=42)
        self.model_.fit(X, y, sample_weight=class_weights(y, self.strength))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class CountryCodes(BaseEstimator, TransformerMixin):
    """Country as an integer code in column 0, followed by the numeric inputs unscaled (for trees)."""

    def __init__(self, numeric=()):
        self.numeric = numeric

    def fit(self, X, y=None):
        self.countries_ = {c: i for i, c in enumerate(np.sort(X["meta_country"].unique()))}
        return self

    def transform(self, X):
        codes = X["meta_country"].map(self.countries_).fillna(-1).to_numpy(float)
        codes[codes < 0] = np.nan
        return np.column_stack([codes, X[list(self.numeric)].to_numpy(float)])


def build(step, params):
    if step["model"] == "boosting":
        return make_pipeline(CountryCodes(tuple(step["features"]["numeric"])), WeightedBoosting(**params))
    model = WeightedOrdinal(**params) if step["model"] == "ordinal" else WeightedLogistic(**params)
    return make_pipeline(design(None, step["features"]), model)


# ---------------------------------------------------------------- decision rule
def tune_multipliers(prob, y, classes):
    """Per-class multipliers on predicted probabilities that maximise macro-F1 (class 0 fixed at 1)."""
    grid = np.exp(np.linspace(np.log(0.2), np.log(5.0), 41))
    weights = np.ones(prob.shape[1])
    best = macro_f1(y, (prob * weights).argmax(1), classes)
    for _ in range(3):
        for k in range(1, prob.shape[1]):
            for value in grid:
                trial = weights.copy()
                trial[k] = value
                score = macro_f1(y, (prob * trial).argmax(1), classes)
                if score > best + 1e-12:
                    best, weights = score, trial
    return weights


def macro_f1(y, pred, classes, weights=None):
    return f1_score(y, pred, labels=classes, average="macro", zero_division=0, sample_weight=weights)


# ---------------------------------------------------------------- cross-validation
def fit_fold(step, params, tr, folds, target, k):
    fit_rows, valid_rows = folds[k]
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        model = step.get("builder", build)(step, params).fit(tr.iloc[fit_rows], tr[target].iloc[fit_rows])
        return k, model.predict_proba(tr.iloc[valid_rows])


def cross_validate(step, tr, folds, target, jobs):
    classes = list(range(len(LABELS[target])))
    configs = [dict(zip(step["grid"], values)) for values in itertools.product(*step["grid"].values())]
    tasks = [(i, k) for i in range(len(configs)) for k in range(len(folds))]
    outputs = Parallel(n_jobs=jobs)(delayed(fit_fold)(step, configs[i], tr, folds, target, k) for i, k in tasks)
    y = tr[target].to_numpy()
    candidates = []
    for i, params in enumerate(configs):
        oof = np.zeros((len(tr), len(classes)))
        for (j, k), (_, prob) in zip(tasks, outputs):
            if j == i:
                oof[folds[k][1]] = prob
        fold_scores = [macro_f1(y[v], oof[v].argmax(1), classes) for _, v in folds]
        candidates.append({"params": params, "mean_macro_f1": float(np.mean(fold_scores)),
                           "sd_macro_f1": float(np.std(fold_scores)), "fold_macro_f1": fold_scores, "oof": oof})
    best = max(candidates, key=lambda c: c["mean_macro_f1"])
    result = {"candidates": [{k: v for k, v in c.items() if k != "oof"} for c in candidates],
              "selected": {k: v for k, v in best.items() if k != "oof"}, "oof": best["oof"]}
    if step.get("multipliers"):
        # Honest estimate: tune on four folds' out-of-fold scores, score the fifth.
        nested = []
        for _, held in folds:
            rest = np.setdiff1d(np.arange(len(tr)), held)
            w = tune_multipliers(best["oof"][rest], y[rest], classes)
            nested.append(macro_f1(y[held], (best["oof"][held] * w).argmax(1), classes))
        result["multipliers"] = tune_multipliers(best["oof"], y, classes).tolist()
        result["selected"] = {**result["selected"], "mean_macro_f1_before_multipliers": result["selected"]["mean_macro_f1"],
                              "mean_macro_f1": float(np.mean(nested)), "sd_macro_f1": float(np.std(nested)),
                              "fold_macro_f1": nested}
    return result


# ---------------------------------------------------------------- test-set reporting
def scores(y, pred, classes, weights=None):
    return {"macro_f1": float(macro_f1(y, pred, classes, weights)),
            "accuracy": float(accuracy_score(y, pred, sample_weight=weights)),
            "macro_recall": float(recall_score(y, pred, labels=classes, average="macro", zero_division=0,
                                               sample_weight=weights)),
            "mean_absolute_class_error": float(mean_absolute_error(y, pred, sample_weight=weights)),
            "quadratic_weighted_kappa": float(cohen_kappa_score(y, pred, weights="quadratic", sample_weight=weights))}


def alert_counts(y, score, threshold, first=2):
    """Matthias's illustrative alert: 2 units per miss, 1 per false alarm. Positive = class >= first."""
    observed, flagged = np.asarray(y) >= first, np.asarray(score) >= threshold
    misses, alarms = int((observed & ~flagged).sum()), int((~observed & flagged).sum())
    return {"threshold": float(threshold), "respondents": int(observed.size), "hits": int((observed & flagged).sum()),
            "misses": misses, "false_alarms": alarms, "illustrative_cost": 2 * misses + alarms}


def choose_alert(y, oof_score, first=2):
    rows = [alert_counts(y, oof_score, step / 100, first) for step in range(0, 101, 5)]
    return min(rows, key=lambda r: (r["illustrative_cost"], -r["threshold"]))["threshold"]


def bootstrap_gain(y, pred, reference, classes, draws=1000):
    """Paired bootstrap over test respondents: macro-F1 gain over Matthias's step 0."""
    rng = np.random.default_rng(5110)
    gains = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        gains.append(macro_f1(y[i], pred[i], classes) - macro_f1(y[i], reference[i], classes))
    return [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))]


def evaluate(step, cv, tr, te, target):
    classes = list(range(len(LABELS[target])))
    with warnings.catch_warnings(), threadpool_limits(limits=4):
        warnings.simplefilter("error", ConvergenceWarning)
        model = step.get("builder", build)(step, cv["selected"]["params"]).fit(tr, tr[target])
        prob = model.predict_proba(te)
    multipliers = np.asarray(cv.get("multipliers", np.ones(len(classes))))
    pred = (prob * multipliers).argmax(1)
    y = te[target].to_numpy()
    weights = te["meta_W_WEIGHT"].to_numpy() * te["meta_S018"].to_numpy()
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    first = FIRST_POSITIVE[target]
    recurring = prob[:, first:].sum(axis=1)
    cutoff = choose_alert(tr[target].to_numpy(), cv["oof"][:, first:].sum(axis=1), first)
    older = (te["x_age"].ge(65) & te["x_age_missing"].eq(0)).to_numpy()
    positive = y >= first
    return pred, prob, {
        "test": scores(y, pred, classes), "survey_weighted_test": scores(y, pred, classes, weights),
        "per_class": [{"label": LABELS[target][c], "support": int(support[c]), "precision": float(precision[c]),
                       "recall": float(recall[c]), "f1": float(f1[c]), "predicted": int((pred == c).sum())}
                      for c in classes],
        "confusion_actual_by_predicted": confusion_matrix(y, pred, labels=classes).tolist(),
        "recurring_alert": {"positive_classes": LABELS[target][first:], "chosen_cutoff_from_training_oof": cutoff,
                            "roc_auc": float(roc_auc_score(positive, recurring)),
                            "average_precision": float(average_precision_score(positive, recurring)),
                            "test": [alert_counts(y, recurring, t, first) for t in sorted({0.5, cutoff})],
                            "test_age_65_plus": [alert_counts(y[older], recurring[older], t, first)
                                                 for t in sorted({0.5, cutoff})]},
    }


# ---------------------------------------------------------------- the ladder
def steps(tr):
    base = columns(tr, "x_")
    new = columns(tr, "n_")
    gdp = columns(tr, "g_")
    sensitivity = columns(tr, "s_")
    matthias_grid = {"C": [0.01, 0.1, 1.0, 10.0], "strength": [0.0, 1.0]}
    wider_grid = {"C": [0.001, 0.003, 0.01, 0.1, 1.0], "strength": [0.0, 1.0]}
    weight_grid = {"C": [0.001, 0.003, 0.01, 0.03, 0.1], "strength": [0.0, 0.25, 0.5, 0.75, 1.0]}
    rich = {"numeric": base + new, "country": True}
    interacted = {**rich, "interact": ["x_income", "x_financial_satisfaction"], "spline": ["x_age"]}
    return [
        {"id": "S0", "name": "Matthias's model (18 inputs)", "model": "logistic",
         "features": {"numeric": base}, "grid": matthias_grid},
        {"id": "S1", "name": "+ country", "model": "logistic",
         "features": {"numeric": base, "country": True}, "grid": wider_grid},
        {"id": "S2", "name": "+ 9 more survey questions", "model": "logistic", "features": rich, "grid": wider_grid},
        {"id": "S3", "name": "+ tuned class-weight strength", "model": "logistic", "features": rich, "grid": weight_grid},
        {"id": "S4", "name": "+ country-specific income slopes, age curve", "model": "logistic",
         "features": interacted, "grid": weight_grid},
        {"id": "S5", "name": "+ tuned decision rule", "model": "logistic", "features": interacted,
         "grid": weight_grid, "multipliers": True, "reuse": "S4"},
        {"id": "O1", "name": "Ordinal logistic regression (S2 inputs)", "model": "ordinal", "features": rich,
         "grid": {"alpha": [0.1, 1.0, 10.0], "strength": [0.0, 0.5, 1.0]}},
        {"id": "O2", "name": "Ordinal + tuned decision rule", "model": "ordinal", "features": rich,
         "grid": {"alpha": [0.1, 1.0, 10.0], "strength": [0.0, 0.5, 1.0]}, "multipliers": True, "reuse": "O1"},
        {"id": "G1", "name": "GDP per head instead of country (S3 settings)", "model": "logistic",
         "features": {"numeric": base + new + gdp}, "grid": weight_grid},
        {"id": "X1", "name": "Sensitivity: S3 + same-period hardship (Q52-Q55)", "model": "logistic",
         "features": {**rich, "numeric": base + new + sensitivity}, "grid": weight_grid},
        {"id": "R1", "name": "Reference: gradient-boosted trees (S2 inputs)", "model": "boosting",
         "features": rich, "grid": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "strength": [0.5, 1.0]},
         "multipliers": False},
        {"id": "R2", "name": "Reference: boosted trees + tuned decision rule", "model": "boosting", "features": rich,
         "grid": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "strength": [0.5, 1.0]},
         "multipliers": True, "reuse": "R1"},
    ]


def to_json(value):
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def run(target, only, jobs):
    tr, te, folds = load()
    ladder = [s for s in steps(tr) if not only or s["id"] in only or s.get("reuse") in only]
    if len(LABELS[target]) == 2:  # ordered models add nothing with two answers
        ladder = [s for s in ladder if s["model"] != "ordinal"]
    done, rows, predictions, reference = {}, [], {}, None
    for step in ladder:
        started = time.time()
        if step.get("reuse") in done:
            cv = dict(done[step["reuse"]])
            if step.get("multipliers"):
                cv = with_multipliers(cv, tr, folds, target)
        else:
            cv = cross_validate(step, tr, folds, target, jobs)
        done[step["id"]] = cv
        pred, prob, report = evaluate(step, cv, tr, te, target)
        if step["id"] == "S0":
            reference = pred
        y = te[target].to_numpy()
        classes = list(range(len(LABELS[target])))
        gain = bootstrap_gain(y, pred, reference, classes) if reference is not None and step["id"] != "S0" else None
        predictions[step["id"]] = {"pred": pred, "prob": prob}
        record = {"id": step["id"], "name": step["name"], "model": step["model"],
                  "n_inputs_before_encoding": len(step["features"]["numeric"]) + bool(step["features"].get("country")),
                  "cv": {k: v for k, v in cv.items() if k != "oof"}, **report,
                  "test_macro_f1_gain_vs_S0_95ci": gain, "seconds": round(time.time() - started, 1)}
        rows.append(to_json(record))
        print(f"{target} {step['id']:<3} cv {cv['selected']['mean_macro_f1']:.4f}  test {report['test']['macro_f1']:.4f}"
              f"  acc {report['test']['accuracy']:.3f}  qwk {report['test']['quadratic_weighted_kappa']:.3f}"
              f"  {cv['selected']['params']}  ({record['seconds']}s)  {step['name']}", flush=True)
    return rows, predictions, te


def with_multipliers(cv, tr, folds, target):
    classes = list(range(len(LABELS[target])))
    y = tr[target].to_numpy()
    nested = []
    for _, held in folds:
        rest = np.setdiff1d(np.arange(len(tr)), held)
        w = tune_multipliers(cv["oof"][rest], y[rest], classes)
        nested.append(macro_f1(y[held], (cv["oof"][held] * w).argmax(1), classes))
    selected = {**cv["selected"], "mean_macro_f1_before_multipliers": cv["selected"]["mean_macro_f1"],
                "mean_macro_f1": float(np.mean(nested)), "sd_macro_f1": float(np.std(nested)), "fold_macro_f1": nested}
    return {**cv, "selected": selected, "multipliers": tune_multipliers(cv["oof"], y, classes).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=[*TARGETS, "both", "binary"], default="both")
    parser.add_argument("--only", nargs="*", help="Run only these step ids, e.g. S0 S1")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    chosen = {"both": ["target4", "target3"], "binary": ["binary_any", "binary_recurring"]}.get(args.target, [args.target])
    for target in chosen:
        rows, predictions, te = run(target, args.only, args.jobs)
        payload = {"target": target, "classes": LABELS[target], "rows": 96704, "train_n": 77363, "test_n": len(te),
                   "split_sha256": SPLIT_SHA256, "folds_sha256": FOLDS_SHA256,
                   "matthias_reported_test_macro_f1": MATTHIAS_TEST_MACRO_F1.get(target),
                   "selection": "mean macro-F1 over Matthias's five training folds; test scored once per step",
                   "steps": rows,
                   "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                                "numpy": np.__version__, "pandas": pd.__version__}}
        suffix = "" if not args.only else "_partial"
        (RESULTS / f"{target}{suffix}.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
        # Respondent-level predictions stay private (they carry row keys).
        private = HERE / "private" / f"test_predictions_{target}{suffix}.npz"
        np.savez_compressed(private, key=te[KEY].to_numpy(), y=te[target].to_numpy(),
                            **{f"{k}_pred": v["pred"] for k, v in predictions.items()},
                            **{f"{k}_prob": v["prob"] for k, v in predictions.items()})


if __name__ == "__main__":
    main()

"""Fit separate boosted models for any shortage and for recurrence among shortages."""
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from study import ensemble_scores
from models import CATEGORICAL, lgb_input

CAPACITIES = {"cat": [200, 500], "lgb": [180, 450]}


def fit_binary(engine, rounds, x, y):
    if engine == "cat":
        model = CatBoostClassifier(iterations=rounds, depth=6, learning_rate=.085, l2_leaf_reg=5,
            loss_function="Logloss", random_seed=42, cat_features=CATEGORICAL, max_ctr_complexity=1,
            thread_count=3, verbose=False, allow_writing_files=False)
        return {"engine": engine, "model": model.fit(x,y)}
    if engine != "lgb":
        raise ValueError(f"Unknown tree engine: {engine}")
    levels = {c: sorted(x[c].unique().tolist()) for c in CATEGORICAL}
    model = LGBMClassifier(n_estimators=rounds, learning_rate=.055, num_leaves=15, reg_lambda=4,
        min_child_samples=55, colsample_bytree=.88, random_state=42, verbosity=-1, n_jobs=3,
        deterministic=True, force_col_wise=True)
    model.fit(lgb_input(x,levels), y, categorical_feature=CATEGORICAL)
    return {"engine": engine, "levels": levels, "model": model}


def binary_score(bundle, rounds, x):
    if bundle["engine"] == "cat":
        return bundle["model"].predict_proba(x, ntree_end=rounds, thread_count=3)[:,1]
    return bundle["model"].predict_proba(lgb_input(x,bundle["levels"]),num_iteration=rounds)[:,1]


def stage_scores(p_any, p_recurring_given_any):
    return np.column_stack([1-p_any, p_any*(1-p_recurring_given_any), p_any*p_recurring_given_any])


def raw_scores(artifact, x):
    out = np.zeros((len(x),3))
    for part in artifact["components"]:
        if part["kind"] == "flat":
            values = ensemble_scores(part["model"]["parts"], x)
        else:
            any_score = binary_score(part["first"], part["rounds"][0], x)
            recur_score = binary_score(part["second"], part["rounds"][1], x)
            values = stage_scores(any_score, recur_score)
        out += part["weight"] * values
    if not np.isfinite(out).all() or not np.allclose(out.sum(axis=1),1):
        raise ValueError("Invalid three-class scores.")
    return out


def classify(artifact, x):
    return (raw_scores(artifact,x) * artifact["multipliers"]).argmax(axis=1)

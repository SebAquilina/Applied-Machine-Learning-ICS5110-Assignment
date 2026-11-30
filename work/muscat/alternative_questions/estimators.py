"""Models shared by all targets. Each estimator learns transforms within the fitting fold."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from questions import CATEGORICAL, NUMERIC

ROUNDS = [100, 300]
FAMILIES = ["age_tree", "logistic", "lightgbm"]


def categories(frame, levels):
    result = frame.copy()
    for col in CATEGORICAL:
        result[col] = pd.Categorical(result[col], categories=levels[col])
    return result


def fit(family, x, y, rounds=None):
    if family == "age_tree":
        model = make_pipeline(SimpleImputer(strategy="median"),
                              DecisionTreeClassifier(max_depth=4, min_samples_leaf=150, random_state=42))
        return {"family": family, "model": model.fit(x[["Q262"]], y)}
    if family == "logistic":
        age = make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=6))
        numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        preprocess = ColumnTransformer([
            ("age", age, ["Q262"]), ("numeric", numeric, [c for c in NUMERIC if c != "Q262"]),
            ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ])
        model = make_pipeline(preprocess, LogisticRegression(C=0.5, max_iter=600))
        return {"family": family, "model": model.fit(x, y)}
    if family != "lightgbm":
        raise ValueError(f"Unknown model family {family}")
    levels = {c: sorted(x[c].unique()) for c in CATEGORICAL}
    model = LGBMClassifier(n_estimators=rounds, num_leaves=23, learning_rate=.065,
                           min_child_samples=60, reg_lambda=4, random_state=42,
                           n_jobs=2, verbosity=-1, deterministic=True, force_col_wise=True)
    model.fit(categories(x, levels), y, categorical_feature=CATEGORICAL)
    return {"family": family, "model": model, "levels": levels}


def probabilities(bundle, x, rounds=None):
    if bundle["family"] == "age_tree":
        return bundle["model"].predict_proba(x[["Q262"]])
    if bundle["family"] == "lightgbm":
        return bundle["model"].predict_proba(categories(x, bundle["levels"]), num_iteration=rounds)
    return bundle["model"].predict_proba(x)


def predict(bundle, x, rule):
    scores = probabilities(bundle, x, rule["rounds"])
    return np.argmax(scores * rule["multipliers"], axis=1)

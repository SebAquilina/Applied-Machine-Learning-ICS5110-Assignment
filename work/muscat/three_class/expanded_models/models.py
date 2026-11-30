"""Prepare the stated WVS input schema and fit the benchmark's model families."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = {"Q262": "age", "Q275": "education", "Q288": "income",
        "Q50": "financial_satisfaction", "Q47": "health"}
CATEGORICAL = ["B_COUNTRY_ALPHA", "N_REGION_ISO", "Q273", "Q260", "Q263", "Q285", "H_URBRURAL"]
NUMERIC = ["Q270", "Q274", "Q286", "Q287", "G_TOWNSIZE", "Q56", *[f"Q{i}" for i in range(131, 144)]]
INPUTS = [*BASE, "Q279", *CATEGORICAL, *NUMERIC]
MISSING = "__missing__"
LABELS = ["Never", "Rarely", "Sometimes or often"]
# All capacity choices are fixed before evaluation. Each shorter tree fit is a prefix.
CAPACITY = {"logistic": [1], "cat5": [220, 550], "cat7": [220, 550],
            "lgb15": [180, 450], "lgb31": [180, 450], "ordinal": [180, 450]}


def features(raw):
    missing = set(INPUTS).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing WVS input columns: {sorted(missing)}")
    frame = pd.DataFrame(index=raw.index)
    def valid(field):
        x = pd.to_numeric(raw[field], errors="raise")
        return x.where(x >= 0)
    for field, name in BASE.items():
        values = valid(field)
        frame[f"x_{name}"] = values.fillna(0)
        frame[f"x_{name}_missing"] = values.isna().astype(int)
    employment = valid("Q279")
    for code in range(2, 9):
        frame[f"x_employment_{code}"] = employment.eq(code).astype(int)
    frame["x_employment_missing"] = employment.isna().astype(int)
    frame["B_COUNTRY_ALPHA"] = raw["B_COUNTRY_ALPHA"].fillna(MISSING).astype(str)
    for field in CATEGORICAL[1:]:
        values = valid(field).astype("Int64").astype("string")
        if field == "N_REGION_ISO":
            values = frame["B_COUNTRY_ALPHA"] + "_" + values
        frame[field] = values.fillna(MISSING).astype(str)
    for field in NUMERIC:
        values = valid(field)
        if field in {"Q270", "Q274"}:
            values = values.clip(upper=15 if field == "Q270" else 10)
        frame[field] = values.astype(float)
    return frame


def lgb_input(frame, levels):
    result = frame.copy()
    for col in CATEGORICAL:
        result[col] = pd.Categorical(result[col], categories=levels[col])
    return result


def fit(family, rounds, x, y):
    if family == "logistic":
        numeric = [c for c in x if c not in CATEGORICAL]
        preprocess = ColumnTransformer([
            ("continuous", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                         StandardScaler()), numeric),
            ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL),
        ])
        estimator = make_pipeline(preprocess, LogisticRegression(C=0.35, max_iter=600, solver="lbfgs"))
        return {"family": family, "models": [estimator.fit(x, y)]}
    if family.startswith("cat"):
        estimator = CatBoostClassifier(iterations=rounds, depth=int(family[3:]),
            learning_rate=0.095, l2_leaf_reg=5, loss_function="MultiClass", random_seed=42,
            cat_features=CATEGORICAL, max_ctr_complexity=1, thread_count=3, verbose=False,
            allow_writing_files=False)
        return {"family": family, "models": [estimator.fit(x, y)]}
    levels = {c: sorted(x[c].unique().tolist()) for c in CATEGORICAL}
    x_numeric = lgb_input(x, levels)
    targets = [(y >= 1).astype(int), (y >= 2).astype(int)] if family == "ordinal" else [y]
    models = []
    for target in targets:
        estimator = LGBMClassifier(n_estimators=rounds, learning_rate=0.055,
            num_leaves=31 if family == "lgb31" else 15, reg_lambda=4.0,
            min_child_samples=55, colsample_bytree=0.88, random_state=42,
            verbosity=-1, n_jobs=3, deterministic=True, force_col_wise=True)
        models.append(estimator.fit(x_numeric, target, categorical_feature=CATEGORICAL))
    return {"family": family, "models": models, "levels": levels}


def proba(bundle, x, rounds):
    family, models = bundle["family"], bundle["models"]
    if family == "logistic":
        return models[0].predict_proba(x)
    if family.startswith("cat"):
        return models[0].predict_proba(x, ntree_end=rounds, thread_count=3)
    data = lgb_input(x, bundle["levels"])
    if family != "ordinal":
        return models[0].predict_proba(data, num_iteration=rounds)
    any_score, recurring = [m.predict_proba(data, num_iteration=rounds)[:, 1] for m in models]
    # Enforce P(any shortage) >= P(recurring shortage) when thresholds cross.
    midpoint = (any_score + recurring) / 2
    any_score, recurring = np.maximum(any_score, midpoint), np.minimum(recurring, midpoint)
    return np.column_stack([1 - any_score, any_score - recurring, recurring])


def ensemble_scores(parts, frame):
    return np.mean([proba(p["model"], frame, p["rounds"]) for p in parts], axis=0)

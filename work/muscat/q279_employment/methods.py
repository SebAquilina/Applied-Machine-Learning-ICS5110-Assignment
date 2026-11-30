"""Five estimators with a shared raw feature allowlist and fold-local preprocessing."""
import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from dataset import CATEGORICAL, NUMERIC

SETTINGS = {"svm": [0.1, 1.0], "least_squares": [None], "logistic": [0.1, 0.5, 2.0],
            "tree": [4, 8, 14], "kmeans": [3, 12, 36]}
NAMES = {"svm": "Linear SVM", "least_squares": "Linear regression", "logistic": "Logistic regression",
         "tree": "Decision tree", "kmeans": "K-means"}


def encoder(family):
    columns = NUMERIC
    transforms = []
    if family in {"logistic", "svm", "least_squares"}:
        columns = [c for c in NUMERIC if c != "Q262"]
        age = make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=6))
        transforms.append(("age", age, ["Q262"]))
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    transforms.extend([("numeric", numeric, columns),
                       ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL)])
    return ColumnTransformer(transforms)


def fit_encoded(family, setting, x, y):
    if family == "svm":
        estimator = LinearSVC(C=setting, dual=False, max_iter=3000, random_state=42)
    elif family == "least_squares":
        estimator = LinearRegression(tol=1e-6)
        return {"model": estimator.fit(x, np.eye(3)[y])}
    elif family == "logistic":
        estimator = LogisticRegression(C=setting, max_iter=700)
    elif family == "tree":
        estimator = DecisionTreeClassifier(max_depth=setting, min_samples_leaf=75, random_state=42)
    elif family == "kmeans":
        # Employment labels are first consulted after fitting the unsupervised centres.
        estimator = KMeans(n_clusters=setting, n_init=3, max_iter=160, random_state=42).fit(x)
        counts = np.bincount(3 * estimator.labels_ + y, minlength=3 * setting).reshape(setting, 3)
        return {"model": estimator, "cluster_counts": counts,
                "class_shares": (counts + 1) / (counts.sum(axis=1, keepdims=True) + 3)}
    else:
        raise ValueError(f"Unknown method: {family}")
    return {"model": estimator.fit(x, y)}


def scores(family, fitted, x):
    model = fitted["model"]
    if family == "kmeans":
        return fitted["class_shares"][model.predict(x)]
    if family == "svm":
        # Monotonic conversion for applying class factors. These are uncalibrated scores.
        return softmax(model.decision_function(x), axis=1)
    if family == "least_squares":
        values = np.maximum(model.predict(x), 0)
        return values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    return model.predict_proba(x)


def predict(bundle, x):
    encoded = bundle["encoder"].transform(x)
    values = scores(bundle["family"], bundle["fitted"], encoded)
    return (values * bundle["multipliers"]).argmax(axis=1)

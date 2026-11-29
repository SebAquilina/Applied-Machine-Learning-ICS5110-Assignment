"""Round 2: less obvious ideas, on the same respondents, split, folds and tests as experiment.py.

R2-1  Location within the country: region (N_REGION_ISO) and town size (G_TOWNSIZE).
R2-2  + economic worries and neighbourhood security: Q142-Q143 (worries about losing a job and
      about children's education), Q131-Q141 (neighbourhood security and precautions), Q56
      (living standard compared with parents), Q46 and Q49 (happiness, life satisfaction),
      Q48 (control over life).
R2-3  + every other survey question on a 0-10 or shorter scale (a broad screen). Q51-Q55 and
      inputs already used are left out. Nominal codes become indicators.
H1    Two-stage model on the R2-2 inputs: any shortage versus never, then how often among
      those with a shortage. Both stages are logistic regressions.
LCO   Countries the model has never seen: five folds of training countries. Shows whether
      country indicators or GDP per head carry over to new countries.

Every model is chosen on mean macro-F1 over Matthias's five training folds. Run: python experiment2.py
"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

import experiment as base
from experiment import (HERE, KEY, LABELS, TARGETS, RESULTS, CountryInteraction, ImputedSpline, WeightedLogistic,
                        bootstrap_gain, class_weights, columns, cross_validate, evaluate, load, macro_f1,
                        to_json, with_multipliers)

RAW = HERE.parents[2] / "04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv"
LOCATION_NUMERIC = ["G_TOWNSIZE"]
FOCUSED = ["Q131", "Q132", "Q133", "Q134", "Q135", "Q136", "Q137", "Q138", "Q139", "Q140", "Q141",
           "Q142", "Q143", "Q56", "Q46", "Q48", "Q49"]
NOMINAL = ["Q281", "Q282", "Q283", "Q284", "Q289"]  # occupation, sector, religious denomination
EXCLUDED = {"Q51", "Q52", "Q53", "Q54", "Q55",
            # Already among the inputs, or recodes of them.
            "Q47", "Q50", "Q260", "Q261", "Q262", "Q263", "Q270", "Q273", "Q274", "Q275", "Q275R", "Q279",
            "Q285", "Q286", "Q287", "Q288", "Q288R"}


def extra_columns(data):
    """Join the round 2 survey items to the prepared table by source row. Fixed coding rules only."""
    header = pd.read_csv(RAW, nrows=2000, low_memory=False)
    numeric_q = []
    for column in header.columns:
        if not column.startswith("Q") or column in EXCLUDED or column in NOMINAL:
            continue
        values = pd.to_numeric(header[column], errors="coerce")
        if values.notna().all() and values.max() <= 10 and not column.endswith(("A", "_ABREV", "_LOCAL", "CS9")):
            numeric_q.append(column)
    raw = pd.read_csv(RAW, usecols=["N_REGION_ISO", *LOCATION_NUMERIC, *numeric_q, *NOMINAL], low_memory=False)
    raw[KEY] = raw.index + 1
    raw = raw.set_index(KEY).loc[data[KEY]].reset_index()
    out = {KEY: raw[KEY]}
    out["region"] = np.where(raw["N_REGION_ISO"] > 0, raw["N_REGION_ISO"].astype(str), "missing")
    blocks = {"location": [], "focused": [], "broad": []}
    for column in [*LOCATION_NUMERIC, *numeric_q]:
        valid = raw[column] >= 0
        if valid.mean() < 0.5:  # mostly not asked: skip rather than add a near-constant column
            continue
        out[f"r_{column}"] = raw[column].where(valid, 0)
        out[f"r_{column}_missing"] = (~valid).astype(int)
        group = "location" if column in LOCATION_NUMERIC else "focused" if column in FOCUSED else "broad"
        blocks[group] += [f"r_{column}", f"r_{column}_missing"]
    for column in NOMINAL:
        out[f"nom_{column}"] = np.where(raw[column] >= 0, raw[column].astype(str), "missing")
    return data.merge(pd.DataFrame(out), on=KEY, validate="one_to_one"), blocks


def design(features):
    parts = [("numeric", StandardScaler(), features["numeric"])]
    categorical = (["meta_country"] if features.get("country") else []) + features.get("categorical", [])
    if categorical:
        parts.append(("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical))
    if features.get("interact"):
        needed = sorted({"meta_country", *features["interact"], *[f"{n}_missing" for n in features["interact"]]})
        parts.append(("interact", base.make_pipeline(CountryInteraction(tuple(features["interact"])),
                                                     StandardScaler()), needed))
    for name in features.get("spline", ()):
        parts.append((f"spline_{name}", ImputedSpline(name), [name, f"{name}_missing"]))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.3)


class Hurdle(BaseEstimator, ClassifierMixin):
    """Stage 1: any shortage vs never. Stage 2: frequency among those with a shortage."""

    def __init__(self, C=0.01, strength=0.75):
        self.C = C
        self.strength = strength

    def fit(self, X, y):
        y = np.asarray(y)
        self.first_ = WeightedLogistic(self.C, self.strength).fit(X, (y > 0).astype(int))
        positive = y > 0
        self.second_ = WeightedLogistic(self.C, self.strength).fit(X[positive], y[positive])
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        p_any = self.first_.predict_proba(X)[:, 1]
        return np.column_stack([1 - p_any, p_any[:, None] * self.second_.predict_proba(X)])


def build(step, params):
    model = Hurdle(**params) if step["model"] == "hurdle" else WeightedLogistic(**params)
    return base.make_pipeline(design(step["features"]), model)


def steps(tr, blocks):
    core = columns(tr, "x_") + columns(tr, "n_")
    location = {"numeric": core + blocks["location"], "country": True, "categorical": ["region"],
                "interact": ["x_income", "x_financial_satisfaction"], "spline": ["x_age"]}
    focused = {**location, "numeric": location["numeric"] + blocks["focused"]}
    broad = {**focused, "numeric": focused["numeric"] + blocks["broad"], "categorical": ["region"] + [f"nom_{c}" for c in NOMINAL]}
    grid = {"C": [0.003, 0.01, 0.03, 0.1], "strength": [0.5, 0.75, 1.0]}
    return [
        {"id": "S0", "name": "Matthias's model (18 inputs)", "model": "logistic",
         "features": {"numeric": columns(tr, "x_")}, "grid": {"C": [0.01, 0.1, 1.0, 10.0], "strength": [0.0, 1.0]}},
        {"id": "R2-1", "name": "S5 + region and town size", "model": "logistic", "features": location, "grid": grid,
         "multipliers": True},
        {"id": "R2-2", "name": "+ economic worries, neighbourhood security, wellbeing", "model": "logistic",
         "features": focused, "grid": grid, "multipliers": True},
        {"id": "R2-3", "name": f"+ broad screen of {len(blocks['broad']) // 2} more survey questions",
         "model": "logistic", "features": broad, "grid": grid, "multipliers": True},
        {"id": "H1", "name": "Two-stage model (R2-2 inputs)", "model": "hurdle", "features": focused, "grid": grid,
         "multipliers": True},
    ]


def unseen_countries(tr, target, step_configs, jobs):
    """Five folds of whole countries within the training rows; macro-F1 on the held-out countries."""
    countries = np.sort(tr["meta_country"].unique())
    order = np.random.default_rng(42).permutation(countries)
    group = {c: i % 5 for i, c in enumerate(order)}
    fold = tr["meta_country"].map(group).to_numpy()
    classes = list(range(len(LABELS[target])))

    def one(name, step, params, k):
        step = {**step, "features": step["features"]}
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = build(step, params).fit(tr[fold != k], tr.loc[fold != k, target])
            prob = model.predict_proba(tr[fold == k])
        return name, k, macro_f1(tr.loc[fold == k, target].to_numpy(), prob.argmax(1), classes)

    tasks = [(name, step, params, k) for name, (step, params) in step_configs.items() for k in range(5)]
    scores = Parallel(n_jobs=jobs)(delayed(one)(*task) for task in tasks)
    summary = {}
    for name in step_configs:
        values = [s for n, _, s in scores if n == name]
        summary[name] = {"mean_macro_f1": float(np.mean(values)), "fold_macro_f1": values}
    return {"country_folds": {c: int(g) for c, g in group.items()}, "results": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=[*TARGETS, "both", "binary"], default="both")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    chosen = {"both": ["target4", "target3"], "binary": ["binary_any", "binary_recurring"]}.get(args.target, [args.target])
    for target in chosen:
        tr, te, folds = load()
        tr, blocks = extra_columns(tr)
        te, _ = extra_columns(te)
        rows, predictions, done, reference = [], {}, {}, None
        classes = list(range(len(LABELS[target])))
        for step in steps(tr, blocks):
            if step["model"] == "hurdle" and len(LABELS[target]) == 2:
                continue  # a two-stage model needs more than two answers
            step = {**step, "builder": build}  # experiment.py fits models through this
            started = time.time()
            cv = cross_validate({**step, "multipliers": False}, tr, folds, target, args.jobs)
            if step.get("multipliers"):
                cv = with_multipliers(cv, tr, folds, target)
            done[step["id"]] = (step, cv)
            pred, prob, report = evaluate(step, cv, tr, te, target)
            reference = pred if step["id"] == "S0" else reference
            gain = None if step["id"] == "S0" else bootstrap_gain(te[target].to_numpy(), pred, reference, classes)
            predictions[step["id"]] = {"pred": pred, "prob": prob}
            rows.append(to_json({"id": step["id"], "name": step["name"], "model": step["model"],
                                 "cv": {k: v for k, v in cv.items() if k != "oof"}, **report,
                                 "test_macro_f1_gain_vs_S0_95ci": gain,
                                 "seconds": round(time.time() - started, 1)}))
            print(f"{target} {step['id']:<5} cv {cv['selected']['mean_macro_f1']:.4f}  test {report['test']['macro_f1']:.4f}"
                  f"  acc {report['test']['accuracy']:.3f}  qwk {report['test']['quadratic_weighted_kappa']:.3f}"
                  f"  {cv['selected']['params']}  ({rows[-1]['seconds']}s)  {step['name']}", flush=True)
        # Unseen countries: individual inputs only, + country indicators, + GDP per head, + region-free location.
        core = columns(tr, "x_") + columns(tr, "n_")
        configs = {
            "individual inputs only": ({"model": "logistic", "features": {"numeric": core}}, {"C": 0.01, "strength": 0.75}),
            "+ country indicators (S3)": ({"model": "logistic", "features": {"numeric": core, "country": True}},
                                          {"C": 0.01, "strength": 0.75}),
            "+ GDP per head (G1)": ({"model": "logistic", "features": {"numeric": core + columns(tr, "g_")}},
                                    {"C": 0.03, "strength": 0.75}),
            "+ GDP + worries, security, wellbeing": (
                {"model": "logistic", "features": {"numeric": core + columns(tr, "g_") + blocks["location"] + blocks["focused"]}},
                {"C": 0.03, "strength": 0.75}),
        }
        lco = unseen_countries(tr, target, configs, args.jobs)
        for name, result in lco["results"].items():
            print(f"{target} unseen countries  {result['mean_macro_f1']:.4f}  {name}", flush=True)
        payload = {"target": target, "classes": LABELS[target], "split_sha256": base.SPLIT_SHA256,
                   "folds_sha256": base.FOLDS_SHA256, "blocks": blocks, "steps": rows, "unseen_countries": lco}
        (RESULTS / f"round2_{target}.json").write_text(json.dumps(to_json(payload), indent=1, allow_nan=False) + "\n")
        np.savez_compressed(HERE / "private" / f"round2_test_predictions_{target}.npz", key=te[KEY].to_numpy(),
                            y=te[target].to_numpy(), **{f"{k}_pred": v["pred"] for k, v in predictions.items()},
                            **{f"{k}_prob": v["prob"] for k, v in predictions.items()})


if __name__ == "__main__":
    main()

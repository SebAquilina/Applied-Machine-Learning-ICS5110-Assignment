"""Refit the locked rule per family and measure classification and errors on identical respondents."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             adjusted_rand_score, silhouette_score)
from threadpoolctl import threadpool_limits

from dataset import HERE, INPUTS, LABELS, ORIGINAL, PRIVATE, RESULTS, load, write_json
from methods import encoder, fit_encoded, predict


def macro_interval(counts, seed=42):
    """Percentile interval conditional on the observed number of test answers per class."""
    rng = np.random.default_rng(seed)
    draws = np.stack([rng.multinomial(row.sum(), row / row.sum(), size=5000) for row in counts], axis=1)
    denominator = draws.sum(axis=1) + draws.sum(axis=2)
    scores = (2 * draws.diagonal(axis1=1, axis2=2) / np.maximum(denominator, 1)).mean(axis=1)
    return np.quantile(scores, [.025, .975]).tolist()


def paired_interval(y, old, new):
    """Resample paired decisions within each actual class, retaining test class counts."""
    # Each actual class has nine possible (prior prediction, new prediction) pairs.
    joint = np.bincount(y * 9 + old * 3 + new, minlength=27).reshape(3, 9)
    rng = np.random.default_rng(42)
    samples = [
        rng.multinomial(counts.sum(), counts / counts.sum(), size=5000)
        for counts in joint
    ]
    # Axes are replicate, actual class, prior prediction, new prediction.
    draws = np.stack(samples, axis=1).reshape(-1, 3, 3, 3)

    def macro_f1(confusion):
        correct = confusion.diagonal(axis1=1, axis2=2)
        denominator = confusion.sum(axis=1) + confusion.sum(axis=2)
        return (2 * correct / np.maximum(denominator, 1)).mean(axis=1)

    gain = macro_f1(draws.sum(axis=2)) - macro_f1(draws.sum(axis=3))
    return np.quantile(gain, [0.025, 0.975]).tolist()


GROUPS = {"Age": ["Q262"], "Education": ["Q275"], "Income": ["Q288"], "Financial satisfaction": ["Q50"],
          "Health": ["Q47"], "Household size": ["Q270"], "Children": ["Q274"], "Town size": ["G_TOWNSIZE"],
          "Country and region": ["B_COUNTRY_ALPHA", "N_REGION_ISO"], "Urban/rural": ["H_URBRURAL"], "Sex": ["Q260"]}


def evaluate(y, pred):
    counts = confusion_matrix(y, pred, labels=[0, 1, 2])
    report = classification_report(y, pred, labels=[0, 1, 2], target_names=LABELS,
                                   output_dict=True, zero_division=0)
    return {"macro_f1": report["macro avg"]["f1-score"], "accuracy": float(accuracy_score(y, pred)),
            "macro_recall": report["macro avg"]["recall"], "confusion": counts.tolist(),
            "macro_f1_95_interval": macro_interval(counts), "classes": {l: report[l] for l in LABELS}}


def permutation_rows(bundle, x, y, baseline):
    rng = np.random.default_rng(42)
    orders = [rng.permutation(len(y)) for _ in range(3)]
    for group, columns in GROUPS.items():
        effects = []
        for order in orders:
            changed = x.copy()
            changed[columns] = x.iloc[order][columns].to_numpy()
            effects.append(baseline - f1_score(y, predict(bundle, changed), average="macro"))
        yield {"family": bundle["family"], "group": group, "mean_macro_f1_drop": np.mean(effects),
               "repeat_1": effects[0], "repeat_2": effects[1], "repeat_3": effects[2]}


def main():
    data, record = load()
    selection = json.loads((RESULTS / "selection.json").read_text())
    if record["clean_sha256"] != selection["clean_sha256"]:
        raise ValueError("Cleaned data differs from validation.")
    train, test = data.fold >= 0, data.fold == -1
    x_train, x_test = data.loc[train, INPUTS], data.loc[test, INPUTS]
    y_train, y_test = data.loc[train, "employment_class"].to_numpy(), data.loc[test, "employment_class"].to_numpy()
    majority = int(np.bincount(y_train).argmax())
    baseline = evaluate(y_test, np.full(len(y_test), majority))
    reports, predictions, parameters, importance, subgroups = {}, {}, {}, [], []
    with TemporaryDirectory(dir=PRIVATE) as temp, threadpool_limits(limits=1):
        for family, item in selection["families"].items():
            rule = item["selected"]
            transform = encoder(family)
            encoded = transform.fit_transform(x_train)
            fitted = fit_encoded(family, rule["setting"], encoded, y_train)
            bundle = {"family": family, "fitted": fitted, "encoder": transform,
                      "multipliers": rule["multipliers"], "inputs": INPUTS, "labels": LABELS}
            pred = predict(bundle, x_test)
            predictions[family] = pred
            reports[family] = evaluate(y_test, pred)
            parameters[family] = bundle
            for code, label in enumerate(ORIGINAL, 1):
                keep = data.loc[test, "q279_original"].to_numpy() == code
                counts = np.bincount(pred[keep], minlength=3)
                subgroups.append({"family": family, "original_code": code, "answer": label, "n": int(keep.sum()),
                                  "pred_paid": counts[0], "pred_retired": counts[1], "pred_other": counts[2],
                                  "correct_group_rate": float((pred[keep] == y_test[keep]).mean())})
            importance.extend(permutation_rows(bundle, x_test, y_test, reports[family]["macro_f1"]))
            if family == "kmeans":
                counts = fitted["cluster_counts"]
                mapped = (fitted["class_shares"] * rule["multipliers"]).argmax(axis=1)
                clusters = fitted["model"].predict(transform.transform(x_test))
                silhouette = silhouette_score(transform.transform(x_test), clusters, sample_size=2000, random_state=42)
                reports[family]["clustering"] = {"test_adjusted_rand": float(adjusted_rand_score(y_test, clusters)),
                    "test_silhouette_n2000": float(silhouette),
                    "train_majority_purity": float(counts.max(axis=1).sum() / counts.sum()),
                    "clusters_mapped_per_class": np.bincount(mapped, minlength=3).tolist()}
                pd.DataFrame({"cluster": np.arange(len(counts)), "paid": counts[:, 0], "retired": counts[:, 1],
                              "other": counts[:, 2], "mapped_class": mapped}).to_csv(RESULTS / "clusters.csv", index=False)
            print(family, reports[family]["macro_f1"], flush=True)
        artifact = Path(temp) / "Q279_five_models.joblib"
        joblib.dump(parameters, artifact, compress=3)
        restored = joblib.load(artifact)
        for family, bundle in restored.items():
            np.testing.assert_array_equal(predict(bundle, x_test), predictions[family])
        artifact.replace(PRIVATE / artifact.name)
    ranked = sorted(selection["families"], key=lambda k: selection["families"][k]["selected"]["cv_macro_f1"], reverse=True)
    winner, second = ranked[:2]
    interval = paired_interval(y_test, predictions[second], predictions[winner])
    pd.DataFrame(importance).to_csv(RESULTS / "permutation.csv", index=False)
    pd.DataFrame(subgroups).to_csv(RESULTS / "original_answer_errors.csv", index=False)
    write_json(RESULTS / "metrics.json", {"train_n": len(y_train), "test_n": len(y_test), "majority": baseline,
               "families": reports, "selected": winner, "cv_runner_up": second, "paired_difference_interval": interval})


if __name__ == "__main__":
    main()

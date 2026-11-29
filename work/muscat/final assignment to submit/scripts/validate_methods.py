"""Compare settings by five-fold training macro-F1, then write the selected rules."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from threadpoolctl import threadpool_limits

from dataset import INPUTS, RESULTS, load, write_json
from methods import SETTINGS, encoder, fit_encoded, scores
import itertools


def fold_scores(y, predicted, folds, classes):
    cells = classes ** 2 * folds + classes * y + predicted
    counts = np.bincount(cells, minlength=5 * classes ** 2).reshape(5, classes, classes)
    denom = counts.sum(axis=1) + counts.sum(axis=2)
    return (2 * counts.diagonal(axis1=1, axis2=2) / np.maximum(denom, 1)).mean(axis=1)


def best_rule(scores, y, folds, family, rounds):
    classes = scores.shape[1]
    best = None
    for last in itertools.product((1.0, 1.25, 1.5, 2.0, 2.5, 3.0), repeat=classes - 1):
        weights = [1.0, *last]
        pred = np.argmax(scores * weights, axis=1)
        cv = fold_scores(y, pred, folds, classes)
        if best is None or cv.mean() > best["cv_macro_f1"]:
            best = {"family": family, "rounds": rounds, "multipliers": weights,
                    "cv_macro_f1": float(cv.mean()), "fold_macro_f1": cv.tolist()}
    return best


def validate(family, x, y, fold):
    candidates = {setting: np.full((len(y), 3), np.nan) for setting in SETTINGS[family]}
    for n in range(5):
        train, valid = fold != n, fold == n
        transform = encoder(family)
        x_train = transform.fit_transform(x.loc[train])
        x_val = transform.transform(x.loc[valid])
        for setting, out in candidates.items():
            estimator = fit_encoded(family, setting, x_train, y[train])
            out[valid] = scores(family, estimator, x_val)
        print(f"{family}: fold {n + 1}/5 complete", flush=True)
    rules = []
    for setting, out in candidates.items():
        if not np.isfinite(out).all() or not np.allclose(out.sum(axis=1), 1):
            raise ValueError(f"Invalid validation scores for {family}")
        rule = best_rule(out, y, fold, family, None)
        del rule["rounds"]
        rules.append({**rule, "setting": setting})
    return family, {"selected": max(rules, key=lambda r: r["cv_macro_f1"]), "candidates": rules}


def main():
    data, record = load()
    training = data.loc[data.fold >= 0]
    runner = partial(validate, x=training[INPUTS], y=training.employment_class.to_numpy(),
                     fold=training.fold.to_numpy())
    # Start the more expensive clustering first.
    families = ["kmeans", "logistic", "svm", "least_squares", "tree"]
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(runner, families))
    write_json(RESULTS / "selection.json", {"clean_sha256": record["clean_sha256"], "train_n": len(training),
               "families": results, "winner": max(results, key=lambda f: results[f]["selected"]["cv_macro_f1"])})
    for family, rows in results.items():
        print(family, rows["selected"], flush=True)


if __name__ == "__main__":
    main()

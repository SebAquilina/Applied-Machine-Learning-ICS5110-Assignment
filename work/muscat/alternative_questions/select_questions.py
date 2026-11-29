"""Choose all settings and the leading three-class alternative using training folds only."""
import itertools
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from estimators import FAMILIES, ROUNDS, fit, probabilities
from questions import QUESTIONS, RESULTS, cohort, write_json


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


def screen(name, x, outcomes, folds):
    y = outcomes[name].to_numpy()
    classes = int(y.max()) + 1
    choices = []
    for family in FAMILIES:
        capacities = ROUNDS if family == "lightgbm" else [None]
        predictions = {r: np.full((len(y), classes), np.nan) for r in capacities}
        for f in range(5):
            training, valid = folds != f, folds == f
            model = fit(family, x.loc[training], y[training], capacities[-1])
            for rounds in capacities:
                predictions[rounds][valid] = probabilities(model, x.loc[valid], rounds)
        for rounds, array in predictions.items():
            if not np.isfinite(array).all() or not np.allclose(array.sum(axis=1), 1):
                raise ValueError(f"Invalid out-of-fold predictions for {name}")
            choices.append(best_rule(array, y, folds, family, rounds))
    best = max(choices, key=lambda r: r["cv_macro_f1"])
    print(name, best, flush=True)
    return name, {"selected": best, "candidates": choices, "train_counts": np.bincount(y).tolist()}


def main():
    x, outcomes, partition, info = cohort()
    train = partition >= 0
    runner = partial(screen, x=x.loc[train], outcomes=outcomes.loc[train], folds=partition[train])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(runner, QUESTIONS))
    candidates = ["Q54", "Q273", "Q279"]
    winner = max(candidates, key=lambda name: results[name]["selected"]["cv_macro_f1"])
    write_json(RESULTS / "selection.json", {"source": info, "train_n": int(train.sum()),
               "questions": results, "leading_new_three_class": winner})
    print("Selected three-class alternative:", winner)


if __name__ == "__main__":
    main()

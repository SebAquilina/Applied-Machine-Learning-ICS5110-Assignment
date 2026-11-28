"""Lock model components and class score multipliers using training predictions only."""
import itertools
import json

import numpy as np
import pandas as pd

from models import CAPACITY
from validate import PRIVATE, RESULTS, TARGET, load_data, provenance

FACTORS = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5)


def macro_f1_by_fold(y, predicted, fold_id):
    counts = np.bincount(9 * fold_id + 3 * y + predicted, minlength=45).reshape(5, 3, 3)
    denom = counts.sum(axis=1) + counts.sum(axis=2)
    f1 = 2 * counts.diagonal(axis1=1, axis2=2) / np.maximum(denom, 1)
    return f1.mean(axis=1)


def pick_rule(parts, values, y, fold_id):
    best = None
    for rarely, recurring in itertools.product(FACTORS, repeat=2):
        multipliers = [1, rarely, recurring]
        pred = (values * multipliers).argmax(axis=1)
        folds = macro_f1_by_fold(y, pred, fold_id)
        mean_score = float(folds.mean())
        if best is None or mean_score > best["cv_macro_f1"]:
            best = {"parts": list(parts), "multipliers": multipliers, "cv_macro_f1": mean_score,
                    "fold_macro_f1": folds.tolist()}
    return best


def main():
    _, base, train, _, folds, hashes = load_data()
    source = provenance(hashes)
    if json.loads((PRIVATE / "validation_source.json").read_text()) != source:
        raise ValueError("Re-run validation on the current code and data before selection.")
    y = base.loc[train, TARGET].to_numpy()
    fold_id = np.full(len(y), -1, dtype=int)
    for i, (_, val) in enumerate(folds):
        fold_id[val] = i
    if np.any(fold_id < 0):
        raise ValueError("Incomplete validation assignment.")
    arrays, candidates = {}, []
    for family, capacities in CAPACITY.items():
        with np.load(PRIVATE / f"{family}.npz") as output:
            for rounds in capacities:
                name = f"{family}:{rounds}"
                arrays[name] = output[str(rounds)]
                candidates.append(pick_rule([name], arrays[name], y, fold_id))
    best_per_group = []
    for group in [("cat5", "cat7"), ("lgb15", "lgb31"), ("ordinal",), ("logistic",)]:
        choices = [r for r in candidates if r["parts"][0].split(":")[0] in group]
        best_per_group.append(max(choices, key=lambda r:r["cv_macro_f1"])["parts"][0])
    for count in range(2, len(best_per_group) + 1):
        for parts in itertools.combinations(best_per_group, count):
            values = np.mean([arrays[name] for name in parts], axis=0)
            candidates.append(pick_rule(parts, values, y, fold_id))
    best = max(candidates, key=lambda row:row["cv_macro_f1"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "selection.json").write_text(json.dumps({"source": source, "selected": best,
        "candidates": candidates, "selection_metric": "mean validation macro-F1 across the original five training folds",
        "decision_grid": list(FACTORS)}, indent=2, allow_nan=False) + "\n")
    print(pd.DataFrame({"components": [" + ".join(r["parts"]) for r in candidates],
                        "cv_macro_f1": [r["cv_macro_f1"] for r in candidates]})
          .sort_values("cv_macro_f1", ascending=False).head(8).to_string(index=False))
    print("Selected", best, flush=True)


if __name__ == "__main__":
    main()

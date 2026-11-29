"""Compare settings by five-fold training macro-F1, then write the selected rules."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from threadpoolctl import threadpool_limits

from dataset import INPUTS, RESULTS, load, write_json
from methods import SETTINGS, encoder, fit_encoded, scores
from select_questions import best_rule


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

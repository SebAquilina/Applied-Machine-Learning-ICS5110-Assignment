"""Additional three-class topics named in the handover, analysed on their joint eligible subset."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from sklearn.metrics import accuracy_score, f1_score

from estimators import fit, predict
from questions import FREQUENCY, RESULTS, cohort, write_json
from select_questions import screen

EXTRA = {
    "Q53": ("Q53", ["Never", "Rarely", "Sometimes or often"], FREQUENCY),
    "Q131": ("Q131", ["Quite secure", "Very secure", "Not very or not at all secure"],
             {2: 0, 1: 1, 3: 2, 4: 2}),
}


def main():
    x, outcomes, partition, source = cohort(EXTRA)
    train, test = partition >= 0, partition < 0
    runner = partial(screen, x=x.loc[train], outcomes=outcomes.loc[train], folds=partition[train])
    with ThreadPoolExecutor(max_workers=2) as pool:
        choices = dict(pool.map(runner, EXTRA))
    write_json(RESULTS / "handover_selection.json", {"source": source, "questions": choices})
    results = {}
    for name, (_, labels, _) in EXTRA.items():
        train_y, test_y = outcomes.loc[train, name], outcomes.loc[test, name]
        rule = choices[name]["selected"]
        model = fit(rule["family"], x.loc[train], train_y, rule["rounds"])
        pred = predict(model, x.loc[test], rule)
        majority = [int(train_y.mode().iloc[0])] * len(test_y)
        results[name] = {"labels": labels, "counts": test_y.value_counts().sort_index().tolist(),
                         "test_macro_f1": float(f1_score(test_y, pred, average="macro")),
                         "accuracy": float(accuracy_score(test_y, pred)),
                         "majority_macro_f1": float(f1_score(test_y, majority, average="macro"))}
    write_json(RESULTS / "handover_metrics.json", {"train_n": int(train.sum()), "test_n": int(test.sum()),
               "questions": results})
    print(results)


if __name__ == "__main__":
    main()

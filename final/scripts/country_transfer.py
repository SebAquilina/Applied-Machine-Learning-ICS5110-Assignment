"""Compare unseen-country transfer with a size- and class-matched mixed-country control."""
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from dataset import INPUTS, RESULTS, load, write_json
from methods import encoder, fit_encoded, scores


def evaluate_fit(training, testing):
    transform = encoder("logistic")
    fit_x = transform.fit_transform(training[INPUTS])
    fit = fit_encoded("logistic", 1.0, fit_x, training.employment_class.to_numpy())
    test_x = transform.transform(testing[INPUTS])
    prediction = scores("logistic", fit, test_x).argmax(axis=1)
    return confusion_matrix(testing.employment_class, prediction, labels=[0, 1, 2])


def macro_f1(counts):
    return float((2 * counts.diagonal() / (counts.sum(axis=0) + counts.sum(axis=1))).mean())


def main():
    data, _ = load()
    train = data.loc[data.fold >= 0]
    test = data.loc[data.fold == -1]
    group = "B_COUNTRY_ALPHA"
    assert set(train[group]) == set(test[group])
    seen = np.zeros(len(test), dtype=int)
    totals = {key: np.zeros((3, 3), dtype=int) for key in ["unseen", "mixed"]}
    rng = np.random.default_rng(5110)
    folds = []
    with threadpool_limits(limits=1):
        for idx, omit in GroupKFold(n_splits=5).split(train, groups=train[group]):
            training = train.iloc[idx]
            countries = sorted(train.iloc[omit][group].unique().tolist())
            mask = test[group].isin(countries)
            seen += mask.to_numpy()
            testing = test.loc[mask]
            assert not set(training[group]).intersection(countries)
            # Sample from the original training rows only, with matching totals per outcome.
            control_indices = []
            for label, count in training.employment_class.value_counts().sort_index().items():
                pool = train.index[train.employment_class == label]
                control_indices.extend(rng.choice(pool, size=count, replace=False))
            control = train.loc[sorted(control_indices)]
            assert set(countries).issubset(control[group].unique())
            assert control.employment_class.value_counts().equals(training.employment_class.value_counts())
            record = {"held_out_countries": countries, "train_n_per_fit": len(training), "test_n": len(testing)}
            for name, sample in [("unseen", training), ("mixed", control)]:
                counts = evaluate_fit(sample, testing)
                totals[name] += counts
                record[name] = {"confusion": counts.tolist(), "macro_f1": macro_f1(counts)}
            folds.append(record)
    np.testing.assert_array_equal(seen, 1)
    write_json(RESULTS / "country_transfer.json", {
        "test_n": len(test), "countries": int(test[group].nunique()), "fixed_C": 1.0,
        "class_factors": [1, 1, 1], "control_seed": 5110, "folds": folds,
        "pooled": {k: {"confusion": cm.tolist(), "macro_f1": macro_f1(cm)} for k, cm in totals.items()}})
    print({k: macro_f1(cm) for k, cm in totals.items()})


if __name__ == "__main__":
    main()

"""Check the cleaned table and every held-out prediction against the raw WVS release."""
import json
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from dataset import CSV, HERE, INPUTS, LABELS, RAW, RESULTS


def main():
    raw = pd.read_csv(RAW, usecols=INPUTS + ["Q279", "Q51"])
    eligible = raw.Q279.between(1, 8)
    observed = raw.loc[eligible]
    target = np.select([observed.Q279 <= 3, observed.Q279 == 4], [0, 1], default=2)
    table = pd.read_csv(CSV, dtype={c: str for c in ["Q260", "H_URBRURAL", "B_COUNTRY_ALPHA", "N_REGION_ISO"]})
    np.testing.assert_array_equal(table.q279_original, observed.Q279)
    np.testing.assert_array_equal(table.employment_class, target)
    for col in INPUTS:
        if col == "B_COUNTRY_ALPHA":
            np.testing.assert_array_equal(table[col], observed[col])
        elif col in ["Q260", "H_URBRURAL", "N_REGION_ISO"]:
            s = observed[col]
            strings = s.astype(str)
            if col == "N_REGION_ISO":
                strings = observed.B_COUNTRY_ALPHA + "_" + strings
            np.testing.assert_array_equal(table[col], strings.where(s >= 0, "Missing"))
        else:
            np.testing.assert_allclose(table[col], observed[col].where(observed[col] >= 0), equal_nan=True)
    assignments = pd.Series(-2, index=raw.index)
    historical = raw.Q51.between(1,4)
    for rows, strata in [(raw.index[historical], 4 - raw.loc[historical, "Q51"]),
                         (observed.index[~historical[eligible]], pd.Series(target, index=observed.index)[~historical[eligible]])]:
        train, test = train_test_split(rows, test_size=.20, random_state=42, stratify=strata)
        train = np.sort(train)
        assignments.loc[test] = -1
        folds = StratifiedKFold(5, shuffle=True, random_state=42).split(train, strata.loc[train])
        for f, (_, valid) in enumerate(folds):
            assignments.loc[train[valid]] = f
    np.testing.assert_array_equal(assignments[eligible], table.fold)
    is_test = table.fold.to_numpy() == -1
    y = target[is_test]
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    subs = pd.read_csv(RESULTS / "original_answer_errors.csv")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "inputs.csv"
        observed.loc[is_test, INPUTS].to_csv(path, index=False)
        result = subprocess.run([sys.executable, str(HERE / "scripts/predict.py"), str(path), "--model", str(HERE / "private/Q279_five_models.joblib")], capture_output=True, check=True)
        predicted = pd.read_csv(BytesIO(result.stdout))
    raw_codes = observed.loc[is_test, "Q279"].to_numpy()
    for family, row in metrics["families"].items():
        pred = pd.Categorical(predicted[family], categories=LABELS).codes
        assert (pred >= 0).all()
        np.testing.assert_array_equal(confusion_matrix(y, pred), row["confusion"])
        np.testing.assert_allclose([f1_score(y, pred, average="macro"), accuracy_score(y, pred)],
                                   [row["macro_f1"], row["accuracy"]])
        for sub in subs[subs.family == family].itertuples():
            counts = np.bincount(pred[raw_codes == sub.original_code], minlength=3)
            np.testing.assert_array_equal(counts, [sub.pred_paid, sub.pred_retired, sub.pred_other])
    print(f"Verified all {len(table):,} cleaned records, partitions, and predictions from five methods on {len(y):,} test cases.")


if __name__ == "__main__":
    main()

"""Prepare the Q279-only cohort, retaining existing respondent assignments."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
MEMBER = HERE.parent
sys.path.insert(0, str(MEMBER / "alternative_questions"))
from questions import CATEGORICAL, INPUTS, NUMERIC, QUESTIONS, RAW, RAW_SHA, features, write_json
from q51_model_data import KEY, TARGET as HISTORIC_TARGET, proposed_split
from q51_performance import assignment_digest

LABELS = QUESTIONS["Q279"][1]
CODES = QUESTIONS["Q279"][2]
ORIGINAL = ["Full-time", "Part-time", "Self-employed", "Retired / pensioned",
            "Homemaker", "Student", "Unemployed", "Other"]
PRIVATE = HERE / "private"
RESULTS = HERE / "results"
CSV = PRIVATE / "Q279_clean.csv"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def assign_folds(partition, rows, stratify):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (_, validation) in enumerate(splitter.split(rows, stratify)):
        partition[rows[validation]] = fold


def partitions(raw):
    # Reproduce the original run, including its one-based keys and ordered training rows.
    valid = raw.Q51.isin([1, 2, 3, 4])
    old = pd.DataFrame({KEY: raw.index[valid] + 1, HISTORIC_TARGET: (4 - raw.loc[valid, "Q51"]).to_numpy()})
    groups = proposed_split(old)
    train = groups.loc[groups.split == "train", KEY].to_numpy() - 1
    partition = np.full(len(raw), -2, dtype=int)
    partition[groups.loc[groups.split == "test", KEY].to_numpy() - 1] = -1
    assign_folds(partition, train, 4 - raw.loc[train, "Q51"])
    split_hash = assignment_digest(groups[[KEY, "split"]].sort_values(KEY))
    fold_hash = assignment_digest(pd.DataFrame({KEY: train + 1, "fold": partition[train] + 1}))
    prior = json.loads((MEMBER / "results/logistic_regression/metrics.json").read_text())
    if (split_hash, fold_hash) != (prior["split"]["sha256"], prior["validation"]["sha256"]):
        raise ValueError("Historical respondent assignments changed.")
    new = raw.index[~valid & raw.Q279.isin(CODES)].to_numpy()
    new_labels = raw.loc[new, "Q279"].map(CODES)
    train_new, test_new = train_test_split(new, stratify=new_labels, test_size=.20, random_state=42)
    train_new.sort()
    assign_folds(partition, train_new, raw.loc[train_new, "Q279"].map(CODES))
    partition[test_new] = -1
    return partition, {"historic_split_sha256": split_hash, "historic_folds_sha256": fold_hash,
                       "new_train_n": len(train_new), "new_test_n": len(test_new)}


def main():
    if digest(RAW) != RAW_SHA:
        raise ValueError("Use the verified Wave 7 cross-national v6.0 CSV.")
    raw = pd.read_csv(RAW, usecols=INPUTS + ["Q279", "Q51"])
    valid = raw.Q279.isin(CODES)
    partition, info = partitions(raw)
    cleaned = features(raw.loc[valid])
    cleaned["q279_original"] = raw.loc[valid, "Q279"].astype(int)
    cleaned["employment_class"] = cleaned.q279_original.map(CODES).astype(int)
    cleaned["fold"] = partition[valid]
    assert set(cleaned.fold.unique()) == set(range(-1, 5))
    PRIVATE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    temporary = CSV.with_suffix(".tmp")
    cleaned.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(CSV)
    train = cleaned.fold >= 0
    miss = cleaned[INPUTS].isna() | cleaned[INPUTS].eq("Missing")
    counts = pd.crosstab(cleaned.q279_original, np.where(train, "train", "test"))
    counts["total"] = counts.sum(axis=1)
    counts["answer"] = ORIGINAL
    counts["class"] = [LABELS[CODES[k]] for k in counts.index]
    counts.to_csv(RESULTS / "answer_counts.csv")
    pd.DataFrame({"train_missing": miss.loc[train].sum(), "test_missing": miss.loc[~train].sum(),
                  "all_missing": miss.sum()}).rename_axis("field").to_csv(RESULTS / "missingness.csv")
    record = {**info, "raw_sha256": RAW_SHA, "clean_sha256": digest(CSV), "source_n": len(raw),
              "valid_n": len(cleaned), "train_n": int(train.sum()), "test_n": int((~train).sum()),
              "excluded_target_codes": {str(k): int(v) for k, v in raw.loc[~valid, "Q279"].value_counts().items()},
              "rows_with_missing_input": int(miss.any(axis=1).sum()), "inputs": INPUTS,
              "fold_counts": cleaned.fold.value_counts().sort_index().to_dict()}
    write_json(RESULTS / "cleaning.json", record)
    print(record, flush=True)


def load():
    record = json.loads((RESULTS / "cleaning.json").read_text())
    if digest(CSV) != record["clean_sha256"]:
        raise ValueError("Rebuild Q279_clean.csv before fitting.")
    return pd.read_csv(CSV, dtype={field: str for field in CATEGORICAL}), record


if __name__ == "__main__":
    main()

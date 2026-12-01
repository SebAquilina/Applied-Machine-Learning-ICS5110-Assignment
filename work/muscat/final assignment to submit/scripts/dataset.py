"""Prepare the Q279-only cohort, retaining existing respondent assignments."""
import hashlib
import json
from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent.parent
RAW_NAME = "WVS_Cross-National_Wave_7_csv_v6_0.csv"
local_raw = HERE / "data" / RAW_NAME
shared_raw = next((p / "04_data" / "raw" / RAW_NAME for p in HERE.parents if (p / "04_data").is_dir()), local_raw)
RAW = Path(os.environ.get("WVS_RAW_CSV", local_raw if local_raw.is_file() else shared_raw))
RAW_SHA = "593a18671f9edd4d53d1e0cf2101c8f5a34b159c5bed9da4de9bd07bc8d56cd4"
CATEGORICAL = ["B_COUNTRY_ALPHA", "N_REGION_ISO", "H_URBRURAL", "Q260"]
NUMERIC = ["Q262", "Q275", "Q288", "Q50", "Q47", "Q270", "Q274", "G_TOWNSIZE"]
INPUTS = CATEGORICAL + NUMERIC
KEY = "meta_source_row"
HISTORIC_TARGET = "target_frequency"
LABELS = ["Paid employment", "Retired or pensioned", "Other reported status"]
CODES = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2, 7: 2, 8: 2}
ORIGINAL = ["Full-time", "Part-time", "Self-employed", "Retired / pensioned",
            "Homemaker", "Student", "Unemployed", "Other"]
PRIVATE = HERE / "private"
RESULTS = HERE / "results"
CSV = PRIVATE / "Q279_clean.csv"


def features(raw):
    frame = raw[INPUTS].copy()
    country = frame["B_COUNTRY_ALPHA"].astype("string").fillna("Missing")
    frame["B_COUNTRY_ALPHA"] = country.astype(str)
    for col in INPUTS[1:]:
        values = pd.to_numeric(frame[col], errors="raise")
        values = values.where(values >= 0)
        if col in CATEGORICAL:
            values = values.astype("Int64").astype("string")
            if col == "N_REGION_ISO":
                values = country + "_" + values
            frame[col] = values.fillna("Missing").astype(str)
        else:
            frame[col] = values.astype(float)
    return frame


def write_json(path, record):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def assignment_digest(frame):
    """Hash the ordered CSV including its header, using LF line endings."""
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def proposed_split(data):
    """80/20 split stratified by Q51, seeded after sorting by the stable source-row key."""
    ordered = data.sort_values(KEY)
    _, test_keys = train_test_split(
        ordered[KEY], test_size=0.20, random_state=42, stratify=ordered[HISTORIC_TARGET],
    )
    return pd.DataFrame({
        KEY: ordered[KEY], "split": np.where(ordered[KEY].isin(test_keys), "test", "train"),
    }).reset_index(drop=True)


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
    expected = ("7d807fe1cb8217757fd8af4ed7ec86f56056aedd0f2b0934c5d77ecbd77fb0cf",
                "c574cff340599c48a56166cb77e9aca6cba4a404dfb7f5302f89343b607789b2")
    if (split_hash, fold_hash) != expected:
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

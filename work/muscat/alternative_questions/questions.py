"""Survey definitions, shared predictors and the respondent partitions."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MEMBER = HERE.parent
RESULTS = HERE / "results"
PRIVATE = HERE / "private"
sys.path.insert(0, str(MEMBER / "three_class" / "expanded_models"))
from validate import KEY, RAW, RAW_SHA, prepare_data

CATEGORICAL = ["B_COUNTRY_ALPHA", "N_REGION_ISO", "H_URBRURAL", "Q260"]
NUMERIC = ["Q262", "Q275", "Q288", "Q50", "Q47", "Q270", "Q274", "G_TOWNSIZE"]
INPUTS = CATEGORICAL + NUMERIC
FREQUENCY = {4: 0, 3: 1, 2: 2, 1: 2}
QUESTIONS = {
    "Q51": ("Q51", ["Never", "Rarely", "Sometimes or often"], FREQUENCY),
    "Q54": ("Q54", ["Never", "Rarely", "Sometimes or often"], FREQUENCY),
    "Q273": ("Q273", ["Married or cohabiting", "Divorced, separated or widowed", "Single"], {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2}),
    "Q279": ("Q279", ["Paid employment", "Retired or pensioned", "Other reported status"], {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2, 7: 2, 8: 2}),
    "Q51_binary": ("Q51", ["Never", "Any food shortage"], {4: 0, 3: 1, 2: 1, 1: 1}),
}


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


def cohort(extra_questions=None):
    definitions = {**QUESTIONS, **(extra_questions or {})}
    with RAW.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != RAW_SHA:
            raise ValueError("Use the verified WVS Wave 7 v6.0 release.")
    base, original, train, test, folds, fingerprints = prepare_data()
    targets = {q[0] for q in definitions.values()}
    assert targets.isdisjoint(INPUTS)
    raw = pd.read_csv(RAW, usecols=[*INPUTS, *sorted(targets)])
    raw = raw.iloc[base[KEY].to_numpy() - 1].reset_index(drop=True)
    np.testing.assert_array_equal(4 - raw["Q51"], original)
    partition = np.full(len(raw), -1, dtype=int)
    train_rows = np.flatnonzero(train)
    for number, (_, validation) in enumerate(folds):
        partition[train_rows[validation]] = number
    np.testing.assert_array_equal(partition == -1, test)
    outcomes = pd.DataFrame({name: raw[field].map(codes)
                             for name, (field, labels, codes) in definitions.items()})
    valid = outcomes.notna().all(axis=1)
    cohort_hash = hashlib.sha256(base.loc[valid, KEY].to_numpy(dtype="<i8").tobytes()).hexdigest()
    info = {"raw_sha256": RAW_SHA, **fingerprints, "cohort_sha256": cohort_hash,
            "original_n": len(raw), "common_n": int(valid.sum()),
            "original_train_n": int(train.sum()), "original_test_n": int(test.sum()),
            "invalid_by_target": {k: int(v) for k, v in outcomes.isna().sum().items()}}
    return (features(raw.loc[valid]).reset_index(drop=True), outcomes.loc[valid].astype(int).reset_index(drop=True),
            partition[valid], info)


def write_json(path, record):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

"""Generate training-only out-of-fold class scores on the five original folds."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from models import CAPACITY, INPUTS, features, fit, proba

HERE = Path(__file__).resolve().parent
THREE = HERE.parent
PRIVATE = HERE / "private"
RESULTS = HERE / "results"
sys.path.insert(0, str(THREE))
from experiment import FEATURES, KEY, TARGET, prepare_data

RAW = HERE.parents[3] / "04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv"
RAW_SHA = "593a18671f9edd4d53d1e0cf2101c8f5a34b159c5bed9da4de9bd07bc8d56cd4"


def load_data():
    with RAW.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != RAW_SHA:
            raise ValueError("Unexpected WVS release. Use the team's version 6.0 file.")
    base, _, train, test, folds, hashes = prepare_data()
    prior = json.loads((THREE / "results/metrics.json").read_text())
    if any(hashes[k] != prior[k] for k in hashes):
        raise ValueError("The data or respondent assignments have changed.")
    raw = pd.read_csv(RAW, usecols=INPUTS + ["Q51"])
    kept = raw.Q51.isin([1, 2, 3, 4])
    np.testing.assert_array_equal(raw.index[kept] + 1, base[KEY])
    np.testing.assert_array_equal(raw.loc[kept, "Q51"].map({4: 0, 3: 1, 2: 2, 1: 2}), base[TARGET])
    x = features(raw.loc[kept, INPUTS].reset_index(drop=True))
    np.testing.assert_array_equal(x[FEATURES], base[FEATURES])
    return x, base, train, test, folds, hashes


def provenance(hashes):
    code = hashlib.sha256()
    for name in ["models.py", "validate.py"]:
        code.update((HERE / name).read_bytes())
    return {**hashes, "raw_sha256": RAW_SHA, "validation_code_sha256": code.hexdigest()}


def generate_family(family, x, y, folds):
    scores = {str(r): np.empty((len(y), 3)) for r in CAPACITY[family]}
    for i, (tr, va) in enumerate(folds, 1):
        bundle = fit(family, max(CAPACITY[family]), x.iloc[tr], y[tr])
        for rounds in CAPACITY[family]:
            scores[str(rounds)][va] = proba(bundle, x.iloc[va], rounds)
        print(f"{family}: fold {i}/5 finished", flush=True)
    for values in scores.values():
        if not np.isfinite(values).all() or not np.allclose(values.sum(axis=1), 1):
            raise ValueError(f"Invalid validation scores for {family}")
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        path = Path(tmp) / f"{family}.npz"
        np.savez_compressed(path, **scores)
        path.replace(PRIVATE / path.name)


def main():
    x, base, train, _, folds, hashes = load_data()
    PRIVATE.mkdir(exist_ok=True)
    # Each family writes a separate file. Invalidate the completion marker before a rerun.
    marker = PRIVATE / "validation_source.json"
    marker.unlink(missing_ok=True)
    x_train = x.loc[train].reset_index(drop=True)
    y_train = base.loc[train, TARGET].to_numpy()
    # Run the costlier CatBoost fits alongside the lighter LightGBM fits.
    families = ["cat7", "logistic", "lgb15", "ordinal", "cat5", "lgb31"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name: generate_family(name, x_train, y_train, folds), families))
    marker.write_text(json.dumps(provenance(hashes), indent=2) + "\n")


if __name__ == "__main__":
    main()

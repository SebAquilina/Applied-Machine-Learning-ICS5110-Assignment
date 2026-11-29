"""Shared inputs and locked reference for the data-guided Q51 comparison."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPANDED = HERE.parent / "expanded_models"
RESULTS = HERE / "results"
PRIVATE = HERE / "private"
sys.path.insert(0, str(EXPANDED))
from validate import load_data, provenance, TARGET
from models import INPUTS, LABELS, features, ensemble_scores
from select_model import pick_rule


def reference_scores(hashes):
    record = json.loads((EXPANDED / "results/selection.json").read_text())
    source = json.loads((EXPANDED / "private/validation_source.json").read_text())
    if source != provenance(hashes) or source != record["source"]:
        raise ValueError("Recreate the expanded benchmark on the verified source and folds.")
    values = []
    for name in record["selected"]["parts"]:
        family, rounds = name.split(":")
        with np.load(EXPANDED / "private" / f"{family}.npz") as data:
            values.append(data[rounds])
    return np.mean(values, axis=0), record["selected"]

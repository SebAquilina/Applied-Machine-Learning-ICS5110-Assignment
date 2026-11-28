"""Predict shortage frequency for each input row using the selected private model."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from models import LABELS, ensemble_scores, features


def classify(artifact, frame):
    scores = ensemble_scores(artifact["parts"], frame)
    if scores.shape != (len(frame), 3) or not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1):
        raise ValueError("Unexpected model scores.")
    chosen = (scores * artifact["multipliers"]).argmax(axis=1)
    return chosen, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="CSV with the documented WVS predictor columns")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "private/q51_expanded.joblib")
    args = parser.parse_args()
    artifact = joblib.load(args.model)
    chosen, _ = classify(artifact, features(pd.read_csv(args.input_csv)))
    pd.DataFrame({"class": chosen, "answer": np.asarray(LABELS)[chosen]}).to_csv(sys.stdout, index=False)

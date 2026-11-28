"""Predict one of three Q51 responses with the saved numeric tree parameters."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

MODEL = Path(__file__).resolve().parent / "private/boosted_trees_model.json"


def export_parameters(model, weights, features, labels):
    """Save numeric splits and leaf contributions from the pinned sklearn training version."""
    rounds = []
    for group in model._predictors:
        trees = []
        for predictor in group:
            nodes = predictor.nodes
            trees.append({
                "feature": np.where(nodes["is_leaf"], -1, nodes["feature_idx"].astype(int)).tolist(),
                "threshold": nodes["num_threshold"].tolist(),
                "left": nodes["left"].tolist(),
                "right": nodes["right"].tolist(),
                "value": nodes["value"].tolist(),
            })
        rounds.append(trees)
    return {"features": features, "labels": labels, "multipliers": weights.tolist(),
            "initial_logits": model._baseline_prediction.ravel().tolist(), "rounds": rounds}


def probabilities(frame, artifact):
    inputs = frame.loc[:, artifact["features"]].to_numpy(dtype=float)
    if not np.isfinite(inputs).all():
        raise ValueError("Use the cleaned input values and their missing-answer flags.")
    logits = np.tile(artifact["initial_logits"], (len(frame), 1))
    for trees in artifact["rounds"]:
        for k, tree in enumerate(trees):
            feature = np.asarray(tree["feature"])
            threshold = np.asarray(tree["threshold"])
            left, right = np.asarray(tree["left"]), np.asarray(tree["right"])
            node = np.zeros(len(frame), dtype=int)
            active = np.flatnonzero(feature[node] >= 0)
            while active.size:
                current = node[active]
                go_left = inputs[active, feature[current]] <= threshold[current]
                node[active] = np.where(go_left, left[current], right[current])
                active = active[feature[node[active]] >= 0]
            logits[:, k] += np.asarray(tree["value"])[node]
    return softmax(logits, axis=1)


def predict_answers(frame, artifact):
    """Apply the training-selected rule and preserve input row order."""
    scores = probabilities(frame, artifact)
    predicted = (scores * artifact["multipliers"]).argmax(axis=1)
    labels = np.asarray(artifact["labels"])[predicted]
    return pd.DataFrame({"class": predicted, "answer": labels}, index=frame.index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="CSV containing the 18 cleaned x_ columns")
    args = parser.parse_args()
    answers = predict_answers(pd.read_csv(args.input_csv), json.loads(MODEL.read_text()))
    answers.to_csv(sys.stdout, index=False)

"""Refresh the embedded public aggregates in the standalone member dashboard."""
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dataset import HERE, INPUTS, PRIVATE, RESULTS, load
from methods import NAMES, scores

FACTORS = [1, 1.25, 1.5, 2, 2.5, 3]
BINS = [0, .5, .7, .9, np.inf]


def summarize(score, y, factors):
    pred = (score * factors).argmax(axis=1)
    cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    assigned_score = score[np.arange(len(y)), pred]
    counts, _ = np.histogram(assigned_score, bins=BINS)
    errors, _ = np.histogram(assigned_score[pred != y], bins=BINS)
    return {"cm": cm.tolist(), "bin_n": counts.tolist(), "bin_errors": errors.tolist()}


def main():
    data, _ = load()
    test = data[data.fold == -1]
    y = test.employment_class.to_numpy()
    masks = {"all": np.ones(len(test), dtype=bool), "young": test.Q262.between(18, 34).to_numpy()}
    bundles = joblib.load(PRIVATE / "Q279_five_models.joblib")
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    families = {}
    with threadpool_limits(limits=1):
        for family, bundle in bundles.items():
            encoded = bundle["encoder"].transform(test[INPUTS])
            score = scores(family, bundle["fitted"], encoded)
            fixed = bundle["multipliers"]
            records = {}
            for group, mask in masks.items():
                records[group] = {str(f): summarize(score[mask], y[mask], [fixed[0], fixed[1], f])
                                  for f in FACTORS}
            np.testing.assert_array_equal(records["all"][f"{fixed[2]:g}"]["cm"],
                                          metrics["families"][family]["confusion"])
            families[family] = {"name": NAMES[family], "locked": fixed[2], "groups": records}
    ages = pd.read_csv(RESULTS / "training_age.csv")
    answers = pd.read_csv(RESULTS / "answer_counts.csv")[["answer", "train", "test"]]
    payload = {"families": families, "ages": ages.to_dict("records"), "answers": answers.to_dict("records")}
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    document = HERE / "Q279_dashboard.html"
    marker = '<script id="evidence" type="application/json">'
    head, rest = document.read_text().split(marker)
    _, tail = rest.split("</script>", 1)
    temporary = document.with_suffix(".tmp")
    temporary.write_text(head + marker + encoded + "</script>" + tail)
    temporary.replace(document)


if __name__ == "__main__":
    main()

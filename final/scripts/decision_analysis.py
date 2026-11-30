"""Compare the locked Q279 decisions under alternative review costs and class factors."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from dataset import CODES, INPUTS, PRIVATE, RAW, RESULTS, digest, load, write_json
from methods import scores


def main():
    data, record = load()
    if digest(RAW) != record["raw_sha256"]:
        raise ValueError("Survey weights must come from the same release as the cleaned table.")
    raw = pd.read_csv(RAW, usecols=["Q279", "W_WEIGHT"])
    valid = raw.loc[raw.Q279.isin(CODES)].reset_index(drop=True)
    np.testing.assert_array_equal(valid.Q279, data.q279_original)
    test = data.loc[data.fold == -1]
    weights = valid.loc[test.index, "W_WEIGHT"].to_numpy()
    positive = np.isfinite(weights) & (weights > 0)
    y = test.employment_class.to_numpy()
    other = y == 2
    young = test.Q262.between(18, 34).to_numpy()
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    bundles = joblib.load(PRIVATE / "Q279_five_models.joblib")
    families = {}
    extra = {}
    with threadpool_limits(limits=1):
        for name, bundle in bundles.items():
            encoded = bundle["encoder"].transform(test[INPUTS])
            score = scores(name, bundle["fitted"], encoded)
            factors = np.asarray(bundle["multipliers"])
            decision = (score * factors).argmax(axis=1)
            cm = confusion_matrix(y, decision, labels=[0, 1, 2])
            np.testing.assert_array_equal(cm, metrics["families"][name]["confusion"])
            misses = int((other & (decision != 2)).sum())
            mistakes = int((decision != y).sum())
            subgroup = []
            for other_factor in [1.0, 2.0]:
                factors_changed = [factors[0], factors[1], other_factor]
                alt = (score * factors_changed).argmax(axis=1)
                subgroup.append({
                    "other_factor": other_factor,
                    "true_other_found_18_34": int((young & other & (alt == 2)).sum()),
                    "false_other_18_34": int((young & ~other & (alt == 2)).sum())
                })
            families[name] = {
                "locked_factors": factors.tolist(), "unit_cost_errors": mistakes,
                "missed_other": misses, "false_other": int((~other & (decision == 2)).sum()),
                "cost_with_three_for_missed_other": mistakes + 2 * misses,
                "survey_weighted_macro_f1": float(f1_score(y[positive], decision[positive],
                    average="macro", sample_weight=weights[positive])),
                "young_group_sensitivity": subgroup
            }
            if name == "logistic":
                wrong = (test.q279_original.to_numpy() == 7) & (decision == 0)
                extra["unemployed_as_paid"] = {
                    "count": int(wrong.sum()),
                    "max_unadjusted_paid_probability_percent_rounded": round(100 * score[wrong, 0].max()),
                    "with_raw_paid_probability_at_least_90pct": int((score[wrong, 0] >= .90).sum())
                }
                top_countries = test.B_COUNTRY_ALPHA.value_counts().head(2).index
                extra["largest_test_samples"] = {}
                for country in top_countries:
                    subset = test.B_COUNTRY_ALPHA.to_numpy() == country
                    extra["largest_test_samples"][country] = {
                        "n": int(subset.sum()), "observed_other": int((subset & other).sum()),
                        "correct_other": int((subset & other & (decision == 2)).sum())
                    }
    write_json(RESULTS / "decision_analysis.json", {
        "test_n": len(y), "positive_weight_n": int(positive.sum()),
        "ages_18_34_n": int(young.sum()), "ages_18_34_true_other_n": int((young & other).sum()),
        "families": families, **extra})


if __name__ == "__main__":
    main()

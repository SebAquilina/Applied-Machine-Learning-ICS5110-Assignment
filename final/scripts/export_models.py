"""Export the five fitted predictors, omitting the per-respondent K-means label vector."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from dataset import HERE, INPUTS, PRIVATE, load
from methods import predict


def main():
    clean, _ = load()
    full = joblib.load(PRIVATE / "Q279_five_models.joblib")
    portable = deepcopy(full)
    del portable["kmeans"]["fitted"]["model"].labels_
    output_dir = HERE / "models"
    output_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp, threadpool_limits(limits=1):
        target = Path(temp) / "Q279_predictors.joblib"
        joblib.dump(portable, target, compress=3)
        checked = joblib.load(target)
        for key in full:
            before = predict(full[key], clean[INPUTS])
            after = predict(checked[key], clean[INPUTS])
            np.testing.assert_array_equal(before, after)
        target.replace(output_dir / target.name)
    print(f"Verified five inference models on {len(clean):,} rows.")


if __name__ == "__main__":
    main()

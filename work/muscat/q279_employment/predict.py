"""Predict employment status from the 12 raw WVS fields for each input respondent."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dataset import LABELS, PRIVATE, features
from methods import NAMES, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw WVS input fields")
    parser.add_argument("--model", type=Path, default=PRIVATE / "Q279_five_models.joblib")
    parser.add_argument("--method", choices=[*NAMES, "all"], default="all")
    args = parser.parse_args()
    x = features(pd.read_csv(args.csv))
    bundles = joblib.load(args.model)
    families = NAMES if args.method == "all" else [args.method]
    with threadpool_limits(limits=1):
        output = {k: np.asarray(LABELS)[predict(bundles[k], x)] for k in families}
    pd.DataFrame(output).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()

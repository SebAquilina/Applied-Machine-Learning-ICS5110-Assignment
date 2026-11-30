"""Apply a saved alternative-question model to raw WVS input columns."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from estimators import predict
from questions import features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    x = features(pd.read_csv(args.csv))
    codes = predict(bundle["estimator"], x, bundle["rule"])
    print(pd.DataFrame({"class": codes, "answer": np.asarray(bundle["labels"])[codes]}).to_csv(index=False), end="")


if __name__ == "__main__":
    main()

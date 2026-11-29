"""Return one food-shortage frequency per input row, in its original order."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from conditional import classify
from study import LABELS, PRIVATE, features


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path,help="Raw WVS predictor CSV, with the prior benchmark’s 32 fields")
    p.add_argument("--model",type=Path,default=PRIVATE/"q51_data_guided.joblib")
    args=p.parse_args()
    pred=classify(joblib.load(args.model),features(pd.read_csv(args.csv)))
    pd.DataFrame({"class":pred,"answer":np.asarray(LABELS)[pred]}).to_csv(sys.stdout,index=False)

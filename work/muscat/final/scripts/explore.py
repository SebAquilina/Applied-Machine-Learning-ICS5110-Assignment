"""Aggregate training data before plotting and testing."""
import pandas as pd

from dataset import RESULTS, load


def main():
    data, _ = load()
    train = data.loc[data.fold >= 0].copy()
    train["age_band"] = pd.cut(train.Q262, bins=[0, 24, 34, 44, 54, 64, 74, 130],
                               labels=["Under 25", "25–34", "35–44", "45–54", "55–64", "65–74", "75+"])
    counts = pd.crosstab(train.age_band, train.employment_class)
    counts.columns = ["paid", "retired", "other"]
    counts.to_csv(RESULTS / "training_age.csv")
    print("Observed training ages:", int(counts.sum().sum()))


if __name__ == "__main__":
    main()

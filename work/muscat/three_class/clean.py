"""Build the three-class respondent CSV from the checksum-verified four-class release."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MEMBER = HERE.parent
sys.path.insert(0, str(MEMBER))
from review_q51 import write_csv

RECORD = json.loads((MEMBER / "q51_dataset.json").read_text())
REFERENCE = MEMBER / "private" / RECORD["filename"]
PRIVATE = HERE / "private"
GROUPED = PRIVATE / "ICS5110_Q51_clean_three_class.csv"
TARGET = "target_frequency_three_class"
LABELS = ["Never", "Rarely", "Sometimes or often"]
MAPPING = {0: 0, 1: 1, 2: 2, 3: 2}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(source=REFERENCE):
    if digest(source) != RECORD["sha256"]:
        raise ValueError("The source differs from the verified four-class survey release.")
    # Preserve the exact text of weights, metadata and features while replacing the label.
    four = pd.read_csv(source, dtype=str, keep_default_na=False)
    raw = four.pop(RECORD["target"]).astype(int)
    labels = raw.map(MAPPING)
    if labels.isna().any() or len(raw) != RECORD["rows"]:
        raise ValueError("Unexpected responses or row count.")
    four.insert(0, TARGET, labels.astype(int))
    PRIVATE.mkdir(exist_ok=True)
    write_csv(four, GROUPED)
    print(f"Saved {len(four):,} respondents to {GROUPED.name}. SHA-256 {digest(GROUPED)}")
    return GROUPED


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REFERENCE)
    prepare(parser.parse_args().source)

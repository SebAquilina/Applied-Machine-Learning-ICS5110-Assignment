"""Build the private respondent-level table for the improved Q51 experiment.

Separate from Matthias Muscat's work in work/muscat/: nothing there is read or
written at run time. His 18 inputs and the Q51 labels are rebuilt here with the
same rules (see work/muscat/clean_q51.py on member/muscat), and --check-against
confirms they match his private CSV value for value. New inputs are added
alongside them. Fixed coding rules only: nothing is learned from the data, so
this can run before the train-test split.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv"
OUTPUT = HERE / "private/q51_improved.csv"
CONTEXT = HERE / "country_context.csv"
MISSING = [-1, -2, -3, -4, -5]  # don't know, no answer, not applicable, not asked, missing

# Matthias's inputs, unchanged.
BASE_NUMERIC = {"Q262": "x_age", "Q275": "x_education", "Q288": "x_income", "Q50": "x_financial_satisfaction",
                "Q47": "x_health"}
# New inputs. Numeric ones get a missing flag; categorical ones become indicators.
NEW_NUMERIC = {"Q270": "n_household_size", "Q274": "n_children", "Q287": "n_social_class"}
NEW_BINARY = {"Q260": ("n_female", 2), "Q263": ("n_immigrant", 2), "Q285": ("n_chief_earner", 1),
              "H_URBRURAL": ("n_rural", 2)}
NEW_CATEGORICAL = {"Q273": ("n_marital", 1, range(2, 7)), "Q286": ("n_savings", 1, range(2, 5))}
CAPS = {"Q270": 15, "Q274": 10}  # a handful of extreme household sizes and child counts
SENSITIVITY = {"Q52": "s_unsafe_home", "Q53": "s_no_medicine", "Q54": "s_no_cash", "Q55": "s_no_shelter"}
EMPLOYMENT_CODES = range(2, 9)  # full-time (1) is the reference, as in Matthias's table


def clean(series):
    values = series.astype("Int64")
    return values.mask(values.isin(MISSING))


def numeric(out, name, values):
    out[name] = values.fillna(0).astype(int)
    out[f"{name}_missing"] = values.isna().astype(int)


def build(raw, context):
    if not (raw["version"].str.startswith("6-0-0 ").all() and raw["A_WAVE"].eq(7).all()):
        raise ValueError("Expected the WVS Wave 7 cross-national v6.0 CSV.")
    q51 = clean(raw["Q51"])
    keep = q51.notna()
    df, q51 = raw.loc[keep], q51[keep].astype(int)
    out = pd.DataFrame(index=df.index)
    out["target4"] = q51.map({4: 0, 3: 1, 2: 2, 1: 3})
    out["target3"] = out["target4"].clip(upper=2)

    for field, name in BASE_NUMERIC.items():
        numeric(out, name, clean(df[field]))
    employment = clean(df["Q279"])
    for code in EMPLOYMENT_CODES:
        out[f"x_employment_{code}"] = employment.eq(code).fillna(False).astype(int)
    out["x_employment_missing"] = employment.isna().astype(int)

    for field, name in NEW_NUMERIC.items():
        values = clean(df[field])
        numeric(out, name, values.clip(upper=CAPS[field]) if field in CAPS else values)
    for field, (name, code) in NEW_BINARY.items():
        values = clean(df[field])
        out[name] = values.eq(code).fillna(False).astype(int)
        out[f"{name}_missing"] = values.isna().astype(int)
    for field, (prefix, _reference, codes) in NEW_CATEGORICAL.items():
        values = clean(df[field])
        for code in codes:
            out[f"{prefix}_{code}"] = values.eq(code).fillna(False).astype(int)
        out[f"{prefix}_missing"] = values.isna().astype(int)

    gdp = df[["B_COUNTRY_ALPHA"]].merge(context, left_on="B_COUNTRY_ALPHA", right_on="country", how="left")
    log_gdp = np.log(gdp["gdp_pc_ppp"].to_numpy(dtype=float))
    out["g_log_gdp_pc"] = np.nan_to_num(log_gdp, nan=0.0)
    out["g_log_gdp_pc_missing"] = np.isnan(log_gdp).astype(int)

    for field, name in SENSITIVITY.items():
        numeric(out, name, clean(df[field]))

    out["meta_source_row"] = df.index + 1  # same one-based key as Matthias's table
    out["meta_country"] = df["B_COUNTRY_ALPHA"]
    out["meta_year"] = df["A_YEAR"]
    out["meta_W_WEIGHT"] = df["W_WEIGHT"]
    out["meta_S018"] = df["S018"]
    if out.drop(columns=["g_log_gdp_pc"]).isna().any().any():
        raise ValueError("Unexpected missing value after coding.")
    return out.reset_index(drop=True)


def check_against(out, path):
    """Confirm the 18 shared inputs, labels, keys and weights equal Matthias's private CSV."""
    his = pd.read_csv(path).sort_values("meta_source_row").reset_index(drop=True)
    mine = out.sort_values("meta_source_row").reset_index(drop=True)
    features = [c for c in his.columns if c.startswith("x_")]
    if len(features) != 18 or len(his) != len(mine):
        raise ValueError("Unexpected shape of Matthias's table.")
    for column in ["meta_source_row", *features]:
        np.testing.assert_array_equal(mine[column].to_numpy(), his[column].to_numpy(), err_msg=column)
    np.testing.assert_array_equal(mine["target4"].to_numpy(), his["target_frequency"].to_numpy())
    np.testing.assert_array_equal(mine["meta_country"].to_numpy(), his["meta_country"].to_numpy())
    np.testing.assert_allclose(mine[["meta_W_WEIGHT", "meta_S018"]].to_numpy(float),
                               his[["meta_W_WEIGHT", "meta_S018"]].to_numpy(float), rtol=0, atol=0)
    np.testing.assert_array_equal(mine["s_no_cash"].to_numpy(), his["optional_cash_shortage"].to_numpy())
    print(f"Matches Matthias's table on {len(his):,} rows: keys, labels, 18 inputs, Q54, country and weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--check-against", type=Path, help="Matthias's private ICS5110_Q51_clean_frequency.csv")
    args = parser.parse_args()
    columns = ["version", "A_WAVE", "A_YEAR", "B_COUNTRY_ALPHA", "W_WEIGHT", "S018", "Q51", "Q279",
               *BASE_NUMERIC, *NEW_NUMERIC, *NEW_BINARY, *NEW_CATEGORICAL, *SENSITIVITY]
    raw = pd.read_csv(args.source, usecols=columns)
    out = build(raw, pd.read_csv(CONTEXT))
    if args.check_against:
        check_against(out, args.check_against)
    OUTPUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUTPUT, index=False, lineterminator="\n")
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(f"Saved {len(out):,} respondents and {out.shape[1]} columns to {OUTPUT.relative_to(ROOT)}. SHA-256 {digest}")


if __name__ == "__main__":
    main()

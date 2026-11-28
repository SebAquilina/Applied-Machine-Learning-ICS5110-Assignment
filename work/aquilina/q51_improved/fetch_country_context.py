"""Fetch GDP per head for each survey sample from the World Bank into country_context.csv.

Indicator NY.GDP.PCAP.PP.KD: GDP per capita, PPP (constant 2021 international $).
World Bank, World Development Indicators, licensed CC BY 4.0. The value is taken for
the survey year, or the nearest year within three years. Northern Ireland (NIR)
takes the United Kingdom value, which is an approximation. Taiwan and Venezuela
have no World Bank value and are left blank; the experiment flags them as missing.
The output is public country-level data only.
"""
import json
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv"
URL = ("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD"
       "?format=json&date=2010:2024&per_page=20000")
PROXY = {"NIR": "GBR"}

samples = pd.read_csv(RAW, usecols=["B_COUNTRY_ALPHA", "A_YEAR"]).drop_duplicates()
with urllib.request.urlopen(URL, timeout=60) as response:
    rows = json.load(response)[1]
series = pd.DataFrame([{"iso3": r["countryiso3code"], "year": int(r["date"]), "value": r["value"]}
                       for r in rows if r["value"] is not None])
records = []
for country, year in samples.sort_values("B_COUNTRY_ALPHA")[["B_COUNTRY_ALPHA", "A_YEAR"]].itertuples(index=False):
    source = PROXY.get(country, country)
    match = series[series.iso3.eq(source)].assign(gap=lambda t: (t.year - year).abs()).query("gap <= 3")
    best = match.sort_values(["gap", "year"]).head(1)
    records.append({"country": country, "survey_year": year, "wb_country": source,
                    "wb_year": int(best.year.iloc[0]) if len(best) else None,
                    "gdp_pc_ppp": round(float(best.value.iloc[0]), 1) if len(best) else None})
table = pd.DataFrame(records).astype({"wb_year": "Int64"})
table.to_csv(HERE / "country_context.csv", index=False, lineterminator="\n")
print(table.to_string(index=False))
print("Missing:", table.loc[table.gdp_pc_ppp.isna(), "country"].tolist())

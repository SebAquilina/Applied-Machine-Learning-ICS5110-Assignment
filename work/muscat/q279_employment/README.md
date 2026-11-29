# Predicting employment status in the World Values Survey

Matthias Muscat · ICS5110 Applied Machine Learning · 29 November 2026

## Cleaned cohort

Of 97,220 Wave 7 v6.0 respondents, 95,987 reported a valid Q279 employment status. We excluded 1,233 missing employment answers and retained 11,612 people with at least one missing predictor. The table contains the 12 background fields, the original Q279 answer, the three-class outcome and the fold assignment. Only the 12 background fields enter a model. There are no respondent identifiers in the export.

| Output | Original Q279 answers | Respondents |
|---|---|---:|
| Paid employment | 1 full-time, 2 part-time, 3 self-employed | 56,987 |
| Retired or pensioned | 4 retired or pensioned | 12,079 |
| Other reported status | 5 homemaker, 6 student, 7 unemployed, 8 other | 26,921 |

The 12 inputs are country, region within country, urban/rural setting, sex, age, education, income, financial satisfaction, health, household size, number of children and town size. Negative WVS numeric response codes become missing. Categorical nonresponse is labelled Missing. Legitimate zero counts remain valid. Imputation for a fitted model uses its training portion only.

Previously assigned respondents retain their exact split and validation fold. The 417 newly eligible respondents who answered Q279 but had no valid Q51 answer receive a reproducible Q279-stratified split and training folds (seed 42). This gives 76,792 training and 19,195 test respondents. The earlier cross-question study required a valid response to several other questions. Here eligibility depends on Q279 alone.

Place the approved CSV at the raw path documented in [the expanded benchmark](../three_class/expanded_models/README.md#reproduce-or-predict) and install its pinned requirements. From the repository root run:

```bash
python work/muscat/q279_employment/dataset.py
```

This writes the cleaned respondent table to `private/Q279_clean.csv`. Its SHA-256 is recorded with the data and partition fingerprints. Rebuilding from the approved source respects the WVS redistribution condition. [Cleaning record](results/cleaning.json) · [Counts for all eight original answers](results/answer_counts.csv) · [Missing values by field](results/missingness.csv) · [WVS Wave 7 release](https://doi.org/10.14281/18241.24) · [WVS conditions of use](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp)

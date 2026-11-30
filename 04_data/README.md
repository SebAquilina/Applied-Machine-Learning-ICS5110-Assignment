# WVS Wave 7 data

Use an authorised copy of the official [World Values Survey Wave 7 release](https://doi.org/10.14281/18241.24). Place the CSV in the Git-ignored `04_data/raw/` directory for local use.

## Q279 employment-status data

Use Wave 7 cross-national release 6.0.0, filename `WVS_Cross-National_Wave_7_csv_v6_0.csv`, SHA-256 `593a18671f9edd4d53d1e0cf2101c8f5a34b159c5bed9da4de9bd07bc8d56cd4`. Run the [preparation notebook](../03_code/00_data_preparation.ipynb). The script reads the repository raw path above, a standalone study’s `data/` copy, or the path supplied through `WVS_RAW_CSV`. It writes the eligible respondent table and fold assignments privately within the study.

The target `employment_class` maps original Q279 codes 1–3 to 0 (paid), 4 to 1 (retired) and 5–8 to 2 (other). The raw answer supports subgroup checks. The [input allowlist, class mapping and split procedure](../work/muscat/final%20assignment%20to%20submit/scripts/dataset.py) and [cohort fingerprints](../work/muscat/final%20assignment%20to%20submit/results/cleaning.json) define the experiment. The 95,987 eligible rows split into 76,792 train and 19,195 test. W_WEIGHT is used only for the separate sensitivity analysis. Share aggregate results and rebuild scripts. Keep respondent-level raw and cleaned files private.

[WVS release and citation](https://doi.org/10.14281/18241.24) · [WVS conditions of use](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp)

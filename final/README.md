# Predicting employment status from the World Values Survey

The group selected Q279 as its research question. This folder contains the five-method comparison, for the ICS5110 Applied Machine Learning group assignment. All methods use the same twelve background fields, three outputs and test respondents.

This folder is the group review copy for Q279. Read the [current project configuration and agent handoff](Project_configuration.md) before starting a new analysis. The [page-by-page value and graph audit](Report_value_audit.md) gives the source of each reported number.

**Start with the [six-page report](Q279_Employment_Report.pdf) or the [editable Word copy](Q279_Employment_Report.docx).** Logistic regression led on the main comparison with 71.55% test macro-F1 and 73.52% accuracy. Linear SVM had the lowest cost in the illustrative follow-up scenario.

| Material | Where to find it |
|---|---|
| Four figures used in the report | [Report figures](report_figures/) |
| Nine assignment figures, individual images and aggregate tables | [Figure booklet](results/Q279_figures.pdf) · [Results and charts](results/) |
| Interactive two-model comparison | [Standalone dashboard](Q279_dashboard.html). Download the HTML and open it in a browser. |
| Data preparation | [Preparation notebook](00_data_preparation.ipynb) · [Data source and fingerprint](Data_source.md) |
| Executed comparison | [Comparison notebook](Q279_comparison.ipynb) |
| Five technique notebooks | [Linear SVM](techniques/linear_svm.ipynb) · [Linear regression](techniques/linear_regression.ipynb) · [Logistic regression](techniques/logistic_regression.ipynb) · [Decision tree](techniques/decision_tree.ipynb) · [K-means](techniques/kmeans.ipynb) |
| Data cleaning, fitting, prediction and plot generation | [Scripts](scripts/) · [Exact package versions](requirements.txt) |
| Five ready-to-use predictors | [Fitted models](models/Q279_predictors.joblib) |
| Checks, sources and contribution record | [Verification](Verification.md) |

## Review and download

[Download final.zip from GitHub](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/raw/refs/heads/integration/q279-project-alignment/final/final.zip) and extract it. Open the Word report to give feedback, or use the PDF to check the layout. Start Jupyter in the extracted `final/` folder to run the notebooks. The dashboard opens locally in a browser. To refresh the archive after a change, run `python scripts/package_study.py` from this folder.

For the VLE submission, the group still needs its combined AI journal, live dashboard URL, completed submission README, signed contribution statement and excerpt-consent choices. Use the assigned group number for the final report filename. Keep signatures, student IDs and consent details in the private submission package.

## Predict from new inputs

Use Python 3.12. From this folder, install the requirements and run the prediction script. The row in `example_input.csv` is fictional. The command prints one class for each of the five methods.

```bash
python -m pip install -r requirements.txt
python scripts/predict.py example_input.csv
```

To predict for another file, supply a CSV with the same twelve raw WVS column names. The prediction script applies the cleaning and encodings automatically. Use the fitted bundle distributed in this folder with the recorded package versions.

## Reproduce the study

Obtain the approved WVS Wave 7 cross-national v6.0 CSV and place it in the repository’s `04_data/raw/` directory. A standalone copy can use `data/WVS_Cross-National_Wave_7_csv_v6_0.csv` inside this folder. You can also point the `WVS_RAW_CSV` environment variable to your existing copy. The cleaning script checks the source file's SHA-256. It writes the cleaned survey table to `private/Q279_clean.csv`. [Survey release](https://doi.org/10.14281/18241.24) · [Conditions of use](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp)

From this folder, set `rebuild = True` in the first cell of the notebook and run all cells. To run the same stages in a terminal, use the commands below.

```bash
python scripts/dataset.py
python scripts/explore.py
python scripts/validate_methods.py
python scripts/evaluate_methods.py
python scripts/decision_analysis.py
python scripts/country_transfer.py
python scripts/dashboard.py
python scripts/figures.py
python scripts/export_models.py
python scripts/verify.py
python scripts/report.py
python scripts/check_values.py
```

After exporting the PDF, run `python scripts/check_figures.py` to compare all four report figures, the nine supplementary graphs and all rendered PDF pages against fresh copies. This image check uses LibreOffice and Poppler.

The report script writes the four report figures and the editable document. Export the Word document to PDF in a word processor, or run `libreoffice --headless --convert-to pdf --outdir . Q279_Employment_Report.docx`. The supplied PDF has already been rendered and checked. The package can be moved as a unit and uses paths inside this folder.

## Source

Haerpfer, C., R. Inglehart, A. Moreno, C. Welzel, K. Kizilova, J. Diez-Medrano, M. Lagos, P. Norris, E. Ponarin and B. Puranen (eds.). *World Values Survey Wave 7, cross-national data file*, version 6.0.0. World Values Survey Association. [Dataset DOI](https://doi.org/10.14281/18241.24) · [Master questionnaire, Q279, page 20](https://www.worldvaluessurvey.org/docs/EVS_WVS_Joint_v1_0_0_bq_WVS7.pdf#page=20)

# Q279 project configuration and agent handoff

The group is studying whether twelve background fields can predict a respondent’s current employment status in the World Values Survey Wave 7. The assignment compares five methods and explains when their errors matter. There is no minimum performance score in this protocol. Start with the [report](Q279_Employment_Report.pdf), [executed comparison](Q279_comparison.ipynb) and [page-by-page evidence](Report_value_audit.md).

## Outcome, inputs and cohort

| Model class | Original Q279 answer codes |
| --- | --- |
| 0 · Paid employment | 1 full-time, 2 part-time, 3 self-employed |
| 1 · Retired or pensioned | 4 retired or pensioned |
| 2 · Other reported status | 5 homemaker, 6 student, 7 unemployed, 8 other |

Use the Wave 7 cross-national v6.0.0 CSV. Of 97,220 rows, 95,987 have one of the eight valid Q279 answers. Keep eligible respondents with missing inputs. Categorical inputs are country (B_COUNTRY_ALPHA), region within country (N_REGION_ISO), urban/rural setting (H_URBRURAL) and sex (Q260). Numeric or ordered inputs are age (Q262), education (Q275), household income (Q288), financial satisfaction (Q50), health (Q47), household size (Q270), children (Q274) and town size (G_TOWNSIZE). Q279, its recodes, occupation and spouse employment are excluded from the predictors. [Cleaning code and input allowlist](scripts/dataset.py) · [Source and split fingerprints](results/cleaning.json)

## Training, selection and decisions

Keep the same 76,792 training and 19,195 test people across methods. The cleaning script reproduces the original source-row assignments and five folds using seed 42. Q51 is read only to recover historical partition membership. For the 417 additional eligible people, it assigns 333 to training and 84 to test using the Q279 classes. A new random split across all rows would change the experiment.

Fit encoders, medians, numeric scaling and any age spline inside each training fold. Use mean training-fold macro-F1 to select settings and class-score multipliers. Refit on the training set and predict the class with the largest adjusted score. The multiplier order below is paid, retired, other.

| Method | Selected setting | Score multipliers |
| --- | --- | --- |
| Linear SVM | C = 0.1 | 1, 1.25, 1.5 |
| Linear regression | Least squares on three class indicators | 1, 1.25, 1.5 |
| Multinomial logistic regression | C = 2 | 1, 1, 1.5 |
| Decision tree | Maximum depth 14 | 1, 1.5, 1.5 |
| K-means | 36 clusters, labelled using training outcomes | 1, 2, 1.5 |

These are the selected full-study settings. [Validation candidates and fold scores](results/selection.json) · [Estimator definitions](scripts/methods.py) · [Fitted models](models/Q279_predictors.joblib)

Report unweighted test macro-F1 as the primary comparison, alongside accuracy, class recall and confusion matrices. Logistic regression led at 71.55% macro-F1 and 73.52% accuracy. The separate survey-weighted check uses W_WEIGHT. The separate illustrative decision rule costs a missed other-status case three units, another error one and a correct decision zero. Linear SVM had the lowest cost under that rule. The held-out-country experiment uses logistic regression with fixed C = 1 and equal multipliers. [Main results](results/metrics.json) · [Decision and weighting results](results/decision_analysis.json) · [Country experiment](results/country_transfer.json)

## For anyone continuing the project

Use this folder for the submitted report, charts, scripts, model bundle and dashboard. Follow the [rebuild guide](README.md). Previous Q51 four-class, three-class and binary experiments, alternate-question comparisons and older Q279 folders are historical. Preserve their original labels and results when citing them. The current fitted predictors take the twelve raw WVS columns and return one of the three Q279 classes.

Record future agreed target or protocol changes in the [shared coordination issue](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/issues/3). If the cohort or settings change, identify the new experiment and recompute all affected results before comparing them with this version. Keep raw and cleaned respondent records private.

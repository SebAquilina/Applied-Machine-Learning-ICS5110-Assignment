# Q279 report audit

Every numerical result in the six-page [submission report](Q279_Employment_Report.pdf) was traced to its source. All four report tables and all 49 numerical labels in its four figures agreed at their displayed precision. The nine supplementary plots also reproduced. No numerical correction was needed.

**Verification.** We checked the original survey file by SHA-256, rebuilt the cleaned table, repeated the five-fold model selection, fitted all five models again and repeated the five country comparisons. We also ran the released models on the test rows, recalculated the metrics from their decisions and checked the actual Word tables and rendered PDF pages. Percentages are rounded only for display. Differences between percentages are given in percentage points (pp).

**Files.** Paths below are relative to `work/muscat/final assignment to submit/` on branch `member/muscat`. The source CSV is `WVS_Cross-National_Wave_7_csv_v6_0.csv`; its SHA-256 is `593a18671f9edd4d53d1e0cf2101c8f5a34b159c5bed9da4de9bd07bc8d56cd4`. The rebuilt private file is `private/Q279_clean.csv`; its SHA-256 is `99162ee6b1d50690dd5ae56d1daf3e5f44702decd512e126d951706aed166305`. The [cleaning record](results/cleaning.json) contains both fingerprints. The published [predictors](models/Q279_predictors.joblib) hold the five fitted methods.

## Page 1 · Which model did best?

The title page is dated **29 November 2026**. **Q279** is the survey question number, as confirmed on [questionnaire page 20](https://www.worldvaluessurvey.org/docs/EVS_WVS_Joint_v1_0_0_bq_WVS7.pdf#page=20). The 12 inputs are listed on page 2 below. The five fitted methods use the same 19,195 test rows and predict three classes. Logistic regression got **14,113 of 19,195** correct. Its confusion matrix diagonal is 9,050 + 1,744 + 3,319. Accuracy divides the diagonal total by all test cases. Macro-F1 averages the three class F1 scores. Each class F1 is twice its correct count divided by the sum of its actual and predicted counts. [results/metrics.json](results/metrics.json)

**Figure 1.** The bars show one decimal place. The page 4 table uses two. The majority baseline assigns every case to paid work. It got 11,382 of 19,195 correct, giving **59.30%** accuracy and **24.82%** macro-F1. It identified zero retirees and zero other-status respondents. [report_figures/01_model_comparison.png](report_figures/01_model_comparison.png)

| Figure 1 method | Correct / test cases | Macro-F1 shown | Accuracy shown |
| --- | --- | --- | --- |
| Logistic regression | 14,113 / 19,195 | 71.5% | 73.5% |
| Linear SVM | 13,981 / 19,195 | 71.2% | 72.8% |
| Linear regression | 13,983 / 19,195 | 70.5% | 72.8% |
| Decision tree | 13,842 / 19,195 | 69.5% | 72.1% |
| K-means | 10,766 / 19,195 | 49.7% | 56.1% |
| Always choose paid work | 11,382 / 19,195 | 24.8% | 59.3% |

The paragraph below Figure 1 gives the K-means scores to two decimal places. Its 10,766 correct predictions out of 19,195 give **56.09%** accuracy. The mean F1 across its three classes is **49.72%**. [Test confusion matrix and class scores](results/metrics.json)

## Page 2 · Survey, classes and split

Wave **7**, release **6.0.0**, is the [WVS cross-national file](https://doi.org/10.14281/18241.24). **Q279** is the respondent’s own employment status. Its **eight** answer codes are on [questionnaire page 20](https://www.worldvaluessurvey.org/docs/EVS_WVS_Joint_v1_0_0_bq_WVS7.pdf#page=20). The report date is **29 November 2026**. **ICS5110** identifies the course. The footer references Question **279** on every page. Page numbers **1–6** and figure numbers **1–4** identify locations in the report.

**Counts from the raw file.** It contains **97,220** respondents. The excluded Q279 codes were −2 (792), −5 (323) and −1 (118), totalling **1,233**. The remaining **95,987** respondents represented **66** distinct country or territory codes. Of them, **11,612** had at least one missing input, counted once per respondent across the 12 fields. The raw file includes negative missing-value codes for some location fields. [results/cleaning.json](results/cleaning.json) · [results/missingness.csv](results/missingness.csv) · [scripts/dataset.py](scripts/dataset.py)

| Report class and survey codes | Training | Test | How obtained |
| --- | --- | --- | --- |
| Paid work · 1 full-time, 2 part-time, 3 self-employed | 45,605 | 11,382 | Sum codes 1–3 |
| Retired · 4 retired or pensioned | 9,665 | 2,414 | Count code 4 |
| Other status · 5 homemaker, 6 student, 7 unemployed, 8 other | 21,522 | 5,399 | Sum codes 5–8 |
| Total | 76,792 | 19,195 | Sum the three rows in each split |

Exact counts by original answer and split: [results/answer_counts.csv](results/answer_counts.csv). Training uses fold 0–4. The test fold is −1. Of eligible Q279 respondents, **417** lacked a valid answer to the earlier splitting question, Q51. Cross-tabulating this condition with the split gives **333** train and **84** test. [scripts/dataset.py](scripts/dataset.py) · [scripts/check_values.py](scripts/check_values.py)

**Exploratory overlap.** Of the 19,195 final test respondents, **18,944 (98.7%)** had been test respondents in the earlier question comparison. We reconstructed the earlier common cohort and matched the source row numbers with the final test assignments. Training-fold scores selected the final settings. A different survey wave would provide a more independent evaluation. [Earlier cohort definition](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/blob/3f444befa9c13411925ee53debae832cc2a3ec35/work/muscat/alternative_questions/questions.py) · [Earlier cohort fingerprint](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/blob/3f444befa9c13411925ee53debae832cc2a3ec35/work/muscat/alternative_questions/results/selection.json)

| Input identifiers | Meaning and check |
| --- | --- |
| Q262 · Q275 · Q47 · Q260 | Age · respondent education · health · sex |
| Q288 · Q50 · Q270 · Q274 | Household income group · financial satisfaction · household size · number of children |
| B_COUNTRY_ALPHA · N_REGION_ISO · H_URBRURAL · G_TOWNSIZE | Country · region within country · urban/rural setting · town size. These are the four location inputs. |

The allowlist has **12** entries. The **five** training folds each fit preprocessing on their training part. Cleaning preserves **zero** children (Q274) as a valid answer. The models then standardise this numeric field using the training data. Category frequency threshold **20** and **six** age-spline knots for the **three** linear methods are settings in the implementation. [scripts/dataset.py](scripts/dataset.py) · [scripts/methods.py](scripts/methods.py) · [scripts/validate_methods.py](scripts/validate_methods.py) · [Survey questionnaire](https://www.worldvaluessurvey.org/docs/EVS_WVS_Joint_v1_0_0_bq_WVS7.pdf)

## Page 3 · Why performance differed

**Figure 2.** Each numerator is a correct prediction from the confusion-matrix diagonal. Each denominator is the number of test people who actually reported that class. The graph shows the percentages. [results/metrics.json](results/metrics.json) · [report_figures/02_class_recall.png](report_figures/02_class_recall.png)

| Model | Paid work | Retired | Other status |
| --- | --- | --- | --- |
| Logistic regression | 9,050/11,382 = 79.5% | 1,744/2,414 = 72.2% | 3,319/5,399 = 61.5% |
| Linear SVM | 8,736/11,382 = 76.8% | 1,802/2,414 = 74.6% | 3,443/5,399 = 63.8% |
| Linear regression | 8,903/11,382 = 78.2% | 1,766/2,414 = 73.2% | 3,314/5,399 = 61.4% |
| Decision tree | 8,880/11,382 = 78.0% | 1,773/2,414 = 73.4% | 3,189/5,399 = 59.1% |
| K-means | 7,544/11,382 = 66.3% | 1,768/2,414 = 73.2% | 1,454/5,399 = 26.9% |

The current Word and PDF compare positive predictions as well as recall. Of all other-status predictions, logistic regression was correct in 3,319 of 5,455 cases (60.8%) and SVM in 3,443 of 5,852 (58.8%). These denominators are the other-status column sums of their [test confusion matrices](results/metrics.json). The first three splits of the fitted [decision tree](models/Q279_predictors.joblib) use age. Every row of the [36-cluster training counts](results/clusters.csv) contains all three classes.

Page 3 compares the two methods whose accuracy was closest. Linear regression correctly classified 13,983 of 19,195 respondents (**72.85%**). Linear SVM correctly classified 13,981 (**72.84%**). [Test confusion matrices](results/metrics.json)

**Age.** In training, 51/11,051 = 0.46% under age **25** were retired, confirming **fewer than 1%**. At age **75 or over**, the count is 2,264/2,848 = 79.5%. [results/training_age.csv](results/training_age.csv)

**Shuffles.** Each number is the original test macro-F1 minus the score after shuffling the specified field(s), averaged over three permutations. Country and region were shuffled together. [results/permutation.csv](results/permutation.csv) · [scripts/evaluate_methods.py](scripts/evaluate_methods.py)

| Method and input | Three drops (pp, extra precision) | Reported mean (pp) |
| --- | --- | --- |
| Logistic regression · Age | 26.5636, 27.1074, 27.0994 | 26.92 |
| Linear SVM · Age | 27.4333, 27.8311, 27.8193 | 27.69 |
| Logistic regression · Country and region | 10.7368, 10.2249, 9.7799 | 10.25 |

**Validation settings.** Tree depth **4 → 14** gave **67.11% → 68.66%** average validation macro-F1. K-means cluster count **3 → 36** gave **36.87% → 48.62%**. Each value is the five-fold mean for that candidate with its own selected class-score multipliers. Linear regression ranked **third** by test macro-F1. Logistic regression outputs **three** class probabilities. [results/selection.json](results/selection.json) · [results/metrics.json](results/metrics.json) · [scripts/methods.py](scripts/methods.py)

**Clusters.** Applying the selected factors to the fitted cluster class shares assigned **6 of 36** clusters to other status. On test, K-means identified 1,454/5,399 = 26.9% of that class. [results/clusters.csv](results/clusters.csv) · [results/selection.json](results/selection.json) · [results/metrics.json](results/metrics.json)

## Page 4 · Scores, intervals and original answers

Validation is the mean of the selected candidate’s five fold scores. The test results use the same 19,195 people for every method. The two interval endpoints are the 2.5th and 97.5th percentiles from **5,000** class-stratified bootstrap draws, with seed 42. These are **95%** intervals conditional on this test sample’s class counts. [results/selection.json](results/selection.json) · [results/metrics.json](results/metrics.json) · [scripts/validate_methods.py](scripts/validate_methods.py) · [scripts/evaluate_methods.py](scripts/evaluate_methods.py) · [scripts/check_values.py](scripts/check_values.py)

| Model | Validation macro-F1 | Test macro-F1 | 95% test interval | Test accuracy |
| --- | --- | --- | --- | --- |
| Logistic regression | 71.1% | 71.55% | 70.84–72.26% | 73.52% |
| Linear SVM | 70.8% | 71.19% | 70.50–71.87% | 72.84% |
| Linear regression | 70.2% | 70.54% | 69.84–71.25% | 72.85% |
| Decision tree | 68.7% | 69.47% | 68.77–70.19% | 72.11% |
| K-means | 48.6% | 49.72% | 49.01–50.42% | 56.09% |

**Paired lead.** Logistic regression minus SVM is 0.356618 pp, displayed as **0.36 pp**. Keeping both predictions paired within each actual class in **5,000** resamples gave a **95%** interval of **0.010 to 0.695 pp**. The unrounded endpoints are 0.0098381, 0.6951672 pp. [results/metrics.json](results/metrics.json) (`paired_difference_interval`).

**Survey weights.** Using each test row’s `W_WEIGHT` from the matched raw file gave **71.51%** weighted macro-F1 for logistic regression and **71.15%** for SVM. All **five** methods retained their order. The weight changes how much each respondent contributes to the confusion matrix. [results/decision_analysis.json](results/decision_analysis.json) (`families.<method>.survey_weighted_macro_f1`) · [scripts/decision_analysis.py](scripts/decision_analysis.py)

**Figure 3.** Each numerator counts test respondents assigned to the correct broad class. The denominator is the number with that original Q279 answer. Bars display whole percentages. [results/original_answer_errors.csv](results/original_answer_errors.csv) · [report_figures/03_original_answer_recall.png](report_figures/03_original_answer_recall.png)

| Original survey answer | Logistic regression | Linear SVM | Decision tree |
| --- | --- | --- | --- |
| Homemaker | 1,732/2,607 = 66% | 1,722/2,607 = 66% | 1,621/2,607 = 62% |
| Student | 805/1,133 = 71% | 865/1,133 = 76% | 901/1,133 = 80% |
| Unemployed | 698/1,433 = 49% | 760/1,433 = 53% | 600/1,433 = 42% |
| Other answer | 84/226 = 37% | 96/226 = 42% | 67/226 = 30% |

**Within-class gap.** Logistic regression correctly grouped **805 of 1,133** students and **698 of 1,433** unemployed respondents. Subtracting the two unrounded rates gives **22.3 pp**. The decision tree has the highest student recall and the lowest unemployed recall among the three plotted methods. [results/original_answer_errors.csv](results/original_answer_errors.csv)

**High-confidence error.** The largest raw paid-work probability among unemployed respondents classified as paid was 99.299%, hence the example of **one** person at about **99%**. Counting those with a probability **at least 90%** gives **73**. These are logistic probabilities before the class multipliers. [results/decision_analysis.json](results/decision_analysis.json) (`unemployed_as_paid`) · [scripts/decision_analysis.py](scripts/decision_analysis.py)

## Page 5 · Follow-up costs

The cost rule is an illustration chosen for the study. Correct predictions cost **0** units, ordinary errors **1**, and missed other-status cases **3**. Counting every error once and adding 2 for each missed other-status case gives the reported totals. [results/decision_analysis.json](results/decision_analysis.json) · [results/metrics.json](results/metrics.json)

| Model | All errors | Missed other status | Total cost |
| --- | --- | --- | --- |
| Logistic regression | 5,082 | 2,080 | 9,242 |
| Linear SVM | 5,214 | 1,956 | 9,126 |
| Linear regression | 5,212 | 2,085 | 9,382 |
| Decision tree | 5,353 | 2,210 | 9,773 |
| K-means | 8,429 | 3,945 | 16,319 |

**Differences.** 5,214 − 5,082 = **132** fewer errors for logistic regression. 2,080 − 1,956 = **124** fewer misses for SVM. 9,242 − 9,126 = **116** fewer cost units for SVM. The two totals tie at 1 + 132/124 = **2.06** times the cost of another mistake (rounded). A paid/retired mix-up carries **one** unit. [results/decision_analysis.json](results/decision_analysis.json)

**Age and multipliers.** The selected logistic factors were **1, 1 and 1.5** for paid, retired and other. The separate sensitivity comparison sets the other-status factor to **×1** or **×2**, retaining each method’s other two factors. The test age filter **18–34** includes both endpoints and yields **6,760** people, of whom **2,717** reported other status. [results/selection.json](results/selection.json) · [results/decision_analysis.json](results/decision_analysis.json)

| Model | Found ×1 | Found ×2 | False invites ×1 | False invites ×2 |
| --- | --- | --- | --- | --- |
| Logistic regression | 1,619 | 2,111 | 774 | 1,428 |
| Linear SVM | 1,562 | 2,282 | 723 | 1,762 |
| Linear regression | 1,508 | 2,244 | 675 | 1,680 |
| Decision tree | 1,729 | 2,204 | 884 | 1,538 |
| K-means | 405 | 1,596 | 335 | 1,671 |

For logistic regression, 2,111 − 1,619 = **492** additional intended respondents, and 1,428 − 774 = **654** additional false invitations. The four columns were also recounted from the model scores, age filter and actual outcomes. [scripts/decision_analysis.py](scripts/decision_analysis.py) · [scripts/check_values.py](scripts/check_values.py)

## Page 6 · Country transfer

**Figure 4.** There were **66** country or territory codes split into **five** groups. Each group had exactly the same test respondents for the two models. The mixed control and held-out fit used matching training counts for each of the three classes. Logistic regularisation **C = 1** and class multipliers **1, 1, 1** were fixed for both. Percentages below are the plotted labels. [results/country_transfer.json](results/country_transfer.json) · [scripts/country_transfer.py](scripts/country_transfer.py) · [report_figures/04_country_comparison.png](report_figures/04_country_comparison.png)

| Figure 4 group | Test people | Countries held out | Countries represented |
| --- | --- | --- | --- |
| 1 | 3,865 | 64.1% | 72.5% |
| 2 | 3,863 | 62.8% | 67.7% |
| 3 | 3,804 | 59.4% | 67.0% |
| 4 | 3,808 | 65.9% | 70.5% |
| 5 | 3,855 | 61.9% | 71.0% |

**Pooled result.** Each of the **19,195** original test people contributes once. For each condition, sum its five confusion matrices and then calculate macro-F1. This gives **70.20%** with countries represented and **62.93%** when held out. The represented condition was higher in all **five** groups. [results/country_transfer.json](results/country_transfer.json) (`folds`, `pooled`).

**Other-status recall.** Canada and Indonesia had the two largest test samples (781 and 639). For Canada, **52/136 = 38.2%**. For Indonesia, **54/143 = 37.8%**. The full test cohort gives **3,319/5,399 = 61.5%** under the main selected logistic model. These are recalls within the other-status class. The final recommendation uses the same **three** employment groups and the **three-unit** illustrative cost verified on page 5. [results/decision_analysis.json](results/decision_analysis.json) · [results/metrics.json](results/metrics.json)

## Graph files, scales and reproduction

The breakpoints on the axes are plotting guides. Figure 1 uses 0, 20, 40, 60 and 80%. Figure 2 labels classes on its horizontal axis. Figure 3 uses 0, 25, 50, 75 and 100%. Figure 4 uses 55, 60, 65, 70 and 75%. The four figures carry 12, 15, 12 and 10 data labels respectively.

All four report figures were rebuilt from the checked aggregates, compared pixel by pixel with the standalone PNGs and the Word images, and checked in the rendered submission PDF. The nine supplementary graphs also matched, both as standalone images and on all nine rendered pages of the [figure booklet](results/Q279_figures.pdf).

| Supplementary graph or graphs | Source data |
| --- | --- |
| [results/cohort.png](results/cohort.png) | [results/answer_counts.csv](results/answer_counts.csv) · [results/training_age.csv](results/training_age.csv) |
| [results/comparison.png](results/comparison.png) | [results/selection.json](results/selection.json) · [results/metrics.json](results/metrics.json) |
| [results/input_reliance.png](results/input_reliance.png) | [results/permutation.csv](results/permutation.csv) |
| [results/errors_logistic.png](results/errors_logistic.png) · [results/errors_svm.png](results/errors_svm.png) · [results/errors_least_squares.png](results/errors_least_squares.png) · [results/errors_tree.png](results/errors_tree.png) · [results/errors_kmeans.png](results/errors_kmeans.png) | [results/metrics.json](results/metrics.json) · [results/original_answer_errors.csv](results/original_answer_errors.csv) |
| [results/clusters.png](results/clusters.png) | [results/clusters.csv](results/clusters.csv) · [results/selection.json](results/selection.json) |

For the source-to-prediction check, run [scripts/verify.py](scripts/verify.py). For the report numbers, run [scripts/check_values.py](scripts/check_values.py). For a fresh image comparison, run [scripts/check_figures.py](scripts/check_figures.py) with the pinned Python packages, LibreOffice and Poppler. The [folder guide](README.md) gives the complete reproduction order. The checks establish what happened in this survey split. Performance in a new country or survey wave requires a new test.

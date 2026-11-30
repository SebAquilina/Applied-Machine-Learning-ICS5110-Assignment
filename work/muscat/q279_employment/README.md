# Predicting employment status in the World Values Survey

**Historical study.** For the active group target, model configuration and submission, use the [Q279 submission folder](../final%20assignment%20to%20submit/).

Matthias Muscat · ICS5110 Applied Machine Learning · 29 November 2026

**Multinomial logistic regression had the highest five-fold macro-F1 (0.7109) and test macro-F1 (0.7155).** It classified 73.52% of 19,195 held-out respondents correctly. In a follow-up scenario with a three-unit cost for missing an other-status respondent, linear SVM had the lowest total cost.

[Assessment review and group submission status](Assessment_review.md) · [Interactive Q279 dashboard](Q279_dashboard.html)

## Study files

| File | What it contains |
|---|---|
| [Written report (PDF)](Q279_Employment_Report.pdf) · [Editable report (Word)](Q279_Employment_Report.docx) | Six-page student report on the research question, predictor choices, evaluation, subgroup errors, costs and recommendation. |
| [Nine assignment figures in one PDF](results/Q279_figures.pdf) · [Individual figures and tables](results/) | Cohort and age patterns, model comparison, input importance, errors for each method and cluster composition. |
| [Executed comparison notebook](Q279_comparison.ipynb) | Tables and figures from the completed run. |
| [Cleaning code](dataset.py) · [Cleaning record](results/cleaning.json) | Eligibility, 12 inputs, three-class mapping, split assignments and the cleaned CSV checksum. |
| [Member dashboard](Q279_dashboard.html) · [Country transfer results](results/country_transfer.json) | Download and open the standalone HTML to compare decisions. The separate geographic evaluation compares matched mixed-country and unseen-country training. |
| [Five methods](methods.py) · [Validation](validate_methods.py) · [Test evaluation](evaluate_methods.py) · [Verification](verify.py) | Code to fit, select and check each model. |
| [Validation results](results/selection.json) · [Test results](results/metrics.json) | Settings, model scores, confusion counts and uncertainty intervals. |
| [Decision analysis](decision_analysis.py) · [Decision and subgroup results](results/decision_analysis.json) | Class factors, review costs, survey weights, a confident error and checks by age and country. |

The private companion, `Q279_private_companion.zip`, contains the cleaned respondent CSV and the five fitted models. Extract it in this study folder to populate `private/`. The cleaning and training commands below also rebuild both files from the approved survey.

**Rechecked on 29 November 2026.** A fresh run from the original survey reproduced the cleaned CSV, notebook outputs, all aggregate tables and all nine figure pages. The five refitted models matched all 95,975 original test predictions. All seven existing member tests passed.

## Five methods on the same respondents

| Method | Selected setting | Five-fold macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---:|---:|---:|
| Multinomial logistic regression | C = 2.0 | 0.7109 | **0.7155** | **73.52%** |
| Linear SVM | C = 0.1 | 0.7075 | 0.7119 | 72.84% |
| Linear regression | Least squares on three class indicators | 0.7019 | 0.7054 | 72.85% |
| Decision tree | Maximum depth 14, minimum leaf size 75 | 0.6866 | 0.6947 | 72.11% |
| K-means | 36 clusters mapped to the three outputs | 0.4862 | 0.4972 | 56.09% |
| Always predict paid employment | Most frequent training class | — | 0.2482 | 59.30% |

The test difference between the validation winner and runner-up was 0.0036 macro-F1. A paired 95% bootstrap interval for logistic regression minus SVM was +0.0001 to +0.0070. This is a small lead within participating survey samples. Respondents from earlier experiments appear in this test set, and the evaluation does not establish performance in a new country or wave. The linear regression test interval was 0.6984–0.7125.

![Five-method comparison with uncertainty intervals and accuracy](results/comparison.png)

## What happens in countries excluded from fitting?

In a supplementary test, five groups held out all training respondents from the countries being evaluated. A mixed-country control used the same training counts per class and the same 19,195 test people. Both conditions used logistic regression with C = 1 and equal class factors. Pooled macro-F1 was 0.7020 for the control and 0.6293 for countries excluded from training. All five country groups scored lower. The main comparison above uses its own validation-selected rule. [Code](country_transfer.py) · [Fold assignments, confusion counts and scores](results/country_transfer.json)

## What difference does the decision make?

The main comparison gives each employment class equal weight when calculating macro-F1. In a different use case, a survey team might invite respondents who appear to belong to the other-status class. With one unit per error, logistic regression made 5,082 errors and SVM made 5,214. Counting a missed other-status case as three units and all other errors as one gave SVM the lowest total cost, 9,126, compared with 9,242 for logistic regression. These costs are illustrative.

Changing the other-status score factor from 1 to 2 for logistic regression found 492 additional true other-status respondents aged 18–34 and produced 654 extra false invitations in that age group. The same calculation for all five methods, the survey-weight sensitivity check and the anonymised confident error are in the [written report](Q279_Employment_Report.pdf) and [supporting results](results/decision_analysis.json).

## What explains the performance differences?

**Age separates retirement more clearly than it separates paid work from other statuses.** In training, fewer than 1% of respondents under 25 were retired, compared with 79.5% of those aged 75 or over. Middle age also had a higher paid-employment share than either end. Shuffling age reduced test macro-F1 by 0.269 for logistic regression and 0.277 for SVM. All three linear models used a spline for age, allowing the score to change direction. Shuffling country and region together reduced logistic macro-F1 by a further 0.103 in a separate experiment. The drops measure reliance on inputs and are not additive or causal. [Permutation results](results/permutation.csv)

![Employment class sizes and age patterns](results/cohort.png)

**Logistic regression and SVM made different trade-offs.** Logistic regression recognised 79.5% of paid workers, 72.2% of retired respondents and 61.5% of the other group. SVM recognised fewer paid workers (76.8%) but more retirees (74.6%) and more of the other group (63.8%). Logistic regression's largest error within the other group was assigning 1,907 people to paid work. Among unemployed respondents it assigned only 698 of 1,433 (48.7%) to the correct group, compared with 805 of 1,133 students (71.1%). These distinctions matter when summarising who the model misses. [Logistic regression figure](results/errors_logistic.png) · [SVM figure](results/errors_svm.png)

**Least squares and the decision tree learned different patterns.** Employment categories have no numeric order, so least squares fitted a separate 0/1 indicator for each class, then chose the largest adjusted score. It recognised 78.2% of paid workers and 61.4% of the other group. The tree learnt threshold splits directly. Increasing maximum depth from 4 to 14 improved validation macro-F1 from 0.671 to 0.687. The selected tree recognised 79.5% of students but just 41.9% of unemployed respondents. Shuffling country and region reduced its macro-F1 by 0.015, compared with 0.066 for least squares. [Linear regression figure](results/errors_least_squares.png) · [Decision tree figure](results/errors_tree.png) · [Original-answer breakdown](results/original_answer_errors.csv)

**K-means found groups with mixed employment statuses.** Its centres minimise within-cluster distances in the predictor space. The labels were used after fitting to learn a class distribution per cluster. Validation macro-F1 increased from 0.369 with 3 clusters to 0.486 with 36, with just six of the 36 clusters mapped to the other class after score adjustment. On the test set it identified only 26.9% of that class. Its adjusted Rand index against the three employment labels was 0.011. Even though its accuracy was below the majority rule, it recovered some members of all three classes and had higher macro-F1. [Cluster composition figure](results/clusters.png) · [K-means errors](results/errors_kmeans.png) · [Cluster counts](results/clusters.csv)

![Test macro-F1 change from shuffling inputs](results/input_reliance.png)

## Cleaned cohort

Of 97,220 Wave 7 v6.0 respondents, 95,987 reported a valid Q279 employment status. We excluded 1,233 missing employment answers and retained 11,612 people with at least one missing predictor. The table contains the 12 background fields, the original Q279 answer, the three-class outcome and the fold assignment. Only the 12 background fields enter a model. There are no respondent identifiers in the export.

| Output | Original Q279 answers | Respondents |
|---|---|---:|
| Paid employment | 1 full-time, 2 part-time, 3 self-employed | 56,987 |
| Retired or pensioned | 4 retired or pensioned | 12,079 |
| Other reported status | 5 homemaker, 6 student, 7 unemployed, 8 other | 26,921 |

The 12 inputs are country, region within country, urban/rural setting, sex, age, education, income, financial satisfaction, health, household size, number of children and town size. Negative WVS numeric response codes become missing. Categorical nonresponse is labelled Missing. Legitimate zero counts remain valid. Imputation for a fitted model uses its training portion only.

Previously assigned respondents retain their exact split and validation fold. The 417 newly eligible respondents who answered Q279 but had no valid Q51 answer receive a reproducible Q279-stratified split and training folds (seed 42). This gives 76,792 training and 19,195 test respondents. The earlier cross-question study required a valid response to several other questions. Here eligibility depends on Q279 alone.

Place the approved CSV at the raw path documented in [the expanded benchmark](../three_class/expanded_models/README.md#reproduce-or-predict) and install the [pinned requirements](../three_class/expanded_models/requirements.txt). From the repository root run:

```bash
python work/muscat/q279_employment/dataset.py
```

This writes the cleaned respondent table to `private/Q279_clean.csv`. Its SHA-256 is recorded with the data and partition fingerprints. Rebuilding from the approved source respects the WVS redistribution condition. [Cleaning record](results/cleaning.json) · [Counts for all eight original answers](results/answer_counts.csv) · [Missing values by field](results/missingness.csv) · [WVS Wave 7 release](https://doi.org/10.14281/18241.24) · [WVS conditions of use](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp)


## Fitting and verification

All methods used the same outcome, inputs, folds and test rows. Median imputation, scaling and one-hot encoding were fitted within each training fold. Low-frequency categories were grouped at 20 training occurrences. A numeric missingness indicator was available where the numeric imputer observed missing values; age in the spline models used median imputation and six knots. The supervised candidates used multinomial log loss, one-vs-rest squared hinge loss, least-squares error, or CART Gini impurity as appropriate. K-means used Euclidean distance, three initialisations and a fixed random seed. We compared 3, 12 and 36 clusters. All validation decisions used unweighted mean macro-F1. [Settings and all five fold scores](results/selection.json)

For each model setting, five-fold training predictions selected factors for the retired and other scores from 1, 1.25, 1.5, 2, 2.5 and 3. The paid-work factor was fixed at 1. The final decision is the class with the largest adjusted score. SVM margins are converted to positive scores using softmax; least-squares scores are clipped at zero and normalised. These scores are used for decisions and were not calibrated as probabilities. For K-means, the score is the smoothed training class share of the nearest cluster. No test answer is used to fit the preprocessing, cluster centres, cluster mapping or decision factors.

After building the cleaned CSV, run the following commands from the member experiment folder.

```bash
python explore.py
python validate_methods.py
python evaluate_methods.py
python decision_analysis.py
python country_transfer.py
python dashboard.py
python figures.py
python verify.py
python predict.py ../three_class/expanded_models/fictional_input.csv --method all
```

The private fitted bundle is `private/Q279_five_models.joblib`. The prediction command accepts 12 raw WVS fields and returns one class per method for each row in order. Use `--model` for a separately downloaded bundle and `--method logistic` to use logistic regression alone. The notebook displays the published results and can rerun the experiment with the approved source. Verification independently rebuilt the clean values and assignments from the release and reproduced every test decision and the eight original-answer error counts through the prediction command.

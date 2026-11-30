# Which WVS questions reach 0.70 macro-F1?

**Historical study.** For the active group target, model configuration and submission, use the [Q279 submission folder](../final%20assignment%20to%20submit/).

Matthias Muscat · ICS5110 Applied Machine Learning · 29 November 2026

**For a new three-class question using Matthias's logistic regression technique, choose Q279 employment status.** It reached 0.715 macro-F1 with logistic regression and 0.742 with LightGBM. For the existing food topic, asking whether the household experienced **any shortage** reached 0.720 and 0.726 respectively with two outputs. The strongest three-class result overall was Q273 marital status using LightGBM (0.760). These are different survey outcomes. The team can review whether a new target fits its research question before changing its shared protocol.

[Three presentation figures (PDF)](results/question_comparison.pdf) · [Five-fold comparison](results/selection.json) · [Test results and confusion matrices](results/metrics.json)

## Outcomes on identical respondents

All five tasks used the same 75,941 training respondents, 18,944 test respondents and 12 background fields. We selected each model and its class decision rule by mean five-fold training macro-F1. Among the three new questions in the primary comparison, Q273 won on training validation. Scores below are unweighted. The baseline always predicts the most frequent training answer.

| Question | Outputs | Baseline test macro-F1 | Logistic test macro-F1 | Selected model validation macro-F1 | Selected model test macro-F1 | Selected model test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Q279 employment status | 3 | 0.248 | **0.715** | 0.732 | **0.742** | 75.82% |
| Q273 marital status | 3 | 0.260 | 0.682 | 0.758 | **0.760** | 84.02% |
| Q54 cash-shortage frequency | 3 | 0.233 | 0.551 | 0.558 | 0.559 | 62.86% |
| Q51 food-shortage frequency | 3 | 0.272 | 0.533 | 0.542 | 0.545 | 68.88% |
| Q51 any food shortage | 2 | 0.408 | **0.720** | 0.725 | **0.726** | 76.37% |

The selected model was LightGBM with 100 boosting rounds for every row. On this cohort 69.00% reported no food shortage, so predicting “never” already gives 69.00% accuracy. Reporting macro-F1 gives every answer equal weight. The previous three-class food experiment scored 0.575 with 32 raw predictors and 19,341 test respondents. The 0.545 food row above uses the smaller common cohort and 12 fields. [Previous food-shortage experiment](../three_class/data_analysis/)

![Validation-selected model against the majority baseline for each question](results/question_comparison.png)

## What each output means

| WVS item | Output classes and original codes |
|---|---|
| Q279 employment | Paid employment (1 full-time, 2 part-time, 3 self-employed) · Retired or pensioned (4) · Other reported status (5 homemaker, 6 student, 7 unemployed, 8 other) |
| Q273 marital status | Married or living together as married (1–2) · Divorced, separated or widowed (3–5) · Single (6) |
| Q54 cash and Q51 food frequency | Never (4) · Rarely (3) · Sometimes or often (2 or 1) |
| Q51 any food shortage | Never (4) · Any shortage in the last 12 months (1–3) |

For Q279, these classes answer how well background characteristics distinguish paid work, retirement and the remaining reported statuses. They cannot distinguish students from unemployed respondents. For Q51, the binary question identifies whether any shortage occurred and gives up the distinction between a rare and recurring shortage. The binary LightGBM model identified 63.4% of respondents who reported any food shortage. [WVS Wave 7 codebook](https://cwebassets.s3.amazonaws.com/cw2/9781538175927/uploads/WVS%20Wave%207%20Codebook.pdf)

## Where the models make mistakes

The employment logistic model recognised 79.5% of those in paid work, 72.0% of retired or pensioned respondents and 61.2% of the other group. It incorrectly assigned 1,898 of 5,323 people in the last group to paid work. This matters if the assignment discusses the model's usefulness for identifying who is outside paid employment.

For the marital-status model the 95% bootstrap interval for test macro-F1 was 0.753–0.768. The model recognised 90.3% of married or cohabiting respondents and 83.6% of single respondents, but only 51.8% of those divorced, separated or widowed. Age is informative in the survey. An age-only tree reached 0.581 macro-F1 on training folds, compared with 0.758 for the selected model. The age chart describes associations within the training respondents.

![Marital status by age in training and the held-out marital status confusion matrix](results/leading_question.png)

![Same-cohort logistic regression and boosted-tree results for each question](results/logistic_comparison.png)

## Two alternatives in the team handover

A supplementary run checked Q53 going without needed medicine or treatment and Q131 perceived neighbourhood safety. Respondents needed a valid answer to both supplementary questions as well, leaving 75,355 training and 18,821 test respondents. We used the original respondent assignments, predictors and training-only model selection. This run followed the primary comparison and did not change its selected question.

| Question | Outputs | Validation macro-F1 | Test macro-F1 | Baseline test macro-F1 |
|---|---|---:|---:|---:|
| Q53 needed medicine or treatment | Never · Rarely · Sometimes or often | 0.531 | 0.533 | 0.254 |
| Q131 perceived neighbourhood safety | Quite secure · Very secure · Not very or not at all secure | 0.560 | 0.561 | 0.214 |

[Supplementary validation scores](results/handover_selection.json) · [Supplementary test metrics](results/handover_metrics.json)

## Data and evaluation

The WVS Wave 7 v6.0 file and the original Q51-stratified split and fold fingerprints are verified against Matthias's earlier run. Of the original 96,704 respondents with a valid Q51 answer, 1,819 lacked a valid answer to one or more additional primary targets. Missing predictor values were retained. The primary tasks all use the same intersection of respondents. The test respondents are drawn from participating survey samples and were used in earlier project work. The results are exploratory and do not measure performance in a new country or future wave.

The 12 raw inputs are age (Q262), education (Q275), income (Q288), household financial satisfaction (Q50), self-reported health (Q47), sex (Q260), household size (Q270), number of children (Q274), country (B_COUNTRY_ALPHA), region (N_REGION_ISO), urban/rural setting (H_URBRURAL) and town size (G_TOWNSIZE). The feature allowlist excludes all targets, their recodes, spouse-only questions, occupation and job-routing fields, and the neighbouring hardship questions. Region categories are qualified by country. Negative numeric survey codes are treated as missing. The source data and all individual predictions remain private.

The comparisons include an age-only depth-four decision tree, regularised logistic regression with a spline for age, and LightGBM with 100 or 300 rounds. Each model was fitted within each training fold, including any category encoding and imputation. Each candidate used the same grid of decision multipliers relative to class 0 (1, 1.25, 1.5, 2, 2.5, 3). The final three-class employment logistic model uses the multipliers recorded in the validation results. Intervals use 5,000 respondent bootstrap draws stratified by test answer. They quantify test-sample uncertainty conditional on the fitted model and the observed class counts.

## Reproduce the comparison

Use the pinned [Python environment](../three_class/expanded_models/requirements.txt) and the approved WVS Wave 7 v6.0 CSV. From the repository root, run the following.

```bash
python -m pip install -r work/muscat/three_class/expanded_models/requirements.txt
python work/muscat/clean_q51.py 04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv
cd work/muscat/alternative_questions
python select_questions.py
python evaluate_questions.py
python handover_options.py
python plot_results.py
python predict.py private/Q279_logistic_model.joblib ../three_class/expanded_models/fictional_input.csv
```

The prediction command reads the 12 raw columns listed above and returns one class and one answer per input row. The evaluation also saves private fitted models for Q273 and binary Q51. Public outputs include executable code, aggregate counts and metrics, the PDF and individual PNG figures.

# Predicting food shortages with boosted trees

**Historical study.** For the active group target, model configuration and submission, use the [Q279 submission folder](../../final%20assignment%20to%20submit/).

Histogram gradient-boosted trees achieved the highest macro-F1 among the methods tested for Matthias’s three-class Q51 experiment. On the same 19,341 test respondents, macro-F1 rose from **0.432 to 0.470** and accuracy from **55.12% to 60.44%**. The trees identified more “rarely” answers but missed more recurring shortages than the original logistic model. This matters if the predictions determine who receives a follow-up.

[Executed notebook with a single-input example](boosted_trees.ipynb) · [Full metrics](results/metrics.json) · [Original logistic regression](../README.md)

## Comparison on the same test respondents

| Method | Macro-F1 | Accuracy | “Rarely” recall | “Sometimes or often” recall |
|---|---:|---:|---:|---:|
| Original three-class logistic regression | 0.432 | 55.12% | 21.8% | 56.5% |
| Logistic regression with a tuned decision rule | 0.452 | 61.48% | 21.8% | 40.9% |
| **Boosted trees with a tuned decision rule** | **0.470** | **60.44%** | **31.7%** | **41.8%** |
| Same fitted trees with the ordinary highest-score rule | 0.359 | 69.98% | 0.0% | 17.2% |
| Always predict never | 0.272 | 69.05% | 0.0% | 0.0% |

Changing how logistic regression chose a label accounted for 0.020 of the 0.039 macro-F1 gain over the original model, before rounding. Changing to trees added 0.018 over adjusted logistic regression. Using survey weights for evaluation gave macro-F1 of 0.469 for adjusted trees and 0.448 for adjusted logistic regression.

![Macro-F1 and class F1 for the original and adjusted linear model and adjusted trees](results/model_comparison.png)

## What changed for households reporting shortages?

The boosted model identified **954 of 3,008** respondents who answered “rarely”, up from 655 with the original logistic model. Among 2,979 who answered “sometimes or often”, it identified **1,244**, down from 1,682. Its precision for a recurring-shortage prediction increased from **28.6% to 36.3%**. For a follow-up survey, that means fewer unnecessary contacts alongside more missed households. Separating “rarely” from the adjacent answers remains difficult.

![Confusion matrix for the selected model, including counts and recall within each reported answer](results/confusion_matrix.png)

One respondent who reported recurring shortages was classified as “never” even though the unadjusted model score for “never” was 0.959. Relying on that prediction could exclude the household from follow-up. The six background answers provide no direct measurement of food access. A reviewer could seek confirmation by asking Q51 directly.

The team can also set a separate binary alert on the unadjusted recurring-class score. Assigning two illustrative units per missed case and one per false alarm selected a threshold of 0.35 using out-of-fold training predictions. Among 233 test respondents aged 65 or older who reported recurring shortages, lowering the threshold from 0.50 to 0.35 found 42 people instead of 10 and raised false alarms from 9 to 46. The resulting illustrative cost fell from 455 to 428. This alert answers a separate yes/no question.

## How the comparison was run

The three answers and six survey questions match the preceding experiment. Those questions yield 18 inputs covering age, education, employment, relative household income, financial satisfaction and self-rated health, including indicators for skipped answers. Source-row identifiers, country, year, weights and the optional cash-shortage measure stay outside the model. Exact CSV, split and fold fingerprints are in the metrics file.

Boosted trees can combine inputs and learn nonlinear changes without specifying an interaction in advance. We fitted multiclass log-loss trees to the 77,363 training respondents using unweighted observations. Five-fold validation compared 7 and 31 leaves with 80 and 180 boosting rounds (learning rate 0.075, minimum leaf size 40, L2 regularisation 2). We disabled early stopping so candidates used the same folds and number of rounds. [Estimator documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)

Each candidate also tried 15 rules for choosing a class from its three scores. The rules varied how much extra weight to give less common classes and whether to favour “rarely” slightly more or less. Each fold computed class frequencies from its training rows. We applied the same adjustment search to the earlier balanced logistic model, accounting for its built-in class weights. All choices used mean validation macro-F1. Full validation scores are available for inspection. [Validation results](results/validation.csv)

Seven leaves and 180 rounds won. Validation macro-F1 was 0.464 for trees and 0.452 for adjusted logistic regression. At prediction time, the winning tree rule multiplies class scores by approximately 1.00, 3.52 and 3.08 before choosing the highest. These are decision weights. The unadjusted tree chose “rarely” for zero test respondents, illustrating why the higher raw accuracy was a poor guide for this task. The familiar test set supports an exploratory comparison within the participating samples. Independent confirmation requires untouched data.

## Reproduce or use the model

The run used scikit-learn 1.8.0. From the repository root, rebuild the authorised four-class input if needed, then run the training script. It writes the fitted numeric tree parameters to the private local file `private/boosted_trees_model.json` and the aggregate scores and charts to `results/`.

```bash
python work/muscat/clean_q51.py 04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv
python work/muscat/three_class/boosted_trees/train.py
```

To classify new rows, supply the 18 cleaned input columns defined in the member guide. Extra columns are ignored. The command writes one class number and label per input row, in input order. The fitted model includes the selected decision weights.

```bash
python work/muscat/three_class/boosted_trees/predict.py inputs.csv > predictions.csv
```

[Input coding and missing-answer rules](../../README.md#use-the-model-inputs) · [WVS Wave 7 data source](https://doi.org/10.14281/18241.24)

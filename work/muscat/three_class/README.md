# Food shortages with three output classes

**Historical study.** For the active group target, model configuration and submission, use the [Q279 submission folder](../final%20assignment%20to%20submit/).

Matthias Muscat · ICS5110 Applied Machine Learning · 28 November 2026

Refitting multinomial logistic regression to predict **never**, **rarely** and **sometimes or often** gave macro-F1 of **0.432** on 19,341 test respondents. Simply merging the old model’s predicted labels gave **0.426** on the same people. Combining the two recurring-shortage answers fits a use case where they trigger the same follow-up. It sacrifices the ability to identify “often” separately. The team has yet to adopt a common target.

[Executed notebook](three_class_logistic.ipynb) · [Machine-readable results](results/metrics.json) · [Three-class fitted parameters](results/model.json) · [Original four-class experiment](../results/logistic_regression/)

## Respondents and labels

Q51 asks how often the respondent or their family went without enough food during the preceding 12 months. The Wave 7 v6.0 source contains 97,220 respondents in 66 country or territory samples. We excluded 516 without a usable Q51 response. The six background questions, 18 numeric inputs and missing-answer flags are identical to the four-class run. The flags retain 5,107 respondents who skipped at least one input. All three classes use the same preprocessing. Only the target changed.

| Class | Answer | Original WVS code | Old cleaned class | Train | Test | Total |
|---:|---|---|---|---:|---:|---:|
| 0 | Never | 4 | 0 | 53,418 | 13,354 | 66,772 |
| 1 | Rarely | 3 | 1 | 12,033 | 3,008 | 15,041 |
| 2 | Sometimes or often | 2 or 1 | 2 or 3 | 11,912 | 2,979 | 14,891 |

![Class sizes for the 96,704 respondents with valid answers](results/class_distribution.png)

[Download aggregate class counts](results/class_counts.csv) · [Input definitions and cleaning rules](../README.md#use-the-model-inputs) · [WVS Wave 7 release](https://doi.org/10.14281/18241.24)

## Performance on the same three labels

| Method | Macro-F1 | Accuracy | Average recall | Mean absolute class error |
|---|---:|---:|---:|---:|
| Three-class logistic regression | **0.432** | 55.12% | 46.85% | 0.638 |
| Old model, merge its winning labels | 0.426 | 54.54% | 46.76% | 0.659 |
| Old model, sum the two recurring scores before selecting a label | 0.294 | 41.76% | 42.71% | 1.009 |
| Always predict never | 0.272 | 69.05% | 33.33% | 0.464 |

Macro-F1 gives each class equal weight. Predicting “never” maximises accuracy among these comparisons but misses all reported shortages. Retraining increased macro-F1 by 0.006 over regrouping the old model’s winning labels. The original four-class macro-F1 of 0.304 measures a more detailed task. Survey weighting using W_WEIGHT × S018 gave macro-F1 of 0.423 for the refit and 0.417 for the regrouped winning labels.

![Performance of the refit, regrouped four-class predictions and majority baseline](results/model_comparison.png)

## Which answers does the model miss?

| Actual answer | Correct / test respondents | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| Never | 8,323 / 13,354 | 62.3% | 82.0% | 0.708 |
| Rarely | 655 / 3,008 | 21.8% | 19.7% | 0.207 |
| Sometimes or often | 1,682 / 2,979 | 56.5% | 28.6% | 0.380 |

Of 2,979 respondents who reported recurring shortages, the model assigned 784 to “never” and 513 to “rarely”. A follow-up restricted to the recurring class would miss these 1,297 respondents. Only 1,682 of its 5,872 recurring predictions were correct, so this rule would also send many follow-ups to people reporting a rare shortage or none. “Rarely” was the hardest answer to identify.

![Confusion matrix for the refitted model with counts and within-answer percentages](results/confusion_matrix.png)

## Following up recurring shortages

The main model chooses the highest of three class scores. A separate alert lets the team change how much evidence it requires to flag a recurring shortage. We assigned two illustrative cost units per missed recurring case and one per false alarm. Five-fold out-of-fold training scores selected a cutoff of 0.50 from a grid spaced by 0.05. These costs express the follow-up scenario. Survey weights describe representation.

| Test group | Cutoff | Recurring cases found | Missed | False alarms | Illustrative cost |
|---|---:|---:|---:|---:|---:|
| All respondents | 0.25 | 2,478 / 2,979 | 501 | 9,138 | 10,140 |
| All respondents | 0.50 | 659 / 2,979 | 2,320 | 838 | 5,478 |
| Age 65 or over | 0.25 | 156 / 233 | 77 | 668 | 822 |
| Age 65 or over | 0.50 | 33 / 233 | 200 | 32 | 432 |

The higher cutoff cut false alarms substantially, but it missed 200 of the 233 older respondents reporting recurring shortages. A team prioritising contact with those households would need to weigh that loss against the follow-up workload.

![Training-fold miss and false-alarm rates across recurring-shortage score cutoffs](results/alert_threshold.png)

## Reproduce the experiment

With an authorised copy of the WVS v6.0 CSV, run these commands from the repository root. The first rebuilds the four-class reference. The second verifies it, writes the three-class CSV and runs the full experiment. To perform just the recoding, run the new folder’s clean.py. The notebook can also run the experiment after the first command.

```bash
python work/muscat/clean_q51.py 04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv
python work/muscat/three_class/experiment.py
```

The respondent file is written to `work/muscat/three_class/private/ICS5110_Q51_clean_three_class.csv`, which Git ignores. Its SHA-256 is `cf1806c78591ba1bb675ddb1a3ffd268e7cf5648dc813511542b1b943f42ecf0`. GitHub holds the rebuild code, aggregate CSV, figures and fitted coefficients. [WVS conditions of use](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp)

The code reconstructs the original 80/20 split and five shuffled training folds with seed 42 using the original four answers for stratification, then checks both assignment hashes against the four-class run. It learns only from the 18 designated inputs. The source key, country, year, weights and optional cash-shortage measure are excluded. Within each training fold, the pipeline fits a scaler and multinomial logistic regression with L2 regularisation and the lbfgs solver. It tests C values of 0.01, 0.1, 1 and 10 with ordinary and balanced weights. Mean validation macro-F1 selected balanced weights and C = 0.01 (0.43017). The final fit used all 77,363 training respondents. Exact package versions and validation scores are in the metrics file.

The test errors of the original model motivated the new grouping, so the comparison is exploratory. Independent confirmation requires untouched respondents. This split measures performance within the participating survey samples. It cannot establish transfer to an unseen country.

## Later model comparisons

[Boosted trees on the original inputs](boosted_trees/README.md) · [CatBoost and LightGBM with the expanded inputs](expanded_models/README.md) · [Data exploration and two-stage model comparison](data_analysis/README.md)

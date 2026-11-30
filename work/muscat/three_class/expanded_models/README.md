# Testing the 0.70 target for food shortage classification

**Historical study.** For the active group target, model configuration and submission, use the [Q279 submission folder](../../final%20assignment%20to%20submit/).

Matthias Muscat · ICS5110 · World Values Survey Wave 7, Q51

The selected ensemble combined CatBoost, depth 7 (550 rounds) and LightGBM, 15 leaves (450 rounds). It achieved **0.574 macro-F1** and **71.45% accuracy** on 19,341 test respondents. The target was 0.70 macro-F1. The gap was 0.126. The original 18-input boosted trees scored 0.470. The new experiment adds household and geographic information as well as changing the estimator, so the improvement includes both changes.

[Presentation notebook](comparison.ipynb) · [Held-out results](results/metrics.json) · [Training-fold selection](results/selection.json)

## Model selection and the 0.70 target

Macro-F1 gives equal weight to the three reported answers. Accuracy gives every respondent equal weight, so the 69% who answered “never” have a much larger influence. We fixed the metric and the labels before fitting. On the original five training folds, the selected ensemble achieved mean macro-F1 of 0.572. The respondent-level 95% bootstrap interval for the test macro-F1 was 0.566–0.583, conditional on this sample and its class counts.

| Model and decision | Test macro-F1 | Test accuracy |
|---|---:|---:|
| Prior 18-input boosted trees | 0.470 | 60.44% |
| Expanded ensemble, highest unadjusted score | 0.519 | 74.41% |
| Expanded ensemble, validation-selected decision | **0.574** | **71.45%** |

![Validation macro-F1 by method and the 0.70 target](results/validation.png)

The 22 candidates covered logistic regression, two CatBoost depths, two multiclass LightGBM tree sizes, ordinal LightGBM, shorter and longer fits, and equal-weight blends. Ordinal LightGBM fits the two ordered boundaries, any shortage and recurring shortage, and converts them into three scores. All choices use out-of-fold predictions from the original 77,363 training respondents. For every candidate, the decision search tried 81 pairs of class multipliers. Geography levels and learned transformations were fitted within the training portion of each fold. The program locks the winner in a separate selection file before refitting and scoring.

The final ensemble averages the component scores, multiplies them by 1, 2.5 and 2 in class order, and selects the highest value. The multipliers are decision weights. For a sensitivity check, the product of the two survey weights gives test macro-F1 of 0.569.

## Test errors

| Reported answer | Respondents | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Never | 13,354 | 85.0% | 83.5% | 0.843 |
| Rarely | 3,008 | 35.0% | 39.5% | 0.371 |
| Sometimes or often | 2,979 | 52.3% | 49.5% | 0.509 |

![Held-out confusion matrix with counts and within-class percentages](results/confusion.png)

Of the 3,008 people who answered “rarely”, the model classified 1,211 as “never” and 608 as “sometimes or often”. Among the 2,979 reporting recurring shortages, it found 1,475. This split assesses other respondents from the participating surveys. Earlier team experiments informed the predictor choices and had already used these test respondents. An untouched survey sample would be needed for independent confirmation.

## Inputs and fair comparison

The same raw v6.0 file, 96,704 valid Q51 responses, original split and fold fingerprints are verified at run time. The six original survey questions reproduce all 18 existing input columns exactly. The expanded inputs follow the household, location, worries and security proposal. The choice is a member experiment pending team agreement. The earlier team reference around 0.550 also included happiness, control and life satisfaction. This run excludes those three items, the same-period Q52–Q55 hardship battery, the outcome and individual identifiers from prediction.

| Input group | Raw columns |
|---|---|
| Age, education, income, financial satisfaction, health, employment | Q262, Q275, Q288, Q50, Q47, Q279 |
| Household and personal circumstances | Q260, Q263, Q270, Q273, Q274, Q285, Q286, Q287 |
| Place | B_COUNTRY_ALPHA, N_REGION_ISO, H_URBRURAL, G_TOWNSIZE |
| Relative living standard, security, precautions and economic worries | Q56, Q131 through Q143 |

The inference file expects 32 raw predictor columns and produces 44 inputs. Missing answers use negative WVS codes or empty cells. The six original items retain their missing indicators. Additional numeric items use missing values, and the household-size and child-count inputs are capped at 15 and 10. Country and region are categorical. A region code is qualified by country. The model estimates associations and has not been tested on unseen countries.

[Team proposal](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/issues/3#issuecomment-7243211155) · [Earlier team comparison](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/pull/6) · [CatBoost categorical handling](https://catboost.ai/docs/en/features/categorical-features) · [WVS Wave 7 release](https://doi.org/10.14281/18241.24)

## Reproduce or predict

Use Python 3.12 and the package versions in requirements.txt. From the repository root, place the approved WVS file at the raw path below. The commands recreate the reference inputs, compare the candidates, lock the chosen settings, and refit and evaluate that model.

```bash
python -m pip install -r work/muscat/three_class/expanded_models/requirements.txt
python work/muscat/clean_q51.py 04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv
cd work/muscat/three_class/expanded_models
python validate.py
python select_model.py
python evaluate.py
python plot_validation.py
```

The fitted model is written to `private/q51_expanded.joblib`. If using the separately provided private model file, supply its path with `--model`. The notebook reads public aggregate results and can be viewed without the private survey. A fictional input row illustrates the WVS schema. To obtain one answer per input row, run the following from this folder.

```bash
python predict.py fictional_input.csv
python predict.py survey_inputs.csv --model private/q51_expanded.joblib > predictions.csv
```

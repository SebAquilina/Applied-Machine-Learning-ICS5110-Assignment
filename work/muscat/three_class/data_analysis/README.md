# Can a two-stage model distinguish rare from recurring food shortages?

**Historical study.** For the active group target, model configuration and submission, use the [Q279 submission folder](../../final%20assignment%20to%20submit/).

Matthias Muscat · ICS5110 Applied Machine Learning · 29 November 2026

The highest-scoring model combines the previous CatBoost–LightGBM ensemble (75%) with a two-stage LightGBM model (25%). It predicts one Q51 answer per respondent: **never**, **rarely** or **sometimes or often**. It reached **0.5752 macro-F1** and **71.57% accuracy**. The estimated gain over the previous ensemble was 0.0010 macro-F1, with a paired 95% interval from −0.0020 to +0.0041. The two models performed similarly on this test. The 0.70 goal was reached for accuracy alone.

## What the training data showed

Among respondents who scored satisfaction with their household finances at 1 out of 10, 1,803 of 4,249 (42.4%) reported recurring shortages. At 10 out of 10, 1,017 of 8,083 (12.6%) gave that answer. All three answers occurred at both ends. The curves also turn upward for recurring shortages at the highest satisfaction and income scores. This supports testing trees that can learn a nonlinear association.

![All three reported shortage frequencies across household financial satisfaction and income](results/household_finances.png)

The share reporting any shortage ranged from 4.4% to 90.9% across 66 participating country or territory samples. Half the samples fell between 16.8% and 45.2%. This explains why location is a plausible predictor within these samples. The respondent-level split does not evaluate prediction in an unseen country. [Unweighted counts by sample](results/survey_samples.csv)

![Any shortage versus recurring shortage rates for the 66 training samples](results/survey_samples.png)

On training respondents held out of each fitting fold, the previous ensemble separated any shortage from never with AUC 0.848. Among the 23,945 respondents reporting a shortage, its AUC for recurring versus rarely was 0.716. The second decision was harder even after restricting the comparison to households reporting shortages. [Training counts and AUCs](results/exploration.json)

![Out-of-fold ROC curves for any shortage and for recurring versus rare shortages](results/frequency_boundaries.png)

## What we learned from GitHub

Sebastian Aquilina's team experiment fitted one logistic regression for any hardship and a second for severity among affected respondents. We used that split with boosted trees, which can fit the patterns in the financial plots, and compared it with the existing three-way ensemble. The multiplication rule also appears in the public HiClass implementation. Here the first stage estimates the probability of any shortage, *a*. The second estimates the probability of recurrence given a shortage, *b*. The three scores are 1 − *a*, *a*(1 − *b*) and *ab*. We combine these scores before choosing a single answer, so an early hard decision cannot rule out a class. [Team experiment in PR #6](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/blob/fc30278d02229a553177776f74c7af8b827b270a/work/aquilina/q51_improved/experiment2.py) · [HiClass probability combination](https://github.com/scikit-learn-contrib/hiclass/blob/6384239b29c691b50f25f1c467a4d5dab6cfb901/hiclass/probability_combiner/MultiplyCombiner.py)

## Comparing the techniques

We reused the same 32 raw input fields, 77,363 training respondents, five stratified training folds and 19,341 test respondents as the expanded benchmark. Each of 19 configurations received the same 81 candidate pairs of class multipliers. Mean validation macro-F1 selected the blend and multipliers before this experiment's test evaluation. Macro-F1 gives each answer equal weight. Always guessing “never” already gives 69.05% test accuracy. [Validation settings and scores](results/selection.json) · [Held-out metrics and confusion matrices](results/metrics.json)

| Technique | Five-fold macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| Previous three-way CatBoost–LightGBM ensemble | 0.5724 | 0.5742 | 71.45% |
| Best fully two-stage model (CatBoost and LightGBM) | 0.5691 | 0.5735 | 69.94% |
| Selected blend (75% previous ensemble, 25% two-stage LightGBM) | **0.5732** | **0.5752** | **71.57%** |

The selected two-stage component used 450 boosting rounds for any shortage and 180 for recurring versus rare. The final decision multiplied the three blended scores by 1, 2.5 and 2 in class order and chose the largest. The selected model recognised 11,172 of 13,354 “never” answers (83.7%), 1,203 of 3,008 “rarely” answers (40.0%) and 1,467 of 2,979 recurring answers (49.2%). “Rarely” had the lowest F1 at 0.375.

![Overall macro-F1 and F1 for each of the three answers across models](results/model_comparison.png)

The uncertainty interval uses 5,000 paired bootstrap samples within the three actual test classes, keeping their counts fixed. The test respondents also appeared in earlier project comparisons, so the result is exploratory. A fresh sample would be needed to confirm a small advantage.

## Reproduce the plots, training and predictions

Use the [expanded benchmark setup and requirements](../expanded_models/README.md#reproduce-or-predict) to recreate its cleaned inputs, out-of-fold scores and privately fitted ensemble from the approved WVS v6.0 file. From this repository's root, run the following after completing that setup.

```bash
cd work/muscat/three_class/data_analysis
python explore.py
python compare.py
python run.py
python plot_result.py
python predict_selected.py ../expanded_models/fictional_input.csv --model private/q51_data_guided.joblib
```

The prediction command accepts a CSV with the same 32 raw fields as the fictional example and returns the class number and answer for each row in input order. The fitting command writes the selected model to the private path shown above. The public results folder contains aggregate scores, counts and the four figures.

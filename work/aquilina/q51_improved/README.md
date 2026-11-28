# Q51 food shortage: improving on Matthias's logistic regression

Sebastian Aquilina · ICS5110 · exploratory, 28 November 2026. The target, predictors and dataset are still team decisions ([team log](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/issues/3)).

The best defensible logistic regression adds four things to Matthias's 18 inputs:
- country
- nine more survey items
- region and town size
- economic worries and neighbourhood security

It raises held-out macro-F1 from 0.304 to 0.450 on the four answers, and ROC-AUC from 0.72 to 0.84. That ROC-AUC barely changes across the four target definitions. **How well the model ranks respondents does not depend on how many answers we predict.** The large F1 differences between targets come from the number of classes, so choose the target for the research question, not the score.

## What is the same as Matthias's experiment

Nothing in `work/muscat/` is read at run time or changed.
- `prepare.py --check-against` confirms that the 18 inputs, labels, keys, country and weights rebuilt from the raw v6.0 file match Matthias's private table on all 96,704 rows.
- `experiment.py` re-derives his 80/20 split and five training folds, and asserts his SHA-256 fingerprints.
- Step S0 reproduces his test results exactly (0.30434 and 0.4318).
- Every step is chosen on mean macro-F1 over his training folds. The test set is scored once per step, never used to choose.
- `verify.py` was written separately from the experiment and recomputes every reported score from the saved predictions. Last run: 403 checks passed, 0 failed.

## Results


**Test macro-F1 (19,341 held-out respondents). Not comparable across columns.**

| Step | Four answers | Three answers | Any vs never | Sometimes/often vs rarely/never |
|---|---:|---:|---:|---:|
| Matthias's model (reproduced) | 0.304 | 0.432 | 0.636 | 0.571 |
| + country | 0.370 | 0.495 | 0.694 | 0.631 |
| + 9 more survey items | 0.382 | 0.505 | 0.698 | 0.639 |
| + tuned class-weight strength | 0.411 | 0.518 | 0.709 | 0.671 |
| + country income slopes, age curve | 0.410 | 0.521 | 0.712 | 0.680 |
| + tuned decision rule | 0.415 | 0.523 | 0.710 | 0.681 |
| + region and town size | 0.435 | 0.539 | 0.722 | 0.697 |
| + worries, neighbourhood security, wellbeing (**recommended set**) | 0.450 | 0.550 | 0.738 | 0.709 |
| Broad screen of 262 more items (ceiling only) | 0.466 | 0.571 | 0.756 | 0.727 |
| Two-stage model | 0.452 | 0.555 | – | – |
| Ordinal logistic regression + decision rule | 0.389 | 0.504 | – | – |
| GDP per head instead of country | 0.363 | 0.460 | 0.672 | 0.638 |
| Boosted-tree reference | 0.432 | 0.536 | 0.724 | 0.693 |
| Sensitivity: + Q52–Q55 (not a valid input) | 0.503 | 0.615 | 0.799 | 0.765 |

**ROC-AUC of the shortage score (any shortage for the binary 'any' column; sometimes or often otherwise)**

| Step | Four answers | Three answers | Any vs never | Sometimes/often vs rarely/never |
|---|---:|---:|---:|---:|
| Matthias's model (reproduced) | 0.718 | 0.719 | 0.714 | 0.719 |
| + country | 0.789 | 0.794 | 0.791 | 0.797 |
| + 9 more survey items | 0.795 | 0.801 | 0.799 | 0.804 |
| + tuned class-weight strength | 0.797 | 0.802 | 0.799 | 0.804 |
| + country income slopes, age curve | 0.808 | 0.809 | 0.802 | 0.811 |
| + tuned decision rule | 0.808 | 0.809 | 0.802 | 0.811 |
| + region and town size | 0.823 | 0.822 | 0.815 | 0.824 |
| + worries, neighbourhood security, wellbeing (**recommended set**) | 0.839 | 0.840 | 0.833 | 0.841 |
| Broad screen of 262 more items (ceiling only) | 0.861 | 0.860 | 0.851 | 0.862 |
| Two-stage model | 0.841 | 0.840 | – | – |
| Ordinal logistic regression + decision rule | 0.802 | 0.803 | – | – |
| GDP per head instead of country | 0.759 | 0.759 | 0.755 | 0.757 |
| Boosted-tree reference | 0.824 | 0.823 | 0.816 | 0.823 |
| Sensitivity: + Q52–Q55 (not a valid input) | 0.902 | 0.901 | 0.895 | 0.902 |

**Countries the model never saw (mean macro-F1 over five folds of whole countries, training rows only)**

| Inputs | Four answers | Three answers | Any vs never | Sometimes/often vs rarely/never |
|---|---:|---:|---:|---:|
| individual inputs only | 0.343 | 0.444 | 0.655 | 0.628 |
| + country indicators (S3) | 0.338 | 0.442 | 0.653 | 0.634 |
| + GDP per head (G1) | 0.339 | 0.442 | 0.649 | 0.615 |
| + GDP + worries, security, wellbeing | 0.353 | 0.462 | 0.669 | 0.631 |

The ROC-AUC rows for the binary targets are of the yes/no score itself. For three and four answers, they are of the summed probability of the shortage classes.

## What the results say

1. **Country is the largest single gain, but it is memorisation.** On countries the model never saw, country indicators and GDP per head add nothing. Most of the country gain is each sample's own rate. This is the brief's warning that country averages do not describe individuals, now measured, and the report should say so.
2. **People's own circumstances are what carries over to unseen countries.** Individual answers alone keep most of the score on unseen countries. Adding the worries and neighbourhood-security block (Q131–Q143, Q56) clearly raises it on three of the four targets (on the fourth the gain is 0.003). Which single items matter most is not yet measured.
3. **Partial class weighting beats full balancing.** A strength of 0.5 to 0.75 beat Matthias's `balanced` setting on macro-F1 and on accuracy for every target.
4. **More model flexibility buys little.** Boosted trees beat the best round 1 logistic regression by 0.01–0.02. The round 2 inputs then put logistic regression above the tree reference. Ordinal and two-stage models did not raise macro-F1, though the ordinal model has the best quadratic weighted kappa among the round 1 logistic models.
5. **The 262-item broad screen adds only about 0.02**, and several of its items are plausibly consequences of hunger (for example life satisfaction). Use the focused set.
6. **Q52–Q55 must stay out.** They are the same 12-month hardship battery as the target, and adding them inflates every score.

## Error costs: any shortage versus never

Recommended inputs, 2:1 cost of a miss to a false alarm, cutoff chosen on training folds:

| Cutoff | Shortages caught | Missed | False alarms |
|---|---:|---:|---:|
| 0.40 (chosen on training folds) | 4,520 of 5,987 (75%) | 1,467 | 3,364 |
| 0.50 (default) | 3,877 (65%) | 2,110 | 2,242 |

Among respondents aged 65 or over, the 0.40 cutoff catches only 284 of 459 (62%). That is a group the model serves worse, which is relevant to "who pays for a miss".

## Run it

Use Python 3.13 with pandas 2.2.3, numpy 2.3.5, scikit-learn 1.8.0, mord 0.7 and matplotlib. Place the raw file at `04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv` (see `04_data/README.md`), then from this folder:

```bash
python fetch_country_context.py
python prepare.py
python experiment.py
python experiment.py --target binary
python experiment2.py
python experiment2.py --target binary
python verify.py
python summarise.py
```

- `fetch_country_context.py` is optional: `country_context.csv` is already committed.
- `experiment.py` is round 1 and `experiment2.py` is round 2. Each runs the three- and four-answer targets by default, and the binary ones with `--target binary`.
- The whole set takes about two hours on four cores.
- Respondent-level data and predictions go to `private/`, which Git ignores, because WVS terms forbid redistributing the data.

World Bank GDP per head (NY.GDP.PCAP.PP.KD, CC BY 4.0) is nearest-year to each survey. Northern Ireland takes the UK value; Taiwan and Venezuela have no value and are flagged as missing.

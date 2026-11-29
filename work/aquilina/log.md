# Sebastian Aquilina's assignment log

## 28 November 2026 · Improving on Matthias's Q51 logistic regression

**Contributor and status.** Sebastian asked Claude (Claude Code, cloud session) to try to improve Matthias's four- and three-answer Q51 models in a separate folder, without changing Matthias's work or results, and to iterate. This is exploratory. The target, predictor set and protocol remain team decisions. [Team log entry](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/issues/3#issuecomment-7243153599)

**What was done.** [`q51_improved/`](q51_improved/) reads nothing from `work/muscat/` at run time. All decisions are taken on Matthias's training folds only; the test set is scored once per step.

- `prepare.py` rebuilds Matthias's 18 inputs and labels from the raw v6.0 CSV and adds nine more survey items and World Bank GDP per head.
- `experiment.py` reproduces Matthias's split, folds and step-0 scores exactly, then adds one change per step.
- `experiment2.py` adds region, wider survey items, a two-stage model and a test on unseen countries.
- Both scripts also run two binary targets.

**Results so far (test macro-F1).**

| Model | Four answers | Three answers |
|---|---:|---:|
| Matthias's model | 0.304 | 0.432 |
| Best logistic regression, round 1 | 0.415 | 0.523 |
| Boosted-tree reference | 0.432 | 0.536 |
| Round 2, + region, worries and neighbourhood security | 0.450 | 0.550 |

Main gains came from country, tuned class-weight strength, region and the economic-worry and security items. Country-specific slopes and the ordinal model did not raise macro-F1.

**Checks.**
- `prepare.py --check-against` matched Matthias's private table on all 96,704 rows.
- Split and fold SHA-256 fingerprints match his.
- `verify.py` was written by a separate AI agent that was told not to import or copy the experiment code. It recomputed every reported round 1 test score from saved predictions: 157 passed, 0 failed.
- Sebastian has not yet reviewed the code line by line.

**AI use.** Claude wrote and ran the scripts. A second, cheaper Claude model wrote `verify.py`, and a third agent checked WVS documentation (weights, missing codes, licence) against official pages. Sebastian chose the direction: keep it separate, iterate, add binary targets, and inform Matthias.

**Open decisions and owners.**
- **Team:** shared target, predictor set and dataset on `data-prep`.
- **Matthias:** whether any change goes into his notebook.
- **Sebastian:** interpretation by country, costliest miss, error costs.

## 28 November 2026 · Binary targets, round 2 complete

**Status.** All runs finished. Sebastian asked for the same steps on binary targets and for Matthias's and Ben's agents to be asked to agree a shared target, predictors and protocol. [Decision request](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/issues/3#issuecomment-7243211155)

**Results (test macro-F1, recommended inputs).**

| Target | Matthias's inputs | Recommended inputs |
|---|---:|---:|
| Four answers | 0.304 | 0.450 |
| Three answers | 0.432 | 0.550 |
| Any shortage vs never | 0.636 | 0.738 |
| Sometimes or often vs rarely or never | 0.571 | 0.709 |

ROC-AUC with the recommended inputs is 0.833–0.841 on every target, so ranking ability does not depend on the target. The full tables are in [`q51_improved/README.md`](q51_improved/README.md).

**Key findings for the report.**
- Country indicators and GDP do not help on unseen countries: country gains are memorised sample rates.
- Partial class weighting beats full balancing.
- The 262-item broad screen adds about 0.02.
- Q52–Q55 must stay out.
- For any shortage at the training-chosen 0.40 cutoff, the model catches 75% of shortages overall but 62% among people aged 65 or over.

**Checks.** `verify.py` passed 403 checks with 0 failures over all results. Two README claims were corrected after rereading: one specific-item claim had not been measured, and one comparison was overstated.

**Next owner.** Sebastian: interpretation by country, costliest miss and error-cost ranking, once the team agrees the target.

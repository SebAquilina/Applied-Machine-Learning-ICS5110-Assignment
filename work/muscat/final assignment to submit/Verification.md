# Verification and contribution record

The [detailed audit](Report_value_audit.md) lists each result by report page and gives the data or calculation behind it.

The study tests whether twelve background fields can distinguish paid work, retirement and other reported status. The group selected Q279. This comparison was prepared by Matthias Muscat. The examples of follow-up costs are illustrative.

| Report pages | What was checked |
|---|---|
| 1–2 | Matched the eight response codes to the questionnaire. Recounted the source records, missing inputs, eligible respondents and class counts by split. Confirmed the majority baseline and both metrics for every model. |
| 3 | Recomputed recall for every method and class. Repeated the age and location shuffles and verified the tree-depth and cluster-count comparisons. The location effect is a **10.25 percentage-point** fall in logistic macro-F1. |
| 4 | Recalculated all test scores and intervals, the paired interval and the survey-weighted scores. Checked correct predictions by original answer and counted the high-probability paid-work mistakes among unemployed respondents. |
| 5 | Recounted all five methods’ false invitations, missed cases, cost totals and age-group results directly from the class scores. The 116-unit difference uses the stated three-class cost rule. |
| 6 | Checked both country samples, all five held-out groups and the two pooled scores. For each fold, the control and held-out fits had matching training counts per class and tested the same respondents. |

A fresh run from the approved source reproduced 95,987 cleaned rows and all 95,975 test decisions across the five methods. The inference bundle contains the parameters needed for prediction. Individual training-cluster assignments were removed before export. All five exported predictors gave the same decisions as the full fits on every cleaned row. The source data, cleaned respondent table and row-level predictions are kept out of the public release. [Export check](scripts/export_models.py) · [Independent report checks](scripts/check_values.py)

The report uses percentages for macro-F1 and accuracy. A change in either score is expressed in percentage points. The survey weights adjust how much respondents contribute to a score. The error costs express how much a decision maker cares about each kind of mistake.

## Contributions and group submission

Matthias confirmed the group question and requested the five-method comparison and verification. Generative tools assisted with implementation, figures, checking and drafting. One check corrected the rounding of the location effect. Reading the missing-value codes also showed why missing inputs cannot all be described as skipped questions. These are documented examples for the group's journal. Each contributor supplies their own reflection and signs their own contribution statement.

The repository contains the dashboard HTML and reproducible evidence. The group still needs to record its live dashboard URL, combine members’ contributions, and arrange the journal, signed forms and VLE submission.

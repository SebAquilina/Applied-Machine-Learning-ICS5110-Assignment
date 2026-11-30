# Assessment review for the Q279 employment study

Matthias Muscat · ICS5110 Applied Machine Learning · 29 November 2026

My research question is whether twelve background fields can distinguish paid work, retirement and other reported employment status in World Values Survey Wave 7. My assigned technique is logistic regression. The other four methods in this folder are comparisons for my investigation. The team's recorded topic was Q51 on food shortages. A Q279 group submission needs agreement from the other members and a common Q279 evaluation. [Team decision and marking breakdown](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/blob/876b32b0cf50f7a23361a5fdbf72fbecb5c9cbc3/AGENTS.md)

## Where to find the evidence

| Marked area | Evidence in the member study | What still depends on the group |
|---|---|---|
| Judgement · 30% | Report pp. 4–6 show a confident error, who could correct it, all five methods' decision trade-offs for ages 18–34 and a cost ratio that reverses the recommendation. The three-unit cost is an illustration. [Written report](Q279_Employment_Report.pdf) | Agree whose decision the model supports and what a missed case costs in that setting. |
| Dataset · 15% | Report pp. 1–2 give the source, sample, missing values, inputs, exclusions and label mapping. Page 3 checks survey weights. Source and clean checksums and split counts are public. [Cleaning record](results/cleaning.json) | Use the same cleaned data, predictors and split for every member's chosen technique. |
| Interactive dashboard · 15% | Download the single HTML file and open it in a browser. It compares two models, changes the class rule and error costs, shows mistakes by score band and explores the training cohort. [Q279 dashboard](Q279_dashboard.html) | Integrate the agreed group results, publish the dashboard and record its live URL. |
| Comparison and insights · 15% | Five methods and the majority baseline use the same test cases. The study compares uncertainty, original answer groups and model reliance on age. A separate paired comparison tests geographic transfer. [Executed notebook](Q279_comparison.ipynb) · [Country folds and scores](results/country_transfer.json) | Compare the techniques actually assigned to group members under the final protocol. |
| Documentation · 15% | The six-page report is editable. The index links settings, rerun instructions, source data and all nine figures. [Study index](README.md) · [Word report](Q279_Employment_Report.docx) | Incorporate the agreed evidence in the combined report, within 20 pages. |
| GenAI journal · 10% | The dated member log records tools, actual checks and corrections. Two examples below identify what changed and how the revised work was verified. [Member log](../log.md) | Each member supplies their own reflection and contribution. The combined journal has a 10-page limit including references. |

These percentages come from the team's transcription, which it recorded as checked against the assignment brief. The original lecturer-issued document was unavailable for this audit. [Team verification record](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/issues/3)

## Reproduction from the source survey

The rerun started from commit `704691c` in a clean checkout with an empty results folder and the approved raw release. It rebuilt the 95,987-row cleaned CSV, five training folds, model selection and all five test predictions for every one of the 19,195 test respondents. All 20 existing aggregate result files reproduced, including visual agreement on all nine PDF figure pages. The notebook output matched and all seven member tests passed. Raw survey records and fitted estimators are private. [Original experiment verifier](verify.py)

The geographic test holds out the test person's country and every other country in its fold from all fitting and preprocessing. Its comparison model has the same training counts per class and scores the identical test people. Both use C = 1 and equal class factors. Pooled test macro-F1 was 0.7020 for mixed-country training and 0.6293 for held-out countries. All five fold differences had the same direction. This tests transfer to countries in this survey. A later wave would still be valuable. [Reproduction script](country_transfer.py) · [Results by fold](results/country_transfer.json)

## Evidence for the AI journal

| Actual instruction to Codex | What was used or corrected | How the output was checked |
|---|---|---|
| “Keep in mind that the 0.7 was a goal that I set.” | The earlier draft presented a personal target as an assignment requirement. The revised report and comparison figure focus on the survey question and consequences of errors. | Compared the objective with the recorded marking criteria. Checked the text in both report formats and the figure packet. Actual measured scores were retained. |
| “Recheck everything from the start to get max marks” | A clean rerun tested the published evidence. The audit also found that the notebook's rebuild list omitted the later decision analysis. The updated notebook rebuilds and displays those results and the geographic comparison. | Compared saved and refitted decisions row by row and reproduced the figure pages. Checked that every test respondent appears once in the country comparison and that the control and held-out models use matching training counts per class. |

OpenAI Codex assisted with code, figures, verification and drafting. It did not supply a student's personal reflection or authorise a change to the group topic.

## Submission status

The [team assignment record](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/blob/876b32b0cf50f7a23361a5fdbf72fbecb5c9cbc3/AGENTS.md) lists a topic, target and data paragraph due **5 December 2026** and one group VLE ZIP due **11 January 2027**. The dashboard branch reviewed for this audit contains a starter page. Its tracked files did not establish a live URL or confirm submission of either checkpoint. The group also needs to verify its roster or an approved exception, the final report and journal, the submission README, signed contributions and individual consent choices. Those private items require confirmation from the members. [Dashboard branch reviewed](https://github.com/SebAquilina/Applied-Machine-Learning-ICS5110-Assignment/blob/6d71652b7606f096227fd74d4ecf3fd84a94f9d5/03_code/dashboard/index.html) · [Group packaging instructions](../../../README.md)

"""Print the results tables in README.md from the saved results files, so the README never drifts from them."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
TARGETS = [("target4", "Four answers"), ("target3", "Three answers"),
           ("binary_any", "Any vs never"), ("binary_recurring", "Sometimes/often vs rarely/never")]


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def steps(payload):
    return {s["id"]: s for s in payload["steps"]} if payload else {}


rows = [
    ("Matthias's model (reproduced)", "r1", "S0"),
    ("+ country", "r1", "S1"),
    ("+ 9 more survey items", "r1", "S2"),
    ("+ tuned class-weight strength", "r1", "S3"),
    ("+ country income slopes, age curve", "r1", "S4"),
    ("+ tuned decision rule", "r1", "S5"),
    ("+ region and town size", "r2", "R2-1"),
    ("+ worries, neighbourhood security, wellbeing (**recommended set**)", "r2", "R2-2"),
    ("Broad screen of 262 more items (ceiling only)", "r2", "R2-3"),
    ("Two-stage model", "r2", "H1"),
    ("Ordinal logistic regression + decision rule", "r1", "O2"),
    ("GDP per head instead of country", "r1", "G1"),
    ("Boosted-tree reference", "r1", "R2"),
    ("Sensitivity: + Q52–Q55 (not a valid input)", "r1", "X1"),
]
data = {t: {"r1": steps(load(t)), "r2": steps(load(f"round2_{t}"))} for t, _ in TARGETS}


def saved_auc(target, run, sid):
    """Results saved before ROC-AUC was added: compute it from the private saved test predictions."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    prefix = "round2_" if run == "r2" else ""
    saved = np.load(RESULTS.parent / "private" / f"{prefix}test_predictions_{target}.npz")
    first = 1 if target.startswith("binary") else 2
    return roc_auc_score(saved["y"] >= first, saved[f"{sid}_prob"][:, first:].sum(axis=1))


def table(metric, title):
    print(f"\n**{title}**\n")
    print("| Step | " + " | ".join(label for _, label in TARGETS) + " |")
    print("|---|" + "---:|" * len(TARGETS))
    for name, run, sid in rows:
        cells = []
        for target, _ in TARGETS:
            step = data[target][run].get(sid)
            if step is None:
                cells.append("–")
            elif metric == "auc":
                auc = step["recurring_alert"].get("roc_auc")
                cells.append(f"{auc if auc is not None else saved_auc(target, run, sid):.3f}")
            else:
                cells.append(f"{step['test'][metric]:.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


table("macro_f1", "Test macro-F1 (19,341 held-out respondents). Not comparable across columns.")
table("auc", "ROC-AUC of the shortage score (any shortage for the binary 'any' column; sometimes or often otherwise)")

print("\n**Countries the model never saw (mean macro-F1 over five folds of whole countries, training rows only)**\n")
print("| Inputs | " + " | ".join(label for _, label in TARGETS) + " |")
print("|---|" + "---:|" * len(TARGETS))
names = None
for target, _ in TARGETS:
    payload = load(f"round2_{target}")
    if payload:
        names = list(payload["unseen_countries"]["results"])
        break
for name in names or []:
    cells = []
    for target, _ in TARGETS:
        payload = load(f"round2_{target}")
        cells.append(f"{payload['unseen_countries']['results'][name]['mean_macro_f1']:.3f}" if payload else "–")
    print(f"| {name} | " + " | ".join(cells) + " |")

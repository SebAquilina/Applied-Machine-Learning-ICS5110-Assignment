"""Independent check of the q51_improved experiment. Uses only numpy / pandas / sklearn.metrics (no import of
experiment.py or prepare.py). Run from this folder. Exit code 1 if any check fails."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, recall_score)
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "04_data/raw/WVS_Cross-National_Wave_7_csv_v6_0.csv"
SPLIT_SHA = "7d807fe1cb8217757fd8af4ed7ec86f56056aedd0f2b0934c5d77ecbd77fb0cf"
TOL = 1e-9
rows = []  # (target, step, check, ok, detail)


def rec(target, step, check, ok, detail=""):
    rows.append((target, step, check, ok if ok is None else bool(ok), detail))


def close(a, b):
    return abs(float(a) - float(b)) <= TOL


df = pd.read_csv(HERE / "private/q51_improved.csv").sort_values("meta_source_row").reset_index(drop=True)
keys = df["meta_source_row"].to_numpy()
rec("-", "-", "keys unique, 96704 rows", len(df) == 96704 and df["meta_source_row"].is_unique)
raw_cols = ["Q51", "Q288", "Q286", "Q262", "Q260"]
raw = pd.read_csv(RAW, usecols=raw_cols)

# ---- 1. split (independent derivation)
tr_k, te_k = train_test_split(keys, test_size=0.20, random_state=42, stratify=df["target4"].to_numpy())
tr_set, te_set = set(tr_k), set(te_k)
rec("-", "-", "split sizes 77363/19341, disjoint", len(tr_k) == 77363 and len(te_k) == 19341 and not (tr_set & te_set))
assign = pd.DataFrame({"meta_source_row": keys, "split": np.where(np.isin(keys, te_k), "test", "train")})
sha = hashlib.sha256(assign.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
rec("-", "-", "split SHA-256 matches", sha == SPLIT_SHA, sha[:12])

# ---- Matthias 18-input rule vs raw (seed 1, 2000 rows)
idx = np.random.default_rng(1).choice(len(df), 2000, replace=False)
sub = df.iloc[idx]
r = raw.iloc[sub["meta_source_row"].to_numpy() - 1].reset_index(drop=True)
sub = sub.reset_index(drop=True)
inc, age, sav, fem = r["Q288"], r["Q262"], r["Q286"], r["Q260"]
rec("-", "-", "x_income / x_income_missing", (sub["x_income"] == np.where(inc.between(1, 10), inc, 0)).all()
    and (sub["x_income_missing"] == (inc < 0).astype(int)).all())
rec("-", "-", "x_age / x_age_missing", (sub["x_age"] == np.where(age > 0, age, 0)).all()
    and (sub["x_age_missing"] == (age < 0).astype(int)).all())
rec("-", "-", "n_savings_2..4 one-hot + missing", all((sub[f"n_savings_{c}"] == (sav == c).astype(int)).all() for c in (2, 3, 4))
    and (sub["n_savings_missing"] == (sav < 0).astype(int)).all())
rec("-", "-", "n_female == (Q260==2)", (sub["n_female"] == (fem == 2).astype(int)).all())

# ---- per-target checks
recode = {4: 0, 3: 1, 2: 2, 1: 3}
RUNS = [(t, HERE / "results" / f"{t}.json", HERE / "private" / f"test_predictions_{t}.npz")
        for t in ("target4", "target3", "binary_any", "binary_recurring")]
RUNS += [(t, HERE / "results" / f"round2_{t}.json", HERE / "private" / f"round2_test_predictions_{t}.npz")
         for t in ("target4", "target3", "binary_any", "binary_recurring")]
for target, jpath, npath in RUNS:
    if "round2" in jpath.name and not jpath.exists():
        continue
    if not (jpath.exists() and npath.exists()):
        rec(target, "-", f"all results checks ({jpath.name})", None, "SKIPPED (no results yet)")
        continue
    res, z = json.load(open(jpath)), np.load(npath)
    key, y = z["key"], z["y"]
    # 1. keys
    rec(target, "-", "npz keys == derived test keys", len(key) == 19341 and set(key) == te_set and len(set(key)) == len(key))
    # 2. labels
    truth = df.assign(binary_any=(df["target4"] > 0).astype(int), binary_recurring=(df["target4"] >= 2).astype(int))
    lab = truth.set_index("meta_source_row").loc[key, target].to_numpy()
    rec(target, "-", "npz y == CSV target", (y == lab).all())
    samp = np.random.default_rng(0).choice(key, 2000, replace=False)
    q = raw["Q51"].to_numpy()[samp - 1]
    t4 = df.set_index("meta_source_row").loc[samp, "target4"].to_numpy()
    rec(target, "-", "target4 vs raw Q51 (2000 test rows)", (q > 0).all() and (pd.Series(q).map(recode).to_numpy() == t4).all())
    ncls = int(y.max()) + 1
    classes = list(range(ncls))
    meta = df.set_index("meta_source_row").loc[key]
    w = (meta["meta_W_WEIGHT"] * meta["meta_S018"]).to_numpy()
    for step in res["steps"]:
        sid = step["id"] if "round2" not in jpath.name else "round2 " + step["id"]
        key_id = step["id"]
        pred, prob = z[f"{key_id}_pred"], z[f"{key_id}_prob"]
        # 4. probabilities
        rec(target, sid, "prob shape & rows sum to 1", prob.shape == (len(y), ncls) and np.abs(prob.sum(1) - 1).max() < 1e-6)

        def five(wt):
            return {"macro_f1": f1_score(y, pred, labels=classes, average="macro", zero_division=0, sample_weight=wt),
                    "accuracy": accuracy_score(y, pred, sample_weight=wt),
                    "macro_recall": recall_score(y, pred, labels=classes, average="macro", zero_division=0, sample_weight=wt),
                    "mean_absolute_class_error": np.average(np.abs(y - pred), weights=wt),
                    "quadratic_weighted_kappa": cohen_kappa_score(y, pred, weights="quadratic", sample_weight=wt)}
        # 3. metrics
        for name, wt in (("test", None), ("survey_weighted_test", w)):
            mine = five(wt)
            bad = [k for k, v in mine.items() if not close(v, step[name][k])]
            rec(target, sid, f"{name} metrics", not bad, ",".join(bad))
        cm = confusion_matrix(y, pred, labels=classes).tolist()
        rec(target, sid, "confusion matrix", cm == step["confusion_actual_by_predicted"])
        p, rc, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
        ok = len(step["per_class"]) == ncls and all(
            close(p[c], d["precision"]) and close(rc[c], d["recall"]) and close(f[c], d["f1"])
            and s[c] == d["support"] and int((pred == c).sum()) == d["predicted"]
            for c, d in enumerate(step["per_class"]))
        rec(target, sid, "per-class prec/rec/f1/support/predicted", ok)
        # 5. recurring alert
        first = 1 if ncls == 2 else 2  # binary: class 1; three or four answers: sometimes or often
        score, obs = prob[:, first:].sum(1), y >= first
        ok = True
        for a in step["recurring_alert"]["test"]:
            fl = score >= a["threshold"]
            hits, miss, fa = int((obs & fl).sum()), int((obs & ~fl).sum()), int((~obs & fl).sum())
            ok &= (hits, miss, fa, 2 * miss + fa) == (a["hits"], a["misses"], a["false_alarms"], a["illustrative_cost"])
        rec(target, sid, "recurring alert counts", ok and len(step["recurring_alert"]["test"]) > 0)

# ---- 6. table
print(f"{'target':<8} {'step':<28} {'check':<42} result")
for t, s, c, ok, d in rows:
    print(f"{t:<8} {s:<28} {c:<42} {'SKIPPED' if ok is None else 'PASS' if ok else 'FAIL'}" + (f"  {d}" if d else ""))
fails = [x for x in rows if x[3] is False]
print(f"\n{sum(x[3] is True for x in rows)} passed, {len(fails)} failed, {sum(x[3] is None for x in rows)} skipped")
sys.exit(1 if fails else 0)

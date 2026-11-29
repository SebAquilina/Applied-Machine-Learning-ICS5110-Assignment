"""Refit validation-selected configurations, evaluate, and save the selected estimator privately."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from conditional import classify, fit_binary
from study import EXPANDED, INPUTS, LABELS, PRIVATE, RESULTS, TARGET, load_data
from evaluate import test_summary


def paired_interval(y, old, new):
    """Resample paired decisions within each actual class, retaining test class counts."""
    # Each actual class has nine possible (prior prediction, new prediction) pairs.
    joint = np.bincount(y * 9 + old * 3 + new, minlength=27).reshape(3, 9)
    rng = np.random.default_rng(42)
    samples = [
        rng.multinomial(counts.sum(), counts / counts.sum(), size=5000)
        for counts in joint
    ]
    # Axes are replicate, actual class, prior prediction, new prediction.
    draws = np.stack(samples, axis=1).reshape(-1, 3, 3, 3)

    def macro_f1(confusion):
        correct = confusion.diagonal(axis1=1, axis2=2)
        denominator = confusion.sum(axis=1) + confusion.sum(axis=2)
        return (2 * correct / np.maximum(denominator, 1)).mean(axis=1)

    gain = macro_f1(draws.sum(axis=2)) - macro_f1(draws.sum(axis=3))
    return np.quantile(gain, [0.025, 0.975]).tolist()


def main():
    select = json.loads((RESULTS/"selection.json").read_text())
    x, base, train, test, _, hashes = load_data()
    if select["hashes"] != hashes:
        raise ValueError("Training and test assignments differ from selection.")
    xtr,ytr = x.loc[train],base.loc[train,TARGET].to_numpy()
    positive = ytr>0
    reference = joblib.load(EXPANDED/"private/q51_expanded.joblib")
    fitted = {}
    def build(rule):
        parts = []
        for name,weight in rule["components"].items():
            if name == "flat":
                parts.append({"kind":"flat","weight":weight,"model":reference})
                continue
            eng,a,b = name.split("-")
            for stage,r in enumerate([int(a),int(b)]):
                key=(eng,stage,r)
                if key not in fitted:
                    if stage==0:
                        fitted[key]=fit_binary(eng,r,xtr,positive.astype(int))
                    else:
                        fitted[key]=fit_binary(eng,r,xtr.loc[positive],(ytr[positive]==2).astype(int))
            parts.append({"kind":"two_stage","weight":weight,"rounds":[int(a),int(b)],
                          "first":fitted[eng,0,int(a)],"second":fitted[eng,1,int(b)]})
        return {"components":parts,"multipliers":rule["multipliers"],"labels":LABELS,"input_fields":INPUTS}
    keys=["prior","best_pure_two_stage","selected"]
    models={k:build(select[k]) for k in keys}
    xtest,ytest=x.loc[test],base.loc[test,TARGET].to_numpy()
    weights=base.loc[test,["meta_W_WEIGHT","meta_S018"]].prod(axis=1).to_numpy()
    predictions={k:classify(m,xtest) for k,m in models.items()}
    results={k:test_summary(ytest,pred,weights) for k,pred in predictions.items()}
    prior=json.loads((EXPANDED/"results/metrics.json").read_text())
    np.testing.assert_array_equal(results["prior"]["confusion"],prior["test"]["confusion"])
    for k in keys:
        results[k]["macro_f1_gain_95_interval"]=paired_interval(ytest,predictions["prior"],predictions[k])
    record={"train_n":len(ytr),"test_n":len(ytest),"hashes":hashes,"test":results,
            "settings":{k:select[k] for k in keys},"evaluated_candidates":len(select["candidates"])}
    PRIVATE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        stage=Path(tmp)
        modelpath=stage/"q51_data_guided.joblib"
        joblib.dump(models["selected"],modelpath,compress=3)
        np.testing.assert_array_equal(classify(joblib.load(modelpath),xtest),predictions["selected"])
        (stage/"metrics.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        modelpath.replace(PRIVATE/modelpath.name)
        (stage/"metrics.json").replace(RESULTS/"metrics.json")
    print({k:v["metrics"] for k,v in results.items()})


if __name__=="__main__":
    main()

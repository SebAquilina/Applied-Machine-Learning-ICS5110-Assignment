"""Compare the published flat ensemble against the two-stage candidates on training folds."""
import itertools
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from study import RESULTS, TARGET, load_data, pick_rule, reference_scores
from conditional import CAPACITIES, binary_score, fit_binary, stage_scores


def stage_oof(engine, x, y, folds):
    rounds = CAPACITIES[engine]
    first = {r:np.empty(len(y)) for r in rounds}
    second = {r:np.empty(len(y)) for r in rounds}
    for i, (tr, va) in enumerate(folds,1):
        positive = tr[y[tr]>0]
        any_model = fit_binary(engine,max(rounds),x.iloc[tr],(y[tr]>0).astype(int))
        frequency_model = fit_binary(engine,max(rounds),x.iloc[positive],(y[positive]==2).astype(int))
        for r in rounds:
            first[r][va] = binary_score(any_model,r,x.iloc[va])
            second[r][va] = binary_score(frequency_model,r,x.iloc[va])
        print(f"{engine}: completed fold {i}/5",flush=True)
    return {f"{engine}-{a}-{b}":stage_scores(first[a],second[b])
            for a,b in itertools.product(rounds,rounds)}


def main():
    x, base, train, _, folds, hashes = load_data()
    ref, published = reference_scores(hashes)
    x_train = x.loc[train].reset_index(drop=True)
    y = base.loc[train,TARGET].to_numpy()
    fold_id = np.full(len(y),-1,dtype=int)
    for f, (_, val) in enumerate(folds):
        fold_id[val] = f
    assert (fold_id>=0).all()
    arrays = {"flat":ref}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for bundle in pool.map(lambda e:stage_oof(e,x_train,y,folds),CAPACITIES):
            arrays.update(bundle)
    rows = []
    def assess(components):
        prob = sum(weight*arrays[k] for k,weight in components.items())
        row = pick_rule(list(components),prob,y,fold_id)
        row["components"] = components
        rows.append(row)
        return row
    baseline = assess({"flat":1})
    np.testing.assert_allclose(baseline["fold_macro_f1"],published["fold_macro_f1"],rtol=0,atol=1e-12)
    best = []
    for engine in CAPACITIES:
        group = [assess({key:1}) for key in arrays if key.startswith(engine+"-")]
        best.append(max(group,key=lambda r:r["cv_macro_f1"])["parts"][0])
    cat, lgb = best
    assess({cat:.5,lgb:.5})
    for share in [.25,.5,.75]:
        assess({"flat":1-share,cat:share})
        assess({"flat":1-share,lgb:share})
        assess({"flat":1-share,cat:share/2,lgb:share/2})
    candidates = sorted(rows,key=lambda r:r["cv_macro_f1"],reverse=True)
    record = {"hashes":hashes,"train_n":len(y),"criterion":"mean training-fold three-class macro-F1",
              "prior":baseline,"selected":candidates[0],
              "best_pure_two_stage":max((r for r in rows if "flat" not in r["components"]),
                                        key=lambda r:r["cv_macro_f1"]),
              "candidates":candidates}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"selection.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print("Selected:",record["selected"],flush=True)


if __name__=='__main__':
    main()

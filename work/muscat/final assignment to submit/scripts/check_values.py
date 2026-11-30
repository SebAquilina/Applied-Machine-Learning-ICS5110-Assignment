"""Check the report's statistics against the raw answers, predictions and actual Word tables."""
import io
import json
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from docx import Document
from PIL import Image
from threadpoolctl import threadpool_limits

from dataset import HERE, INPUTS, RAW, RAW_SHA, RESULTS, digest, load
from methods import scores


def read(name):
    return json.loads((RESULTS / name).read_text())


def f1(matrix):
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    return np.mean(2 * diagonal / np.maximum(1, matrix.sum(axis=-1) + matrix.sum(axis=-2)), axis=-1)


def counted(y, predicted, weights=None):
    return np.bincount(3*y+predicted, weights=weights, minlength=9).reshape(3, 3)


def interval(confusion):
    rng = np.random.default_rng(42)
    draws = [rng.multinomial(sum(row), row/sum(row), size=5000) for row in confusion]
    return np.quantile(f1(np.stack(draws, axis=1)), [.025, .975])


def main():
    assert digest(RAW) == RAW_SHA
    raw = pd.read_csv(RAW, usecols=INPUTS+["Q279", "Q51", "W_WEIGHT", "A_WAVE"])
    d, _ = load()
    good = raw.Q279.between(1,8)
    source = raw.loc[good].reset_index(drop=True)
    np.testing.assert_array_equal(source.Q279, d.q279_original)
    outputs = np.select([source.Q279 <= 3, source.Q279 == 4], [0,1], default=2)
    np.testing.assert_array_equal(outputs, d.employment_class)
    train = d.fold >= 0
    test = ~train
    assert raw.A_WAVE.eq(7).all() and len(INPUTS) == 12
    assert (len(raw), len(d), int((~good).sum()), source.B_COUNTRY_ALPHA.nunique()) == (97220,95987,1233,66)
    numeric = source[INPUTS].drop(columns="B_COUNTRY_ALPHA")
    missing = numeric.lt(0) | numeric.isna()
    assert missing.any(axis=1).sum() == 11612
    new = ~source.Q51.between(1,4)
    assert (new.sum(), (new & train).sum(), (new & test).sum()) == (417,333,84)
    assert (train.sum(), test.sum()) == (76792,19195)
    assert (source.loc[train & source.Q262.between(0,24), "Q279"] == 4).mean() < .01
    assert f"{(source.loc[train & (source.Q262 >= 75),'Q279']==4).mean():.1%}" == "79.5%"
    young = source.loc[test, "Q262"].between(18,34).to_numpy()
    y = outputs[test]
    assert (young.sum(), (young & (y==2)).sum()) == (6760,2717)
    assert (source.loc[test, "W_WEIGHT"]>0).all()
    metric = read("metrics.json")
    selection = read("selection.json")
    decision = read("decision_analysis.json")
    errors = pd.read_csv(RESULTS/"original_answer_errors.csv").set_index(["family","original_code"])
    models = joblib.load(HERE/"models/Q279_predictors.joblib")
    doc = Document(HERE/"Q279_Employment_Report.docx")
    tables = [[[c.text for c in r.cells] for r in t.rows[1:]] for t in doc.tables]
    assert len(tables)==4
    order = ["logistic","svm","least_squares","tree","kmeans"]
    all_counts = [(int((outputs[train]==i).sum()),int((y==i).sum())) for i in range(3)]
    assert [r[-2:] for r in tables[0]]==[[f"{a:,}",f"{b:,}"] for a,b in all_counts+[(int(train.sum()),len(y))]]
    x = d.loc[test,INPUTS]; original = source.loc[test,"Q279"].to_numpy()
    predictions = {}; weighted = {}; primary = {}
    with threadpool_limits(limits=1):
        for i, k in enumerate(order):
            b = models[k]; factors = np.array(b["multipliers"])
            def get_scores(frame):
                return scores(k,b["fitted"],b["encoder"].transform(frame))
            model_scores = get_scores(x)
            predicted = (model_scores*factors).argmax(axis=1)
            predictions[k] = predicted
            cm=counted(y,predicted)
            np.testing.assert_array_equal(cm,metric["families"][k]["confusion"])
            score=f1(cm);primary[k]=score
            ci=interval(cm)
            np.testing.assert_allclose(ci,metric["families"][k]["macro_f1_95_interval"],atol=1e-12)
            cv=selection["families"][k]["selected"]
            assert cv["cv_macro_f1"]==max(v["cv_macro_f1"] for v in selection["families"][k]["candidates"])
            np.testing.assert_allclose(np.mean(cv["fold_macro_f1"]),cv["cv_macro_f1"])
            assert tables[1][i][1:] == [f"{np.mean(cv['fold_macro_f1']):.1%}",f"{score:.2%}",
                f"{100*ci[0]:.2f}–{100*ci[1]:.2f}%", f"{cm.trace()/cm.sum():.2%}"]
            weight = source.loc[test, "W_WEIGHT"].to_numpy()
            weighted[k]=f1(counted(y,predicted,weight))
            np.testing.assert_allclose(weighted[k],decision["families"][k]["survey_weighted_macro_f1"])
            mistakes=int((predicted!=y).sum());miss=int(((predicted!=2)&(y==2)).sum())
            assert tables[2][i][1:]==[f"{v:,}" for v in [mistakes,miss,mistakes+2*miss]]
            subgroup_counts=[]
            for fac in [1,2]:
                alt=(model_scores*[factors[0],factors[1],fac]).argmax(axis=1)
                subgroup_counts.append([int((young&(y==2)&(alt==2)).sum()),int((young&(y!=2)&(alt==2)).sum())])
            assert tables[3][i][1:]==[f"{v:,}" for v in np.array(subgroup_counts).T.ravel()]
            for code in range(1,9):
                mask=original==code
                outcome=int(y[mask][0])
                row=errors.loc[k,code]
                assert int(row.n)==mask.sum()
                np.testing.assert_allclose(row.correct_group_rate,(predicted[mask]==outcome).mean())
            if k in ["logistic","svm"]:
                for fields,rounded in [(["Q262"],26.92 if k=="logistic" else 27.69)]+(
                        [(["B_COUNTRY_ALPHA","N_REGION_ISO"],10.25)] if k=="logistic" else []):
                    rng=np.random.default_rng(42);drops=[]
                    for _ in range(3):
                        xx=x.copy();xx[fields]=x.iloc[rng.permutation(len(x))][fields].to_numpy()
                        drops.append(score-f1(counted(y,(get_scores(xx)*factors).argmax(axis=1))))
                    assert round(100*np.mean(drops),2)==rounded
            if k=="logistic":
                wrong=(original==7)&(predicted==0)
                assert round(100*model_scores[wrong,0].max())==99
                assert (wrong&(model_scores[:,0]>=.9)).sum()==73
                assert ((original==7)&(predicted==2)).sum()==698
                assert ((original==6)&(predicted==2)).sum()==805
                assert round(100*(805/(original==6).sum()-698/(original==7).sum()),1)==22.3
                assert cm.trace()==14113 and tuple(factors)==(1,1,1.5)
                country = source.loc[test,"B_COUNTRY_ALPHA"].to_numpy()
                assert pd.Series(country).value_counts().index[:2].tolist()==["CAN","IDN"]
                for countrycode,den,found in [("CAN",136,52),("IDN",143,54)]:
                    mask=(country==countrycode)&(y==2)
                    assert mask.sum()==den and (predicted[mask]==2).sum()==found
            if k=="kmeans":
                assert not hasattr(b["fitted"]["model"],"labels_")
                assert len(b["fitted"]["class_shares"])==36
                assert ((b["fitted"]["class_shares"]*factors).argmax(axis=1)==2).sum()==6
    log=decision["families"]["logistic"]
    svm=decision["families"]["svm"]
    gained=log["young_group_sensitivity"][1]["true_other_found_18_34"]-log["young_group_sensitivity"][0]["true_other_found_18_34"]
    false_extra=log["young_group_sensitivity"][1]["false_other_18_34"]-log["young_group_sensitivity"][0]["false_other_18_34"]
    fewer_errors=svm["unit_cost_errors"]-log["unit_cost_errors"]
    more_misses=log["missed_other"]-svm["missed_other"]
    assert (gained,false_extra,fewer_errors,more_misses)==(492,654,132,124)
    assert log["cost_with_three_for_missed_other"]-svm["cost_with_three_for_missed_other"]==116
    assert round(1+fewer_errors/more_misses,2)==2.06
    assert sorted(primary,key=primary.get,reverse=True)==sorted(weighted,key=weighted.get,reverse=True)==order
    assert f"{weighted['logistic']:.2%}"=="71.51%" and f"{weighted['svm']:.2%}"=="71.15%"
    baseline=counted(y,np.zeros(len(y),int))
    assert f"{f1(baseline):.2%}"=="24.82%" and f"{baseline.trace()/len(y):.2%}"=="59.30%"
    assert f"{100*(primary['logistic']-primary['svm']):.2f}"=="0.36"
    # Each of the nine categories per actual class preserves the paired predictions.
    rng=np.random.default_rng(42)
    joint=np.bincount(9*y+3*predictions["svm"]+predictions["logistic"],minlength=27).reshape(3,9)
    draws=np.stack([rng.multinomial(sum(row),row/sum(row),size=5000) for row in joint],axis=1).reshape(-1,3,3,3)
    delta=f1(draws.sum(axis=2))-f1(draws.sum(axis=3))
    bounds=np.quantile(delta,[.025,.975])
    np.testing.assert_allclose(bounds,metric["paired_difference_interval"],atol=1e-12)
    assert [f"{100*v:.3f}" for v in bounds]==["0.010","0.695"]
    for k,settings,rounded in [("tree",[4,14],[67.11,68.66]),("kmeans",[3,36],[36.87,48.62])]:
        cv={v["setting"]:v["cv_macro_f1"] for v in selection["families"][k]["candidates"]}
        assert [round(100*cv[n],2) for n in settings]==rounded
    tr=read("country_transfer.json")
    assert tr["test_n"]==len(y) and tr["fixed_C"]==1 and tr["class_factors"]==[1,1,1]
    countries=[c for row in tr["folds"] for c in row["held_out_countries"]]
    assert len(tr["folds"])==5 and len(set(countries))==len(countries)==66
    for key,rounded in [("mixed","70.20%"),("unseen","62.93%")]:
        cms=[np.array(v[key]["confusion"]) for v in tr["folds"]]
        for fold,cm in zip(tr["folds"],cms):
            assert fold["mixed"]["macro_f1"]>fold["unseen"]["macro_f1"]
            np.testing.assert_allclose(f1(cm),fold[key]["macro_f1"])
        pooled=sum(cms);assert pooled.sum()==len(y) and f"{f1(pooled):.2%}"==rounded
    with ZipFile(HERE/"Q279_Employment_Report.docx") as z:
        media=sorted(k for k in z.namelist() if k.startswith("word/media/"))
        plots=sorted((HERE/"report_figures").glob("*.png"))
        assert len(plots)==len(media)==4
        for image,plot in zip(media,plots):
            np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(z.read(image)))),np.asarray(Image.open(plot)))
    print("Verified the source counts, model decisions, four report tables, four embedded charts, score intervals, error costs and country comparison.")


if __name__ == "__main__":
    main()

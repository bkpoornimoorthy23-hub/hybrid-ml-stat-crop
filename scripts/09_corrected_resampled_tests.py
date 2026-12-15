"""Corrected resampled t-tests (Nadeau-Bengio) for all fold comparisons.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Corrected resampled t-tests for Study 1, Study 2, engineered ablation and FAO fold comparisons
import numpy as np, pandas as pd
from scipy import stats
from itertools import combinations
def nb(a, b, ratio):
    d = np.asarray(a)-np.asarray(b); k=len(d); v=d.var(ddof=1)
    t = d.mean()/np.sqrt((1/k+ratio)*v) if v>0 else np.inf
    return d.mean(), t, k-1, 2*stats.t.sf(abs(t), k-1), f"{int((d>0).sum())}/{k}"
R=[]
def add(study, family, metric, wide, pairs, ratio, note=""):
    m = len(pairs)
    for a,b in pairs:
        g,t,df,p,fi = nb(wide[a], wide[b], ratio)
        R.append(dict(study=study, family=family, metric=metric, comparison=f"{a} vs {b}", mean_diff=g, corrected_t=t, df=df, p_raw=p, n_comparisons=m, p_bonferroni=min(1, p*m), folds_a_higher=fi, test_to_train=ratio, note=note))
# Study 1
s1 = pd.read_csv("v2_study1_cv_fold_metrics_all.csv"); s1 = s1[s1.model!="Mean baseline"]
print(s1.groupby(["model","feature_set"]).size())
r1 = 14997/59990
for met in ["R2_within_crop","RMSE_tph"]:
    w = s1[s1.feature_set=="Full"].pivot(index="fold", columns="model", values=met)
    add(1, "models (Full set)", met, w, list(combinations(sorted(w.columns),2)), r1)
    for mod in ["RF","XGBoost"]:
        w = s1[s1.model==mod].pivot(index="fold", columns="feature_set", values=met)
        order = ["Practice-only","Sensor-only","Sensor+Practice","Full"]
        add(1, f"feature sets ({mod})", met, w, [("Sensor+Practice","Practice-only"),("Full","Sensor+Practice"),("Sensor-only","Practice-only"),("Full","Sensor-only"),("Sensor+Practice","Sensor-only"),("Full","Practice-only")], r1)
# engineered ablation (Study 1, XGBoost)
e1 = pd.read_csv("eng_study1_ablation_folds.csv"); print(e1.feature_set.unique())
w = e1.pivot(index="fold", columns="feature_set", values="R2_within_crop"); cols = list(w.columns); print(cols)
# Study 2
a2 = pd.read_csv("study2_cv_fold_metrics.csv"); b2 = pd.read_csv("v2_study2_cv_fold_metrics.csv"); r2 = 14997/59990
print(a2.groupby(["task","model"]).size())
for task, met, mod in [("regression","R2","Linear"),("classification","AUC","Logistic")]:
    mod_a = [m for m in a2[a2.task==task].model.unique() if m.startswith(mod)][0]
    x = b2[(b2.task==task)&(b2.model==mod_a)].set_index("fold")[met]; y = a2[(a2.task==task)&(a2.model==mod_a)].set_index("fold")[met]
    add(2, "with vs without management variables", f"{met} ({mod_a})", pd.DataFrame({"with":x,"without":y}), [("with","without")], r2)
    w = b2[b2.task==task].pivot(index="fold", columns="model", values=met)
    add(2, f"models ({task})", met, w, list(combinations(sorted(w.columns),2)), r2)
R1 = pd.DataFrame(R); 
# engineered ablation after printing names
for c in cols: print(c, w.shape)
CT = pd.DataFrame(R); CT.to_csv("corrected_tests_study1_2.csv", index=False)
pd.set_option("display.width", 250); print(CT.round(4).to_string())

# ---- Corrected tests for engineered-feature ablation and FAO validation
e1 = pd.read_csv("eng_study1_ablation_folds.csv")
w = e1.pivot(index="fold", columns="feature_set", values="R2_within_crop")
add("1 (ablation)", "engineered features (XGBoost)", "R2_within_crop", w,
    [("Sensor+Practice+Engineered","Sensor+Practice (paper)"),("Sensor+Practice+RawExtras","Sensor+Practice (paper)"),("Sensor+Practice+RawExtras+Engineered","Sensor+Practice+RawExtras")], r1)
e2 = pd.read_csv("eng_study2_ablation_folds.csv"); print(e2.feature_set.unique(), e2.metric.unique())
for met in e2.metric.unique():
    w = e2[e2.metric==met].pivot(index="fold", columns="feature_set", values="value"); c = list(w.columns)
    base = [x for x in c if x.startswith("Base") and "+" not in x.replace("Base","",1)] or [c[0]]
    pairs = [(x, base[0]) for x in c if x!=base[0]]
    if "Base+RawExtras" in c and "Base+RawExtras+Engineered" in c: pairs.append(("Base+RawExtras+Engineered","Base+RawExtras"))
    add("2 (ablation)", "engineered features", met, w, pairs, r2)
fao = pd.read_csv("val_fao_cv_fold_metrics.csv"); print(fao.scheme.unique(), fao.groupby(["scheme"]).fold.nunique())
for sch in ["Random 5-fold x2","Leave-country-out 5-fold x2"]:
    sub = fao[fao.scheme==sch]
    for mod in ["RF","XGBoost"]:
        w = sub[sub.model==mod].pivot(index="fold", columns="feature_set", values="R2_within_crop")
        add("FAO", f"feature sets ({mod}, {sch})", "R2_within_crop", w, [("Full","Crop + climate + inputs"),("Full","Crop + country"),("Crop + climate + inputs","Crop + country")], 0.25,
            note="leave-country-out folds approx. 1:4 test:train")
    w = sub[sub.feature_set=="Full"].pivot(index="fold", columns="model", values="R2_within_crop")
    add("FAO", f"models (Full, {sch})", "R2_within_crop", w, list(combinations(sorted(w.columns),2)), 0.25)
CT = pd.DataFrame(R); CT.to_csv("corrected_tests_study1_2.csv", index=False)
print(CT[CT.study.astype(str).isin(["1 (ablation)","2 (ablation)","FAO"])].round(4).drop(columns=["note","test_to_train"]).to_string())

# ---- Review round: FAO leave-country-out tests without country indicators, within-crop correlations, forward-in-time sign tests
from sklearn.model_selection import GroupKFold
from scipy import stats
V = pd.read_csv("val_fao_cv_fold_metrics.csv")
fd = pd.read_pickle(WORK+"/.cache/ext/fao_model.pkl")
r_lco = np.mean([len(te)/len(tr) for rs in [42, 7] for tr, te in GroupKFold(n_splits=5, shuffle=True, random_state=rs).split(fd, groups=fd.Area)])
def ct_lco(a, b, k=10):
    d = np.asarray(a)-np.asarray(b); t = d.mean()/np.sqrt((1/k+r_lco)*d.var(ddof=1)); p = 2*stats.t.sf(abs(t), k-1); return d.mean(), t, p, int((d>0).sum())
sch = "Leave-country-out 5-fold x2"; out = []
for m in ["RF", "XGBoost", "NeuralNet(MLP)"]:
    w = V[(V.scheme==sch)&(V.model==m)].pivot(index="fold", columns="feature_set", values="R2_within_crop")
    for a, b in [("Crop + climate + inputs","Crop only"), ("Crop + climate + inputs","Crop + country"), ("Full","Crop + climate + inputs")]:
        g, t, p, n = ct_lco(w[a], w[b]); out.append(dict(model=m, comparison=f"{a} vs {b}", mean_gain=g, corrected_t=t, df=9, p=p, p_bonf3=min(1, 3*p), folds_improved=f"{n}/10"))
w = V[(V.scheme==sch)&(V.feature_set=="Crop + climate + inputs")].pivot(index="fold", columns="model", values="R2_within_crop")
for a, b in [("RF","NeuralNet(MLP)"), ("XGBoost","NeuralNet(MLP)"), ("RF","XGBoost")]:
    g, t, p, n = ct_lco(w[a], w[b]); out.append(dict(model="Crop + climate + inputs", comparison=f"{a} vs {b}", mean_gain=g, corrected_t=t, df=9, p=p, p_bonf3=min(1, 3*p), folds_improved=f"{n}/10"))
pd.DataFrame(out).to_csv("val_lco_climate_tests.csv", index=False); print(pd.DataFrame(out).round(4).to_string())
# within-crop Spearman correlations with crop-centred log yield (Section 4.1)
d = pd.read_csv(DATA+"/modern_agriculture_ai_crop_production_cleaned.csv"); d = d[d.flag_yield_outlier_z4!=1]
ly = np.log(d.yield_ton_per_ha); lyc = ly-ly.groupby(d.crop).transform("mean")
for c in ["ai_adoption_score","climate_stress_index","iot_sensor_density_per_ha","mechanization_index","water_use_m3_per_ha"]:
    print(c, round(stats.spearmanr(d[c], lyc)[0], 3))
# two-sided sign tests across the eight forward-in-time test years (maize 8/8, wheat 5/8 years improved)
print("sign test maize 8/8:", stats.binomtest(8, 8).pvalue, " wheat 5/8:", round(stats.binomtest(5, 8).pvalue, 3))

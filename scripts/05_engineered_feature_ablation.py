"""Engineered-feature ablation for Studies 1-3 and Figure 6.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Study 2 rerun: disease-risk models with leak-safe engineered features on the paper's folds
import numpy as np, pandas as pd, os, pickle, time
from scipy import stats
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, f1_score, r2_score, mean_squared_error
from xgboost import XGBRegressor, XGBClassifier
CACHE = WORK+"/.cache/"
dat = pd.read_pickle(CACHE+"clean.pkl")          # paper's 74,987 rows, same order
eng = pd.read_csv(DATA+"/engineered_features_dataset.csv")
ENG_ALL = [c for c in eng.columns if c not in dat.columns]
dat = dat.merge(eng[["record_id"]+ENG_ALL], on="record_id", how="left", validate="1:1")
assert dat[ENG_ALL].isna().sum().sum()==0 and len(dat)==74987
dat.to_pickle(CACHE+"clean_eng.pkl")
LEAK_DISEASE = ["ai_x_disease","bio_risk","composite_stress","stress_buffer"]
CAT2 = ["crop","irrigation_type"]; NUM2 = ["satellite_monitoring_score","avg_temperature_c","annual_rainfall_mm","soil_moisture_percent","climate_stress_index"]
ENG2 = ["aridity_index","heat_stress_deg","water_to_rain_ratio","moisture_per_rain","ai_x_climate","tech_index","iks_moisture_conservation"]
X = dat[CAT2+NUM2+ENG2]; yr = dat.disease_risk_score.values
o2 = pickle.load(open(CACHE+"study2_oof.pkl","rb")); thr = o2["thr"]; yc = (yr>=thr).astype(int)
def ct(): return ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT2),("n",StandardScaler(),NUM2+ENG2)])
regs = {"XGBoost": lambda: XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42),
        "RF": lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.5, n_jobs=2, random_state=42),
        "Linear regression": lambda: LinearRegression()}
clfs = {"XGBoost": lambda: XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42, eval_metric="logloss"),
        "RF": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=10, max_features=0.5, n_jobs=2, random_state=42),
        "Logistic regression": lambda: LogisticRegression(max_iter=3000)}
rows=[]; oofr={}; oofp={}; t0=time.time()
for k,(tr,te) in enumerate(KFold(5, shuffle=True, random_state=42).split(X)):
    for n,f in regs.items():
        p = make_pipeline(ct(), f()).fit(X.iloc[tr], yr[tr]).predict(X.iloc[te]); oofr.setdefault(n,np.zeros(len(dat)))[te]=p
        rows.append(dict(task="regression", model=n, fold=k, R2=r2_score(yr[te],p), RMSE=mean_squared_error(yr[te],p)**0.5))
for k,(tr,te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X,yc)):
    for n,f in clfs.items():
        pr = make_pipeline(ct(), f()).fit(X.iloc[tr], yc[tr]).predict_proba(X.iloc[te])[:,1]; oofp.setdefault(n,np.zeros(len(dat)))[te]=pr
        rows.append(dict(task="classification", model=n, fold=k, AUC=roc_auc_score(yc[te],pr), F1_at_0_25=f1_score(yc[te],(pr>=0.25).astype(int))))
    print("fold",k,round(time.time()-t0),"s",flush=True)
cvE = pd.DataFrame(rows); cvE.to_csv("eng_study2_cv_fold_metrics.csv", index=False)
pickle.dump(dict(oofr=oofr,oofp=oofp), open(CACHE+"eng_study2_oof.pkl","wb"))
cvB = pd.read_csv("study2_cv_fold_metrics.csv")
comp=[]
for task,met in [("regression","R2"),("regression","RMSE"),("classification","AUC"),("classification","F1_at_0_25")]:
    for m in cvE[cvE.task==task].model.unique():
        b = cvB[(cvB.task==task)&(cvB.model==m)].sort_values("fold")[met].values; e_ = cvE[(cvE.task==task)&(cvE.model==m)].sort_values("fold")[met].values
        t = stats.ttest_rel(e_, b)
        comp.append(dict(study=2, task=task, model=m, metric=met, paper_mean=b.mean(), engineered_mean=e_.mean(), change=e_.mean()-b.mean(), folds_improved=int((e_>b).sum()), n_folds=len(b), paired_t=t.statistic, p_value=t.pvalue))
C2 = pd.DataFrame(comp); C2.to_csv("eng_study2_comparison.csv", index=False); pd.set_option("display.width",220); print(C2.round(4).to_string())

# ---- Study 1 rerun: yield models with engineered features on the paper's 5x2 folds, plus SHAP
import shap
from sklearn.model_selection import RepeatedKFold
from sklearn.neural_network import MLPRegressor
dat = pd.read_pickle(CACHE+"clean_eng.pkl")
SENS = ["iot_sensor_density_per_ha","drone_usage_hours_per_month","satellite_monitoring_score","soil_moisture_percent",
        "avg_temperature_c","annual_rainfall_mm","fertilizer_kg_per_ha","pesticide_litre_per_ha","water_use_m3_per_ha","climate_stress_index"]
PRAC = ["farm_type","irrigation_type","soil_type"]
ENG1 = ["aridity_index","heat_stress_deg","water_to_rain_ratio","fert_pest_ratio","tech_index","ai_x_climate","log_farm_size","moisture_per_rain",
        "iks_low_input","iks_water_frugal","iks_low_mechanisation","iks_moisture_conservation","iks_practice_score","iks_hybrid_index"]
cat, num = ["crop"]+PRAC, SENS+ENG1
def make_model(name):
    ctr = ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat),("n",StandardScaler(),num)])
    if name=="RF": m = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5, n_jobs=2, random_state=42)
    elif name=="XGBoost": m = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42)
    else: m = MLPRegressor(hidden_layer_sizes=(64,32), alpha=1e-3, early_stopping=True, max_iter=200, random_state=42)
    return make_pipeline(ctr, m)
y = dat.log_yield.values; X = dat[cat+num]
folds = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=42).split(dat))
rows=[]; t0=time.time()
for k,(tr,te) in enumerate(folds):
    cm = dat.iloc[tr].groupby("crop").log_yield.mean(); cmte = dat.crop.iloc[te].map(cm).values
    for mname in ["XGBoost","RF","NeuralNet(MLP)"]:
        p = make_model(mname).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        yt, yp = np.exp(y[te]), np.exp(p); sse=((y[te]-p)**2).sum()
        rows.append(dict(fold=k, model=mname, feature_set="Sensor+Practice+Engineered", R2_log=1-sse/((y[te]-y[te].mean())**2).sum(), R2_within_crop=1-sse/((y[te]-cmte)**2).sum(),
                         RMSE_tph=np.sqrt(((yt-yp)**2).mean()), MAE_tph=np.abs(yt-yp).mean(), MAPE_pct=100*np.mean(np.abs(yt-yp)/yt)))
    print("fold",k,round(time.time()-t0),"s",flush=True)
cv1E = pd.DataFrame(rows); cv1E.to_csv("eng_study1_cv_fold_metrics.csv", index=False)
cvB = pd.read_csv("study1_cv_fold_metrics.csv"); comp=[]
for m in ["XGBoost","RF","NeuralNet(MLP)"]:
    for met in ["R2_within_crop","RMSE_tph","MAPE_pct"]:
        b = cvB[(cvB.feature_set=="Sensor+Practice")&(cvB.model==m)].sort_values("fold")[met].values; e_ = cv1E[cv1E.model==m].sort_values("fold")[met].values
        w = stats.wilcoxon(e_, b); better = (e_>b) if met=="R2_within_crop" else (e_<b)
        comp.append(dict(study=1, model=m, metric=met, paper_mean=b.mean(), engineered_mean=e_.mean(), change=e_.mean()-b.mean(), folds_improved=int(better.sum()), n_folds=len(b), wilcoxon_W=w.statistic, p_value=w.pvalue))
C1 = pd.DataFrame(comp); C1.to_csv("eng_study1_comparison.csv", index=False); print(C1.round(4).to_string())
pipe = make_model("XGBoost").fit(X, y); pickle.dump(pipe, open(CACHE+"eng_study1_xgb.pkl","wb"))
idx = np.random.default_rng(42).choice(len(dat), 3000, replace=False)
Xs = pipe[0].transform(X.iloc[idx]); names=[n.split("__")[1] for n in pipe[0].get_feature_names_out()]
sv = shap.TreeExplainer(pipe[1]).shap_values(Xs)
par = {n:(next((c for c in cat if n.startswith(c+"_")), n)) for n in names}
imp = pd.Series(np.abs(sv).mean(0), index=names).groupby(par).sum().sort_values(ascending=False)
imp.round(4).rename("mean_abs_SHAP_log_yield").to_csv("eng_study1_shap_importance.csv"); print(imp.round(4).head(12))

# ---- Ablation (raw extra columns vs engineered), Study 2 SHAP and Study 3 targeting with the new risk model
RAWX = ["ai_adoption_score","mechanization_index","farm_size_hectares"]
# ---- Study 1 ablation, XGBoost only, same folds
def xgb1(numc): return make_pipeline(ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat),("n",StandardScaler(),numc)]),
                                     XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42))
abl=[]
for lab,numc in [("Sensor+Practice+RawExtras", SENS+RAWX), ("Sensor+Practice+RawExtras+Engineered", SENS+RAWX+ENG1)]:
    for k,(tr,te) in enumerate(folds):
        cm = dat.iloc[tr].groupby("crop").log_yield.mean(); cmte = dat.crop.iloc[te].map(cm).values
        p = xgb1(numc).fit(dat[cat+numc].iloc[tr], y[tr]).predict(dat[cat+numc].iloc[te]); sse=((y[te]-p)**2).sum()
        abl.append(dict(fold=k, feature_set=lab, R2_within_crop=1-sse/((y[te]-cmte)**2).sum(), RMSE_tph=np.sqrt(((np.exp(y[te])-np.exp(p))**2).mean())))
A1 = pd.DataFrame(abl)
base = pd.read_csv("study1_cv_fold_metrics.csv").query("model=='XGBoost' and feature_set=='Sensor+Practice'")[["fold","R2_within_crop","RMSE_tph"]].assign(feature_set="Sensor+Practice (paper)")
engf = cv1E.query("model=='XGBoost'")[["fold","R2_within_crop","RMSE_tph"]].assign(feature_set="Sensor+Practice+Engineered")
A1 = pd.concat([base, engf, A1]); A1.to_csv("eng_study1_ablation_folds.csv", index=False)
s1 = A1.groupby("feature_set")[["R2_within_crop","RMSE_tph"]].agg(["mean","std"]).round(4); print(s1)
w = A1.pivot(index="fold", columns="feature_set", values="R2_within_crop")
r = stats.wilcoxon(w["Sensor+Practice+RawExtras+Engineered"], w["Sensor+Practice+RawExtras"]); print("engineered over raw extras (within-crop R2): W",r.statistic,"p",r.pvalue, "folds better", int((w["Sensor+Practice+RawExtras+Engineered"]>w["Sensor+Practice+RawExtras"]).sum()))
r2 = stats.wilcoxon(w["Sensor+Practice+RawExtras"], w["Sensor+Practice (paper)"]); print("raw extras over paper: p", r2.pvalue)
# ---- Study 2 ablation (linear + logistic, same folds)
X2b = dat[CAT2+NUM2+RAWX]; X2e = dat[CAT2+NUM2+RAWX+ENG2]
def ct2(numc): return ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT2),("n",StandardScaler(),numc)])
abl2=[]
for lab,numc in [("Base+RawExtras", NUM2+RAWX), ("Base+RawExtras+Engineered", NUM2+RAWX+ENG2)]:
    for k,(tr,te) in enumerate(KFold(5, shuffle=True, random_state=42).split(dat)):
        p = make_pipeline(ct2(numc), LinearRegression()).fit(dat[CAT2+numc].iloc[tr], yr[tr]).predict(dat[CAT2+numc].iloc[te])
        abl2.append(dict(fold=k, feature_set=lab, metric="R2 (linear)", value=r2_score(yr[te],p)))
    for k,(tr,te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(dat,yc)):
        pr = make_pipeline(ct2(numc), LogisticRegression(max_iter=3000)).fit(dat[CAT2+numc].iloc[tr], yc[tr]).predict_proba(dat[CAT2+numc].iloc[te])[:,1]
        abl2.append(dict(fold=k, feature_set=lab, metric="AUC (logistic)", value=roc_auc_score(yc[te],pr)))
A2 = pd.DataFrame(abl2); cvB2 = pd.read_csv("study2_cv_fold_metrics.csv"); cvE2 = pd.read_csv("eng_study2_cv_fold_metrics.csv")
for met,task,mod,col in [("R2 (linear)","regression","Linear regression","R2"),("AUC (logistic)","classification","Logistic regression","AUC")]:
    A2 = pd.concat([A2, cvB2.query("task==@task and model==@mod")[["fold",col]].rename(columns={col:"value"}).assign(feature_set="Base (paper)", metric=met),
                    cvE2.query("task==@task and model==@mod")[["fold",col]].rename(columns={col:"value"}).assign(feature_set="Base+Engineered", metric=met)])
A2.to_csv("eng_study2_ablation_folds.csv", index=False); print(A2.groupby(["metric","feature_set"]).value.mean().round(4))
# ---- Study 2 SHAP, XGBoost with engineered features
ctx = ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT2),("n","passthrough",NUM2+ENG2)]).fit(X)
xg = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42).fit(ctx.transform(X), yr)
idx = np.random.default_rng(42).choice(len(dat), 3000, replace=False)
names=[n.split("__")[1] for n in ctx.get_feature_names_out()]; sv2 = shap.TreeExplainer(xg).shap_values(ctx.transform(X.iloc[idx]))
par = {n:(next((c for c in CAT2 if n.startswith(c+"_")), n)) for n in names}
imp2 = pd.Series(np.abs(sv2).mean(0), index=names).groupby(par).sum().sort_values(ascending=False).round(4); imp2.rename("mean_abs_SHAP").to_csv("eng_study2_shap_importance.csv"); print(imp2)
# (Study 3 targeting with the engineered risk model is computed in the next block.)

# ---- Study 3 targeting comparison: paper risk model vs engineered risk model
from scipy.stats import binomtest
o2e = pickle.load(open(CACHE+"eng_study2_oof.pkl","rb")); o2b = pickle.load(open(CACHE+"study2_oof.pkl","rb"))
P = dat.pesticide_litre_per_ha.values; hi = yr>=thr; res=[]; hightier={}
for lab,pred in [("Paper risk model", o2b["oofr"]["Linear regression"]), ("Engineered risk model", o2e["oofr"]["Linear regression"])]:
    tier = np.asarray(pd.qcut(pred, 3, labels=["Low","Moderate","High"]).astype(str))
    cut = np.select([tier=="Low", tier=="Moderate"], [0.30, 0.15], 0.0); removed = P*cut; hightier[lab] = tier=="High"
    res.append(dict(risk_model=lab, total_reduction_pct=100*removed.sum()/P.sum(), high_risk_farms_receiving_cut_pct=100*(cut[hi]>0).mean(),
                    low_tier_actually_high_risk_pct=100*hi[tier=="Low"].mean(), high_tier_actually_high_risk_pct=100*hi[tier=="High"].mean(),
                    removed_volume_from_high_risk_pct=100*removed[hi].sum()/removed.sum()))
R3 = pd.DataFrame(res); R3.round(3).to_csv("eng_study3_targeting_comparison.csv", index=False); print(R3.round(2).to_string())
b_, e2 = hightier["Paper risk model"][hi], hightier["Engineered risk model"][hi]
n01 = int((~b_ & e2).sum()); n10 = int((b_ & ~e2).sum())
print("high-risk farms spared only by engineered:", n01, "| only by paper model:", n10, "| exact McNemar p", binomtest(n01, n01+n10).pvalue)

# ---- Figure: what the engineered features add, with the raw-column ablation, across the three studies
from figstyle import *  # plotting helpers (see figstyle.py)
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7))
fig, axs = plt.subplots(1,3, figsize=(7.2,2.9), gridspec_kw=dict(width_ratios=[1.25,1.25,0.9]))
cols = ["#9E9E9E","#1F4E89","#C98A2E","#6A3D9A"]; mks=["o","s","^","D"]
labs = ["Paper\nfeatures","+ Engineered","+ Raw AI,\nmech., size","+ Raw +\nengineered"]
rng = np.random.default_rng(3)
s1order = ["Sensor+Practice (paper)","Sensor+Practice+Engineered","Sensor+Practice+RawExtras","Sensor+Practice+RawExtras+Engineered"]
ax=axs[0]
for i,fs in enumerate(s1order):
    v = A1[A1.feature_set==fs].R2_within_crop.values; ax.scatter(i+rng.uniform(-0.12,0.12,len(v)), v, s=10, color=cols[i], marker=mks[i], alpha=0.7, lw=0); ax.hlines(v.mean(), i-0.25, i+0.25, color="black", lw=1.2)
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylabel("Within-crop R² (log yield)"); ax.set_title("Study 1: yield (XGBoost)"); ax.margins(y=0.1)
s2order = ["Base (paper)","Base+Engineered","Base+RawExtras","Base+RawExtras+Engineered"]
ax=axs[1]; sub = A2[A2.metric=="AUC (logistic)"]
for i,fs in enumerate(s2order):
    v = sub[sub.feature_set==fs].value.values; ax.scatter(i+rng.uniform(-0.12,0.12,len(v)), v, s=10, color=cols[i], marker=mks[i], alpha=0.7, lw=0); ax.hlines(v.mean(), i-0.25, i+0.25, color="black", lw=1.2)
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylabel("AUC, high disease risk"); ax.set_title("Study 2: risk (logistic)"); ax.margins(y=0.1)
ax=axs[2]; v = R3.high_risk_farms_receiving_cut_pct.values
ax.bar([0,1], v, color=[cols[0],cols[1]], width=0.6)
for i,x in enumerate(v): ax.text(i, x+0.8, f"{x:.1f}%", ha="center", fontsize=7)
ax.set_xticks([0,1]); ax.set_xticklabels(["Paper\nrisk model","Engineered\nrisk model"]); ax.set_ylabel("High-risk farms given a cut (%)"); ax.set_title("Study 3: targeting"); ax.set_ylim(0,50)
goodness_arrow(axs[2], "lower = better", loc="upper right")
for i,l in enumerate("abc"): panel_letter(axs[i], l, dx=-0.3)
fig.tight_layout()
# Methods:
# 1. Same 74,987 records and the same cross-validation folds as the paper (a: 5-fold × 2 repeats, 10 points per set; b: 5 stratified folds); bar = mean.
# 2. Feature sets: paper features; plus engineered features (no disease-derived ones); plus raw AI adoption, mechanization and farm size; plus both.
# 3. a: within-crop R² of XGBoost on log yield; b: AUC of logistic regression for disease risk at or above its 75th percentile.
# 4. c: share of observed high-risk farms placed in the low or moderate predicted tier (and so given a 30% or 15% pesticide cut), using out-of-fold linear-regression risk predictions.
fig.savefig("fig_engineered_features_comparison.png")
f = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in f.items() if v}); plt.close(fig)

# ---- Redraw the comparison figure with short tick labels and a key
apply_figure_style(sizes=(9,8,7))
fig, axs = plt.subplots(1,3, figsize=(7.2,3.1), gridspec_kw=dict(width_ratios=[1.2,1.2,0.9]))
labs = ["Paper","+Eng","+Raw","+Raw\n+Eng"]
for ax, order, getv, ylab, title in [
    (axs[0], s1order, lambda fs: A1[A1.feature_set==fs].R2_within_crop.values, "Within-crop R² (log yield)", "Study 1: yield (XGBoost)"),
    (axs[1], s2order, lambda fs: A2[(A2.metric=="AUC (logistic)")&(A2.feature_set==fs)].value.values, "AUC, high disease risk", "Study 2: risk (logistic)")]:
    for i,fs in enumerate(order):
        v = getv(fs); ax.scatter(i+rng.uniform(-0.12,0.12,len(v)), v, s=10, color=cols[i], marker=mks[i], alpha=0.7, lw=0); ax.hlines(v.mean(), i-0.25, i+0.25, color="black", lw=1.2)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylabel(ylab); ax.set_title(title); ax.margins(y=0.1)
ax=axs[2]; v = R3.high_risk_farms_receiving_cut_pct.values
ax.bar([0,1], v, color=[cols[0],cols[1]], width=0.6)
for i,x in enumerate(v): ax.text(i, x+0.8, f"{x:.1f}%", ha="center", fontsize=7)
ax.set_xticks([0,1]); ax.set_xticklabels(["Paper\nmodel","+Eng\nmodel"]); ax.set_ylabel("High-risk farms given a cut (%)"); ax.set_title("Study 3: targeting"); ax.set_ylim(0,52)
goodness_arrow(axs[2], "lower = better", loc="upper right")
for i,l in enumerate("abc"): panel_letter(axs[i], l, dx=-0.3)
fig.text(0.5, 0.01, "Paper = features used in the paper;  +Eng = plus engineered features;  +Raw = plus raw AI adoption, mechanization index and farm size", ha="center", fontsize=7, color="#444444")
fig.tight_layout(rect=(0,0.05,1,1))
# Methods:
# 1. Same 74,987 records and the same cross-validation folds as the paper (a: 5-fold × 2 repeats, 10 points per set; b: 5 stratified folds); bar = mean.
# 2. Feature sets: paper features; plus engineered features (no disease-derived ones); plus raw AI adoption, mechanization and farm size; plus both.
# 3. a: within-crop R² of XGBoost on log yield; b: AUC of logistic regression for disease risk at or above its 75th percentile.
# 4. c: share of observed high-risk farms placed in the low or moderate predicted tier (and so given a 30% or 15% pesticide cut), using out-of-fold linear-regression risk predictions.
fig.savefig("fig_engineered_features_comparison.png")
f = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in f.items() if v}); plt.close(fig)

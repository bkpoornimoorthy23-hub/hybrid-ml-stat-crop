"""Study 1 full feature set, all Study 1-3 tests and reruns with AI adoption, mechanization and farm size; Figures 2-5 and 7.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Study 1 with AI adoption, mechanization and farm size added: 3 models on the paper's 5x2 folds, out-of-fold predictions, SHAP
import numpy as np, pandas as pd, os, pickle, time
from scipy import stats
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
import shap
CACHE = WORK+"/.cache/"
dat = pd.read_pickle(CACHE+"clean_eng.pkl")
SENS = ["iot_sensor_density_per_ha","drone_usage_hours_per_month","satellite_monitoring_score","soil_moisture_percent",
        "avg_temperature_c","annual_rainfall_mm","fertilizer_kg_per_ha","pesticide_litre_per_ha","water_use_m3_per_ha","climate_stress_index"]
PRAC = ["farm_type","irrigation_type","soil_type"]; RAWX = ["ai_adoption_score","mechanization_index","farm_size_hectares"]
cat, num = ["crop"]+PRAC, SENS+RAWX
def make_model(name):
    ctr = ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat),("n",StandardScaler(),num)])
    if name=="RF": m = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5, n_jobs=2, random_state=42)
    elif name=="XGBoost": m = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42)
    else: m = MLPRegressor(hidden_layer_sizes=(64,32), alpha=1e-3, early_stopping=True, max_iter=200, random_state=42)
    return make_pipeline(ctr, m)
y = dat.log_yield.values; X = dat[cat+num]
folds = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=42).split(dat))
rows=[]; oof={}; t0=time.time()
for k,(tr,te) in enumerate(folds):
    cm = dat.iloc[tr].groupby("crop").log_yield.mean(); cmte = dat.crop.iloc[te].map(cm).values
    for mname in ["XGBoost","RF","NeuralNet(MLP)"]:
        p = make_model(mname).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        if k<5: oof.setdefault(mname, np.zeros(len(dat)))[te] = p
        yt, yp = np.exp(y[te]), np.exp(p); sse=((y[te]-p)**2).sum()
        rows.append(dict(fold=k, model=mname, feature_set="Full", R2_log=1-sse/((y[te]-y[te].mean())**2).sum(), R2_within_crop=1-sse/((y[te]-cmte)**2).sum(),
                         R2_tph=1-((yt-yp)**2).sum()/((yt-yt.mean())**2).sum(), RMSE_tph=np.sqrt(((yt-yp)**2).mean()), MAE_tph=np.abs(yt-yp).mean(), MAPE_pct=100*np.mean(np.abs(yt-yp)/yt)))
    print("fold",k,round(time.time()-t0),"s",flush=True)
pd.DataFrame(rows).to_csv("v2_study1_full_cv_fold_metrics.csv", index=False)
pickle.dump(oof, open(CACHE+"v2_study1_full_oof.pkl","wb"))
pipe = make_model("XGBoost").fit(X, y); pickle.dump(pipe, open(CACHE+"v2_study1_full_xgb.pkl","wb"))
idx = np.random.default_rng(42).choice(len(dat), 3000, replace=False)
Xs = pipe[0].transform(X.iloc[idx]); names=[n.split("__")[1] for n in pipe[0].get_feature_names_out()]
sv = shap.TreeExplainer(pipe[1]).shap_values(Xs)
par = {n:(next((c for c in cat if n.startswith(c+"_")), n)) for n in names}
imp = pd.Series(np.abs(sv).mean(0), index=names).groupby(par).sum().sort_values(ascending=False)
imp.round(4).rename("mean_abs_SHAP_log_yield").to_csv("v2_study1_shap_importance.csv"); print(imp.round(4))
print("done", round(time.time()-t0), "s")

# ---- Study 1 tests and per-crop metrics, then Study 2 and Study 3 reruns with AI adoption, mechanization and farm size
import scikit_posthocs as sp, statsmodels.formula.api as smf, statsmodels.api as sm
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score, r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBClassifier
t0=time.time()
# ===== Study 1: tests
cvF = pd.read_csv("v2_study1_full_cv_fold_metrics.csv"); cvO = pd.read_csv("study1_cv_fold_metrics.csv")
cv = pd.concat([cvO, cvF]); cv.to_csv("v2_study1_cv_fold_metrics_all.csv", index=False)
summ = cv.groupby(["feature_set","model"])[["R2_log","R2_within_crop","R2_tph","RMSE_tph","MAE_tph","MAPE_pct"]].agg(["mean","std"]).round(4)
summ.columns = [f"{a}_{b}" for a,b in summ.columns]; summ.to_csv("v2_table_study1_performance.csv"); print(summ[["R2_within_crop_mean","RMSE_tph_mean","MAPE_pct_mean"]])
T=[]
def friedman_block(sub, col, label, study=1):
    w = sub.pivot(index="fold", columns=label, values=col); fr = stats.friedmanchisquare(*[w[c] for c in w])
    out=[dict(study=study,test="Friedman",outcome=f"fold {col}",factor=f"{label}: "+", ".join(w.columns),statistic=fr.statistic,df=w.shape[1]-1,p_value=fr.pvalue,effect="Kendall's W",effect_size=fr.statistic/(len(w)*(w.shape[1]-1)))]
    cols=list(w.columns); k=len(cols)*(len(cols)-1)/2
    for i in range(len(cols)):
        for j in range(i+1,len(cols)):
            r = stats.wilcoxon(w[cols[i]], w[cols[j]])
            out.append(dict(study=study,test="Wilcoxon signed-rank (Bonferroni)",outcome=f"fold {col}",factor=f"{cols[i]} vs {cols[j]}",statistic=r.statistic,df="",p_value=min(1,r.pvalue*k),effect="median difference",effect_size=float(np.median(w[cols[i]]-w[cols[j]]))))
    return out
T += friedman_block(cv[cv.feature_set=="Full"], "R2_within_crop", "model")
T += friedman_block(cv[cv.feature_set=="Full"], "RMSE_tph", "model")
T += friedman_block(cv[(cv.model=="XGBoost")], "R2_within_crop", "feature_set")
T += friedman_block(cv[(cv.model=="XGBoost")], "RMSE_tph", "feature_set")
mod = smf.ols("log_yield ~ C(farm_type) + C(crop) + soil_moisture_percent + annual_rainfall_mm + avg_temperature_c + ai_adoption_score + mechanization_index + farm_size_hectares", dat).fit()
a = sm.stats.anova_lm(mod, typ=2); ssr = a.loc["Residual","sum_sq"]
for term in a.index[:-1]:
    T.append(dict(study=1,test="ANCOVA (Type II)",outcome="log yield",factor=term,statistic=a.loc[term,"F"],df=f"{int(a.loc[term,'df'])},{int(a.loc['Residual','df'])}",p_value=a.loc[term,"PR(>F)"],effect="partial eta^2",effect_size=a.loc[term,"sum_sq"]/(a.loc[term,"sum_sq"]+ssr)))
print(a); print("AI adoption coef (log yield per point):", mod.params["ai_adoption_score"], " mechanization:", mod.params["mechanization_index"])
dat["ly_c"] = dat.log_yield - dat.groupby("crop").log_yield.transform("mean")
H,p = stats.kruskal(*[g.ly_c for _,g in dat.groupby("farm_type")])
T.append(dict(study=1,test="Kruskal-Wallis",outcome="crop-centred log yield",factor="farm_type",statistic=H,df=dat.farm_type.nunique()-1,p_value=p,effect="epsilon^2",effect_size=H/((len(dat)**2-1)/(len(dat)+1))))
for v in ["ai_adoption_score","mechanization_index"]:
    rho,pr = stats.spearmanr(dat[v], dat.ly_c); T.append(dict(study=1,test="Spearman correlation",outcome="crop-centred log yield",factor=v,statistic=rho,df="",p_value=pr,effect="rho",effect_size=rho))
T1 = pd.DataFrame(T); T1.to_csv("v2_table_study1_tests.csv", index=False); pd.set_option("display.width",250); print(T1.round(5).to_string())
oofF = pickle.load(open(CACHE+"v2_study1_full_oof.pkl","rb")); oofO = pickle.load(open(CACHE+"study1_oof.pkl","rb"))
rows=[]
for fs,p in [("Practice-only",oofO[("XGBoost","Practice-only")]),("Sensor+Practice",oofO[("XGBoost","Sensor+Practice")]),("Full",oofF["XGBoost"])]:
    for c,g in dat.groupby("crop"):
        yt, yp, ylog = g.yield_ton_per_ha.values, np.exp(p[g.index]), g.log_yield.values
        rows.append(dict(crop=c, feature_set=fs, n=len(g), RMSE_tph=np.sqrt(((yt-yp)**2).mean()), MAPE_pct=100*np.mean(np.abs(yt-yp)/yt), R2_within_crop=1-((ylog-p[g.index])**2).sum()/((ylog-ylog.mean())**2).sum()))
pc = pd.DataFrame(rows); pc.to_csv("v2_study1_per_crop_metrics.csv", index=False); print(pc.pivot(index="crop",columns="feature_set",values="R2_within_crop").round(3))
print("study1 tests done", round(time.time()-t0),"s", flush=True)
# ===== Study 2 with raw extras
CAT2 = ["crop","irrigation_type"]; NUM2 = ["satellite_monitoring_score","avg_temperature_c","annual_rainfall_mm","soil_moisture_percent","climate_stress_index"]+RAWX
X2 = dat[CAT2+NUM2]; yr = dat.disease_risk_score.values; o2b = pickle.load(open(CACHE+"study2_oof.pkl","rb")); thr = o2b["thr"]; yc=(yr>=thr).astype(int)
def ct2(): return ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT2),("n",StandardScaler(),NUM2)])
regs = {"XGBoost": lambda: XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42),
        "RF": lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.5, n_jobs=2, random_state=42), "Linear regression": lambda: LinearRegression()}
clfs = {"XGBoost": lambda: XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42, eval_metric="logloss"),
        "RF": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=10, max_features=0.5, n_jobs=2, random_state=42), "Logistic regression": lambda: LogisticRegression(max_iter=3000)}
rows=[]; oofr={}; oofp={}
for k,(tr,te) in enumerate(KFold(5, shuffle=True, random_state=42).split(X2)):
    for n,f in regs.items():
        p = make_pipeline(ct2(), f()).fit(X2.iloc[tr], yr[tr]).predict(X2.iloc[te]); oofr.setdefault(n,np.zeros(len(dat)))[te]=p
        rows.append(dict(task="regression", model=n, fold=k, R2=r2_score(yr[te],p), RMSE=mean_squared_error(yr[te],p)**0.5, MAE=mean_absolute_error(yr[te],p)))
for k,(tr,te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X2,yc)):
    for n,f in clfs.items():
        pr = make_pipeline(ct2(), f()).fit(X2.iloc[tr], yc[tr]).predict_proba(X2.iloc[te])[:,1]; oofp.setdefault(n,np.zeros(len(dat)))[te]=pr
        yh=(pr>=0.5).astype(int); yh2=(pr>=0.25).astype(int)
        rows.append(dict(task="classification", model=n, fold=k, AUC=roc_auc_score(yc[te],pr), Accuracy=accuracy_score(yc[te],yh), F1=f1_score(yc[te],yh), F1_at_0_25=f1_score(yc[te],yh2), Precision_at_0_25=precision_score(yc[te],yh2), Recall_at_0_25=recall_score(yc[te],yh2)))
cv2 = pd.DataFrame(rows); cv2.to_csv("v2_study2_cv_fold_metrics.csv", index=False); pickle.dump(dict(oofr=oofr,oofp=oofp,thr=thr), open(CACHE+"v2_study2_oof.pkl","wb"))
s2 = cv2.groupby(["task","model"]).agg(["mean","std"]).drop(columns="fold").dropna(axis=1,how="all").round(4); s2.columns=[f"{a}_{b}" for a,b in s2.columns]; s2.to_csv("v2_table_study2_performance.csv"); print(s2.T)
print("study2 models done", round(time.time()-t0),"s", flush=True)
ctx = ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT2),("n","passthrough",NUM2)]).fit(X2)
xg = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42).fit(ctx.transform(X2), yr)
idx = np.random.default_rng(42).choice(len(dat), 3000, replace=False); names=[n.split("__")[1] for n in ctx.get_feature_names_out()]
sv2 = shap.TreeExplainer(xg).shap_values(ctx.transform(X2.iloc[idx])); par={n:(next((c for c in CAT2 if n.startswith(c+"_")), n)) for n in names}
imp2 = pd.Series(np.abs(sv2).mean(0), index=names).groupby(par).sum().sort_values(ascending=False).round(4); imp2.rename("mean_abs_SHAP").to_csv("v2_study2_shap_importance.csv"); print(imp2)
# Study 2 tests (observed data) + AI adoption
d = dat; d["risk_tier"] = pd.qcut(d.disease_risk_score, 3, labels=["Low","Moderate","High"]); d["high_risk"]=yc
R=[]
def eps2(H,n): return H/((n**2-1)/(n+1))
for v in ["satellite_monitoring_score","climate_stress_index","ai_adoption_score","mechanization_index"]:
    H,p = stats.kruskal(*[g[v] for _,g in d.groupby("risk_tier",observed=True)]); R.append(dict(study=2,test="Kruskal-Wallis",outcome=v,factor="observed risk tertile",statistic=H,df=2,p_value=p,effect="epsilon^2",effect_size=eps2(H,len(d))))
    rho,pr = stats.spearmanr(d[v], d.disease_risk_score); R.append(dict(study=2,test="Spearman correlation",outcome="disease_risk_score",factor=v,statistic=rho,df="",p_value=pr,effect="rho",effect_size=rho))
print(d.groupby("risk_tier",observed=True)[["satellite_monitoring_score","climate_stress_index","ai_adoption_score","mechanization_index"]].median().round(2))
for g in ["crop","irrigation_type"]:
    m_ = smf.ols(f"disease_risk_score ~ C({g})", d).fit(); a_ = sm.stats.anova_lm(m_, typ=2)
    R.append(dict(study=2,test="One-way ANOVA",outcome="disease_risk_score",factor=g,statistic=a_.F.iloc[0],df=f"{int(a_.df.iloc[0])},{int(a_.df.iloc[1])}",p_value=a_["PR(>F)"].iloc[0],effect="eta^2",effect_size=a_.sum_sq.iloc[0]/a_.sum_sq.sum()))
    tk = pairwise_tukeyhsd(d.disease_risk_score, d[g]); tdf = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0]); print(g,"Tukey significant pairs",int(tdf.reject.sum()),"of",len(tdf))
mv = MANOVA.from_formula("satellite_monitoring_score + soil_moisture_percent + avg_temperature_c + ai_adoption_score ~ C(risk_tier)", d).mv_test()
pil = mv.results["C(risk_tier)"]["stat"].loc["Pillai's trace"]
R.append(dict(study=2,test="MANOVA (Pillai's trace)",outcome="satellite score + soil moisture + temperature + AI adoption",factor="observed risk tertile",statistic=float(pil["F Value"]),df=f"{float(pil['Num DF']):.0f},{float(pil['Den DF']):.0f}",p_value=float(pil["Pr > F"]),effect="Pillai's trace",effect_size=float(pil["Value"])))
for g in ["crop","irrigation_type","farm_type"]:
    tab = pd.crosstab(d[g], d.high_risk); chi,pc_,dof,exp = stats.chi2_contingency(tab)
    R.append(dict(study=2,test="Chi-square test of independence",outcome="high risk (top 25%)",factor=g,statistic=chi,df=dof,p_value=pc_,effect="Cramer's V",effect_size=np.sqrt(chi/(tab.values.sum()*(min(tab.shape)-1)))))
for task,met in [("regression","R2"),("classification","AUC")]:
    w = cv2[cv2.task==task].pivot(index="fold",columns="model",values=met); fr = stats.friedmanchisquare(*[w[c] for c in w])
    R.append(dict(study=2,test="Friedman",outcome=f"fold {met} ({task})",factor="model (3)",statistic=fr.statistic,df=2,p_value=fr.pvalue,effect="Kendall's W",effect_size=fr.statistic/(len(w)*2)))
# paired comparison with the paper's feature set (same folds)
cvB2 = pd.read_csv("study2_cv_fold_metrics.csv")
for task,met,m in [("regression","R2","Linear regression"),("classification","AUC","Logistic regression")]:
    b = cvB2.query("task==@task and model==@m").sort_values("fold")[met].values; e_ = cv2.query("task==@task and model==@m").sort_values("fold")[met].values
    t = stats.ttest_rel(e_, b); R.append(dict(study=2,test="Paired t-test over folds",outcome=f"fold {met} ({m})",factor="with vs without AI/mechanization/farm size",statistic=t.statistic,df=len(b)-1,p_value=t.pvalue,effect="mean gain",effect_size=(e_-b).mean()))
T2 = pd.DataFrame(R); T2.to_csv("v2_table_study2_tests.csv", index=False); print(T2.round(5).to_string())
# ===== Study 3
best = s2.loc["regression"]["R2_mean"].idxmax(); print("best regressor:", best)
s3 = dat[["crop","pesticide_litre_per_ha","disease_risk_score","yield_ton_per_ha"]].copy()
s3["pred_tier"] = pd.qcut(oofr[best], 3, labels=["Low","Moderate","High"]); s3["obs_tier"] = d.risk_tier.values
cut = s3.pred_tier.map({"Low":0.30,"Moderate":0.15,"High":0.0}).astype(float).values
s3["P_scen"] = s3.pesticide_litre_per_ha*(1-cut); s3["red_pct"]=100*cut
X0 = dat[cat+num].copy(); X1_ = X0.copy(); X1_["pesticide_litre_per_ha"] = s3.P_scen.values
y0 = np.exp(pipe.predict(X0)); y1 = np.exp(pipe.predict(X1_)); s3["dy_pct"] = 100*(y1-y0)/y0
hi = yr>=thr; removed = s3.pesticide_litre_per_ha.values*cut; tot = 100*removed.sum()/s3.pesticide_litre_per_ha.sum(); u = tot/100
tg = dict(total_reduction_pct=tot, share_high_risk_farms_cut=(cut[hi]>0).mean(), removed_from_high_risk_targeted=removed[hi].sum()/removed.sum(),
          removed_from_high_risk_uniform=(s3.pesticide_litre_per_ha.values*u)[hi].sum()/(s3.pesticide_litre_per_ha.values*u).sum(), best_regressor=best)
pd.Series(tg).to_csv("v2_study3_targeting_summary.csv"); print(tg)
T=[]
w_ = stats.wilcoxon(s3.pesticide_litre_per_ha, s3.P_scen); T.append(dict(study=3,test="Wilcoxon signed-rank (paired)",outcome="pesticide L/ha: actual vs scenario",factor="all farms",statistic=w_.statistic,df="",p_value=w_.pvalue,effect="median paired difference (L/ha)",effect_size=float(np.median(s3.pesticide_litre_per_ha-s3.P_scen))))
t_ = stats.ttest_1samp(s3.red_pct, 0); T.append(dict(study=3,test="One-sample t-test",outcome="per-farm pesticide reduction %",factor="mu0 = 0",statistic=t_.statistic,df=len(s3)-1,p_value=t_.pvalue,effect="mean reduction %",effect_size=s3.red_pct.mean()))
w_ = stats.wilcoxon(y0, y1); T.append(dict(study=3,test="Wilcoxon signed-rank (paired)",outcome="predicted yield t/ha: actual vs scenario pesticide",factor="all farms",statistic=w_.statistic,df="",p_value=w_.pvalue,effect="median paired difference (t/ha)",effect_size=float(np.median(y1-y0))))
t_ = stats.ttest_1samp(s3.dy_pct, 0); T.append(dict(study=3,test="One-sample t-test",outcome="predicted yield change %",factor="mu0 = 0",statistic=t_.statistic,df=len(s3)-1,p_value=t_.pvalue,effect="mean change %",effect_size=s3.dy_pct.mean()))
grp = {k:g.pesticide_litre_per_ha.values for k,g in s3.groupby("obs_tier",observed=True)}; dn = stats.dunnett(grp["Moderate"], grp["High"], control=grp["Low"])
for lab,st,pv in zip(["Moderate vs Low","High vs Low"], dn.statistic, dn.pvalue):
    T.append(dict(study=3,test="Dunnett's test (control = Low risk)",outcome="current pesticide L/ha",factor=lab,statistic=st,df="",p_value=pv,effect="mean difference (L/ha)",effect_size=grp[lab.split()[0]].mean()-grp["Low"].mean()))
mw = stats.mannwhitneyu(grp["High"], grp["Low"]); T.append(dict(study=3,test="Mann-Whitney U",outcome="current pesticide L/ha",factor="High vs Low observed risk tertile",statistic=mw.statistic,df="",p_value=mw.pvalue,effect="rank-biserial r",effect_size=1-2*mw.statistic/(len(grp["High"])*len(grp["Low"]))))
rho,pr = stats.spearmanr(s3.pesticide_litre_per_ha, s3.disease_risk_score); T.append(dict(study=3,test="Spearman correlation",outcome="current pesticide L/ha",factor="disease_risk_score",statistic=rho,df="",p_value=pr,effect="rho",effect_size=rho))
# McNemar vs paper risk model: high-risk farms spared from cuts
tb = np.asarray(pd.qcut(o2b["oofr"]["Linear regression"],3,labels=False)==2); tn = np.asarray(s3.pred_tier=="High")
n01=int((~tb[hi] & tn[hi]).sum()); n10=int((tb[hi] & ~tn[hi]).sum()); from scipy.stats import binomtest
T.append(dict(study=3,test="Exact McNemar test",outcome="high-risk farms kept in high tier",factor="new vs paper risk model",statistic=n01,df="",p_value=binomtest(n01,n01+n10).pvalue,effect="discordant pairs (new only / paper only)",effect_size=n01/max(n10,1)))
T3 = pd.DataFrame(T); T3.to_csv("v2_table_study3_tests.csv", index=False); print(T3.round(5).to_string()); print("discordant", n01, n10)
sc = s3.groupby("pred_tier",observed=True).agg(farms=("red_pct","size"), cut_pct=("red_pct","mean"), actual_L_per_ha=("pesticide_litre_per_ha","mean"), scenario_L_per_ha=("P_scen","mean"),
      obs_risk_mean=("disease_risk_score","mean"), share_obs_high_risk=("disease_risk_score", lambda v:(v>=thr).mean()), pred_yield_change_pct=("dy_pct","mean"))
sc.loc["All"] = [len(s3), s3.red_pct.mean(), s3.pesticide_litre_per_ha.mean(), s3.P_scen.mean(), s3.disease_risk_score.mean(), hi.mean(), s3.dy_pct.mean()]
sc.round(4).to_csv("v2_table_study3_scenario.csv"); print(sc.round(4)); s3.assign(y0=y0,y1=y1).to_pickle(CACHE+"v2_study3.pkl")
print("all done", round(time.time()-t0),"s")

# ---- Redraw Figures 2-6 with the updated results
from figstyle import *  # plotting helpers (see figstyle.py)
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_curve
from PIL import Image
def chk(fig, name):
    f = render_check(fig, final_width_in=7.2, min_pt=7); print(name, {k:v for k,v in f.items() if v}, Image.open(name).size[0]/400); plt.close(fig)
apply_figure_style(sizes=(9,8,7))
FSO = ["Practice-only","Sensor-only","Sensor+Practice","Full"]; MO = ["RF","XGBoost","NeuralNet(MLP)"]
MCOL = {"RF":"#4C72B0","XGBoost":"#C44E52","NeuralNet(MLP)":"#55A868"}; MMK = {"RF":"o","XGBoost":"s","NeuralNet(MLP)":"^"}; MLAB = {"RF":"Random Forest","XGBoost":"XGBoost","NeuralNet(MLP)":"MLP neural net"}
rng = np.random.default_rng(1)
# ---------- Figure 2
fig, axs = plt.subplots(1,2, figsize=(7.2,3.0))
for ai,(col,ylab,title) in enumerate([("R2_within_crop","Within-crop R² (log yield)","Each input group adds within-crop signal"),("RMSE_tph","RMSE (t/ha)","Full model gives the lowest error")]):
    ax=axs[ai]
    for i,fs in enumerate(FSO):
        for j,m in enumerate(MO):
            v = cv[(cv.feature_set==fs)&(cv.model==m)][col].values; x = i + (j-1)*0.22
            ax.scatter(x+rng.uniform(-0.05,0.05,len(v)), v, s=8, color=MCOL[m], marker=MMK[m], alpha=0.55, lw=0, label=MLAB[m] if i==0 else None)
            ax.hlines(np.mean(v), x-0.09, x+0.09, color="black", lw=1.2, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Practice\nonly","Sensor\nonly","Sensor +\npractice","Full"]); ax.set_ylabel(ylab); ax.set_title(title)
    if col=="R2_within_crop": ax.axhline(0,color="#999999",lw=0.6,ls="--")
    ax.margins(x=0.05, y=0.08)
axs[0].legend(loc="center left", frameon=False, handletextpad=0.2, bbox_to_anchor=(0.0,0.62))
goodness_arrow(axs[1], "lower = better", loc="upper right")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout()
# Methods:
# 1. 74,987 records; log yield predicted with Random Forest, XGBoost and an MLP from four feature sets (crop is in all four).
# 2. Full = sensor + practice + AI-adoption score, mechanization index and farm size.
# 3. 5-fold cross-validation repeated twice (10 test folds, the same folds for every set); each point is one fold, black bar = mean of the 10 folds.
# 4. Within-crop R² compares squared error with the spread of log yield around the training crop means; RMSE is on t/ha after back-transformation.
fig.savefig("fig2_study1_model_comparison.png"); chk(fig,"fig2_study1_model_comparison.png")
# ---------- Figure 3
s1i = pd.read_csv("v2_study1_shap_importance.csv", index_col=0).iloc[:,0]; s2i = pd.read_csv("v2_study2_shap_importance.csv", index_col=0).iloc[:,0]
NICE = {"water_use_m3_per_ha":"Water use","climate_stress_index":"Climate stress index","iot_sensor_density_per_ha":"IoT sensor density","farm_type":"Farm type",
 "satellite_monitoring_score":"Satellite score (NDVI proxy)","avg_temperature_c":"Temperature","irrigation_type":"Irrigation type","drone_usage_hours_per_month":"Drone hours",
 "annual_rainfall_mm":"Rainfall","pesticide_litre_per_ha":"Pesticide","soil_moisture_percent":"Soil moisture","soil_type":"Soil type","fertilizer_kg_per_ha":"Fertilizer","crop":"Crop",
 "ai_adoption_score":"AI-adoption score","mechanization_index":"Mechanization index","farm_size_hectares":"Farm size"}
fig, axs = plt.subplots(1,2, figsize=(6.0,3.5)); fig.subplots_adjust(left=0.27, right=0.99, wspace=0.95, bottom=0.15, top=0.9)
for ax,s,xl,tt,drop in [(axs[0],s1i,"Mean |SHAP| (log yield)","Yield model (Full)","crop"),(axs[1],s2i,"Mean |SHAP| (disease-risk score)","Disease-risk model",None)]:
    a_ = (s.drop(drop) if drop else s).sort_values()
    ax.barh([NICE[i] for i in a_.index], a_.values, color=["#E07B39" if i=="satellite_monitoring_score" else ("#1F4E89" if i in ("ai_adoption_score","mechanization_index","farm_size_hectares") else "#8C8C8C") for i in a_.index], height=0.7)
    ax.set_xlabel(xl); ax.set_title(tt); ax.margins(x=0.05)
axs[0].text(0.98,0.04,f"Crop (not shown): {s1i['crop']:.2f}",transform=axs[0].transAxes,ha="right",fontsize=7,color="#444444")
panel_letter(axs[0],"a",dx=-0.8); panel_letter(axs[1],"b",dx=-0.8)
# Methods:
# 1. XGBoost refitted on all 74,987 records (a: Full yield model on log yield; b: disease-risk score model with AI adoption, mechanization and farm size added).
# 2. TreeSHAP values on a random sample of 3,000 records (seed 42); bars show mean absolute SHAP value per variable; one-hot columns summed per variable.
# 3. In a, crop's value is printed instead of drawn because it is about 35 times larger. Orange = satellite score (NDVI proxy); blue = the three added farm-management variables.
fig.savefig("fig3_shap_importance.png"); chk(fig,"fig3_shap_importance.png")
# ---------- Figure 4
w = pc.pivot(index="crop", columns="feature_set", values="R2_within_crop").sort_values("Full")
fig, axs = plt.subplots(1,2, figsize=(7.2,3.0), gridspec_kw=dict(width_ratios=[1,1.15]))
ax=axs[0]; yy=np.arange(len(w))
for fs,c,mk,lab in [("Practice-only","#9E9E9E","o","Practice only"),("Sensor+Practice","#7FA7D4","^","Sensor + practice"),("Full","#1F4E89","s","Full")]:
    ax.scatter(w[fs], yy, color=c, marker=mk, s=18, label=lab, zorder=3)
ax.hlines(yy, w.min(axis=1), w.max(axis=1), color="#CCCCCC", lw=0.8, zorder=1)
ax.axvline(0,color="#999999",lw=0.6,ls="--"); ax.set_yticks(yy); ax.set_yticklabels(w.index); ax.set_xlabel("Within-crop R² (log yield)"); ax.set_title("Gain holds for every crop"); ax.margins(x=0.08)
ax.legend(loc="center", frameon=True, facecolor="white", edgecolor="none", framealpha=1, handletextpad=0.2, bbox_to_anchor=(0.45,0.5))
ax=axs[1]; order = dat.groupby("farm_type").ly_c.median().sort_values().index.tolist()
vals = [100*(np.exp(dat.loc[dat.farm_type==f_,"ly_c"])-1) for f_ in order]
bp = ax.boxplot(vals, orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="black",lw=1.2))
for b_ in bp["boxes"]: b_.set(facecolor="#DCE9F5", edgecolor="#333333", lw=0.7)
ax.set_yticks(range(1,len(order)+1)); ax.set_yticklabels(order); ax.axvline(0,color="#999999",lw=0.6,ls="--"); ax.set_xlabel("Yield relative to crop mean (%)"); ax.set_title("Farm type shifts yield by <3%")
panel_letter(axs[0],"a",dx=-0.32); panel_letter(axs[1],"b",dx=-0.42); fig.tight_layout()
# Methods:
# 1. a: within-crop R² of XGBoost per crop, from out-of-fold predictions of the first 5-fold repeat (each record predicted once), for three feature sets.
# 2. b: log yield minus its crop mean, back-transformed to % above or below the crop mean, by farm type (74,987 records).
# 3. Boxes show median and interquartile range, whiskers 1.5 × IQR; outlying points are not drawn.
fig.savefig("fig4_per_crop_and_farm_type.png"); chk(fig,"fig4_per_crop_and_farm_type.png")
# ---------- Figure 5 (2 x 2)
fig, axs = plt.subplots(2,2, figsize=(7.2,5.4)); axs=axs.ravel()
for ai,(v,lab,title,cols_) in enumerate([("satellite_monitoring_score","Satellite score (NDVI proxy)","NDVI proxy is flat",["#E3F1E0","#A9D3A0","#4E9A47"]),
                                         ("climate_stress_index","Climate stress index","Climate stress rises",["#E3F1E0","#A9D3A0","#4E9A47"]),
                                         ("ai_adoption_score","AI-adoption score","AI adoption falls",["#DCE9F5","#9DBEDF","#1F4E89"])]):
    ax=axs[ai]; vv=[d.loc[d.risk_tier==t,v] for t in ["Low","Moderate","High"]]
    bp=ax.boxplot(vv, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="black",lw=1.2))
    for b_,c in zip(bp["boxes"],cols_): b_.set(facecolor=c, edgecolor="#333333", lw=0.7)
    ax.set_xticks([1,2,3]); ax.set_xticklabels(["Low","Moderate","High"]); ax.set_xlabel("Observed disease-risk tertile"); ax.set_ylabel(lab); ax.set_title(title)
ax=axs[3]
for n,lab,c,ls in [("Logistic regression","Logistic","#1F4E89","-"),("XGBoost","XGBoost","#C44E52","--"),("RF","RF","#4C72B0",":")]:
    fpr,tpr,_ = roc_curve(yc, oofp[n]); ax.plot(fpr,tpr,color=c,ls=ls,lw=1.2,label=f"{lab} {roc_auc_score(yc,oofp[n]):.3f}")
ax.plot([0,1],[0,1],color="#AAAAAA",lw=0.6,ls="--"); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.set_title("High-risk detection")
ax.legend(loc="lower right", frameon=False, fontsize=7, handlelength=1.4, title="AUC", title_fontsize=7, borderaxespad=0.0, bbox_to_anchor=(1.02,0.0)); ax.set_aspect("equal")
for i,l in enumerate("abcd"): panel_letter(axs[i], l, dx=-0.25)
fig.tight_layout()
# Methods:
# 1. a-c: 74,987 records split into tertiles of the observed disease-risk score; boxes show median and IQR, whiskers 1.5 × IQR, outliers not drawn.
# 2. d: ROC curves from 5-fold stratified out-of-fold probabilities for high risk (score at or above its 75th percentile, 39.32); legend gives pooled out-of-fold AUC.
# 3. Classifier inputs: satellite score, temperature, rainfall, soil moisture, climate stress, AI adoption, mechanization, farm size, crop and irrigation type.
fig.savefig("fig5_study2_disease_risk.png"); chk(fig,"fig5_study2_disease_risk.png")
# ---------- Figure 6
fig, axs = plt.subplots(1,3, figsize=(7.2,2.7))
ax=axs[0]; vv=[s3.loc[s3.obs_tier==t,"pesticide_litre_per_ha"] for t in ["Low","Moderate","High"]]
bp=ax.boxplot(vv, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="black",lw=1.2))
for b_,c in zip(bp["boxes"],["#F7EBD9","#EBC48F","#C98A2E"]): b_.set(facecolor=c, edgecolor="#333333", lw=0.7)
ax.set_xticks([1,2,3]); ax.set_xticklabels(["Low","Moderate","High"]); ax.set_xlabel("Observed disease-risk tertile"); ax.set_ylabel("Current pesticide (L/ha)"); ax.set_title("Spraying ignores risk")
ax=axs[1]; scx = sc.loc[["Low","Moderate","High"]]; x=np.arange(3)
ax.bar(x-0.19, scx.actual_L_per_ha, 0.36, color="#BBBBBB", label="Current"); ax.bar(x+0.19, scx.scenario_L_per_ha, 0.36, color="#C98A2E", label="Risk-tiered")
for i,(a_,s_) in enumerate(zip(scx.actual_L_per_ha, scx.scenario_L_per_ha)):
    if a_!=s_: ax.text(i+0.19, s_+0.08, f"−{100*(1-s_/a_):.0f}%", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(["Low","Moderate","High"]); ax.set_xlabel("Predicted risk tier"); ax.set_ylabel("Mean pesticide (L/ha)"); ax.set_title("15% less in total"); ax.legend(loc="upper left", frameon=False); ax.set_ylim(0,3.4)
ax=axs[2]; ax.hist(s3.dy_pct.clip(-3,3), bins=np.linspace(-3,3,61), color="#7F7F7F"); ax.set_yscale("log"); ax.axvline(0,color="black",lw=0.6)
ax.set_xlabel("Predicted yield change (%)"); ax.set_ylabel("Farms"); ax.set_title("Yield essentially unchanged"); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:.0f}k" if v>=1000 else f"{v:.0f}"))
for i,l in enumerate("abc"): panel_letter(axs[i], l, dx=-0.3)
fig.tight_layout()
# Methods:
# 1. a: current pesticide use of 74,987 records by observed disease-risk tertile; boxes show median and IQR, whiskers 1.5 × IQR, outliers not drawn.
# 2. b: records split into tertiles of out-of-fold predicted disease risk (linear regression with AI adoption, mechanization and farm size); low tier cut 30%, moderate 15%, high 0%; bars are tier means.
# 3. c: yield re-predicted by the Full XGBoost yield model with scenario pesticide, all else unchanged; % change per farm, clipped to ±3% (0.12% of farms fall outside and sit in the end bins), log-scaled counts.
fig.savefig("fig6_study3_pesticide.png"); chk(fig,"fig6_study3_pesticide.png")

# ---- Move the legends of Figures 2 and 4 below the panels so they cover no data
apply_figure_style(sizes=(9,8,7)); rng = np.random.default_rng(1)
fig, axs = plt.subplots(1,2, figsize=(7.2,3.2))
for ai,(col,ylab,title) in enumerate([("R2_within_crop","Within-crop R² (log yield)","Each input group adds within-crop signal"),("RMSE_tph","RMSE (t/ha)","Full model gives the lowest error")]):
    ax=axs[ai]
    for i,fs in enumerate(FSO):
        for j,m in enumerate(MO):
            v = cv[(cv.feature_set==fs)&(cv.model==m)][col].values; x = i + (j-1)*0.22
            ax.scatter(x+rng.uniform(-0.05,0.05,len(v)), v, s=8, color=MCOL[m], marker=MMK[m], alpha=0.55, lw=0, label=MLAB[m] if (i==0 and ai==0) else None)
            ax.hlines(np.mean(v), x-0.09, x+0.09, color="black", lw=1.2, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Practice\nonly","Sensor\nonly","Sensor +\npractice","Full"]); ax.set_ylabel(ylab); ax.set_title(title)
    if col=="R2_within_crop": ax.axhline(0,color="#999999",lw=0.6,ls="--")
    ax.margins(x=0.05, y=0.08)
fig.legend(loc="lower center", ncol=3, frameon=False, handletextpad=0.2, bbox_to_anchor=(0.5,0.0), markerscale=1.5)
goodness_arrow(axs[1], "lower = better", loc="upper right")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(rect=(0,0.07,1,1))
# Methods:
# 1. 74,987 records; log yield predicted with Random Forest, XGBoost and an MLP from four feature sets (crop is in all four).
# 2. Full = sensor + practice + AI-adoption score, mechanization index and farm size.
# 3. 5-fold cross-validation repeated twice (10 test folds, the same folds for every set); each point is one fold, black bar = mean of the 10 folds.
# 4. Within-crop R² compares squared error with the spread of log yield around the training crop means; RMSE is on t/ha after back-transformation.
fig.savefig("fig2_study1_model_comparison.png"); chk(fig,"fig2_study1_model_comparison.png")
fig, axs = plt.subplots(1,2, figsize=(7.2,3.25), gridspec_kw=dict(width_ratios=[1,1.15]))
ax=axs[0]; yy=np.arange(len(w))
for fs,c,mk,lab in [("Practice-only","#9E9E9E","o","Practice only"),("Sensor+Practice","#7FA7D4","^","Sensor + practice"),("Full","#1F4E89","s","Full")]:
    ax.scatter(w[fs], yy, color=c, marker=mk, s=18, label=lab, zorder=3)
ax.hlines(yy, w.min(axis=1), w.max(axis=1), color="#CCCCCC", lw=0.8, zorder=1)
ax.axvline(0,color="#999999",lw=0.6,ls="--"); ax.set_yticks(yy); ax.set_yticklabels(w.index); ax.set_xlabel("Within-crop R² (log yield)"); ax.set_title("Gain holds for every crop"); ax.margins(x=0.08)
ax.legend(loc="upper center", ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.6, bbox_to_anchor=(0.45,-0.2), fontsize=7)
ax=axs[1]
bp = ax.boxplot(vals, orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="black",lw=1.2))
for b_ in bp["boxes"]: b_.set(facecolor="#DCE9F5", edgecolor="#333333", lw=0.7)
ax.set_yticks(range(1,len(order)+1)); ax.set_yticklabels(order); ax.axvline(0,color="#999999",lw=0.6,ls="--"); ax.set_xlabel("Yield relative to crop mean (%)"); ax.set_title("Farm type shifts yield by <3%")
panel_letter(axs[0],"a",dx=-0.32); panel_letter(axs[1],"b",dx=-0.42); fig.tight_layout()
# Methods:
# 1. a: within-crop R² of XGBoost per crop, from out-of-fold predictions of the first 5-fold repeat (each record predicted once), for three feature sets.
# 2. b: log yield minus its crop mean, back-transformed to % above or below the crop mean, by farm type (74,987 records).
# 3. Boxes show median and interquartile range, whiskers 1.5 × IQR; outlying points are not drawn.
fig.savefig("fig4_per_crop_and_farm_type.png"); chk(fig,"fig4_per_crop_and_farm_type.png")

# ---- Update the Figure 1 workflow text to match the revised analysis
from matplotlib.patches import FancyBboxPatch
apply_figure_style(sizes=(9,8,7))
fig, ax = plt.subplots(figsize=(7.2, 5.0)); ax.set_xlim(0,100); ax.set_ylim(0,70); ax.axis("off")
def box(x,y,w,h,text,fc,fs=7,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.0",fc=fc,ec="#333333",lw=0.8))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",linespacing=1.3)
def arrow(x0,y0,x1,y1): ax.annotate("",xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle="-|>",lw=0.9,color="#444444"))
box(1,59,98,9,"Dataset: 75,000 farm records (years 2020–2050, simulated/projected) + engineered-feature file\nCleaning: leakage columns removed; z > 4 yield outliers dropped;\nassumption checks (Shapiro–Wilk normality, Brown–Forsythe/Levene variance)","#EEEEEE",fs=7)
W=31; xs=[1,34.5,68]
titles=["Study 1\nYield prediction","Study 2\nDisease-risk prediction\n(NDVI proxy: satellite score)","Study 3\nPesticide reduction"]
fills=["#DCE9F5","#E3F1E0","#F7EBD9"]
ml=["RF, XGBoost, MLP\n4 feature sets incl. AI adoption,\nmechanization, farm size\n5×2 repeated cross-validation\nSHAP; engineered-feature ablation",
    "XGBoost, RF,\nlinear / logistic regression\nrisk score and high-risk class\n5-fold cross-validation\nSHAP; engineered-feature ablation",
    "Risk-tiered spraying scenario\nlow −30%, moderate −15%,\nhigh unchanged\ntiers from Study 2 model;\nyield re-predicted (Study 1)"]
st=["Friedman test\nWilcoxon signed-rank\n(Bonferroni)\nANCOVA\nKruskal–Wallis; Spearman",
    "Kruskal–Wallis; Spearman\nANOVA + Tukey HSD\nMANOVA (Pillai trace)\nChi-square; paired t-test",
    "Wilcoxon signed-rank\none-sample t-test\nDunnett; Mann–Whitney U\nexact McNemar"]
for x,t,f_,m,s_ in zip(xs,titles,fills,ml,st):
    box(x,45,W,10,t,f_,fs=8,bold=True)
    ax.text(x+W-0.5,41.3,"Machine learning",fontsize=7,color="#555555",ha="right")
    box(x,24,W,16,m,"white")
    ax.text(x+W-0.5,20.3,"Statistical tests",fontsize=7,color="#555555",ha="right")
    box(x,3,W,16,s_,"white")
    arrow(x+W/2,58.7,x+W/2,55.3); arrow(x+W/2,44.7,x+W/2,40.3); arrow(x+W/2,23.7,x+W/2,19.3)
# Methods:
# 1. Schematic only: no data are plotted; boxes list the cleaning steps, models and statistical tests used in Studies 1–3.
# 2. Study 3 takes its risk tiers from the Study 2 model and re-predicts yield with the Study 1 model, as stated in its box.
fig.savefig("fig1_framework.png"); chk(fig, "fig1_framework.png")

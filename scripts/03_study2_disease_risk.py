"""Study 2: disease-risk regression and high-risk classification, then the statistical tests.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Study 2: disease-risk regression and high-risk classification with 5-fold CV
import numpy as np, pandas as pd, os, pickle, time
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score, r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor, XGBClassifier
C = WORK+"/.cache/"
d = pd.read_pickle(C+"clean.pkl")
CAT2 = ["crop","irrigation_type"]; NUM2 = ["satellite_monitoring_score","avg_temperature_c","annual_rainfall_mm","soil_moisture_percent","climate_stress_index"]
X = d[CAT2+NUM2]; yr = d.disease_risk_score.values
thr = np.percentile(yr, 75); yc = (yr>=thr).astype(int)
print("high-risk threshold (75th pct) =", round(thr,2), "positives", yc.sum())
def ct(): return ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT2),("n",StandardScaler(),NUM2)])
regs = {"XGBoost": lambda: XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42),
        "RF": lambda: RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.5, n_jobs=2, random_state=42),
        "Linear regression": lambda: LinearRegression()}
clfs = {"XGBoost": lambda: XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42, eval_metric="logloss"),
        "RF": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=10, max_features=0.5, n_jobs=2, random_state=42),
        "Logistic regression": lambda: LogisticRegression(max_iter=2000)}
rows=[]; oofr={}; oofp={}
for k,(tr,te) in enumerate(KFold(5, shuffle=True, random_state=42).split(X)):
    for n,f in regs.items():
        p = make_pipeline(ct(), f()).fit(X.iloc[tr], yr[tr]).predict(X.iloc[te]); oofr.setdefault(n,np.zeros(len(d)))[te]=p
        rows.append(dict(task="regression", model=n, fold=k, R2=r2_score(yr[te],p), RMSE=mean_squared_error(yr[te],p)**0.5, MAE=mean_absolute_error(yr[te],p)))
for k,(tr,te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X,yc)):
    for n,f in clfs.items():
        pr = make_pipeline(ct(), f()).fit(X.iloc[tr], yc[tr]).predict_proba(X.iloc[te])[:,1]; oofp.setdefault(n,np.zeros(len(d)))[te]=pr
        # threshold at the positive rate's matching cut-off would leak; use 0.5 and the base-rate threshold 0.25 both
        yh = (pr>=0.5).astype(int); yh2=(pr>=0.25).astype(int)
        rows.append(dict(task="classification", model=n, fold=k, AUC=roc_auc_score(yc[te],pr), Accuracy=accuracy_score(yc[te],yh), F1=f1_score(yc[te],yh), F1_at_0_25=f1_score(yc[te],yh2),
                         Precision_at_0_25=precision_score(yc[te],yh2), Recall_at_0_25=recall_score(yc[te],yh2)))
    print("clf fold",k,flush=True)
cv2 = pd.DataFrame(rows); cv2.to_csv("study2_cv_fold_metrics.csv", index=False)
pickle.dump(dict(oofr=oofr,oofp=oofp,thr=thr), open(C+"study2_oof.pkl","wb"))
s = cv2.groupby(["task","model"]).agg(["mean","std"]).drop(columns="fold").dropna(axis=1,how="all").round(4)
s.columns=[f"{a}_{b}" for a,b in s.columns]; s.to_csv("table6_study2_model_performance.csv"); print(s.T.to_string())
print("majority-class accuracy", round(1-yc.mean(),4))

# ---- Study 2: statistical tests (rerun after a name clash)
import numpy as np, pandas as pd, os, pickle
from scipy import stats
import scikit_posthocs as sp
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import statsmodels.formula.api as smf, statsmodels.api as sm
CACHE = WORK+"/.cache/"
d = pd.read_pickle(CACHE+"clean.pkl"); o2 = pickle.load(open(CACHE+"study2_oof.pkl","rb"))
d["risk_tier"] = pd.qcut(d.disease_risk_score, 3, labels=["Low","Moderate","High"])
thr = o2["thr"]; d["high_risk"] = (d.disease_risk_score>=thr).astype(int)
R=[]
def eps2(H,n): return H/((n**2-1)/(n+1))
H,p = stats.kruskal(*[g.satellite_monitoring_score for _,g in d.groupby("risk_tier",observed=True)])
R.append(dict(study=2,test="Kruskal-Wallis",outcome="satellite_monitoring_score",factor="observed risk tertile",statistic=H,df=2,p_value=p,effect="epsilon^2",effect_size=eps2(H,len(d))))
H,p = stats.kruskal(*[g.climate_stress_index for _,g in d.groupby("risk_tier",observed=True)])
R.append(dict(study=2,test="Kruskal-Wallis",outcome="climate_stress_index",factor="observed risk tertile",statistic=H,df=2,p_value=p,effect="epsilon^2",effect_size=eps2(H,len(d))))
print(d.groupby("risk_tier",observed=True)[["satellite_monitoring_score","climate_stress_index"]].median().round(2))
sp.posthoc_dunn(d, val_col="climate_stress_index", group_col="risk_tier", p_adjust="bonferroni").to_csv("study2_dunn_climate_stress_by_risk_tertile.csv")
rho,pr = stats.spearmanr(d.satellite_monitoring_score, d.disease_risk_score)
R.append(dict(study=2,test="Spearman correlation",outcome="disease_risk_score",factor="satellite_monitoring_score",statistic=rho,df="",p_value=pr,effect="rho",effect_size=rho))
rho,pr = stats.spearmanr(d.climate_stress_index, d.disease_risk_score)
R.append(dict(study=2,test="Spearman correlation",outcome="disease_risk_score",factor="climate_stress_index",statistic=rho,df="",p_value=pr,effect="rho",effect_size=rho))
for g in ["crop","irrigation_type"]:
    mod = smf.ols(f"disease_risk_score ~ C({g})", d).fit(); a = sm.stats.anova_lm(mod, typ=2)
    F,pa = a.F.iloc[0], a["PR(>F)"].iloc[0]; eta = a.sum_sq.iloc[0]/a.sum_sq.sum()
    R.append(dict(study=2,test="One-way ANOVA",outcome="disease_risk_score",factor=g,statistic=F,df=f"{int(a.df.iloc[0])},{int(a.df.iloc[1])}",p_value=pa,effect="eta^2",effect_size=eta))
    tk = pairwise_tukeyhsd(d.disease_risk_score, d[g]); tdf = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0])
    tdf.to_csv(f"study2_tukey_disease_risk_by_{g}.csv", index=False); print(g, "Tukey significant pairs", int(tdf.reject.sum()), "of", len(tdf))
    print(d.groupby(g).disease_risk_score.mean().round(2).to_dict())
mv = MANOVA.from_formula("satellite_monitoring_score + soil_moisture_percent + avg_temperature_c ~ C(risk_tier)", d).mv_test()
pil = mv.results["C(risk_tier)"]["stat"].loc["Pillai's trace"]; print(mv.results["C(risk_tier)"]["stat"])
R.append(dict(study=2,test="MANOVA (Pillai's trace)",outcome="satellite score + soil moisture + temperature",factor="observed risk tertile",statistic=float(pil["F Value"]),df=f"{float(pil['Num DF']):.0f},{float(pil['Den DF']):.0f}",p_value=float(pil["Pr > F"]),effect="Pillai's trace",effect_size=float(pil["Value"])))
print(d.groupby("risk_tier",observed=True)[["soil_moisture_percent","avg_temperature_c"]].mean().round(2))
for g in ["crop","irrigation_type","farm_type"]:
    tab = pd.crosstab(d[g], d.high_risk); chi,pc,dof,exp = stats.chi2_contingency(tab)
    V = np.sqrt(chi/(tab.values.sum()*(min(tab.shape)-1)))
    R.append(dict(study=2,test="Chi-square test of independence",outcome="high risk (top 25%)",factor=g,statistic=chi,df=dof,p_value=pc,effect="Cramer's V",effect_size=V))
    print(g, "min expected", round(exp.min(),1), (tab[1]/tab.sum(1)).round(3).to_dict())
f2 = pd.read_csv("study2_cv_fold_metrics.csv")
for task,met in [("regression","R2"),("classification","AUC")]:
    w = f2[f2.task==task].pivot(index="fold",columns="model",values=met)
    fr = stats.friedmanchisquare(*[w[c] for c in w])
    R.append(dict(study=2,test="Friedman",outcome=f"fold {met} ({task})",factor="model (3)",statistic=fr.statistic,df=2,p_value=fr.pvalue,effect="Kendall's W",effect_size=fr.statistic/(len(w)*2)))
T2 = pd.DataFrame(R); T2.to_csv("table8_study2_statistical_tests.csv", index=False)
pd.set_option("display.width",250); print(T2.to_string())
d[["risk_tier","high_risk"]].to_pickle(CACHE+"study2_tiers.pkl")

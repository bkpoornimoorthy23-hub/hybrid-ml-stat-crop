"""Study 1 per-crop metrics, SHAP and tests; Study 3 pesticide scenario (original feature set).

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Study 1: per-crop metrics, SHAP and statistical tests
import pickle, shap, scikit_posthocs as sp
from scipy import stats
import statsmodels.formula.api as smf, statsmodels.api as sm
CACHE = WORK+"/.cache/"
if 'dat' not in globals(): dat = pd.read_pickle(CACHE+"clean.pkl")
oof = pickle.load(open(CACHE+"study1_oof.pkl","rb"))
# per-crop metrics, repeat 1 out-of-fold predictions, XGBoost
rows=[]
for fs in ["Practice-only","Sensor-only","Sensor+Practice"]:
    p = oof[("XGBoost",fs)]
    for c,g in dat.groupby("crop"):
        yt, yp = g.yield_ton_per_ha.values, np.exp(p[g.index])
        ylog = g.log_yield.values
        rows.append(dict(crop=c, feature_set=fs, n=len(g), mean_yield_tph=yt.mean(), RMSE_tph=np.sqrt(((yt-yp)**2).mean()), MAE_tph=np.abs(yt-yp).mean(),
                         MAPE_pct=100*np.mean(np.abs(yt-yp)/yt), R2_within_crop=1-((ylog-p[g.index])**2).sum()/((ylog-ylog.mean())**2).sum()))
pc = pd.DataFrame(rows); pc.to_csv("table5_study1_per_crop_metrics.csv", index=False)
print(pc[pc.feature_set=="Sensor+Practice"].round(3).to_string())
print(pc.pivot(index="crop",columns="feature_set",values="R2_within_crop").round(3))
# SHAP for XGBoost Sensor+Practice on all rows
cat,num = FS["Sensor+Practice"]
pipe = make_model("XGBoost",cat,num).fit(dat[cat+num], y)
ctf, xgbm = pipe[0], pipe[1]
idx = np.random.default_rng(42).choice(len(dat), 3000, replace=False)
Xs = ctf.transform(dat[cat+num].iloc[idx]); names=[n.split("__")[1] for n in ctf.get_feature_names_out()]
sv = shap.TreeExplainer(xgbm).shap_values(Xs)
par = {n:(next((c for c in cat if n.startswith(c+"_")), n)) for n in names}
impg = pd.Series(np.abs(sv).mean(0), index=names).groupby(par).sum().sort_values(ascending=False)
impg.round(4).rename("mean_abs_SHAP_log_yield").to_csv("table5b_study1_shap_importance.csv"); print(impg.round(4))
# raw (unscaled) feature values for the beeswarm
Xraw = dat[num].iloc[idx].reset_index(drop=True)
pickle.dump(dict(sv=sv, names=names, Xraw=Xraw, idx=idx), open(CACHE+"study1_shap.pkl","wb"))
# ---- statistical tests
cv = pd.read_csv("study1_cv_fold_metrics.csv"); T=[]
def friedman_block(sub, col, label):
    w = sub.pivot(index="fold", columns=label, values=col); fr = stats.friedmanchisquare(*[w[c] for c in w])
    out=[dict(study=1,test="Friedman",outcome=f"fold {col}",factor=f"{label}: "+", ".join(w.columns),statistic=fr.statistic,df=w.shape[1]-1,p_value=fr.pvalue,effect="Kendall's W",effect_size=fr.statistic/(len(w)*(w.shape[1]-1)))]
    cols=list(w.columns); k=len(cols)*(len(cols)-1)/2
    for i in range(len(cols)):
        for j in range(i+1,len(cols)):
            r = stats.wilcoxon(w[cols[i]], w[cols[j]])
            out.append(dict(study=1,test="Wilcoxon signed-rank (Bonferroni)",outcome=f"fold {col}",factor=f"{cols[i]} vs {cols[j]}",statistic=r.statistic,df="",p_value=min(1,r.pvalue*k),effect="median difference",effect_size=float(np.median(w[cols[i]]-w[cols[j]]))))
    return out
T += friedman_block(cv[cv.feature_set=="Sensor+Practice"], "R2_within_crop", "model")
T += friedman_block(cv[cv.feature_set=="Sensor+Practice"], "RMSE_tph", "model")
T += friedman_block(cv[cv.model=="XGBoost"], "R2_within_crop", "feature_set")
T += friedman_block(cv[cv.model=="XGBoost"], "RMSE_tph", "feature_set")
# ANCOVA
mod = smf.ols("log_yield ~ C(farm_type) + C(crop) + soil_moisture_percent + annual_rainfall_mm + avg_temperature_c", dat).fit()
a = sm.stats.anova_lm(mod, typ=2); ssr = a.loc["Residual","sum_sq"]
for term in a.index[:-1]:
    T.append(dict(study=1,test="ANCOVA (Type II)",outcome="log yield",factor=term,statistic=a.loc[term,"F"],df=f"{int(a.loc[term,'df'])},{int(a.loc['Residual','df'])}",p_value=a.loc[term,"PR(>F)"],effect="partial eta^2",effect_size=a.loc[term,"sum_sq"]/(a.loc[term,"sum_sq"]+ssr)))
print(a)
adj = mod.params.filter(like="farm_type"); print("farm_type adjusted coefs (log, vs Greenhouse):", adj.round(4).to_dict())
# Kruskal-Wallis on crop-centred log yield across farm types
dat["ly_c"] = dat.log_yield - dat.groupby("crop").log_yield.transform("mean")
H,p = stats.kruskal(*[g.ly_c for _,g in dat.groupby("farm_type")])
T.append(dict(study=1,test="Kruskal-Wallis",outcome="crop-centred log yield",factor="farm_type",statistic=H,df=dat.farm_type.nunique()-1,p_value=p,effect="epsilon^2",effect_size=H/((len(dat)**2-1)/(len(dat)+1))))
dn = sp.posthoc_dunn(dat, val_col="ly_c", group_col="farm_type", p_adjust="bonferroni"); dn.round(5).to_csv("study1_dunn_farm_type.csv"); print(dn.round(4))
med = dat.groupby("farm_type").ly_c.median().sort_values(); print("median crop-centred log yield:", med.round(4).to_dict(), "as % :", ((np.exp(med)-1)*100).round(2).to_dict())
T1 = pd.DataFrame(T); T1.to_csv("table9_study1_statistical_tests.csv", index=False); pd.set_option("display.width",250); print(T1.to_string())

# ---- Study 3: risk-tiered pesticide reduction scenario and its statistical tests
o2 = pickle.load(open(CACHE+"study2_oof.pkl","rb"))
s3 = dat[["crop","pesticide_litre_per_ha","disease_risk_score","yield_ton_per_ha"]].copy()
s3["pred_risk"] = o2["oofr"]["Linear regression"]
s3["pred_tier"] = pd.qcut(s3.pred_risk, 3, labels=["Low","Moderate","High"])
s3["obs_tier"] = pd.qcut(s3.disease_risk_score, 3, labels=["Low","Moderate","High"])
cut = s3.pred_tier.map({"Low":0.30,"Moderate":0.15,"High":0.0}).astype(float)
s3["P_scen"] = s3.pesticide_litre_per_ha*(1-cut); s3["red_pct"] = 100*cut
tot_red = 100*(1 - s3.P_scen.sum()/s3.pesticide_litre_per_ha.sum())
print("total pesticide reduction %:", round(tot_red,3), " mean per-farm reduction %:", round(s3.red_pct.mean(),3))
# yield re-prediction with the Study 1 XGBoost (Sensor+Practice) model
X0 = dat[cat+num].copy(); X1 = X0.copy(); X1["pesticide_litre_per_ha"] = s3.P_scen.values
y0 = np.exp(pipe.predict(X0)); y1 = np.exp(pipe.predict(X1)); s3["dy_pct"] = 100*(y1-y0)/y0
print("predicted yield change %: mean", round(s3.dy_pct.mean(),4), "median", round(s3.dy_pct.median(),4), "5th/95th pct", np.percentile(s3.dy_pct,[5,95]).round(3))
print(s3.groupby("pred_tier",observed=True).dy_pct.agg(["mean","median"]).round(4))
# targeting quality: confusion of predicted vs observed tiers
ct3 = pd.crosstab(s3.pred_tier, s3.obs_tier, normalize="index").round(4); print(ct3)
hi = s3.disease_risk_score >= o2["thr"]
share_hi_cut = (cut[hi]>0).mean()
# compare with a uniform cut that removes the same total volume
u = tot_red/100; removed_targeted = (s3.pesticide_litre_per_ha*cut); removed_uniform = s3.pesticide_litre_per_ha*u
frac_from_hi_t = removed_targeted[hi].sum()/removed_targeted.sum(); frac_from_hi_u = removed_uniform[hi].sum()/removed_uniform.sum()
print("share of observed high-risk farms receiving a cut", round(share_hi_cut,4), "| share of removed volume taken from observed high-risk farms: targeted", round(frac_from_hi_t,4), "uniform", round(frac_from_hi_u,4))
T=[]
w = stats.wilcoxon(s3.pesticide_litre_per_ha, s3.P_scen)
T.append(dict(study=3,test="Wilcoxon signed-rank (paired)",outcome="pesticide L/ha: actual vs scenario",factor="all farms",statistic=w.statistic,df="",p_value=w.pvalue,effect="median paired difference (L/ha)",effect_size=float(np.median(s3.pesticide_litre_per_ha-s3.P_scen))))
t = stats.ttest_1samp(s3.red_pct, 0)
T.append(dict(study=3,test="One-sample t-test",outcome="per-farm pesticide reduction %",factor="mu0 = 0",statistic=t.statistic,df=len(s3)-1,p_value=t.pvalue,effect="mean reduction %",effect_size=s3.red_pct.mean()))
w = stats.wilcoxon(y0, y1)
T.append(dict(study=3,test="Wilcoxon signed-rank (paired)",outcome="predicted yield t/ha: actual vs scenario pesticide",factor="all farms",statistic=w.statistic,df="",p_value=w.pvalue,effect="median paired difference (t/ha)",effect_size=float(np.median(y1-y0))))
t = stats.ttest_1samp(s3.dy_pct, 0)
T.append(dict(study=3,test="One-sample t-test",outcome="predicted yield change %",factor="mu0 = 0",statistic=t.statistic,df=len(s3)-1,p_value=t.pvalue,effect="mean change %",effect_size=s3.dy_pct.mean()))
grp = {k:g.pesticide_litre_per_ha.values for k,g in s3.groupby("obs_tier",observed=True)}
dn = stats.dunnett(grp["Moderate"], grp["High"], control=grp["Low"])
for lab,st,pv in zip(["Moderate vs Low","High vs Low"], dn.statistic, dn.pvalue):
    T.append(dict(study=3,test="Dunnett's test (control = Low risk)",outcome="current pesticide L/ha",factor=lab,statistic=st,df="",p_value=pv,effect="mean difference (L/ha)",effect_size=grp[lab.split()[0]].mean()-grp["Low"].mean()))
mw = stats.mannwhitneyu(grp["High"], grp["Low"])
T.append(dict(study=3,test="Mann-Whitney U",outcome="current pesticide L/ha",factor="High vs Low observed risk tertile",statistic=mw.statistic,df="",p_value=mw.pvalue,effect="rank-biserial r",effect_size=1-2*mw.statistic/(len(grp["High"])*len(grp["Low"]))))
rho,pr = stats.spearmanr(s3.pesticide_litre_per_ha, s3.disease_risk_score)
T.append(dict(study=3,test="Spearman correlation",outcome="current pesticide L/ha",factor="disease_risk_score",statistic=rho,df="",p_value=pr,effect="rho",effect_size=rho))
print({k:round(v.mean(),3) for k,v in grp.items()})
T3 = pd.DataFrame(T); T3.to_csv("table10_study3_statistical_tests.csv", index=False); print(T3.to_string())
sc = s3.groupby("pred_tier",observed=True).agg(farms=("red_pct","size"), cut_pct=("red_pct","mean"), actual_L_per_ha=("pesticide_litre_per_ha","mean"), scenario_L_per_ha=("P_scen","mean"),
      obs_risk_mean=("disease_risk_score","mean"), share_obs_high_risk=("disease_risk_score", lambda v:(v>=o2["thr"]).mean()), pred_yield_change_pct=("dy_pct","mean")).round(4)
sc.loc["All"] = [len(s3), s3.red_pct.mean(), s3.pesticide_litre_per_ha.mean(), s3.P_scen.mean(), s3.disease_risk_score.mean(), hi.mean(), s3.dy_pct.mean()]
sc.round(4).to_csv("table11_study3_scenario_summary.csv"); print(sc.round(4))
s3.assign(y0=y0,y1=y1).to_pickle(CACHE+"study3.pkl")
pd.Series(dict(total_reduction_pct=tot_red, share_high_risk_farms_cut=share_hi_cut, removed_from_high_risk_targeted=frac_from_hi_t, removed_from_high_risk_uniform=frac_from_hi_u)).round(4).to_csv("study3_targeting_summary.csv")

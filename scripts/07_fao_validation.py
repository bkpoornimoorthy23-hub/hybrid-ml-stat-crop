"""External validation on FAO-based data: random, leave-country-out and temporal schemes; Figure 8.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Inspect and clean the real FAO/World Bank yield dataset (remove duplicate country-crop-year rows)
import pandas as pd, numpy as np, os, shutil
E = WORK+"/.cache/ext/"
shutil.rmtree(E+"cyb", ignore_errors=True)
r = pd.read_csv(E+"cyp/yield_df.csv"); print(r.shape); print(r.columns.tolist()); print(r.head(3))
r = r.drop(columns=[c for c in r.columns if c.startswith("Unnamed")])
print("dup key rows:", r.duplicated(["Area","Item","Year"]).sum(), "| exact dup rows:", r.duplicated().sum())
print(r.groupby(["Area","Item","Year"]).avg_temp.nunique().describe())
g = r.groupby(["Area","Item","Year"], as_index=False).agg(yield_hg_ha=("hg/ha_yield","first"), n_y=("hg/ha_yield","nunique"), rain=("average_rain_fall_mm_per_year","first"), n_r=("average_rain_fall_mm_per_year","nunique"),
                                                         pest=("pesticides_tonnes","first"), n_p=("pesticides_tonnes","nunique"), temp=("avg_temp","mean"))
print("keys with >1 yield/rain/pest values:", (g.n_y>1).sum(), (g.n_r>1).sum(), (g.n_p>1).sum())
g["yield_t_ha"] = g.yield_hg_ha/10000
print(g.shape, "countries", g.Area.nunique(), "crops", g.Item.nunique(), "years", g.Year.min(), g.Year.max())
print(g.groupby("Item").yield_t_ha.agg(["count","mean","median"]).round(2))
print(g[["rain","pest","temp","yield_t_ha"]].describe().round(2))
print("rain varies within country across years? share of countries:", (g.groupby("Area").rain.nunique()>1).mean())
g.drop(columns=["n_y","n_r","n_p"]).to_csv(E+"fao_clean.csv", index=False)

# ---- Validation study on real FAO/World Bank data: 3 models x 4 feature sets under random, leave-country-out and temporal validation, with SHAP
import numpy as np, pandas as pd, os, pickle, time
from scipy import stats
from sklearn.model_selection import RepeatedKFold, GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
import shap
E = WORK+"/.cache/ext/"
fd = pd.read_csv(E+"fao_clean.csv"); n0=len(fd); fd = fd[fd.yield_t_ha>0].reset_index(drop=True)
fd["log_yield"]=np.log(fd.yield_t_ha); fd["log_pest"]=np.log1p(fd.pest); print("rows", len(fd), "dropped zero-yield", n0-len(fd))
FS = {"Crop only":(["Item"],[]), "Crop + country":(["Item","Area"],[]), "Crop + climate + inputs":(["Item"],["temp","rain","log_pest","Year"]), "Full":(["Item","Area"],["temp","rain","log_pest","Year"])}
def mk(name, cat, num):
    tr_=[("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat)]+([("n",StandardScaler(),num)] if num else [])
    m = {"RF": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, n_jobs=2, random_state=42),
         "XGBoost": lambda: XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42),
         "NeuralNet(MLP)": lambda: MLPRegressor(hidden_layer_sizes=(64,32), alpha=1e-3, early_stopping=True, max_iter=400, random_state=42)}[name]()
    return make_pipeline(ColumnTransformer(tr_), m)
y = fd.log_yield.values
schemes = {"Random 5-fold x2": list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=42).split(fd))}
gk=[]
for rs in [42, 7]:
    gk += list(GroupKFold(n_splits=5, shuffle=True, random_state=rs).split(fd, groups=fd.Area))
schemes["Leave-country-out 5-fold x2"] = gk
tr_idx = np.where(fd.Year<=2008)[0]; te_idx = np.where(fd.Year>2008)[0]; schemes["Temporal (train 1990-2008, test 2009-2013)"] = [(tr_idx, te_idx)]
rows=[]; t0=time.time()
for sch, folds in schemes.items():
    for k,(tr,te) in enumerate(folds):
        cm = fd.iloc[tr].groupby("Item").log_yield.mean(); cmte = fd.Item.iloc[te].map(cm).values
        for fs,(cat,num) in FS.items():
            X = fd[cat+num]
            for mname in ["XGBoost","RF","NeuralNet(MLP)"]:
                p = mk(mname,cat,num).fit(X.iloc[tr], y[tr]).predict(X.iloc[te]); sse=((y[te]-p)**2).sum(); yt,yp=np.exp(y[te]),np.exp(p)
                rows.append(dict(scheme=sch, fold=k, feature_set=fs, model=mname, R2_log=1-sse/((y[te]-y[te].mean())**2).sum(), R2_within_crop=1-sse/((y[te]-cmte)**2).sum(),
                                 RMSE_tph=np.sqrt(((yt-yp)**2).mean()), MAE_tph=np.abs(yt-yp).mean(), MAPE_pct=100*np.median(np.abs(yt-yp)/yt)))
    print(sch, "done", round(time.time()-t0), "s", flush=True)
VAL = pd.DataFrame(rows); VAL.to_csv("val_fao_cv_fold_metrics.csv", index=False)
S = VAL.groupby(["scheme","feature_set","model"])[["R2_log","R2_within_crop","RMSE_tph","MAE_tph"]].agg(["mean","std"]).round(4); S.columns=[f"{a}_{b}" for a,b in S.columns]; S.to_csv("val_table_performance.csv")
pd.set_option("display.width",250); print(S[["R2_log_mean","R2_within_crop_mean","RMSE_tph_mean"]].to_string())
# SHAP: XGBoost on crop + climate + inputs (country-free) fitted to all rows
cat,num = FS["Crop + climate + inputs"]; pipe = mk("XGBoost",cat,num).fit(fd[cat+num], y)
idx = np.random.default_rng(42).choice(len(fd), 3000, replace=False); Xs = pipe[0].transform(fd[cat+num].iloc[idx]); names=[n.split("__")[1] for n in pipe[0].get_feature_names_out()]
sv = shap.TreeExplainer(pipe[1]).shap_values(Xs); par = {n:("Item" if n.startswith("Item_") else n) for n in names}
imp = pd.Series(np.abs(sv).mean(0), index=names).groupby(par).sum().sort_values(ascending=False).round(4); imp.to_csv("val_shap_importance.csv"); print(imp)
fd.to_pickle(E+"fao_model.pkl")

# ---- Validation statistics (Friedman/Wilcoxon, random vs leave-country-out, pesticide-yield ANCOVA) and Figure 8
import statsmodels.formula.api as smf, statsmodels.api as sm
VAL = pd.read_csv("val_fao_cv_fold_metrics.csv"); T=[]
for sch in ["Random 5-fold x2","Leave-country-out 5-fold x2"]:
    for m_ in ["RF","XGBoost"]:
        w = VAL[(VAL.scheme==sch)&(VAL.model==m_)].pivot(index="fold", columns="feature_set", values="R2_within_crop")
        fr = stats.friedmanchisquare(*[w[c_] for c_ in w])
        T.append(dict(test="Friedman", scheme=sch, model=m_, comparison="4 feature sets", statistic=fr.statistic, df=3, p_value=fr.pvalue, effect="Kendall's W", effect_size=fr.statistic/(len(w)*3)))
        for a_,b_ in [("Full","Crop + climate + inputs"),("Full","Crop + country"),("Crop + climate + inputs","Crop + country")]:
            r_ = stats.wilcoxon(w[a_], w[b_]); T.append(dict(test="Wilcoxon signed-rank (Bonferroni x3)", scheme=sch, model=m_, comparison=f"{a_} vs {b_}", statistic=r_.statistic, df="", p_value=min(1,3*r_.pvalue), effect="median difference", effect_size=float(np.median(w[a_]-w[b_]))))
    w = VAL[(VAL.scheme==sch)&(VAL.feature_set=="Full")].pivot(index="fold", columns="model", values="R2_within_crop"); fr = stats.friedmanchisquare(*[w[c_] for c_ in w])
    T.append(dict(test="Friedman", scheme=sch, model="3 models", comparison="Full feature set", statistic=fr.statistic, df=2, p_value=fr.pvalue, effect="Kendall's W", effect_size=fr.statistic/(len(w)*2)))
for m_ in ["RF","XGBoost"]:
    for fs_ in ["Full","Crop + climate + inputs"]:
        a_ = VAL[(VAL.scheme=="Random 5-fold x2")&(VAL.model==m_)&(VAL.feature_set==fs_)].R2_within_crop; b_ = VAL[(VAL.scheme=="Leave-country-out 5-fold x2")&(VAL.model==m_)&(VAL.feature_set==fs_)].R2_within_crop
        u = stats.mannwhitneyu(a_, b_); T.append(dict(test="Mann-Whitney U", scheme="Random vs leave-country-out", model=m_, comparison=fs_, statistic=u.statistic, df="", p_value=u.pvalue, effect="optimism (difference in mean within-crop R²)", effect_size=a_.mean()-b_.mean()))
fd = pd.read_pickle(WORK+"/.cache/ext/fao_model.pkl"); fd["ly_c"] = fd.log_yield - fd.groupby("Item").log_yield.transform("mean")
rho,pr = stats.spearmanr(fd.log_pest, fd.ly_c); T.append(dict(test="Spearman correlation", scheme="all data", model="—", comparison="log pesticide vs crop-centred log yield", statistic=rho, df="", p_value=pr, effect="rho", effect_size=rho))
for frm,lab in [("log_yield ~ C(Item) + log_pest + temp + rain + Year","between countries"),("log_yield ~ C(Item) + C(Area) + log_pest + temp + Year","within countries (country fixed effects)")]:
    mod = smf.ols(frm, fd).fit(); a = sm.stats.anova_lm(mod, typ=2); ssr=a.loc["Residual","sum_sq"]
    for term in ["log_pest","temp"]+(["rain"] if "rain" in frm else [])+["Year"]:
        T.append(dict(test="ANCOVA (Type II)", scheme=lab, model="OLS", comparison=term, statistic=a.loc[term,"F"], df=f"{int(a.loc[term,'df'])},{int(a.loc['Residual','df'])}", p_value=a.loc[term,"PR(>F)"], effect=f"partial eta^2 (coef {mod.params[term]:+.4f})", effect_size=a.loc[term,"sum_sq"]/(a.loc[term,"sum_sq"]+ssr)))
VT = pd.DataFrame(T); VT.to_csv("val_table_tests.csv", index=False); pd.set_option("display.width",250); print(VT.round(5).to_string())
# ---------- Figure 8
from figstyle import *  # plotting helpers (see figstyle.py)
import matplotlib.pyplot as plt
from PIL import Image
apply_figure_style(sizes=(9,8,7)); rng = np.random.default_rng(2)
fig, axs = plt.subplots(1,2, figsize=(7.2,3.2), gridspec_kw=dict(width_ratios=[1.6,1]))
FSO = ["Crop only","Crop + country","Crop + climate + inputs","Full"]; SCH = [("Random 5-fold x2","#C44E52","o","Random 5-fold"),("Leave-country-out 5-fold x2","#1F4E89","s","Leave-country-out")]
ax=axs[0]
for i,fs_ in enumerate(FSO):
    for j,(sch,col,mk_,lab) in enumerate(SCH):
        v = VAL[(VAL.scheme==sch)&(VAL.model=="RF")&(VAL.feature_set==fs_)].R2_within_crop.values; x = i+(j-0.5)*0.32
        ax.scatter(x+rng.uniform(-0.06,0.06,len(v)), v, s=10, color=col, marker=mk_, alpha=0.6, lw=0, label=lab if i==0 else None); ax.hlines(v.mean(), x-0.12, x+0.12, color="black", lw=1.2)
    t_ = VAL[(VAL.scheme.str.startswith("Temporal"))&(VAL.model=="RF")&(VAL.feature_set==fs_)].R2_within_crop.values[0]
    ax.scatter(i+0.33, t_, marker="D", s=16, facecolor="white", edgecolor="#555555", lw=1, label="Temporal hold-out" if i==0 else None, zorder=4)
ax.axhline(0,color="#999999",lw=0.6,ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(["Crop\nonly","Crop +\ncountry","Crop + climate\n+ inputs","Full"])
ax.set_ylabel("Within-crop R² (log yield)"); ax.set_title("Random folds overstate skill on new countries")
ax.legend(loc="upper left", frameon=False, handletextpad=0.2, fontsize=7); ax.margins(y=0.06)
ax=axs[1]; imp = pd.read_csv("val_shap_importance.csv", index_col=0).iloc[:,0].drop("Item").sort_values()
ax.barh([{"log_pest":"Pesticide (log)","temp":"Temperature","rain":"Rainfall","Year":"Year"}[i_] for i_ in imp.index], imp.values, color="#8C8C8C", height=0.6)
ax.set_xlabel("Mean |SHAP| (log yield)"); ax.set_title("Drivers without country"); ax.margins(x=0.05)
ax.text(0.98,0.04,f"Crop (not shown): {pd.read_csv('val_shap_importance.csv', index_col=0).iloc[:,0]['Item']:.2f}",transform=ax.transAxes,ha="right",fontsize=7,color="#444444")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b",dx=-0.45); fig.tight_layout()
# Methods:
# 1. Real FAO/World Bank data: 13,130 country–crop–year records (101 countries, 10 crops, 1990–2013) after merging duplicate temperature rows.
# 2. a: within-crop R² of Random Forest on log yield; points = 10 test folds of random 5-fold ×2 or leave-country-out 5-fold ×2 (countries never shared between training and test); bar = mean; open diamond = single temporal hold-out (train 1990–2008, test 2009–2013).
# 3. b: TreeSHAP on an XGBoost model with crop, temperature, rainfall, log pesticide use and year (no country), fitted to all records; 3,000-record sample.
fig.savefig("Figure_8.png"); f_ = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in f_.items() if v}, Image.open("Figure_8.png").size[0]/400); plt.close(fig)

# ---- Final Figure 8: legend off the data; panel b labels pesticide as the national total
apply_figure_style(sizes=(9,8,7)); rng = np.random.default_rng(2)
fig, axs = plt.subplots(1,2, figsize=(7.2,3.2), gridspec_kw=dict(width_ratios=[1.6,1]))
ax=axs[0]
for i,fs_ in enumerate(FSO):
    for j,(sch,col,mk_,lab) in enumerate(SCH):
        v = VAL[(VAL.scheme==sch)&(VAL.model=="RF")&(VAL.feature_set==fs_)].R2_within_crop.values; x = i+(j-0.5)*0.32
        ax.scatter(x+rng.uniform(-0.06,0.06,len(v)), v, s=10, color=col, marker=mk_, alpha=0.6, lw=0, label=lab if i==0 else None); ax.hlines(v.mean(), x-0.12, x+0.12, color="black", lw=1.2)
    t_ = VAL[(VAL.scheme.str.startswith("Temporal"))&(VAL.model=="RF")&(VAL.feature_set==fs_)].R2_within_crop.values[0]
    ax.scatter(i+0.33, t_, marker="D", s=16, facecolor="white", edgecolor="#555555", lw=1, label="Temporal hold-out" if i==0 else None, zorder=4)
ax.axhline(0,color="#999999",lw=0.6,ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(["Crop\nonly","Crop +\ncountry","Crop + climate\n+ inputs","Full"])
ax.set_ylabel("Within-crop R² (log yield)"); ax.set_title("Random folds overstate skill on new countries")
ax.legend(loc="center left", frameon=False, handletextpad=0.2, fontsize=7, bbox_to_anchor=(0.0,0.5)); ax.margins(y=0.06)
ax=axs[1]; imp = pd.read_csv("val_shap_importance.csv", index_col=0).iloc[:,0]; impd = imp.drop("Item").sort_values()
ax.barh([{"log_pest":"National pesticide\ntotal (log t)","temp":"Temperature","rain":"Rainfall","Year":"Year"}[i_] for i_ in impd.index], impd.values, color="#8C8C8C", height=0.6)
ax.set_xlabel("Mean |SHAP| (log yield)"); ax.set_title("Drivers without country"); ax.margins(x=0.05)
ax.text(0.98,0.04,f"Crop (not shown): {imp['Item']:.2f}",transform=ax.transAxes,ha="right",fontsize=7,color="#444444")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b",dx=-0.55); fig.tight_layout()
# Methods:
# 1. Real FAO/World Bank data: 13,130 country–crop–year records (101 countries, 10 crops, 1990–2013) after merging duplicate temperature rows.
# 2. a: within-crop R² of Random Forest on log yield; points = 10 test folds of random 5-fold ×2 or leave-country-out 5-fold ×2 (countries never shared between training and test); bar = mean; open diamond = single temporal hold-out (train 1990–2008, test 2009–2013).
# 3. b: TreeSHAP on an XGBoost model with crop, temperature, rainfall, log national pesticide use (country total, the same for every crop in a country-year) and year (no country), fitted to all records; 3,000-record sample.
fig.savefig("Figure_8.png"); f_ = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in f_.items() if v}); plt.close(fig)

"""CY-Bench real-NDVI validation: region-out, year-out and forward-in-time tests, per-country gains, SHAP; Figure 9.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Sensitivity analysis WITH crop-calendar dates (leave-region-out, leave-year-out)
import os, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
D = WORK+"/.cache/cybench/"
cb = pd.read_csv(D+"cybench_season_features.csv", low_memory=False)
cb["cc"] = cb.crop+"_"+cb.country
WEATHER = ["tavg_mean","tmax_mean","tmax_days_gt30","prec_total","rad_mean","cwb_total","et0_total"]
SOIL = ["awc","bulk_density","drainage_class","ssm_mean","rsm_mean","sos","eos","season_days","year"]
NDVI = ["ndvi_mean","ndvi_max","ndvi_p90"]; FPAR = ["fpar_mean","fpar_max"]
FS = {"Weather + soil": WEATHER+SOIL, "+ NDVI": WEATHER+SOIL+NDVI, "+ FPAR": WEATHER+SOIL+FPAR, "+ NDVI + FPAR": WEATHER+SOIL+NDVI+FPAR}
def model(name, num):
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=1), ["country"]),
                            ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()) if name=="Ridge" else "passthrough", num)])
    m = Ridge(alpha=1.0) if name=="Ridge" else XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42, tree_method="hist")
    return make_pipeline(ct, m)
out = WORK+"/results/cyb_cv_fold_metrics.csv"; rows=[]; t0=time.time()
for crop in ["maize","wheat"]:
    d = cb[cb.crop==crop].reset_index(drop=True); y = d["yield"].values
    schemes = {"Leave-region-out": list(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(d, groups=d.adm_id)),
               "Leave-year-out": list(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(d, groups=d.year))}
    for sch, folds in schemes.items():
        for k,(tr,te) in enumerate(folds):
            cm = d.iloc[tr].groupby("cc")["yield"].mean(); base = d.cc.iloc[te].map(cm).fillna(y[tr].mean()).values
            rm = d.iloc[tr].groupby("adm_id")["yield"].mean(); rbase = d.adm_id.iloc[te].map(rm).values
            for fs, num in FS.items():
                X = d[["country"]+num]
                for mn in ["XGBoost","Ridge"]:
                    p = model(mn, num).fit(X.iloc[tr], y[tr]).predict(X.iloc[te]); sse = ((y[te]-p)**2).sum()
                    rec = dict(crop=crop, scheme=sch, fold=k, n_train=len(tr), n_test=len(te), feature_set=fs, model=mn,
                               R2=1-sse/((y[te]-y[te].mean())**2).sum(), R2_within_country=1-sse/((y[te]-base)**2).sum(),
                               RMSE=np.sqrt(sse/len(te)), MAE=np.abs(y[te]-p).mean())
                    if sch=="Leave-year-out":
                        ok = ~np.isnan(rbase); rec["R2_within_region"] = 1-((y[te][ok]-p[ok])**2).sum()/((y[te][ok]-rbase[ok])**2).sum()
                    rows.append(rec)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(crop, sch, "fold", k, round(time.time()-t0), "s", flush=True)
M = pd.DataFrame(rows); pd.set_option("display.width",250)
print(M.groupby(["crop","scheme","model","feature_set"])[["R2","R2_within_country","R2_within_region","RMSE"]].mean().round(4).to_string())

# ---- Corrected tests, anomaly correlations and SHAP for the sensitivity run
import os, numpy as np, pandas as pd, shap
from scipy import stats
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
D = WORK+"/.cache/cybench/"
cb = pd.read_csv(D+"cybench_season_features.csv", low_memory=False)
WEATHER = ["tavg_mean","tmax_mean","tmax_days_gt30","prec_total","rad_mean","cwb_total","et0_total"]
SOIL = ["awc","bulk_density","drainage_class","ssm_mean","rsm_mean","sos","eos","season_days","year"]
NDVI = ["ndvi_mean","ndvi_max","ndvi_p90"]; FPAR = ["fpar_mean","fpar_max"]
FS = {"Weather + soil": WEATHER+SOIL, "+ NDVI": WEATHER+SOIL+NDVI, "+ FPAR": WEATHER+SOIL+FPAR, "+ NDVI + FPAR": WEATHER+SOIL+NDVI+FPAR}
def model(name, num):
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["country"]),
                            ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()) if name=="Ridge" else "passthrough", num)])
    m = Ridge(alpha=1.0) if name=="Ridge" else XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42, tree_method="hist")
    return make_pipeline(ct, m)
M = pd.read_csv("cyb_cv_fold_metrics.csv")
def nb_test(a_, b_, ntr, nte):
    d_ = np.asarray(a_)-np.asarray(b_); k=len(d_); var=d_.var(ddof=1); corr=(1/k + nte/ntr)
    t = d_.mean()/np.sqrt(corr*var) if var>0 else np.inf; p = 2*stats.t.sf(abs(t), k-1); return d_.mean(), t, p, int((d_>0).sum())
T=[]
for crop in ["maize","wheat"]:
    for sch in ["Leave-region-out","Leave-year-out"]:
        for mn in ["XGBoost","Ridge"]:
            sub = M[(M.crop==crop)&(M.scheme==sch)&(M.model==mn)]; ntr, nte = sub.n_train.mean(), sub.n_test.mean()
            for met in (["R2_within_country"]+(["R2_within_region"] if sch=="Leave-year-out" else [])):
                w = sub.pivot(index="fold", columns="feature_set", values=met)
                for a_,b_ in [("+ NDVI","Weather + soil"),("+ FPAR","Weather + soil"),("+ NDVI + FPAR","Weather + soil"),("+ NDVI + FPAR","+ FPAR")]:
                    g_,t_,p_,nb = nb_test(w[a_], w[b_], ntr, nte)
                    T.append(dict(crop=crop, scheme=sch, model=mn, metric=met, comparison=f"{a_} vs {b_}", mean_gain=g_, corrected_t=t_, df=len(w)-1, p_value=p_, folds_improved=f"{nb}/{len(w)}"))
CT = pd.DataFrame(T); CT.to_csv("cyb_corrected_tests.csv", index=False); pd.set_option("display.width",250); print(CT[CT.model=="XGBoost"].round(4).to_string())
A=[]
for crop in ["maize","wheat"]:
    d = cb[cb.crop==crop].copy(); ya = d["yield"]-d.groupby("adm_id")["yield"].transform("mean")
    for v_ in ["ndvi_max","ndvi_mean","fpar_max","prec_total","tmax_days_gt30","cwb_total"]:
        xa = d[v_]-d.groupby("adm_id")[v_].transform("mean"); ok = xa.notna()&ya.notna(); rho,p_ = stats.spearmanr(xa[ok], ya[ok])
        A.append(dict(crop=crop, variable=v_, spearman_rho_within_region=rho, p_value=p_, n=int(ok.sum())))
AN = pd.DataFrame(A); AN.to_csv("cyb_anomaly_correlations.csv", index=False); print(AN.round(4).to_string())
SH={}
for crop in ["maize","wheat"]:
    d = cb[cb.crop==crop].reset_index(drop=True); num = FS["+ NDVI + FPAR"]
    pipe = model("XGBoost", num).fit(d[["country"]+num], d["yield"].values)
    idx = np.random.default_rng(42).choice(len(d), 5000, replace=False); Xs = pipe[0].transform(d[["country"]+num].iloc[idx])
    names=[n.split("__")[1] for n in pipe[0].get_feature_names_out()]; sv = shap.TreeExplainer(pipe[1]).shap_values(Xs)
    SH[crop] = pd.Series(np.abs(sv).mean(0), index=names).groupby(lambda n: "country" if n.startswith("country_") else n).sum()
SHdf = pd.DataFrame(SH).round(4).sort_values("maize", ascending=False); SHdf.to_csv("cyb_shap_importance.csv"); print(SHdf.to_string())
cb.groupby("crop").agg(rows=("yield","size"), countries=("country","nunique"), regions=("adm_id","nunique"), y0=("year","min"), y1=("year","max")).to_csv("cyb_summary.csv"); print(pd.read_csv("cyb_summary.csv"))

# ---- CY-Bench rerun without crop-calendar dates: region-out, random year-out, forward-in-time, per-country, SHAP
import os, numpy as np, pandas as pd, shap, time
from scipy import stats
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
t0=time.time()
D = WORK+"/.cache/cybench/"
cb = pd.read_csv(D+"cybench_season_features.csv", low_memory=False)
WEATHER = ["tavg_mean","tmax_mean","tmax_days_gt30","prec_total","rad_mean","cwb_total","et0_total"]
SOIL = ["awc","bulk_density","drainage_class","ssm_mean","rsm_mean","year"]   # crop-calendar dates (sos, eos, season_days) dropped: constant within every region
NDVI = ["ndvi_mean","ndvi_max","ndvi_p90"]; FPAR = ["fpar_mean","fpar_max"]
FS = {"Weather + soil": WEATHER+SOIL, "+ NDVI": WEATHER+SOIL+NDVI, "+ FPAR": WEATHER+SOIL+FPAR, "+ NDVI + FPAR": WEATHER+SOIL+NDVI+FPAR}
def model(name, num):
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["country"]),
                            ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()) if name=="Ridge" else "passthrough", num)])
    m = Ridge(alpha=1.0) if name=="Ridge" else XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42, tree_method="hist")
    return make_pipeline(ct, m)
def r2b(y, p, base): return 1 - np.sum((y-p)**2)/np.sum((y-base)**2)
rows=[]; oof={}
for crop in ["maize","wheat"]:
    d = cb[cb.crop==crop].reset_index(drop=True); y = d["yield"].values
    schemes = {"Leave-region-out": list(GroupKFold(5, shuffle=True, random_state=42).split(d, y, d.adm_id)),
               "Leave-year-out": list(GroupKFold(5, shuffle=True, random_state=42).split(d, y, d.year))}
    yrs = sorted(d.year.unique()); test_years = yrs[-8:]
    schemes["Forward (expanding)"] = [(np.where(d.year<Y)[0], np.where(d.year==Y)[0]) for Y in test_years]
    for sch, splits in schemes.items():
        for mn in (["XGBoost","Ridge"] if sch!="Forward (expanding)" else ["XGBoost"]):
            for fsn, num in FS.items():
                pred = np.full(len(d), np.nan)
                for k,(tr,te) in enumerate(splits):
                    pipe = model(mn, num).fit(d.loc[tr, ["country"]+num], y[tr]); p = pipe.predict(d.loc[te, ["country"]+num]); pred[te]=p
                    cm = d.loc[tr].groupby("country")["yield"].mean(); bc = d.loc[te,"country"].map(cm).fillna(y[tr].mean()).values
                    rm = d.loc[tr].groupby("adm_id")["yield"].mean(); br = d.loc[te,"adm_id"].map(rm); br = br.fillna(pd.Series(bc, index=br.index)).values
                    rows.append(dict(crop=crop, scheme=sch, model=mn, feature_set=fsn, fold=k, test_year=(test_years[k] if sch.startswith("Forward") else np.nan),
                        n_train=len(tr), n_test=len(te), R2=1-np.sum((y[te]-p)**2)/np.sum((y[te]-y[te].mean())**2),
                        R2_within_country=r2b(y[te],p,bc), R2_within_region=(r2b(y[te],p,br) if sch!="Leave-region-out" else np.nan),
                        RMSE=np.sqrt(np.mean((y[te]-p)**2)), MAE=np.mean(np.abs(y[te]-p))))
                if sch=="Leave-region-out" and mn=="XGBoost": oof[(crop,fsn)] = pred
        print(crop, sch, round(time.time()-t0), "s", flush=True)
M = pd.DataFrame(rows); M.to_csv("cyb2_cv_fold_metrics.csv", index=False)
# per-country (leave-region-out out-of-fold, XGBoost)
pc=[]
for crop in ["maize","wheat"]:
    d = cb[cb.crop==crop].reset_index(drop=True)
    for c, g in d.groupby("country"):
        if len(g) < 1000: continue
        idx = g.index.values; yy = g["yield"].values; base = yy.mean()
        rec = dict(crop=crop, country=c, n=len(g), regions=g.adm_id.nunique())
        for fsn in FS: rec[f"R2_within_country | {fsn}"] = r2b(yy, oof[(crop,fsn)][idx], base)
        pc.append(rec)
PC = pd.DataFrame(pc); PC["gain_NDVI_FPAR"] = PC["R2_within_country | + NDVI + FPAR"]-PC["R2_within_country | Weather + soil"]; PC.to_csv("cyb2_per_country.csv", index=False)
print(PC.round(3).to_string())
# corrected resampled t-tests
def nb_test(a_, b_, ntr, nte):
    d_ = np.asarray(a_)-np.asarray(b_); k=len(d_); var=d_.var(ddof=1)
    t = d_.mean()/np.sqrt((1/k + nte/ntr)*var) if var>0 else np.inf; return d_.mean(), t, k-1, 2*stats.t.sf(abs(t), k-1), int((d_>0).sum()), k
T=[]
for (crop,sch,mn), sub in M.groupby(["crop","scheme","model"]):
    ntr, nte = sub.n_train.mean(), sub.n_test.mean()
    for met in ["R2_within_country","R2_within_region"]:
        if sch=="Leave-region-out" and met=="R2_within_region": continue
        w = sub.pivot(index="fold", columns="feature_set", values=met)
        for a_,b_ in [("+ NDVI","Weather + soil"),("+ FPAR","Weather + soil"),("+ NDVI + FPAR","Weather + soil"),("+ NDVI + FPAR","+ FPAR"),("+ NDVI + FPAR","+ NDVI")]:
            g_,t_,df_,p_,nb,k = nb_test(w[a_], w[b_], ntr, nte)
            T.append(dict(crop=crop, scheme=sch, model=mn, metric=met, comparison=f"{a_} vs {b_}", mean_gain=g_, corrected_t=t_, df=df_, p_value=p_, folds_improved=f"{nb}/{k}"))
CT = pd.DataFrame(T); CT.to_csv("cyb2_corrected_tests.csv", index=False)
# within-region anomaly correlations (unchanged by feature choice, recomputed for the new variable list)
A=[]
for crop in ["maize","wheat"]:
    d = cb[cb.crop==crop]; ya = d["yield"]-d.groupby("adm_id")["yield"].transform("mean")
    for v_ in ["ndvi_max","ndvi_mean","fpar_max","fpar_mean","prec_total","tmax_days_gt30","cwb_total","tavg_mean","ssm_mean"]:
        xa = d[v_]-d.groupby("adm_id")[v_].transform("mean"); ok = xa.notna()&ya.notna(); rho,p_ = stats.spearmanr(xa[ok], ya[ok])
        A.append(dict(crop=crop, variable=v_, spearman_rho_within_region=rho, p_value=p_, n=int(ok.sum())))
pd.DataFrame(A).to_csv("cyb2_anomaly_correlations.csv", index=False)
SH={}
for crop in ["maize","wheat"]:
    d = cb[cb.crop==crop].reset_index(drop=True); num = FS["+ NDVI + FPAR"]
    pipe = model("XGBoost", num).fit(d[["country"]+num], d["yield"].values)
    idx = np.random.default_rng(42).choice(len(d), 5000, replace=False); Xs = pipe[0].transform(d[["country"]+num].iloc[idx])
    names=[n.split("__")[1] for n in pipe[0].get_feature_names_out()]; sv = shap.TreeExplainer(pipe[1]).shap_values(Xs)
    SH[crop] = pd.Series(np.abs(sv).mean(0), index=names).groupby(lambda n: "country" if n.startswith("country_") else n).sum()
pd.DataFrame(SH).round(4).sort_values("maize", ascending=False).to_csv("cyb2_shap_importance.csv")
g = M.groupby(["crop","scheme","model","feature_set"])[["R2_within_country","R2_within_region","RMSE","R2"]].mean().round(4)
g.to_csv("cyb2_mean_performance.csv"); print(g.to_string()); print(CT[CT.model=="XGBoost"].round(4).to_string()); print("done", round(time.time()-t0), "s")

# ---- Figure 9 v3: NDVI/FPAR gains by scheme, forward-in-time anomaly skill, per-country gains
import os, pathlib, numpy as np, pandas as pd
from figstyle import *  # plotting helpers (see figstyle.py)
import matplotlib.pyplot as plt
from PIL import Image
M = pd.read_csv("cyb2_cv_fold_metrics.csv"); PC = pd.read_csv("cyb2_per_country.csv")
apply_figure_style(sizes=(9,8,7)); rng = np.random.default_rng(3)
X_ = M[M.model=="XGBoost"]; ADD = ["+ NDVI","+ FPAR","+ NDVI + FPAR"]
COL = {"+ NDVI":"#2E7D32","+ FPAR":"#E07B39","+ NDVI + FPAR":"#1F4E89"}; MK={"+ NDVI":"o","+ FPAR":"s","+ NDVI + FPAR":"^"}
fig, axs = plt.subplots(1,3, figsize=(7.2,3.4), gridspec_kw=dict(width_ratios=[1.5,1,1]))
ax=axs[0]; groups=[]
for crop in ["maize","wheat"]:
    for sch,lab in [("Leave-region-out","regions"),("Leave-year-out","years"),("Forward (expanding)","forward")]: groups.append((crop,sch,f"{crop.capitalize()}\n{lab}"))
for gi,(crop,sch,lab) in enumerate(groups):
    w = X_[(X_.crop==crop)&(X_.scheme==sch)].pivot(index="fold", columns="feature_set", values="R2_within_country")
    x0 = gi + (0.6 if gi>=3 else 0)
    for j,a_ in enumerate(ADD):
        v_ = (w[a_]-w["Weather + soil"]).values; x = x0+(j-1)*0.26
        ax.scatter(x+rng.uniform(-0.04,0.04,len(v_)), v_, s=8, color=COL[a_], marker=MK[a_], alpha=0.7, lw=0, label=a_.replace("+ ","+") if gi==0 else None)
        ax.hlines(v_.mean(), x-0.1, x+0.1, color="black", lw=1.1)
ax.axhline(0,color="#999999",lw=0.6,ls="--")
ax.set_xticks([g+(0.6 if g>=3 else 0) for g in range(6)]); ax.set_xticklabels(["regions","years","forward"]*2)
ax.text(1, -0.27, "Maize", transform=ax.get_xaxis_transform(), ha="center", va="top"); ax.text(4.6, -0.27, "Wheat", transform=ax.get_xaxis_transform(), ha="center", va="top")
ax.set_ylabel("Gain in within-country R²"); ax.set_title("Satellite vigour adds skill"); ax.margins(y=0.06)
ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.36), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.6, fontsize=7)
ax=axs[1]
F = X_[X_.scheme=="Forward (expanding)"]
for ci,(crop,mk) in enumerate([("maize","o"),("wheat","s")]):
    w = F[F.crop==crop].pivot(index="test_year", columns="feature_set", values="R2_within_region")
    xs = np.array([ci-0.18, ci+0.18])
    for yr, r in w.iterrows():
        ax.plot(xs, [r["Weather + soil"], r["+ NDVI + FPAR"]], color="#BBBBBB", lw=0.6, zorder=1)
    ax.scatter(np.full(len(w), xs[0]), w["Weather + soil"], s=10, color="#8A8A8A", marker=mk, zorder=2, lw=0)
    ax.scatter(np.full(len(w), xs[1]), w["+ NDVI + FPAR"], s=10, color=COL["+ NDVI + FPAR"], marker=mk, zorder=2, lw=0)
    for xx,fs in zip(xs,["Weather + soil","+ NDVI + FPAR"]): ax.hlines(w[fs].mean(), xx-0.1, xx+0.1, color="black", lw=1.1, zorder=3)
ax.axhline(0,color="#999999",lw=0.6,ls="--"); ax.set_xticks([0,1]); ax.set_xticklabels(["Maize","Wheat"]); ax.margins(x=0.2, y=0.08)
ax.set_ylabel("Within-region R² (next year)"); ax.set_title("Forecasting the next season")
ax.text(0.02,0.02,"grey = weather + soil\nblue = + NDVI + FPAR", transform=ax.transAxes, fontsize=7, color="#555555", va="bottom")
ax=axs[2]
P = PC.copy(); P["lab"] = P.country + " " + P.crop.str[0].str.upper(); P = P.sort_values(["crop","gain_NDVI_FPAR"])
yy = np.arange(len(P)); cols = np.where(P.crop=="maize", "#1F4E89", "#C98A2E")
ax.barh(yy, P.gain_NDVI_FPAR, color=cols, height=0.7); ax.axvline(0,color="black",lw=0.6)
ax.set_yticks(yy); ax.set_yticklabels(P.lab); ax.set_xlabel("Gain in within-country R²"); ax.set_title("Gain by country")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#1F4E89",label="Maize"),Patch(color="#C98A2E",label="Wheat")], loc="lower right", frameon=False, fontsize=7)
for i,l in enumerate("abc"): panel_letter(axs[i], l, dx=-0.25 if i==0 else (-0.35 if i==1 else -0.42))
fig.tight_layout()
# Methods:
# 1. CY-Bench: 173,909 maize and 76,291 wheat region–year records; XGBoost on yield (t/ha) with country, weather, soil, soil moisture and year; crop-calendar dates excluded because they are constant within each region.
# 2. a: gain in within-country R² over weather + soil when NDVI, FPAR or both are added, per fold: leave-region-out and leave-year-out (5 folds each) and forward-in-time (train on earlier years, test each of the last 8 years); bar = mean.
# 3. b: forward-in-time within-region R² (skill against each region's mean in the training years) per test year, weather + soil vs + NDVI + FPAR; lines join the same year; bar = mean.
# 4. c: gain in within-country R² from adding NDVI + FPAR, per country with at least 1,000 records, from leave-region-out out-of-fold predictions.
fig.savefig("Figure_9.png"); f_ = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in f_.items() if v}, Image.open("Figure_9.png").size[0]/400); plt.close(fig)

# ---- Redraw Figure 9 with shorter tick labels, clipped wheat-2024 marked, panel spacing fixed
F = X_[X_.scheme=="Forward (expanding)"]
print(F[(F.crop=="wheat")&(F.test_year==2024)][["feature_set","R2_within_region","R2_within_country"]])
apply_figure_style(sizes=(9,8,7)); rng = np.random.default_rng(3)
fig, axs = plt.subplots(1,3, figsize=(7.2,3.4), gridspec_kw=dict(width_ratios=[1.5,1,1]))
ax=axs[0]
for gi,(crop,sch,lab) in enumerate(groups):
    w = X_[(X_.crop==crop)&(X_.scheme==sch)].pivot(index="fold", columns="feature_set", values="R2_within_country")
    x0 = gi + (0.6 if gi>=3 else 0)
    for j,a_ in enumerate(ADD):
        v_ = (w[a_]-w["Weather + soil"]).values; x = x0+(j-1)*0.26
        ax.scatter(x+rng.uniform(-0.04,0.04,len(v_)), v_, s=8, color=COL[a_], marker=MK[a_], alpha=0.7, lw=0, label=a_.replace("+ ","+") if gi==0 else None)
        ax.hlines(v_.mean(), x-0.1, x+0.1, color="black", lw=1.1)
ax.axhline(0,color="#999999",lw=0.6,ls="--")
ax.set_xticks([g+(0.6 if g>=3 else 0) for g in range(6)]); ax.set_xticklabels(["reg.","year","fwd"]*2)
ax.text(1, -0.16, "Maize", transform=ax.get_xaxis_transform(), ha="center", va="top"); ax.text(4.6, -0.16, "Wheat", transform=ax.get_xaxis_transform(), ha="center", va="top")
ax.set_ylabel("Gain in within-country R²"); ax.set_title("Satellite vigour adds skill"); ax.margins(y=0.06)
ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.26), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.6, fontsize=7)
ax=axs[1]; FLOOR=-0.3
for ci,(crop,mk) in enumerate([("maize","o"),("wheat","s")]):
    w = F[F.crop==crop].pivot(index="test_year", columns="feature_set", values="R2_within_region")
    xs = np.array([ci-0.18, ci+0.18])
    for yr, r in w.iterrows():
        ax.plot(xs, np.maximum([r["Weather + soil"], r["+ NDVI + FPAR"]], FLOOR), color="#BBBBBB", lw=0.6, zorder=1)
    for xx,fs,c in [(xs[0],"Weather + soil","#8A8A8A"),(xs[1],"+ NDVI + FPAR",COL["+ NDVI + FPAR"])]:
        v = w[fs].values; clip = v < FLOOR
        ax.scatter(np.full((~clip).sum(), xx), v[~clip], s=10, color=c, marker=mk, zorder=2, lw=0)
        ax.scatter(np.full(clip.sum(), xx), np.full(clip.sum(), FLOOR), s=12, facecolor="white", edgecolor=c, marker="v", zorder=2, lw=0.8)
        ax.hlines(v.mean(), xx-0.1, xx+0.1, color="black", lw=1.1, zorder=3)
ax.text(1.0, FLOOR-0.04, "2024 below −0.3", ha="center", va="top", fontsize=7, color="#555555")
ax.axhline(0,color="#999999",lw=0.6,ls="--"); ax.set_xticks([0,1]); ax.set_xticklabels(["Maize","Wheat"]); ax.set_xlim(-0.5,1.5); ax.set_ylim(FLOOR-0.12, 0.42)
ax.set_ylabel("Within-region R² (next season)"); ax.set_title("Forecast skill")
ax.text(0.02,0.98,"grey = weather + soil\nblue = + NDVI + FPAR", transform=ax.transAxes, fontsize=7, color="#555555", va="top")
ax=axs[2]
ax.barh(yy, P.gain_NDVI_FPAR, color=cols, height=0.7); ax.axvline(0,color="black",lw=0.6)
ax.set_yticks(yy); ax.set_yticklabels(P.lab); ax.set_xlabel("Gain in within-country R²"); ax.set_title("Gain by country")
ax.legend(handles=[Patch(color="#1F4E89",label="Maize"),Patch(color="#C98A2E",label="Wheat")], loc="lower right", frameon=False, fontsize=7)
fig.tight_layout(w_pad=1.6)
for i,l in enumerate("abc"): panel_letter(axs[i], l, dx=-0.25 if i==0 else (-0.38 if i==1 else -0.45))
# Methods:
# 1. CY-Bench: 173,909 maize and 76,291 wheat region–year records; XGBoost on yield (t/ha) with country, weather, soil, soil moisture and year; crop-calendar dates excluded because they are constant within each region.
# 2. a: gain in within-country R² over weather + soil when NDVI, FPAR or both are added, per fold: leave-region-out (reg.) and leave-year-out (year), 5 folds each, and forward-in-time (fwd: train on earlier years, test each of the last 8 years); bar = mean.
# 3. b: forward-in-time within-region R² (skill against each region's mean over the training years) per test year, weather + soil vs + NDVI + FPAR; lines join the same year; bar = mean of all years; values below -0.3 (wheat 2024) drawn as open triangles at -0.3.
# 4. c: gain in within-country R² from adding NDVI + FPAR, per country with at least 1,000 records, from leave-region-out out-of-fold predictions.
fig.savefig("Figure_9.png"); f_ = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in f_.items() if v}, Image.open("Figure_9.png").size[0]/400); plt.close(fig)

# ---- Move the panel-b key clear of the data
apply_figure_style(sizes=(9,8,7)); rng = np.random.default_rng(3)
fig, axs = plt.subplots(1,3, figsize=(7.2,3.4), gridspec_kw=dict(width_ratios=[1.5,1,1]))
ax=axs[0]
for gi,(crop,sch,lab) in enumerate(groups):
    w = X_[(X_.crop==crop)&(X_.scheme==sch)].pivot(index="fold", columns="feature_set", values="R2_within_country")
    x0 = gi + (0.6 if gi>=3 else 0)
    for j,a_ in enumerate(ADD):
        v_ = (w[a_]-w["Weather + soil"]).values; x = x0+(j-1)*0.26
        ax.scatter(x+rng.uniform(-0.04,0.04,len(v_)), v_, s=8, color=COL[a_], marker=MK[a_], alpha=0.7, lw=0, label=a_.replace("+ ","+") if gi==0 else None)
        ax.hlines(v_.mean(), x-0.1, x+0.1, color="black", lw=1.1)
ax.axhline(0,color="#999999",lw=0.6,ls="--")
ax.set_xticks([g+(0.6 if g>=3 else 0) for g in range(6)]); ax.set_xticklabels(["reg.","year","fwd"]*2)
ax.text(1, -0.16, "Maize", transform=ax.get_xaxis_transform(), ha="center", va="top"); ax.text(4.6, -0.16, "Wheat", transform=ax.get_xaxis_transform(), ha="center", va="top")
ax.set_ylabel("Gain in within-country R²"); ax.set_title("Satellite vigour adds skill"); ax.margins(y=0.06)
ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.26), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.6, fontsize=7)
ax=axs[1]
for ci,(crop,mk) in enumerate([("maize","o"),("wheat","s")]):
    w = F[F.crop==crop].pivot(index="test_year", columns="feature_set", values="R2_within_region")
    xs = np.array([ci-0.18, ci+0.18])
    for yr, r in w.iterrows():
        ax.plot(xs, np.maximum([r["Weather + soil"], r["+ NDVI + FPAR"]], FLOOR), color="#BBBBBB", lw=0.6, zorder=1)
    for xx,fs,c in [(xs[0],"Weather + soil","#8A8A8A"),(xs[1],"+ NDVI + FPAR",COL["+ NDVI + FPAR"])]:
        v = w[fs].values; clip = v < FLOOR
        ax.scatter(np.full((~clip).sum(), xx), v[~clip], s=10, color=c, marker=mk, zorder=2, lw=0)
        ax.scatter(np.full(clip.sum(), xx), np.full(clip.sum(), FLOOR), s=12, facecolor="white", edgecolor=c, marker="v", zorder=2, lw=0.8)
        ax.hlines(v.mean(), xx-0.1, xx+0.1, color="black", lw=1.1, zorder=3)
ax.text(1.0, FLOOR-0.04, "2024 below −0.3", ha="center", va="top", fontsize=7, color="#555555")
ax.axhline(0,color="#999999",lw=0.6,ls="--"); ax.set_xticks([0,1]); ax.set_xticklabels(["Maize","Wheat"]); ax.set_xlim(-0.5,1.5); ax.set_ylim(FLOOR-0.12, 0.56)
ax.set_ylabel("Within-region R² (next season)"); ax.set_title("Forecast skill")
ax.text(0.03,0.98,"grey = weather + soil\nblue = + NDVI + FPAR", transform=ax.transAxes, fontsize=7, color="#555555", va="top")
ax=axs[2]
ax.barh(yy, P.gain_NDVI_FPAR, color=cols, height=0.7); ax.axvline(0,color="black",lw=0.6)
ax.set_yticks(yy); ax.set_yticklabels(P.lab); ax.set_xlabel("Gain in within-country R²"); ax.set_title("Gain by country")
ax.legend(handles=[Patch(color="#1F4E89",label="Maize"),Patch(color="#C98A2E",label="Wheat")], loc="lower right", frameon=False, fontsize=7)
fig.tight_layout(w_pad=1.6)
for i,l in enumerate("abc"): panel_letter(axs[i], l, dx=-0.25 if i==0 else (-0.38 if i==1 else -0.45))
# Methods:
# 1. CY-Bench: 173,909 maize and 76,291 wheat region–year records; XGBoost on yield (t/ha) with country, weather, soil, soil moisture and year; crop-calendar dates excluded because they are constant within each region.
# 2. a: gain in within-country R² over weather + soil when NDVI, FPAR or both are added, per fold: leave-region-out (reg.) and leave-year-out (year), 5 folds each, and forward-in-time (fwd: train on earlier years, test each of the last 8 years); bar = mean.
# 3. b: forward-in-time within-region R² (skill against each region's mean over the training years) per test year, weather + soil vs + NDVI + FPAR; lines join the same year; bar = mean of all years; values below -0.3 (wheat 2024) drawn as open triangles at -0.3.
# 4. c: gain in within-country R² from adding NDVI + FPAR, per country with at least 1,000 records, from leave-region-out out-of-fold predictions.
fig.savefig("Figure_9.png"); f_ = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in f_.items() if v}); plt.close(fig)

# ---- Sensitivity check: CY-Bench NDVI/FPAR gains with the 2,212 zero-yield region-years removed
import os, numpy as np, pandas as pd, time
from scipy import stats
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
t0=time.time()
cb = pd.read_csv(WORK+"/.cache/cybench/cybench_season_features.csv", low_memory=False)
print("zero-yield rows:", (cb["yield"]==0).groupby(cb.crop).sum().to_dict(), "| by country (top):", cb[cb["yield"]==0].groupby(["crop","country"]).size().sort_values(ascending=False).head(6).to_dict())
WEATHER = ["tavg_mean","tmax_mean","tmax_days_gt30","prec_total","rad_mean","cwb_total","et0_total"]
SOIL = ["awc","bulk_density","drainage_class","ssm_mean","rsm_mean","year"]
FS = {"Weather + soil": WEATHER+SOIL, "+ NDVI + FPAR": WEATHER+SOIL+["ndvi_mean","ndvi_max","ndvi_p90","fpar_mean","fpar_max"]}
def model(num):
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["country"]), ("n","passthrough", num)])
    return make_pipeline(ct, XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42, tree_method="hist"))
def r2b(y,p,b): return 1-np.sum((y-p)**2)/np.sum((y-b)**2)
rows=[]
for crop in ["maize","wheat"]:
    d = cb[(cb.crop==crop)&(cb["yield"]>0)].reset_index(drop=True); y = d["yield"].values
    yrs = sorted(d.year.unique()); ty = yrs[-8:]
    schemes = {"Leave-region-out": list(GroupKFold(5, shuffle=True, random_state=42).split(d, y, d.adm_id)),
               "Leave-year-out": list(GroupKFold(5, shuffle=True, random_state=42).split(d, y, d.year)),
               "Forward (expanding)": [(np.where(d.year<Y)[0], np.where(d.year==Y)[0]) for Y in ty]}
    for sch, sp in schemes.items():
        for fsn, num in FS.items():
            for k,(tr,te) in enumerate(sp):
                p = model(num).fit(d.loc[tr,["country"]+num], y[tr]).predict(d.loc[te,["country"]+num])
                bc = d.loc[te,"country"].map(d.loc[tr].groupby("country")["yield"].mean()).fillna(y[tr].mean()).values
                br = d.loc[te,"adm_id"].map(d.loc[tr].groupby("adm_id")["yield"].mean()); br = br.fillna(pd.Series(bc,index=br.index)).values
                rows.append(dict(crop=crop, scheme=sch, feature_set=fsn, fold=k, n_train=len(tr), n_test=len(te), R2_within_country=r2b(y[te],p,bc), R2_within_region=(r2b(y[te],p,br) if sch!="Leave-region-out" else np.nan)))
        print(crop, sch, round(time.time()-t0), "s", flush=True)
M = pd.DataFrame(rows); M.to_csv("cyb2_nozero_fold_metrics.csv", index=False)
T=[]
for (crop,sch), s in M.groupby(["crop","scheme"]):
    for met in ["R2_within_country","R2_within_region"]:
        if sch=="Leave-region-out" and met=="R2_within_region": continue
        w = s.pivot(index="fold", columns="feature_set", values=met); dd = (w["+ NDVI + FPAR"]-w["Weather + soil"]).values; k=len(dd)
        t = dd.mean()/np.sqrt((1/k + s.n_test.mean()/s.n_train.mean())*dd.var(ddof=1))
        T.append(dict(crop=crop, scheme=sch, metric=met, base=w["Weather + soil"].mean(), with_sat=w["+ NDVI + FPAR"].mean(), gain=dd.mean(), p=2*stats.t.sf(abs(t),k-1), folds_improved=f"{(dd>0).sum()}/{k}"))
T = pd.DataFrame(T); T.to_csv("cyb2_nozero_tests.csv", index=False); pd.set_option("display.width",200); print(T.round(4).to_string())

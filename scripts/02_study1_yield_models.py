"""Study 1: RF, XGBoost and MLP on three feature sets, repeated 5x2 cross-validation.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Set up Study 1 feature sets and time one fold of each model
import time, numpy as np, pandas as pd, os
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
if 'dat' not in globals(): dat = pd.read_pickle(WORK+"/.cache/clean.pkl")
SENS = ["iot_sensor_density_per_ha","drone_usage_hours_per_month","satellite_monitoring_score","soil_moisture_percent",
        "avg_temperature_c","annual_rainfall_mm","fertilizer_kg_per_ha","pesticide_litre_per_ha","water_use_m3_per_ha","climate_stress_index"]
PRAC = ["farm_type","irrigation_type","soil_type"]
FS = {"Practice-only":(["crop"]+PRAC,[]), "Sensor-only":(["crop"],SENS), "Sensor+Practice":(["crop"]+PRAC,SENS)}
def make_model(name, cat, num):
    ct = ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat)]+([("n",StandardScaler(),num)] if num else []))
    if name=="RF": m = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5, n_jobs=2, random_state=42)
    elif name=="XGBoost": m = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=42)
    else: m = MLPRegressor(hidden_layer_sizes=(64,32), alpha=1e-3, early_stopping=True, max_iter=200, random_state=42)
    return make_pipeline(ct, m)
y = dat.log_yield.values
folds = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=42).split(dat))
tr,te = folds[0]
for mname in ["XGBoost","RF","NeuralNet(MLP)"]:
    cat,num = FS["Sensor+Practice"]; X = dat[cat+num]
    t=time.time(); mdl = make_model(mname,cat,num).fit(X.iloc[tr], y[tr]); p = mdl.predict(X.iloc[te])
    print(mname, round(time.time()-t,1),"s", "R2log", round(1-((y[te]-p)**2).sum()/((y[te]-y[te].mean())**2).sum(),4))

# ---- Study 1: repeated 5x2 cross-validation of 3 models x 3 feature sets
import time, pickle
def metrics(yt_log, yp_log, cropmean_te):
    yt, yp = np.exp(yt_log), np.exp(yp_log)
    sse = ((yt_log-yp_log)**2).sum()
    return dict(R2_log=1-sse/((yt_log-yt_log.mean())**2).sum(),
                R2_within_crop=1-sse/((yt_log-cropmean_te)**2).sum(),
                R2_tph=1-((yt-yp)**2).sum()/((yt-yt.mean())**2).sum(),
                RMSE_tph=np.sqrt(((yt-yp)**2).mean()), MAE_tph=np.abs(yt-yp).mean(),
                MAPE_pct=100*np.mean(np.abs(yt-yp)/yt))
rows=[]; oof = {}
t0=time.time()
for k,(tr,te) in enumerate(folds):
    cm = dat.iloc[tr].groupby("crop").log_yield.mean(); cmte = dat.crop.iloc[te].map(cm).values
    rows.append(dict(fold=k, model="Mean baseline", feature_set="None", **metrics(y[te], np.full(len(te), y[tr].mean()), cmte)))
    for fs,(cat,num) in FS.items():
        X = dat[cat+num]
        for mname in ["RF","XGBoost","NeuralNet(MLP)"]:
            p = make_model(mname,cat,num).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            rows.append(dict(fold=k, model=mname, feature_set=fs, **metrics(y[te], p, cmte)))
            if k<5: oof.setdefault((mname,fs), np.zeros(len(dat)))[te] = p
    print("fold",k,"done",round(time.time()-t0),"s", flush=True)
cv = pd.DataFrame(rows); cv.to_csv("study1_cv_fold_metrics.csv", index=False)
pickle.dump(oof, open(WORK+"/.cache/study1_oof.pkl","wb"))
summ = cv.groupby(["feature_set","model"])[["R2_log","R2_within_crop","R2_tph","RMSE_tph","MAE_tph","MAPE_pct"]].agg(["mean","std"]).round(4)
summ.columns = [f"{a}_{b}" for a,b in summ.columns]; summ.to_csv("table4_study1_model_performance.csv"); print(summ.to_string())

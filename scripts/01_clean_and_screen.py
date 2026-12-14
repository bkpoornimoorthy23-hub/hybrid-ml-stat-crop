"""Load the Kaggle data, remove leakage columns and outliers, descriptive table, normality and variance checks.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Load data, check imports, clean and screen
import pandas as pd, numpy as np, importlib, os
for m in ["sklearn","xgboost","shap","statsmodels","scikit_posthocs"]:
    try: importlib.import_module(m); print(m,"ok")
    except Exception as e: print(m,"MISSING")
raw = pd.read_csv(DATA+"/modern_agriculture_ai_crop_production_cleaned.csv")
print(raw.shape)
print(raw.isna().sum()[raw.isna().sum()>0])
for c in ["region","crop","farm_type","soil_type","irrigation_type","ai_system_used","technology_stack","risk_category","recommended_action"]:
    print(c, raw[c].nunique(), dict(raw[c].value_counts().head(12)))
print(raw[[c for c in raw.columns if c.startswith("flag_")]].sum())
print(raw.year.min(), raw.year.max())

# ---- Clean data, descriptive table, normality and variance screening
import pandas as pd, numpy as np, os
from scipy import stats
os.makedirs(WORK+"/.cache", exist_ok=True)
raw = pd.read_csv(DATA+"/modern_agriculture_ai_crop_production_cleaned.csv")
leak = ["production_tons","revenue_usd","profit_usd","yield_forecast_next_year_ton_per_ha"]
dat = raw[raw.flag_yield_outlier_z4==0].drop(columns=leak).reset_index(drop=True)
dat["log_yield"] = np.log(dat.yield_ton_per_ha)
print("rows kept", len(dat), "dropped", len(raw)-len(dat), "min yield", dat.yield_ton_per_ha.min())
dat.to_parquet(WORK+"/.cache/clean.parquet") if False else dat.to_pickle(WORK+"/.cache/clean.pkl")

SENS = ["iot_sensor_density_per_ha","drone_usage_hours_per_month","satellite_monitoring_score","soil_moisture_percent",
        "avg_temperature_c","annual_rainfall_mm","fertilizer_kg_per_ha","pesticide_litre_per_ha","water_use_m3_per_ha","climate_stress_index"]
num = SENS+["disease_risk_score","pest_risk_score","yield_ton_per_ha"]
desc = dat[num].describe().T[["mean","std","min","50%","max"]].rename(columns={"50%":"median"}).round(3)
desc.index.name="variable"; desc.to_csv("table1_descriptive_statistics.csv"); print(desc)

rng = np.random.default_rng(42); s = dat.sample(5000, random_state=42)
rows=[]
for v in ["yield_ton_per_ha","log_yield","disease_risk_score","pesticide_litre_per_ha","satellite_monitoring_score","soil_moisture_percent"]:
    W,p = stats.shapiro(s[v]); rows.append(dict(test="Shapiro-Wilk (n=5000 sample)",variable=v,group="all",statistic=W,df="",p_value=p,skew=stats.skew(dat[v])))
for v,g in [("log_yield","farm_type"),("yield_ton_per_ha","farm_type"),("disease_risk_score","crop"),("pesticide_litre_per_ha","risk_category")]:
    L,p = stats.levene(*[x[v].values for _,x in dat.groupby(g)], center="median")
    rows.append(dict(test="Levene (Brown-Forsythe)",variable=v,group=g,statistic=L,df=f"{dat[g].nunique()-1},{len(dat)-dat[g].nunique()}",p_value=p,skew=""))
scr = pd.DataFrame(rows); scr.to_csv("table2_assumption_checks.csv", index=False); print(scr.to_string())
# simple linear correlations with yield (pearson), within crop (log yield demeaned by crop)
dat["ly_c"] = dat.log_yield - dat.groupby("crop").log_yield.transform("mean")
corr = pd.DataFrame({v:[dat[v].corr(dat.yield_ton_per_ha), dat[v].corr(dat.ly_c)] for v in SENS}, index=["r_raw_yield","r_within_crop_logyield"]).T.round(3)
corr.to_csv("table3_linear_correlations.csv"); print(corr)
print(dat.groupby("crop").yield_ton_per_ha.agg(["mean","std","count"]).round(2))

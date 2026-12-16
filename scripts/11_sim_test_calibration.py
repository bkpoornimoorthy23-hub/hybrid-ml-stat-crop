"""Full simulation: false-alarm (type I error) and detection (power) rates of fold-comparison tests
for crop-yield models, on unstructured (Kaggle) and region-structured (CY-Bench maize) data.

Usage: python scripts/11_sim_test_calibration.py CELL REPS [BETA]
Cells
  K_null    Kaggle, random CV, true null (base+noise1 vs base+noise2, exchangeable)
  K_power   Kaggle, random CV, planted real effect: log yield += BETA * x
  C_null_b  CY-Bench, region-blocked CV, true null
  C_null_r  CY-Bench, random CV, true null
  C_power_b CY-Bench, region-blocked CV, planted real effect: yield += BETA * sd(yield) * x
  C_label   CY-Bench, region label Z (no transferable information): random and region-blocked CV
Each replicate draws a new subsample and new planted variables. For each comparison the script records the 10
paired fold differences of 5-fold CV repeated twice (naive paired t, Wilcoxon signed-rank, sign test, corrected
resampled t of Nadeau and Bengio) and, except in C_label, a separate 5x2 two-fold CV (Alpaydin's combined F-test).
Results are appended per replicate to sim_<cell>[_<beta>].csv; a rerun skips replicates already saved.
"""
import os, sys, time, zlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import DATA, WORK
OUTDIR = os.path.join(HERE, "..", "outputs", "tgfs_study", "sim"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)
from scipy import stats
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, GroupKFold, KFold

CELL = sys.argv[1]; REPS = int(sys.argv[2]); BETA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
OUT = ("sim_rf_" if os.environ.get("MODEL", "xgb") == "rf" else "sim_") + f"{CELL}" + (f"_{BETA:g}" if len(sys.argv) > 3 else "") + ".csv"
N = 3000; NJ = int(os.environ.get("NJOBS", "1"))

MODEL = os.environ.get("MODEL", "xgb")
def model():
    if MODEL == "rf":
        return RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=3, max_features=0.5, n_jobs=NJ, random_state=0)
    return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=NJ, verbosity=0)
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def scores(X, y, folds):
    return np.array([r2(y[te], model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])) for tr, te in folds])

def kfold_tests(d, ratio=0.25):
    k = len(d); m = d.mean(); s2 = d.var(ddof=1)
    p_naive = 2 * stats.t.sf(abs(m / np.sqrt(s2 / k)), k - 1) if s2 > 0 else 1.0
    p_corr = 2 * stats.t.sf(abs(m / np.sqrt((1 / k + ratio) * s2)), k - 1) if s2 > 0 else 1.0
    try: p_wil = stats.wilcoxon(d).pvalue
    except ValueError: p_wil = 1.0
    npos = int((d > 0).sum()); nz = int((d != 0).sum())
    p_sign = stats.binomtest(npos, nz).pvalue if nz else 1.0
    return dict(mean_diff=m, p_naive_t=p_naive, p_wilcoxon=p_wil, p_sign=p_sign, p_corrected_t=p_corr, folds_b_better=npos)

def f52_test(d52):
    # Alpaydin (1999) combined 5x2cv F-test; d52 has shape (5 replications, 2 folds)
    s2 = ((d52 - d52.mean(1, keepdims=True)) ** 2).sum(1)
    if s2.sum() <= 0: return dict(mean_diff_52=d52.mean(), p_f52=1.0)
    F = (d52 ** 2).sum() / (2 * s2.sum())
    return dict(mean_diff_52=d52.mean(), p_f52=stats.f.sf(F, 10, 5))

def folds_random(n, seed): return list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=seed).split(np.arange(n)))
def folds_group(g, seed):
    return [f for rs in (seed, seed + 7919) for f in GroupKFold(n_splits=5, shuffle=True, random_state=rs).split(np.arange(len(g)), groups=g)]
def folds52_random(n, seed): return [list(KFold(2, shuffle=True, random_state=seed * 10 + i).split(np.arange(n))) for i in range(5)]
def folds52_group(g, seed): return [list(GroupKFold(2, shuffle=True, random_state=seed * 10 + i).split(np.arange(len(g)), groups=g)) for i in range(5)]

def compare(XA, XB, y, f10, f52=None):
    d = scores(XB, y, f10) - scores(XA, y, f10); r = kfold_tests(d)
    if f52 is not None:
        d52 = np.array([scores(XB, y, f) - scores(XA, y, f) for f in f52]); r.update(f52_test(d52))
    return r

# ---- data
if CELL.startswith("K"):
    kg = pd.read_csv(DATA + "/modern_agriculture_ai_crop_production_cleaned.csv")
    kg = kg[kg.flag_yield_outlier_z4 != 1].reset_index(drop=True)
    KY = np.log(kg.yield_ton_per_ha.values)
    KX = pd.get_dummies(kg[["crop"]]).astype(float).join(kg[["iot_sensor_density_per_ha", "drone_usage_hours_per_month",
         "satellite_monitoring_score", "soil_moisture_percent", "avg_temperature_c", "annual_rainfall_mm",
         "fertilizer_kg_per_ha", "pesticide_litre_per_ha", "water_use_m3_per_ha", "climate_stress_index"]])
else:
    cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv")
    cb = cb[(cb.crop == "maize") & (cb["yield"] > 0)].reset_index(drop=True)
    WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
          "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
    REGS = cb.adm_id.unique()

done = set(pd.read_csv(OUT).rep) if os.path.exists(OUT) else set()
t0 = time.time(); nd = 0
for rep in range(REPS):
    if rep in done: continue
    rng = np.random.default_rng(zlib.crc32(f"{CELL}|{BETA:g}|{rep}".encode()))  # deterministic (was Python hash(), randomised per process)
    rows = []
    if CELL.startswith("K"):
        s = rng.choice(len(KX), N, replace=False); X = KX.iloc[s].reset_index(drop=True); y = KY[s].copy()
        f10 = folds_random(N, rep); f52 = folds52_random(N, rep)
        if CELL == "K_null":
            r = compare(X.assign(v=rng.normal(size=N)), X.assign(v=rng.normal(size=N)), y, f10, f52)
        else:
            x = rng.normal(size=N); y = y + BETA * x
            r = compare(X.assign(v=rng.normal(size=N)), X.assign(v=x), y, f10, f52)
        rows.append(dict(rep=rep, cell=CELL, scheme="random", beta=BETA, **r))
    else:
        regs = rng.choice(REGS, 400, replace=False); c = cb[cb.adm_id.isin(regs)]
        c = c.sample(min(N, len(c)), random_state=rep).reset_index(drop=True); n = len(c)
        X = pd.get_dummies(c[["country"]]).astype(float).join(c[WS]); y = c["yield"].values.copy(); g = c.adm_id.values
        if CELL in ("C_null_b", "C_power_b"):
            f10, f52, sch = folds_group(g, rep), folds52_group(g, rep), "region-blocked"
        elif CELL == "C_null_r":
            f10, f52, sch = folds_random(n, rep), folds52_random(n, rep), "random"
        if CELL in ("C_null_b", "C_null_r"):
            r = compare(X.assign(v=rng.normal(size=n)), X.assign(v=rng.normal(size=n)), y, f10, f52)
            rows.append(dict(rep=rep, cell=CELL, scheme=sch, beta=0.0, **r))
        elif CELL == "C_power_b":
            x = rng.normal(size=n); y = y + BETA * y.std() * x
            r = compare(X.assign(v=rng.normal(size=n)), X.assign(v=x), y, f10, f52)
            rows.append(dict(rep=rep, cell=CELL, scheme=sch, beta=BETA, **r))
        elif CELL == "C_label":
            code = pd.Series(rng.uniform(size=len(regs)), index=regs); Z = c.adm_id.map(code).values
            for sch, f10 in [("random", folds_random(n, rep)), ("region-blocked", folds_group(g, rep))]:
                r = compare(X.assign(v=rng.normal(size=n)), X.assign(v=Z), y, f10)
                rows.append(dict(rep=rep, cell=CELL, scheme=sch, beta=0.0, **r))
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    nd += 1
    if nd % 10 == 0: print(f"{OUT}: {len(done)+nd} reps, {time.time()-t0:.0f} s", flush=True)
print(f"{OUT}: finished, {time.time()-t0:.0f} s", flush=True)

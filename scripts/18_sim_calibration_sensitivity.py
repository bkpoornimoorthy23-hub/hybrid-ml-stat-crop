"""Sensitivity of the fold-level test calibration (Table 1) to the setting, region-blocked CV only.

Usage: python scripts/18_sim_calibration_sensitivity.py VARIANT CELL REPS        (CELL = null | power; power uses beta = 0.13)
Variants (baseline: maize, 400 regions, 5-fold CV repeated twice, XGBoost, 3,000 records):
  reg100   maize, 100 regions          reg1000  maize, 1,000 regions
  k10      maize, 400 regions, 10-fold CV repeated twice (corrected t uses n_test/n_train = 1/9)
  rf       maize, 400 regions, Random Forest (100 trees, max depth 12, min leaf 3, max features 0.5)
  wheat    wheat, 400 regions
As in sim_test_calibration.py, each replicate draws a new subsample; under 'null' models A and B each receive
their own independent noise column (exchangeable), under 'power' B receives a planted x with
yield += 0.13 * sd(yield) * x. Besides the p-values the script saves the mean and SD of the paired fold
differences, so the true variance of the mean difference can be compared with the naive and corrected estimates.
Seeds are deterministic (CRC32 of variant, cell and replicate). Output: sens_<variant>_<cell>.csv (resumable).
"""
import os, sys, time, zlib, numpy as np, pandas as pd
from scipy import stats
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

VAR, CELL, REPS = sys.argv[1], sys.argv[2], int(sys.argv[3]); BETA = 0.13 if CELL == "power" else 0.0
CROP = "wheat" if VAR == "wheat" else "maize"; NREG = {"reg100": 100, "reg1000": 1000}.get(VAR, 400)
K = 10 if VAR == "k10" else 5; N = 3000; OUT = f"sens_{VAR}_{CELL}.csv"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import WORK; CB = WORK + "/.cache/cybench/cybench_season_features.csv"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "tgfs_study", "rev"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)

def model():
    if VAR == "rf":
        return RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=3, max_features=0.5, n_jobs=1, random_state=0)
    return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=1, verbosity=0)
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def scores(X, y, folds): return np.array([r2(y[te], model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])) for tr, te in folds])

def tests(d, ratio):
    k = len(d); m = d.mean(); s2 = d.var(ddof=1)
    p_naive = 2 * stats.t.sf(abs(m / np.sqrt(s2 / k)), k - 1) if s2 > 0 else 1.0
    p_corr = 2 * stats.t.sf(abs(m / np.sqrt((1 / k + ratio) * s2)), k - 1) if s2 > 0 else 1.0
    try: p_wil = stats.wilcoxon(d).pvalue
    except ValueError: p_wil = 1.0
    npos = int((d > 0).sum()); nz = int((d != 0).sum())
    return dict(mean_diff=m, sd_diff=float(np.sqrt(s2)), n_diff=k, p_naive_t=p_naive, p_wilcoxon=p_wil,
                p_sign=stats.binomtest(npos, nz).pvalue if nz else 1.0, p_corrected_t=p_corr)

def f52(d52):
    s2 = ((d52 - d52.mean(1, keepdims=True)) ** 2).sum(1)
    return dict(mean_diff_52=d52.mean(), p_f52=1.0 if s2.sum() <= 0 else stats.f.sf((d52 ** 2).sum() / (2 * s2.sum()), 10, 5))

cb = pd.read_csv(CB); cb = cb[(cb.crop == CROP) & (cb["yield"] > 0)].reset_index(drop=True)
WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
      "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
REGS = cb.adm_id.unique()
done = set(pd.read_csv(OUT).rep) if os.path.exists(OUT) else set(); t0 = time.time()
for rep in range(REPS):
    if rep in done: continue
    seed = zlib.crc32(f"{VAR}|{CELL}|{rep}".encode()); rng = np.random.default_rng(seed)
    regs = rng.choice(REGS, NREG, replace=False); c = cb[cb.adm_id.isin(regs)]
    c = c.sample(min(N, len(c)), random_state=seed % 2**31).reset_index(drop=True); n = len(c)
    X = pd.get_dummies(c[["country"]]).astype(float).join(c[WS]); y = c["yield"].values.copy(); g = c.adm_id.values
    f10 = [f for rs in (seed % 10**6, seed % 10**6 + 7919) for f in GroupKFold(n_splits=K, shuffle=True, random_state=rs).split(np.arange(n), groups=g)]
    f52s = [list(GroupKFold(2, shuffle=True, random_state=seed % 10**6 + 31 * i).split(np.arange(n), groups=g)) for i in range(5)]
    vA = rng.normal(size=n)
    if CELL == "null": vB = rng.normal(size=n)
    else: vB = rng.normal(size=n); y = y + BETA * y.std() * vB
    XA, XB = X.assign(v=vA), X.assign(v=vB)
    d = scores(XB, y, f10) - scores(XA, y, f10); r = tests(d, ratio=1 / (K - 1))
    r.update(f52(np.array([scores(XB, y, f) - scores(XA, y, f) for f in f52s])))
    pd.DataFrame([dict(rep=rep, variant=VAR, cell=CELL, beta=BETA, n=n, n_regions=len(np.unique(g)), **r)]).to_csv(
        OUT, mode="a", header=not os.path.exists(OUT), index=False)
    if (rep + 1) % 20 == 0: print(f"{OUT}: {rep + 1} reps, {time.time() - t0:.0f} s", flush=True)
print(f"{OUT}: finished, {time.time() - t0:.0f} s", flush=True)

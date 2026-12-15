"""Pilot of the proposed region-level test for comparing two crop-yield models under region-blocked CV.

For each replicate (CY-Bench maize, 400 random regions, up to 3,000 region-years):
  - 5-fold region-blocked CV repeated twice; both models (A, B) are fitted on identical folds.
  - Existing fold-level tests on the 10 paired fold R² differences: naive paired t, sign test, corrected resampled t.
  - Proposed region-level tests on d_g = mean over region g's records of (squared error of A - squared error of B),
    averaged over the 2 repeats (each region is always predicted by a model that never saw it):
        perm  : sign-flip permutation test of mean(d_g) = 0 (4,999 flips, two-sided)
        gt    : one-sample t-test of d_g
        gwil  : Wilcoxon signed-rank test of d_g
Cells: null (base+noise1 vs base+noise2), power (planted effect BETA * sd(yield) * x), label (region code, no transferable info).
Usage: python scripts/12_sim_region_test.py CELL REPS [BETA]   -> appends to gsim_<cell>[_<beta>].csv, resumable.
"""
import os, sys, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import DATA, WORK
OUTDIR = os.path.join(HERE, "..", "outputs", "tgfs_study", "gsim"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)
from scipy import stats
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold

CELL = sys.argv[1]; REPS = int(sys.argv[2]); BETA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
OUT = f"gsim_{CELL}" + (f"_{BETA:g}" if len(sys.argv) > 3 else "") + ".csv"
N = 3000; NPERM = 4999

cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv")
cb = cb[(cb.crop == "maize") & (cb["yield"] > 0)].reset_index(drop=True)
WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
      "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
REGS = cb.adm_id.unique()

def model(): return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=2, verbosity=0)
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

def run(XA, XB, y, g, seed):
    fold_d, sqA, sqB = [], np.zeros((2, len(y))), np.zeros((2, len(y)))
    for k, rs in enumerate((seed, seed + 7919)):
        for tr, te in GroupKFold(n_splits=5, shuffle=True, random_state=rs).split(XA, groups=g):
            pa = model().fit(XA.iloc[tr], y[tr]).predict(XA.iloc[te]); pb = model().fit(XB.iloc[tr], y[tr]).predict(XB.iloc[te])
            fold_d.append(r2(y[te], pb) - r2(y[te], pa)); sqA[k, te] = (y[te] - pa) ** 2; sqB[k, te] = (y[te] - pb) ** 2
    d = np.array(fold_d); k = len(d); m = d.mean(); s2 = d.var(ddof=1)
    out = dict(mean_diff=m,
               p_naive_t=2 * stats.t.sf(abs(m / np.sqrt(s2 / k)), k - 1),
               p_corrected_t=2 * stats.t.sf(abs(m / np.sqrt((1 / k + 0.25) * s2)), k - 1),
               p_sign=stats.binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue if (d != 0).any() else 1.0)
    dg = pd.Series((sqA - sqB).mean(0)).groupby(g).mean().values          # region-level gains of B over A
    rng = np.random.default_rng(seed + 99)
    obs = dg.mean(); flips = rng.choice([-1.0, 1.0], size=(NPERM, len(dg)))
    perm = (flips * dg).mean(1)
    out.update(n_regions=len(dg), mean_region_gain=obs,
               p_perm=(1 + (np.abs(perm) >= abs(obs)).sum()) / (NPERM + 1),
               p_gt=stats.ttest_1samp(dg, 0).pvalue,
               p_gwil=stats.wilcoxon(dg).pvalue if (dg != 0).any() else 1.0)
    return out

done = set(pd.read_csv(OUT).rep) if os.path.exists(OUT) else set()
t0 = time.time(); nd = 0
for rep in range(REPS):
    if rep in done: continue
    rng = np.random.default_rng(hash(("g", CELL, round(BETA, 6), rep)) % 2**32)
    regs = rng.choice(REGS, 400, replace=False); c = cb[cb.adm_id.isin(regs)]
    c = c.sample(min(N, len(c)), random_state=rep).reset_index(drop=True); n = len(c)
    X = pd.get_dummies(c[["country"]]).astype(float).join(c[WS]); y = c["yield"].values.copy(); g = c.adm_id.values
    if CELL == "null":
        XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=rng.normal(size=n))
    elif CELL == "power":
        x = rng.normal(size=n); y = y + BETA * y.std() * x; XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=x)
    elif CELL == "label":
        code = pd.Series(rng.uniform(size=len(regs)), index=regs); XA, XB = X.assign(v=rng.normal(size=n)), X.assign(v=c.adm_id.map(code).values)
    r = run(XA, XB, y, g, rep)
    pd.DataFrame([dict(rep=rep, cell=CELL, beta=BETA, **r)]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    nd += 1
    if nd % 10 == 0: print(f"{OUT}: {len(done)+nd} reps, {time.time()-t0:.0f} s", flush=True)
print(f"{OUT}: finished, {time.time()-t0:.0f} s", flush=True)

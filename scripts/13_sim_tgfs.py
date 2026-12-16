"""Simulation: does each selection method admit useless and region-label variables, and does it find a real one?

Per replicate (CY-Bench maize, 300 random regions, all their region-years):
  base: country indicators (always in). Candidates (each one column):
    real  : tavg_mean, prec_total, cwb_total, rad_mean, ssm_mean, awc, ndvi_max, fpar_mean   (truth unknown)
    calendar: sos, eos, season_days                (real, constant within region)
    label : label1, label2                          (planted: random constant per region, no information)
    noise : noise1, noise2, noise3                  (planted: pure noise)
    signal: signal                                   (planted real effect: yield += BETA * sd(yield) * signal)
  25% of regions are held out first (outer test); selection uses the other 75% only.
Records, per method: selected candidates, steps, held-out-region R² of base+selected, run time.
Usage: python scripts/13_sim_tgfs.py [START:]END [METHODS comma-separated]  -> tgfs_sim.csv (resumable per rep x method)
"""
import os, sys, time, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import DATA, WORK
OUTDIR = os.path.join(HERE, "..", "outputs", "tgfs_study", "tgfs_sim"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)
from tgfs import run_method, holdout_r2

R0, R1 = (int(v) for v in sys.argv[1].split(":")) if ":" in sys.argv[1] else (0, int(sys.argv[1]))
METHODS = (sys.argv[2] if len(sys.argv) > 2 else "tgfs_t,score_random,score_blocked,se_blocked").split(",")
OUT = os.environ.get("OUT", "tgfs_sim.csv"); BETA = 0.15; NREG = 300; NMAX = 10**9
cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv")
cb = cb[(cb.crop == "maize") & (cb["yield"] > 0)].reset_index(drop=True)
REAL = ["tavg_mean", "prec_total", "cwb_total", "rad_mean", "ssm_mean", "awc", "ndvi_max", "fpar_mean"]
CAL = ["sos", "eos", "season_days"]
REGS = cb.adm_id.unique()
done = set()
if os.path.exists(OUT):
    d0 = pd.read_csv(OUT); done = set(zip(d0.rep, d0.method))

t00 = time.time()
for rep in range(R0, R1):
    if all((rep, m) in done for m in METHODS): continue
    rng = np.random.default_rng(424242 + rep)
    regs = rng.choice(REGS, NREG, replace=False); c = cb[cb.adm_id.isin(regs)]
    c = c.sample(min(NMAX, len(c)), random_state=rep).reset_index(drop=True); n = len(c)
    X = pd.get_dummies(c[["country"]], dtype=float).join(c[REAL + CAL])
    base = [col for col in X.columns if col.startswith("country_")]
    for i in (1, 2):
        X[f"label{i}"] = c.adm_id.map(pd.Series(rng.uniform(size=NREG), index=regs)).values
    for i in (1, 2, 3):
        X[f"noise{i}"] = rng.normal(size=n)
    X["signal"] = rng.normal(size=n)
    y = c["yield"].values + BETA * c["yield"].values.std() * X["signal"].values
    g = c.adm_id.values
    cands = {k: [k] for k in REAL + CAL + ["label1", "label2", "noise1", "noise2", "noise3", "signal"]}
    # outer split by region
    test_regs = rng.choice(regs, int(0.25 * NREG), replace=False)
    te = np.where(np.isin(g, test_regs))[0]; tr = np.where(~np.isin(g, test_regs))[0]
    Xtr, ytr, gtr = X.iloc[tr].reset_index(drop=True), y[tr], g[tr]
    for m in METHODS:
        if (rep, m) in done: continue
        t0 = time.time()
        S, log = run_method(m, Xtr, ytr, gtr, cands, base_cols=base, seed=rep)
        cols = base + [k for s in S for k in cands[s]]
        r2 = holdout_r2(X, y, cols, tr, te)
        row = dict(rep=rep, method=m, n_selected=len(S), selected="|".join(S), holdout_r2=r2,
                   signal_in=int("signal" in S), n_noise=sum(s.startswith("noise") for s in S),
                   n_label=sum(s.startswith("label") for s in S), n_cal=sum(s in CAL for s in S),
                   n_real=sum(s in REAL for s in S), seconds=time.time() - t0, log=json.dumps(log))
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"rep {rep} done, {time.time()-t00:.0f} s", flush=True)
print("finished", flush=True)

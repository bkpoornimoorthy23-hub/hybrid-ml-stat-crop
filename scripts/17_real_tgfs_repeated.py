"""Repeated application of the selection rules to real data (stability over region samples and held-out splits).

Replicate r draws its own sample of 800 regions (CY-Bench) and its own controls and held-out split with
numpy seed 2027 + r, and uses selection seed 7 + r. Replicate 0 is exactly the single run reported first
(real_tgfs.py). Methods: tgfs_t, score_random, score_blocked, se_blocked and stabsel (stability selection).
Usage: python scripts/17_real_tgfs_repeated.py DATASET START:END [METHODS]   -> realrep_<dataset>.csv (resumable per rep x method)
"""
import os, sys, time, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tgfs import run_method, holdout_r2
from config import WORK
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "tgfs_study", "rev"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)

DS = sys.argv[1]; R0, R1 = (int(v) for v in sys.argv[2].split(":"))
METHODS = (sys.argv[3] if len(sys.argv) > 3 else "tgfs_t,stabsel,se_blocked,score_blocked,score_random").split(",")
OUT = f"realrep_{DS}.csv"
if DS in ("maize", "wheat"):
    CB = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv"); CB = CB[(CB.crop == DS) & (CB["yield"] > 0)]
else:
    FD = pd.read_pickle(WORK + "/.cache/ext/fao_model.pkl").reset_index(drop=True)
done = set()
if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.rep, d0.method))

for rep in range(R0, R1):
    if all((rep, m) in done for m in METHODS): continue
    rng = np.random.default_rng(2027 + rep)
    if DS in ("maize", "wheat"):
        regs = rng.choice(CB.adm_id.unique(), 800, replace=False)
        c = CB[CB.adm_id.isin(regs)].reset_index(drop=True)
        WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
              "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
        SAT = ["ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max"]; CAL = ["sos", "eos", "season_days"]
        X = pd.get_dummies(c[["country"]], dtype=float).join(c[WS + SAT + CAL])
        base = [k for k in X.columns if k.startswith("country_")]
        g = c.adm_id.values; y = c["yield"].values; cands = {k: [k] for k in WS + SAT + CAL}
    else:
        X = pd.get_dummies(FD[["Item"]], dtype=float).join(FD[["temp", "rain", "log_pest", "Year"]])
        base = [k for k in X.columns if k.startswith("Item_")]
        ctry = pd.get_dummies(FD[["Area"]], dtype=float); X = X.join(ctry)
        g = FD.Area.values; y = FD.log_yield.values
        cands = {k: [k] for k in ["temp", "rain", "log_pest", "Year"]}; cands["country"] = list(ctry.columns)
    ug = np.unique(g)
    X["ctrl_noise"] = rng.normal(size=len(y))
    X["ctrl_label"] = pd.Series(g).map(pd.Series(rng.uniform(size=len(ug)), index=ug)).values
    cands["ctrl_noise"] = ["ctrl_noise"]; cands["ctrl_label"] = ["ctrl_label"]
    test_g = rng.choice(ug, int(0.25 * len(ug)), replace=False)
    te = np.where(np.isin(g, test_g))[0]; tr = np.where(~np.isin(g, test_g))[0]
    Xtr = X.iloc[tr].reset_index(drop=True)
    r2_base = holdout_r2(X, y, base, tr, te)
    for m in METHODS:
        if (rep, m) in done: continue
        t0 = time.time()
        S, log = run_method(m, Xtr, y[tr], g[tr], cands, base_cols=base, seed=7 + rep)
        cols = base + [k for s in S for k in cands[s]]
        pd.DataFrame([dict(dataset=DS, rep=rep, method=m, n_records=len(y), n_selected=len(S), selected="|".join(S),
                           holdout_r2=holdout_r2(X, y, cols, tr, te), holdout_r2_base=r2_base,
                           ctrl_noise_in=int("ctrl_noise" in S), ctrl_label_in=int("ctrl_label" in S),
                           seconds=time.time() - t0, log=json.dumps(log))]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"{DS} rep {rep} {m}: {len(S)} selected, {time.time() - t0:.0f} s", flush=True)

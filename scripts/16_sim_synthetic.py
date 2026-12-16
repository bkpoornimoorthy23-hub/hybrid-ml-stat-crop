"""Fully synthetic grouped data with known truth: which variables does each selection rule admit?

Per replicate: 10 countries x 25 regions each (250 regions), 16 records per region (4,000 records).
  y = country effect + region effect + 0.5*s1 + 0.5*s2 + 0.5*(s3^2 - 1)/sqrt(2) + 0.25*(w1 + w2 + w3) + e
  Every continuous candidate x = sqrt(0.5)*a_region + sqrt(0.5)*e_record (spatially structured, like weather).
  Candidates (14): strong s1, s2 (linear), s3 (nonlinear); weak w1-w3; region-structured nulls n1-n6;
  region labels L1, L2 (random constant per region). Base: country indicators.
Cells: signal (as above), null (all effects 0: every selection is false). 25% of regions are held out first.
Usage: python scripts/16_sim_synthetic.py CELL START:END [METHODS]  -> synth_<cell>.csv (resumable per rep x method)
"""
import os, sys, time, json, zlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tgfs import run_method, holdout_r2
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "tgfs_study", "rev"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)

CELL = sys.argv[1]; R0, R1 = (int(v) for v in sys.argv[2].split(":"))
METHODS = (sys.argv[3] if len(sys.argv) > 3 else
           "tgfs_t,tgfs_fold,tgfs_nomax,tgfs_eqw,stabsel,se_blocked,score_blocked,score_random").split(",")
OUT = os.environ.get("OUT", f"synth_{CELL}.csv"); NC, RPC, NPR = 10, 25, 16
STRONG, WEAK = ["s1", "s2", "s3"], ["w1", "w2", "w3"]; NULLS = [f"n{i}" for i in range(1, 7)]; LABELS = ["L1", "L2"]

def make(rep):
    rng = np.random.default_rng(zlib.crc32(f"synth|{CELL}|{rep}".encode()))
    R = NC * RPC; reg = np.repeat(np.arange(R), NPR); ctry = reg // RPC; n = len(reg)
    y = rng.normal(0, 1, NC)[ctry] + rng.normal(0, 0.7, R)[reg] + rng.normal(0, 1, n)
    X = pd.get_dummies(pd.Series(ctry, name="c").astype(str), prefix="country", dtype=float)
    for v in STRONG + WEAK + NULLS:
        X[v] = np.sqrt(0.5) * rng.normal(size=R)[reg] + np.sqrt(0.5) * rng.normal(size=n)
    for v in LABELS: X[v] = rng.uniform(size=R)[reg]
    if CELL == "signal":
        y = y + 0.5 * X.s1 + 0.5 * X.s2 + 0.5 * (X.s3 ** 2 - 1) / np.sqrt(2) + 0.25 * (X.w1 + X.w2 + X.w3)
    test = rng.choice(R, R // 4, replace=False)
    te = np.where(np.isin(reg, test))[0]; tr = np.where(~np.isin(reg, test))[0]
    return X, np.asarray(y, float), reg, tr, te

if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.rep, d0.method))
    cands = {k: [k] for k in STRONG + WEAK + NULLS + LABELS}
    for rep in range(R0, R1):
        if all((rep, m) in done for m in METHODS): continue
        X, y, g, tr, te = make(rep); base = [c for c in X.columns if c.startswith("country_")]
        Xtr = X.iloc[tr].reset_index(drop=True)
        oracle = holdout_r2(X, y, base + STRONG + WEAK, tr, te) if CELL == "signal" else holdout_r2(X, y, base, tr, te)
        for m in METHODS:
            if (rep, m) in done: continue
            t0 = time.time(); S, log = run_method(m, Xtr, y[tr], g[tr], cands, base_cols=base, seed=rep)
            cols = base + [k for s in S for k in cands[s]]
            pd.DataFrame([dict(rep=rep, cell=CELL, method=m, n_selected=len(S), selected="|".join(S),
                n_strong=sum(s in STRONG for s in S), n_weak=sum(s in WEAK for s in S), n_null=sum(s in NULLS for s in S),
                n_label=sum(s in LABELS for s in S), holdout_r2=holdout_r2(X, y, cols, tr, te), oracle_r2=oracle,
                seconds=time.time() - t0, log=json.dumps(log))]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"{CELL} rep {rep} done", flush=True)

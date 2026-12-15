"""Apply the four selection methods to real data, with two planted negative controls.

Datasets
  maize / wheat : CY-Bench, 800 random regions (all their years). Base: country indicators. Groups: region.
      candidates: weather and soil (13, incl. year), satellite (NDVI x3, FPAR x2), crop calendar (sos, eos,
      season_days; constant within region), controls: ctrl_noise (pure noise), ctrl_label (random code per region).
  fao : FAO/World Bank, 13,130 country-crop-years. Base: crop indicators. Groups: country. Target: log yield.
      candidates: temp, rain, log_pest (national total), Year, country (block of indicators), ctrl_noise, ctrl_label.
25% of groups are held out first; selection uses the rest; the held-out groups give R² of the selected model.
Usage: python scripts/14_real_tgfs.py DATASET [METHODS]   -> real_<dataset>.csv (one row per method, resumable)
"""
import os, sys, time, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import DATA, WORK
OUTDIR = os.path.join(HERE, "..", "outputs", "tgfs_study", "real_tgfs"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)
from tgfs import select, holdout_r2

DS = sys.argv[1]; METHODS = (sys.argv[2] if len(sys.argv) > 2 else "tgfs_t,score_random,score_blocked,se_blocked").split(",")
OUT = f"real_{DS}.csv"; rng = np.random.default_rng(2027)
if DS in ("maize", "wheat"):
    cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv")
    cb = cb[(cb.crop == DS) & (cb["yield"] > 0)]
    regs = rng.choice(cb.adm_id.unique(), 800, replace=False)
    c = cb[cb.adm_id.isin(regs)].reset_index(drop=True)
    WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
          "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
    SAT = ["ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max"]; CAL = ["sos", "eos", "season_days"]
    X = pd.get_dummies(c[["country"]], dtype=float).join(c[WS + SAT + CAL])
    base = [k for k in X.columns if k.startswith("country_")]
    g = c.adm_id.values; y = c["yield"].values
    cands = {k: [k] for k in WS + SAT + CAL}
else:
    fd = pd.read_pickle(WORK + "/.cache/ext/fao_model.pkl").reset_index(drop=True)
    X = pd.get_dummies(fd[["Item"]], dtype=float).join(fd[["temp", "rain", "log_pest", "Year"]])
    base = [k for k in X.columns if k.startswith("Item_")]
    ctry = pd.get_dummies(fd[["Area"]], dtype=float); X = X.join(ctry)
    g = fd.Area.values; y = fd.log_yield.values
    cands = {k: [k] for k in ["temp", "rain", "log_pest", "Year"]}; cands["country"] = list(ctry.columns)
ug = np.unique(g)
X["ctrl_noise"] = rng.normal(size=len(y))
X["ctrl_label"] = pd.Series(g).map(pd.Series(rng.uniform(size=len(ug)), index=ug)).values
cands["ctrl_noise"] = ["ctrl_noise"]; cands["ctrl_label"] = ["ctrl_label"]
test_g = rng.choice(ug, int(0.25 * len(ug)), replace=False)
te = np.where(np.isin(g, test_g))[0]; tr = np.where(~np.isin(g, test_g))[0]
Xtr, ytr, gtr = X.iloc[tr].reset_index(drop=True), y[tr], g[tr]
print(DS, "records", len(y), "groups", len(ug), "candidates", len(cands), flush=True)
done = set(pd.read_csv(OUT).method) if os.path.exists(OUT) else set()
for m in METHODS:
    if m in done: continue
    t0 = time.time()
    S, log = select(Xtr, ytr, gtr, cands, base_cols=base, method=m, seed=7)
    cols = base + [k for s in S for k in cands[s]]
    r2 = holdout_r2(X, y, cols, tr, te); r2_base = holdout_r2(X, y, base, tr, te)
    pd.DataFrame([dict(dataset=DS, method=m, n_selected=len(S), selected="|".join(S), holdout_r2=r2, holdout_r2_base=r2_base,
                       ctrl_noise_in=int("ctrl_noise" in S), ctrl_label_in=int("ctrl_label" in S),
                       seconds=time.time() - t0, log=json.dumps(log))]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"{DS} {m}: {len(S)} selected ({'|'.join(S)}), held-out R2 {r2:.3f}, {time.time()-t0:.0f} s", flush=True)

"""Summaries of the revision experiments (reads ./rev or TGFS_REV_DIR; writes rev_*.csv there).
  rev_synth.csv      synthetic multi-signal and global-null simulation, per rule (Table 5)
  rev_abl.csv        CY-Bench selection simulation incl. ablations and stability selection (Table 3 extended)
  rev_real.csv       repeated real-data selection: R² mean/SD, controls admitted, variables (Table 4 extended)
  rev_realfreq.csv   selection frequency of every candidate, per dataset x rule (Figure 4)
  rev_sens.csv       calibration sensitivity of the fold-level tests (Table 2 new)
Rates carry Wilson 95% intervals."""
import glob, os, numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint
D0 = os.environ.get("TGFS_REV_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "tgfs_study", "rev")); os.chdir(D0)
def W(k, n): lo, hi = proportion_confint(k, n, method="wilson"); return lo, hi
ORDER = ["tgfs_t", "tgfs_eqw", "tgfs_nomax", "tgfs_fold", "stabsel", "se_blocked", "score_blocked", "score_random"]

# ---- synthetic
if glob.glob("synth_*.csv"):
    S = pd.concat([pd.read_csv(f, keep_default_na=False) for f in glob.glob("synth_*.csv")], ignore_index=True); rows = []
    for (cell, m), g in S.groupby(["cell", "method"]):
        n = len(g); nf = g.n_null + g.n_label; anyf = int((nf > 0).sum()); lo, hi = W(anyf, n)
        fdp = np.where(g.n_selected > 0, nf / g.n_selected.clip(lower=1), 0.0)
        rows.append(dict(cell={"null": "global_null"}.get(cell, cell), method=m, n=n, strong_found=g.n_strong.mean() / 3, weak_found=g.n_weak.mean() / 3,
                         any_false=anyf / n, any_false_lo=lo, any_false_hi=hi, mean_false=nf.mean(), fdr=fdp.mean(),
                         any_label=(g.n_label > 0).mean(), mean_selected=g.n_selected.mean(), holdout_r2=g.holdout_r2.mean(),
                         holdout_r2_se=g.holdout_r2.std(ddof=1) / np.sqrt(n), oracle_r2=g.oracle_r2.mean(), seconds=g.seconds.mean()))
    R = pd.DataFrame(rows); R["o"] = R.method.map(ORDER.index); R.sort_values(["cell", "o"]).drop(columns="o").to_csv("rev_synth.csv", index=False)

# ---- CY-Bench selection simulation with ablations (original four rules from ../tgfs_sim)
A = [pd.read_csv(f) for f in glob.glob("tgfs_sim_abl*.csv") + glob.glob(os.path.join(D0, "..", "tgfs_sim", "*.csv"))]
if A:
    A = pd.concat(A, ignore_index=True); rows = []
    for m, g in A.groupby("method"):
        n = len(g); r = dict(method=m, n=n)
        for col, x in [("any_noise", g.n_noise > 0), ("any_label", g.n_label > 0), ("any_calendar", g.n_cal > 0), ("signal_found", g.signal_in > 0)]:
            k = int(x.sum()); lo, hi = W(k, n); r.update({col: k / n, col + "_lo": lo, col + "_hi": hi})
        r.update(mean_selected=g.n_selected.mean(), mean_real=g.n_real.mean(), holdout_r2=g.holdout_r2.mean(),
                 holdout_r2_se=g.holdout_r2.std(ddof=1) / np.sqrt(n), seconds=g.seconds.mean()); rows.append(r)
    R = pd.DataFrame(rows); R["o"] = R.method.map(ORDER.index); R.sort_values("o").drop(columns="o").to_csv("rev_abl.csv", index=False)

# ---- repeated real data
if glob.glob("realrep_*.csv"):
    Q = pd.concat([pd.read_csv(f, keep_default_na=False) for f in glob.glob("realrep_*.csv")], ignore_index=True)
    CAL = {"sos", "eos", "season_days"}; SAT = {"ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max"}; rows = []; fr = []
    for (ds, m), g in Q.groupby(["dataset", "method"]):
        sel = g.selected.str.split("|").apply(lambda s: [v for v in s if v])
        rows.append(dict(dataset=ds, method=m, reps=len(g), r2_mean=g.holdout_r2.mean(), r2_sd=g.holdout_r2.std(ddof=1),
                         r2_base_mean=g.holdout_r2_base.mean(), gain_mean=(g.holdout_r2 - g.holdout_r2_base).mean(),
                         noise_admitted=int(g.ctrl_noise_in.sum()), label_admitted=int(g.ctrl_label_in.sum()),
                         calendar_reps=int(sel.apply(lambda s: bool(CAL & set(s))).sum()),
                         satellite_reps=int(sel.apply(lambda s: bool(SAT & set(s))).sum()),
                         country_reps=int(sel.apply(lambda s: "country" in s).sum()), n_selected_mean=g.n_selected.mean(),
                         n_selected_min=int(g.n_selected.min()), n_selected_max=int(g.n_selected.max())))
        for v, c in pd.Series([v for s in sel for v in s]).value_counts().items():
            fr.append(dict(dataset=ds, method=m, variable=v, reps=len(g), freq=c / len(g)))
    R = pd.DataFrame(rows); R["o"] = R.method.map(ORDER.index); R.sort_values(["dataset", "o"]).drop(columns="o").to_csv("rev_real.csv", index=False)
    pd.DataFrame(fr).to_csv("rev_realfreq.csv", index=False)

# ---- calibration sensitivity
if glob.glob("sens_*.csv"):
    Z = pd.concat([pd.read_csv(f, keep_default_na=False) for f in glob.glob("sens_*.csv")], ignore_index=True); rows = []
    T = {"p_naive_t": "Paired t", "p_wilcoxon": "Wilcoxon", "p_sign": "Sign", "p_corrected_t": "Corrected t", "p_f52": "5x2cv F"}
    for (v, cell), g in Z.groupby(["variant", "cell"]):
        for t, lab in T.items():
            md = g.mean_diff_52 if t == "p_f52" else g.mean_diff
            k = int(((g[t] < 0.05) if cell == "null" else ((g[t] < 0.05) & (md > 0))).sum()); lo, hi = W(k, len(g))
            rows.append(dict(variant=v, cell={"null": "no_effect"}.get(cell, cell), test=lab, n=len(g), rate=k / len(g), lo=lo, hi=hi, mean_gain=g.mean_diff.mean()))
        if cell == "null":   # true vs estimated variance of the mean fold difference
            k_ = g.n_diff.iloc[0]; K = k_ // 2; ratio = 1 / (K - 1)
            rows.append(dict(variant=v, cell="var_check", test="true/naive", n=len(g), rate=g.mean_diff.var(ddof=1) / (g.sd_diff ** 2 / k_).mean()))
            rows.append(dict(variant=v, cell="var_check", test="true/corrected", n=len(g), rate=g.mean_diff.var(ddof=1) / (g.sd_diff ** 2 * (1 / k_ + ratio)).mean()))
    pd.DataFrame(rows).to_csv("rev_sens.csv", index=False)
print("written in", D0)

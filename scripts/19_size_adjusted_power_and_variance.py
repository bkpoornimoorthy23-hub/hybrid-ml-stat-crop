"""Size-adjusted power and variance check for the fold-level tests (Supplementary Tables S2-S3).
Reads the calibration replicates in SIM_DIR (default outputs/tgfs_study/sim) and writes size_adjusted_power.csv and
variance_check.csv into OUT_DIR (default outputs/tgfs_study/rev).
Size-adjusted power: the largest p-value cut-off whose false-alarm rate in the matching no-effect cell is at most 5%.
Variance check: the variance of the mean fold difference across no-effect replicates, against the mean of the naive
(s^2/K) and corrected (s^2 (1/K + 0.25)) estimates, K = 10; the fold SD s is recovered from the naive t-test p-value."""
import glob, os, numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.environ.get("SIM_DIR", os.path.join(HERE, "..", "outputs", "tgfs_study", "sim"))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "..", "outputs", "tgfs_study", "rev")); os.makedirs(OUT, exist_ok=True)
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(SIM, "sim_*.csv")))], ignore_index=True)
TESTS = ["p_naive_t", "p_wilcoxon", "p_sign", "p_corrected_t", "p_f52"]; rows = []
for pc, nc in {"K_power": "K_null", "C_power_b": "C_null_b"}.items():
    N = D[D.cell == nc]
    for t in TESTS:
        pn = N[t].dropna().values; cand = np.unique(np.r_[pn, 1.0]); size = np.array([(pn < c).mean() for c in cand])
        c = cand[size <= 0.05].max(); emp = (pn < c).mean()
        for b, g in D[D.cell == pc].groupby("beta"):
            md = g.mean_diff_52 if t == "p_f52" else g.mean_diff; ok = g[t].notna()
            rows.append(dict(data=nc, test=t, beta=b, nominal_power=((g[t] < 0.05) & (md > 0))[ok].mean(), size_adj_cutoff=c,
                             size_at_cutoff=emp, size_adj_power=((g[t] < c) & (md > 0))[ok].mean(), n=int(ok.sum())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "size_adjusted_power.csv"), index=False)
vr = []
for cell in ["K_null", "C_null_r", "C_null_b"]:
    g = D[D.cell == cell].dropna(subset=["p_naive_t"]); g = g[(g.p_naive_t < 0.999) & (g.mean_diff != 0)]
    s = np.abs(g.mean_diff) * np.sqrt(10) / stats.t.isf(g.p_naive_t / 2, 9); tv = D[D.cell == cell].mean_diff.var(ddof=1)
    vr.append(dict(cell=cell, n=len(g), true_var_mean_diff=tv, naive_est=np.mean(s ** 2 / 10), corrected_est=np.mean(s ** 2 * 0.35),
                   ratio_true_to_naive=tv / np.mean(s ** 2 / 10), ratio_true_to_corrected=tv / np.mean(s ** 2 * 0.35)))
pd.DataFrame(vr).to_csv(os.path.join(OUT, "variance_check.csv"), index=False)
print("written to", OUT)

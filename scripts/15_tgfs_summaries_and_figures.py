"""Summary tables and figures for the calibration study and TG-FS (manuscript Tables 1-4, Figures 1-4).

Reads the per-replicate results written by scripts 11-14 from outputs/tgfs_study/{sim,gsim,tgfs_sim,real_tgfs}/
(or from the folder in the TGFS_DIR environment variable) and writes, into that folder:
  sim_summary.csv        rejection rates of the fold-level tests (Table 1)
  gsim_summary.csv       region-level vs fold-level tests (Table 2)
  tgfs_sim_summary.csv   selection rules in simulation (Table 3)
  real_tgfs_summary.csv  selection rules on real data (Table 4)
  Figure_1_new.png, Figure_sim.png, Figure_tgfs_sim.png, Figure_tgfs_real.png
Rates carry Wilson 95% intervals (alpha = 0.05 throughout).
"""
import glob, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from statsmodels.stats.proportion import proportion_confint
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from figstyle import apply_figure_style, panel_letter, set_frame

D0 = os.path.abspath(os.environ.get("TGFS_DIR", os.path.join(HERE, "..", "outputs", "tgfs_study"))); os.chdir(D0)
def wilson(k, n): return proportion_confint(k, n, method="wilson")

# ---------------- Table 1: fold-level tests
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("sim/sim_*.csv"))], ignore_index=True)
TESTS = {"p_naive_t": "Paired t (naive)", "p_wilcoxon": "Wilcoxon", "p_sign": "Sign test",
         "p_corrected_t": "Corrected t", "p_f52": "5×2cv F-test"}
rows = []
for (cell, sch, beta), g in D.groupby(["cell", "scheme", "beta"]):
    null = cell.endswith(("null", "null_b", "null_r")) or cell == "C_label"
    for t, lab in TESTS.items():
        if t not in g or g[t].isna().all(): continue
        gg = g.dropna(subset=[t])
        if cell == "C_label":
            k = int(((gg[t] < 0.05) & (gg.mean_diff > 0)).sum()); what = "says label helps"
        elif null:
            k = int((gg[t] < 0.05).sum()); what = "false alarm (two-sided)"
        else:
            md = gg.mean_diff_52 if t == "p_f52" else gg.mean_diff
            k = int(((gg[t] < 0.05) & (md > 0)).sum()); what = "detects real gain"
        lo, hi = wilson(k, len(gg))
        rows.append(dict(cell=cell, scheme=sch, beta=beta, test=lab, n=len(gg), rate=k / len(gg), lo=lo, hi=hi,
                         outcome=what, mean_gain=g.mean_diff.mean()))
S = pd.DataFrame(rows); S.to_csv("sim_summary.csv", index=False)

# ---------------- Table 2: region-level vs fold-level tests
G = pd.concat([pd.read_csv(f, keep_default_na=False) for f in sorted(glob.glob("gsim/gsim_*.csv"))], ignore_index=True)
GT = [("p_naive_t", "Fold paired t", "mean_diff"), ("p_sign", "Fold sign test", "mean_diff"),
      ("p_corrected_t", "Fold corrected t", "mean_diff"), ("p_perm", "NEW region sign-flip", "mean_region_gain"),
      ("p_gt", "NEW region t", "mean_region_gain"), ("p_gwil", "NEW region Wilcoxon", "mean_region_gain")]
rows = []
for (cell, beta), g in G.groupby(["cell", "beta"]):
    for t, lab, d in GT:
        if cell == "null": k = int((g[t] < 0.05).sum()); what = "false alarm"
        else: k = int(((g[t] < 0.05) & (g[d] > 0)).sum()); what = "says B better"
        lo, hi = wilson(k, len(g))
        rows.append(dict(cell=cell, beta=beta, test=lab, outcome=what, n=len(g), rate=round(k / len(g), 3), lo=round(lo, 3), hi=round(hi, 3)))
pd.DataFrame(rows).to_csv("gsim_summary.csv", index=False)

# ---------------- Table 3: selection rules in simulation
T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("tgfs_sim/*.csv"))], ignore_index=True)
M = ["score_random", "score_blocked", "se_blocked", "tgfs_t"]; rows = []
for m in M:
    g = T[T.method == m]; n = len(g); r = dict(method=m, n=n)
    for col, x in [("any_noise", g.n_noise > 0), ("any_label", g.n_label > 0), ("any_calendar", g.n_cal > 0), ("signal_found", g.signal_in > 0)]:
        k = int(x.sum()); lo, hi = wilson(k, n); r.update({col: k / n, col + "_lo": lo, col + "_hi": hi})
    r.update(mean_selected=g.n_selected.mean(), mean_real=g.n_real.mean(), holdout_r2=g.holdout_r2.mean(),
             holdout_r2_se=g.holdout_r2.std(ddof=1) / np.sqrt(n), seconds=g.seconds.mean())
    rows.append(r)
TS = pd.DataFrame(rows).set_index("method"); TS.to_csv("tgfs_sim_summary.csv")

# ---------------- Table 4: selection rules on real data
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("real_tgfs/real_*.csv"))], ignore_index=True)
R = R.drop(columns=["seconds", "log"]); R.to_csv("real_tgfs_summary.csv", index=False)

# ---------------- Figure 1: schematic
apply_figure_style(sizes=(9, 8, 7))
fig, ax = plt.subplots(figsize=(7.2, 4.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, txt, fc, head=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h - 1.4, head, ha="center", va="top", fontsize=7, fontweight="bold")
    ax.text(x + w / 2, y + (h - 3.5) / 2, txt, ha="center", va="center", fontsize=7, linespacing=1.3)
def arrow(x0, y0, x1, y1, **k):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#444444", **k))
A = "#DCE9F5"; B = "#E3F1E0"; C = "#F7EBD9"; Gy = "#EEEEEE"
box(1, 38, 21, 20, "records grouped by\nregion or country;\ncandidate variables;\nbase variables\n(e.g. country)", Gy, head="Data")
box(27, 38, 21, 20, "K-fold CV with whole\nregions held out:\neach region is predicted\nby a model that\nnever saw it", A, head="Group-blocked CV")
box(53, 38, 21, 20, "for every candidate c,\nmean out-of-fold loss\nreduction in each\nheld-out region g:\nd(g, c)", A, head="Region-level gains")
box(79, 38, 20, 20, "studentised mean gain T(c),\nregions weighted by\nrecords; flip the signs\nof whole regions jointly\nacross candidates", B, head="Max-statistic\nsign-flip test")
arrow(22.6, 48, 26.4, 48); arrow(48.6, 48, 52.4, 48); arrow(74.6, 48, 78.4, 48)
box(66, 14, 21, 14, "best candidate's T\nvs. maximum T under\n999 sign flips:\np < α ?", C, head="Decision")
arrow(89, 37.4, 80, 28.6)
box(35, 15, 24, 12, "add the variable\nand repeat with\nthe remaining candidates", B, head="Yes")
box(72, 1, 21, 9, "selected set: variables\nwith confirmed transfer", Gy, head="No: stop")
arrow(65.4, 21, 59.6, 21); arrow(79.5, 13.4, 80.5, 10.6)
arrow(47, 27.6, 63.5, 37.4, connectionstyle="arc3,rad=-0.25")
box(1, 6, 28, 22, "compare two fixed models A and B:\nregion gains d(g) = loss(A) − loss(B);\nsign-flip test of their weighted mean\n(no maximum: one comparison)", Gy, head="Region-level paired test")
ax.text(15, 29.5, "used alone for model comparison", ha="center", va="bottom", fontsize=7, color="#444444", style="italic")
fig.savefig("Figure_1_new.png"); plt.close(fig)

# ---------------- Figure 2: calibration of fold-level tests
TL = ["Paired t (naive)", "Wilcoxon", "Sign test", "Corrected t", "5×2cv F-test"]
COL = {"Paired t (naive)": "#C44E52", "Wilcoxon": "#DD8452", "Sign test": "#8C8C8C", "Corrected t": "#1F4E89", "5×2cv F-test": "#55A868"}
MK = {"Paired t (naive)": "o", "Wilcoxon": "s", "Sign test": "^", "Corrected t": "D", "5×2cv F-test": "v"}
apply_figure_style(sizes=(9, 8, 7))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]; cells = [("K_null", "Kaggle\nrandom"), ("C_null_r", "CY-Bench\nrandom"), ("C_null_b", "CY-Bench\nblocked")]
for j, t in enumerate(TL):
    for i, (c, _) in enumerate(cells):
        r = S[(S.cell == c) & (S.test == t)]
        if len(r) == 0: continue
        r = r.iloc[0]; x = i + (j - 2) * 0.14
        ax.errorbar(x, 100 * r.rate, yerr=[[max(0, 100 * (r.rate - r.lo))], [max(0, 100 * (r.hi - r.rate))]], fmt=MK[t], color=COL[t], ms=4, lw=0.8, capsize=0, label=t if i == 0 else None)
ax.axhline(5, color="#555555", lw=0.7, ls="--")
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in cells]); ax.set_ylabel("False alarms (%)"); ax.set_title("No real effect")
ax.set_ylim(bottom=-0.5); ax.margins(x=0.08)
for ax, cell, lab, xl in [(axs[1], "K_power", "Kaggle, random folds", "Planted effect (β, log yield)"),
                          (axs[2], "C_power_b", "CY-Bench, region-blocked", "Planted effect (β × SD of yield)")]:
    for t in TL:
        r = S[(S.cell == cell) & (S.test == t)].sort_values("beta")
        if len(r) == 0: continue
        ax.errorbar(r.beta, 100 * r.rate, yerr=[np.clip(100 * (r.rate - r.lo), 0, None), np.clip(100 * (r.hi - r.rate), 0, None)], fmt="-" + MK[t], color=COL[t], ms=4, lw=1, capsize=0)
    ax.set_ylim(-3, 103); ax.set_xlabel(xl); ax.set_title(lab); ax.margins(x=0.08)
    ax.set_xticks(sorted(S[S.cell == cell].beta.unique()))
axs[1].set_ylabel("Real gains detected (%)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.2)
for a, l in zip(axs, "abc"): panel_letter(a, l, dx=-0.22 if l == "a" else -0.2)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("Figure_sim.png"); plt.close(fig)

# ---------------- Figure 3: TG-FS in simulation
ML = ["Random\nscore", "Blocked\nscore", "Blocked\n1-SE", "TG-FS\n(new)"]
apply_figure_style(sizes=(9, 8, 7))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
ax = axs[0]; x = np.arange(4); w = 0.26; r = TS.loc[M]
for k, (col, lab, c) in enumerate([("any_noise", "Pure-noise variable", "#8C8C8C"), ("any_label", "Fake region label", "#C0392B"), ("any_calendar", "Crop-calendar date", "#E08A1E")]):
    ax.bar(x + (k - 1) * w, 100 * r[col], w, color=c, label=lab, yerr=[100 * (r[col] - r[col + "_lo"]), 100 * (r[col + "_hi"] - r[col])], error_kw=dict(lw=0.7, capsize=0))
ax.set_xticks(x); ax.set_xticklabels(ML); ax.set_ylabel("Runs that selected it (%)"); ax.set_ylim(0, 105); ax.set_title("What got in")
ax = axs[1]
ax.bar(x, 100 * r.signal_found, 0.6, color="#1F4E89", yerr=[100 * (r.signal_found - r.signal_found_lo), 100 * (r.signal_found_hi - r.signal_found)], error_kw=dict(lw=0.7, capsize=0))
for i, m in enumerate(M): ax.text(i, 3, f"{r.loc[m, 'mean_selected']:.1f}", ha="center", va="bottom", fontsize=7, color="white")
ax.set_xticks(x); ax.set_xticklabels(ML); ax.set_ylabel("Runs that found it (%)"); ax.set_ylim(0, 105); ax.set_title("Planted real effect")
ax = axs[2]
ax.errorbar(x, r.holdout_r2, yerr=1.96 * r.holdout_r2_se, fmt="o", color="black", ms=4, lw=1, capsize=0)
ax.set_xticks(x); ax.set_xticklabels(ML); ax.set_ylabel("R² on held-out regions"); ax.set_title("Accuracy"); ax.margins(x=0.15)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
for a, l in zip(axs, "abc"): panel_letter(a, l)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("Figure_tgfs_sim.png"); plt.close(fig)

# ---------------- Figure 4: variables selected on real data
MLr = ["Random CV, best score", "Blocked CV, best score", "Blocked CV, 1-SE rule", "TG-FS (new)"]
WS = ["year", "tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total", "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class"]
SAT = ["ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max"]; CAL = ["sos", "eos", "season_days"]; CTRL = ["ctrl_noise", "ctrl_label"]
NICE = {"year": "Year", "tavg_mean": "Mean temperature", "tmax_mean": "Max temperature", "tmax_days_gt30": "Days > 30 °C", "prec_total": "Precipitation",
        "rad_mean": "Radiation", "cwb_total": "Water balance", "et0_total": "Evapotranspiration", "ssm_mean": "Surface soil moisture", "rsm_mean": "Root-zone soil moisture",
        "awc": "Available water capacity", "bulk_density": "Bulk density", "drainage_class": "Drainage class", "ndvi_mean": "NDVI mean", "ndvi_max": "NDVI max",
        "ndvi_p90": "NDVI 90th pct", "fpar_mean": "FPAR mean", "fpar_max": "FPAR max", "sos": "Season start", "eos": "Season end", "season_days": "Season length",
        "ctrl_noise": "Control: pure noise", "ctrl_label": "Control: fake label", "temp": "Temperature", "rain": "Rainfall", "log_pest": "Pesticide (national, log)",
        "Year": "Year", "country": "Country indicators"}
COLr = {**{v: "#7F7F7F" for v in WS + ["temp", "rain", "log_pest", "Year"]}, **{v: "#2E8B57" for v in SAT}, **{v: "#E08A1E" for v in CAL}, **{v: "#C0392B" for v in CTRL + ["country"]}}
CY = WS + SAT + CAL + CTRL; FA = ["temp", "rain", "log_pest", "Year", "country"] + CTRL; NR = len(CY)
apply_figure_style(sizes=(8, 7, 7))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 5.8))
for ax, ds, rows_, title, letter in [(axs[0], "maize", CY, "CY-Bench maize", "a"), (axs[1], "wheat", CY, "CY-Bench wheat", "b"), (axs[2], "fao", FA, "FAO countries", "c")]:
    d = R[R.dataset == ds].set_index("method")
    for j, m in enumerate(M):
        sel = set(str(d.loc[m, "selected"]).split("|"))
        for i, v in enumerate(rows_):
            if v in sel: ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, color=COLr[v], lw=0))
            else: ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fc="white", ec="#CCCCCC", lw=0.5))
        ax.text(j, len(rows_) + 0.1, f"{d.loc[m, 'holdout_r2']:.2f}", ha="center", va="top", fontsize=7)
    ax.text(-0.55, len(rows_) + 0.1, "R²", ha="right", va="top", fontsize=7)
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(NR + 1.2, -0.7)
    ax.set_yticks(range(len(rows_))); ax.set_yticklabels([NICE[v] for v in rows_] if ds != "wheat" else [])
    ax.set_xticks(range(4)); ax.set_xticklabels(MLr, rotation=90); ax.xaxis.tick_top()
    ax.tick_params(length=0); set_frame(ax, "none")
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 92), textcoords="offset points", ha="left", va="bottom", fontsize=8)
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-10, 92), textcoords="offset points", ha="right", va="bottom", fontsize=9, fontweight="bold")
axs[2].legend(handles=[Patch(color="#7F7F7F", label="Weather, soil,\ninputs, year"), Patch(color="#2E8B57", label="Satellite\n(NDVI, FPAR)"),
                       Patch(color="#E08A1E", label="Crop calendar\n(fixed per region)"), Patch(color="#C0392B", label="Controls,\ncountry indicators")],
              loc="upper left", bbox_to_anchor=(-0.05, 0.62), frameon=False, fontsize=7, labelspacing=1.0)
fig.subplots_adjust(left=0.2, right=0.98, top=0.78, bottom=0.03, wspace=0.95)
fig.savefig("Figure_tgfs_real.png"); plt.close(fig)
print("summaries and figures written to", D0)

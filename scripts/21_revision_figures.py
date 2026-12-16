"""Revision figures: Figure 3 (CY-Bench selection simulation, now with stability selection), Figure 4 (synthetic
multi-signal and global-null simulation) and Figure 5 (selection frequencies over 10 repeated real-data runs).
Reads rev_abl.csv, rev_synth.csv, rev_real.csv and rev_realfreq.csv from REV (default ./rev); writes PNGs into REV.
Each make_* function returns the matplotlib figure after saving it."""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figstyle import apply_figure_style, panel_letter, set_frame
REV = os.environ.get("TGFS_REV_DIR", os.path.join(HERE, "..", "outputs", "tgfs_study", "rev"))
LAB = {"tgfs_t": "TG-FS (new)", "tgfs_eqw": "TG-FS, equal weights", "tgfs_nomax": "TG-FS, no maximum",
       "tgfs_fold": "TG-FS, folds as units", "stabsel": "Stability selection", "se_blocked": "Blocked CV, 1-SE rule",
       "score_blocked": "Blocked CV, best score", "score_random": "Random CV, best score"}
ORDER = ["tgfs_t", "tgfs_eqw", "tgfs_nomax", "tgfs_fold", "stabsel", "se_blocked", "score_blocked", "score_random"]

def make_fig3(path="Figure_tgfs_sim.png"):
    S = pd.read_csv(os.path.join(REV, "rev_abl.csv")).set_index("method")
    M = [m for m in ["stabsel", "score_random", "score_blocked", "se_blocked", "tgfs_t"] if m in S.index]
    ML = {"stabsel": "Stability selection", "score_random": "Random CV, score", "score_blocked": "Blocked CV, score",
          "se_blocked": "Blocked CV, 1-SE", "tgfs_t": "TG-FS (new)"}
    M = [m for m in ["score_random", "score_blocked", "se_blocked", "stabsel", "tgfs_t"] if m in M]
    apply_figure_style(sizes=(9, 8, 7))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1.45, 1, 1]))
    ax = axs[0]; x = np.arange(len(M)); w = 0.26; r = S.loc[M]
    for k, (col, lab, c) in enumerate([("any_noise", "Pure-noise variable", "#8C8C8C"), ("any_label", "Fake region label", "#C0392B"), ("any_calendar", "Crop-calendar date", "#E08A1E")]):
        ax.bar(x + (k - 1) * w, 100 * r[col], w, color=c, label=lab, yerr=[100 * (r[col] - r[col + "_lo"]), 100 * (r[col + "_hi"] - r[col])], error_kw=dict(lw=0.7, capsize=0))
    ax.set_xticks(x); ax.set_xticklabels([ML[m] for m in M]); ax.set_ylabel("Runs that selected it (%)"); ax.set_ylim(0, 105); ax.set_title("What got in")
    ax = axs[1]
    ax.bar(x, 100 * r.signal_found, 0.6, color="#1F4E89", yerr=[100 * (r.signal_found - r.signal_found_lo), 100 * (r.signal_found_hi - r.signal_found)], error_kw=dict(lw=0.7, capsize=0))
    for i, m in enumerate(M): ax.text(i, 3, f"{r.loc[m, 'mean_selected']:.1f}", ha="center", va="bottom", fontsize=7, color="white")
    ax.set_xticks(x); ax.set_xticklabels([ML[m] for m in M]); ax.set_ylabel("Runs that found it (%)"); ax.set_ylim(0, 105); ax.set_title("Planted real effect")
    ax = axs[2]
    ax.errorbar(x, r.holdout_r2, yerr=1.96 * r.holdout_r2_se, fmt="o", color="black", ms=4, lw=1, capsize=0)
    ax.set_xticks(x); ax.set_xticklabels([ML[m] for m in M]); ax.set_ylabel("R² on held-out regions"); ax.set_title("Accuracy"); ax.margins(x=0.12)
    for a in axs:
        a.tick_params(axis="x", labelsize=7); plt.setp(a.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    for a, l in zip(axs, "abc"): panel_letter(a, l)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(REV, path)); return fig

def make_fig4(path="Figure_synth.png"):
    Y = pd.read_csv(os.path.join(REV, "rev_synth.csv"))
    sig = Y[Y.cell == "signal"].set_index("method"); nul = Y[Y.cell == "global_null"].set_index("method") if (Y.cell == "global_null").any() else None
    M = [m for m in ORDER if m in sig.index]; yy = np.arange(len(M))[::-1]
    apply_figure_style(sizes=(9, 8, 7))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    ax = axs[0]; h = 0.38
    ax.barh(yy + h / 2, 100 * sig.loc[M, "strong_found"], h, color="#1F4E89", label="Strong (3)")
    ax.barh(yy - h / 2, 100 * sig.loc[M, "weak_found"], h, color="#8FB3DE", label="Weak (3)")
    ax.set_yticks(yy); ax.set_yticklabels([LAB[m] for m in M]); ax.set_xlim(0, 105); ax.set_xlabel("True signals selected (%)")
    ax.set_title("Signals found")
    ax = axs[1]
    def bars(tab, off, col, lab):
        v = 100 * tab.loc[M, "any_false"]; e = [100 * (tab.loc[M, "any_false"] - tab.loc[M, "any_false_lo"]), 100 * (tab.loc[M, "any_false_hi"] - tab.loc[M, "any_false"])]
        ax.barh(yy + off, v, h, color=col, label=lab, xerr=e, error_kw=dict(lw=0.7, capsize=0))
    bars(sig, h / 2, "#C0392B", "With signals")
    if nul is not None: bars(nul, -h / 2, "#E8A29A", "Global null")
    ax.axvline(5, color="#555555", lw=0.7, ls="--"); ax.set_xlim(0, 105); ax.set_xlabel("Runs with ≥ 1 false selection (%)")
    ax.set_title("False selections")
    ax = axs[2]
    ax.errorbar(sig.loc[M, "holdout_r2"], yy, xerr=1.96 * sig.loc[M, "holdout_r2_se"], fmt="o", color="black", ms=4, lw=1, capsize=0)
    ax.axvline(sig.oracle_r2.mean(), color="#2E8B57", lw=0.9, ls="--"); ax.set_xlabel("R² on held-out regions")
    ax.text(sig.oracle_r2.mean(), yy.max() + 0.75, "true model", color="#2E8B57", fontsize=7, ha="right", va="bottom")
    ax.set_title("Accuracy"); ax.margins(x=0.15)
    ax.set_ylim(-0.7, len(M) - 0.1)
    for a, l in zip(axs, "abc"): panel_letter(a, l, dx=-0.08 if l != "a" else -0.62)
    h0, l0 = axs[0].get_legend_handles_labels(); h1, l1 = axs[1].get_legend_handles_labels()
    fig.legend(h0 + h1, ["Strong signals (3)", "Weak signals (3)", "False selection, with signals", "False selection, global null"][:len(h0 + h1)],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.01), handlelength=1, columnspacing=1.2)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.88, bottom=0.25); fig.savefig(os.path.join(REV, path)); return fig

def make_fig5(path="Figure_tgfs_real.png"):
    F = pd.read_csv(os.path.join(REV, "rev_realfreq.csv")); Rr = pd.read_csv(os.path.join(REV, "rev_real.csv"))
    M = [m for m in ["score_random", "score_blocked", "se_blocked", "stabsel", "tgfs_t"] if m in set(Rr.method)]
    ML = {"score_random": "Random CV, best score", "score_blocked": "Blocked CV, best score", "se_blocked": "Blocked CV, 1-SE rule",
          "stabsel": "Stability selection", "tgfs_t": "TG-FS (new)"}
    WS = ["year", "tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total", "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class"]
    SAT = ["ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max"]; CAL = ["sos", "eos", "season_days"]; CTRL = ["ctrl_noise", "ctrl_label"]
    NICE = {"year": "Year", "tavg_mean": "Mean temperature", "tmax_mean": "Max temperature", "tmax_days_gt30": "Days > 30 °C", "prec_total": "Precipitation",
            "rad_mean": "Radiation", "cwb_total": "Water balance", "et0_total": "Evapotranspiration", "ssm_mean": "Surface soil moisture", "rsm_mean": "Root-zone soil moisture",
            "awc": "Available water capacity", "bulk_density": "Bulk density", "drainage_class": "Drainage class", "ndvi_mean": "NDVI mean", "ndvi_max": "NDVI max",
            "ndvi_p90": "NDVI 90th pct", "fpar_mean": "FPAR mean", "fpar_max": "FPAR max", "sos": "Season start", "eos": "Season end", "season_days": "Season length",
            "ctrl_noise": "Control: pure noise", "ctrl_label": "Control: fake label", "temp": "Temperature", "rain": "Rainfall", "log_pest": "Pesticide (national, log)",
            "Year": "Year", "country": "Country indicators"}
    KIND = {**{v: "#555555" for v in WS + ["temp", "rain", "log_pest", "Year"]}, **{v: "#1E7A46" for v in SAT}, **{v: "#B8650A" for v in CAL}, **{v: "#B03A2E" for v in CTRL + ["country"]}}
    CY = WS + SAT + CAL + CTRL; FA = ["temp", "rain", "log_pest", "Year", "country"] + CTRL; NR = len(CY)
    cmap = plt.get_cmap("Blues")
    apply_figure_style(sizes=(8, 7, 7))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 6.6))
    for ax, ds, rows, title, letter in [(axs[0], "maize", CY, "CY-Bench maize", "a"), (axs[1], "wheat", CY, "CY-Bench wheat", "b"), (axs[2], "fao", FA, "FAO countries", "c")]:
        f = F[F.dataset == ds]; rr = Rr[Rr.dataset == ds].set_index("method")
        for j, m in enumerate(M):
            reps = int(rr.loc[m, "reps"]) if m in rr.index else 0
            for i, v in enumerate(rows):
                q = f[(f.method == m) & (f.variable == v)].freq; q = float(q.iloc[0]) if len(q) else 0.0
                ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fc=cmap(0.08 + 0.85 * q) if q > 0 else "white", ec="#CCCCCC", lw=0.4))
                if q > 0: ax.text(j, i, f"{round(q * reps)}", ha="center", va="center", fontsize=6.5, color="white" if q > 0.55 else "#222222")
            if m in rr.index:
                sd = rr.loc[m, 'r2_sd']; txt = f"{rr.loc[m, 'r2_mean']:.2f}" + ("" if pd.isna(sd) else f" ± {sd:.2f}")
                ax.text(j, len(rows) + 0.15, txt, ha="center", va="top", fontsize=6.5, rotation=90)
        ax.text(-0.6, len(rows) + 0.15, "R² held out\n(mean ± SD)", ha="right", va="top", fontsize=6.5)
        ax.set_xlim(-0.6, len(M) - 0.4); ax.set_ylim(NR + 4.6, -0.7)
        ax.set_yticks(range(len(rows)))
        if ds != "wheat":
            ax.set_yticklabels([NICE[v] for v in rows])
            for lbl, v in zip(ax.get_yticklabels(), rows): lbl.set_color(KIND[v])
        else: ax.set_yticklabels([])
        ax.set_xticks(range(len(M))); ax.set_xticklabels([ML[m] for m in M], rotation=90); ax.xaxis.tick_top()
        ax.tick_params(length=0); set_frame(ax, "none")
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 88), textcoords="offset points", ha="left", va="bottom", fontsize=8)
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-10, 88), textcoords="offset points", ha="right", va="bottom", fontsize=9, fontweight="bold")
    axs[2].legend(handles=[Patch(color=cmap(0.93), label="selected in\nall repeats"), Patch(color=cmap(0.5), label="in about half"),
                           Patch(fc="white", ec="#CCCCCC", label="never")], loc="upper left", bbox_to_anchor=(-0.05, 0.6), frameon=False, fontsize=7, labelspacing=1.0)
    axs[2].text(-0.55, 16.2, "Label colour:\ngrey weather, soil, year\ngreen satellite\norange crop calendar\nred controls, country", fontsize=6.5, va="top", color="#333333")
    fig.subplots_adjust(left=0.2, right=0.98, top=0.8, bottom=0.03, wspace=0.95)
    fig.savefig(os.path.join(REV, path)); return fig

if __name__ == "__main__":
    for f in (make_fig3, make_fig4, make_fig5): plt.close(f())
    print("figures written to", REV)

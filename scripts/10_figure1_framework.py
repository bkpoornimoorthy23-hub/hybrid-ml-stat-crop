"""Figure 1 workflow diagram (final manuscript version).

Code as run for the manuscript. Run through run_all.py, which shares one Python namespace
across scripts, as the original interactive session did."""
from config import *

# ---- Figure 1: hybrid ML + statistical framework, with the two real-data validations
from figstyle import *  # plotting helpers (see figstyle.py)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
apply_figure_style(sizes=(9,8,7))
fig, ax = plt.subplots(figsize=(7.2, 6.9)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
def box(x,y,w,h,fc,head=None,body=None,title=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.0",fc=fc,ec="#333333",lw=0.8))
    if title: ax.text(x+w/2,y+h/2,title,ha="center",va="center",fontsize=8,fontweight="bold",linespacing=1.25)
    if head: ax.text(x+w/2,y+h-1.3,head,ha="center",va="top",fontsize=7,fontweight="bold",color="#333333")
    if body: ax.text(x+w/2,y+(h-3.2)/2,body,ha="center",va="center",fontsize=7,linespacing=1.3)
def arrow(x0,y0,x1,y1): ax.annotate("",xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle="-|>",lw=0.9,color="#444444"))
box(1,89,98,10,"#EEEEEE",body="Main dataset: 75,000 simulated farm records (Kaggle; 43 variables; 2020–2050) + 26 engineered features\nCleaning: leakage columns removed; |z| > 4 yield outliers dropped;\nassumption checks (Shapiro–Wilk normality, Brown–Forsythe variance)")
ax.texts[-1].set_position((50,94))
W=31; xs=[1,34.5,68]
titles=["Study 1\nYield prediction","Study 2\nDisease-risk prediction\n(NDVI proxy)","Study 3\nPesticide reduction"]
fills=["#DCE9F5","#E3F1E0","#F7EBD9"]
ml=["RF, XGBoost, MLP\n4 feature sets incl. AI adoption,\nmechanization, farm size\n5×2 repeated cross-validation\nSHAP; engineered-feature ablation",
    "XGBoost, RF,\nlinear / logistic regression\nrisk score and high-risk class\n5-fold cross-validation\nSHAP; engineered-feature ablation",
    "Risk-tiered spraying scenario\nlow −30%, moderate −15%,\nhigh unchanged;\ntiers from Study 2 model,\nyield re-predicted (Study 1)"]
st=["Corrected resampled t-test\n(Bonferroni); Friedman omnibus\nANCOVA\nKruskal–Wallis; Spearman",
    "Kruskal–Wallis; Spearman\nANOVA + Tukey HSD\nMANOVA (Pillai trace); chi-square\ncorrected resampled t-test",
    "Wilcoxon signed-rank\none-sample t-test\nDunnett; Mann–Whitney U\nexact McNemar"]
for x,t,f_,m,s_ in zip(xs,titles,fills,ml,st):
    box(x,75,W,10,f_,title=t)
    box(x,54,W,18,"white",head="Machine learning",body=m)
    box(x,33,W,18,"white",head="Statistical tests",body=s_)
    arrow(x+W/2,88.6,x+W/2,85.4); arrow(x+W/2,74.6,x+W/2,72.4); arrow(x+W/2,53.6,x+W/2,51.4)
VF="#E8E4F2"
box(1,2,47.5,24,VF,head="Real-data validation 1: FAO country statistics",
    body="13,130 country–crop–years; 101 countries,\n10 crops, 1990–2013\nRF, XGBoost, MLP; 4 feature sets\nrandom 5-fold vs leave-country-out\nvs temporal hold-out\nTests: corrected t; Spearman;\nANCOVA with / without country effects")
box(51.5,2,47.5,24,VF,head="Real-data validation 2: CY-Bench",
    body="250,200 region–years; maize and wheat,\n2001–2024; real satellite NDVI and FPAR\nXGBoost, ridge; weather + soil ± NDVI ± FPAR\nleave-region-out, leave-year-out,\nforward-in-time\nTests: corrected t; within-region R²;\nSpearman of anomalies")
arrow(16.5,32.6,16.5,26.4)
ax.text(18,29.5,"yield on real data",fontsize=7,color="#555555",ha="left",va="center")
arrow(58,32.6,58,26.4)
ax.text(59.5,29.5,"real NDVI replaces the proxy",fontsize=7,color="#555555",ha="left",va="center")
# Methods:
# 1. Schematic only: no data are plotted; boxes list the data, models, validation schemes and statistical tests used in Studies 1–3 and in the two real-data validations.
# 2. Arrows show the order of analysis: Study 3 uses Study 2's risk tiers and Study 1's yield model; the FAO and CY-Bench analyses test the yield conclusions on real data, CY-Bench with real NDVI and FPAR in place of the proxy.
fig.savefig("Figure_1.png")
found = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in found.items() if v})
plt.close(fig)

"""Figure 1 workflow diagram.

Code as run for the manuscript, in its original order. Run through run_all.py, which shares
one Python namespace across scripts, as the original interactive session did."""
from config import *

# ---- Figure 1: hybrid ML + statistical framework workflow diagram
from figstyle import *  # plotting helpers (see figstyle.py)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
apply_figure_style(sizes=(9,8,7))
fig, ax = plt.subplots(figsize=(7.2, 4.4)); ax.set_xlim(0,100); ax.set_ylim(0,62); ax.axis("off")
def box(x,y,w,h,text,fc,ec="#333333",fs=8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec=ec,lw=0.8))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",linespacing=1.25)
def arrow(x0,y0,x1,y1): ax.annotate("",xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle="-|>",lw=0.9,color="#444444"))
box(2,52,96,7.5,"Dataset: 75,000 farm records, 43 variables (2020–2050, projected)\nCleaning: leakage columns removed; z>4 yield outliers dropped; assumption checks (Shapiro–Wilk, Levene)","#EEEEEE",fs=8)
cols=[(2,"Study 1: Yield prediction","#DCE9F5"),(35,"Study 2: Disease-risk prediction\n(satellite-monitoring NDVI proxy)","#E3F1E0"),(68,"Study 3: Pesticide reduction","#F7EBD9")]
ml=["RF, XGBoost, MLP\n3 feature sets + mean baseline\n5×2 repeated CV; SHAP",
    "XGBoost, RF, linear/logistic\nregression and high-risk\nclassification; 5-fold CV; SHAP",
    "Risk-tiered spraying scenario\n(−30% low, −15% moderate, 0% high)\nyield re-predicted with Study 1 model"]
st=["Friedman + Wilcoxon\n(Bonferroni); ANCOVA;\nKruskal–Wallis + Dunn/Tukey",
    "Kruskal–Wallis + Dunn;\nMANOVA (Pillai);\nChi-square / Fisher",
    "Wilcoxon signed-rank; one-sample\nt-test; Dunnett vs low-risk;\nMann–Whitney U"]
for (x,t,c),m,s in zip(cols,ml,st):
    box(x,39,30,8,t,c,fs=8,bold=True)
    ax.text(x+1,35.2,"Machine learning",fontsize=7,color="#555555")
    box(x,23,30,11,m,"white",fs=7.5)
    ax.text(x+1,19.2,"Statistical tests",fontsize=7,color="#555555")
    box(x,7,30,11,s,"white",fs=7.5)
    arrow(x+15,52,x+15,48); arrow(x+15,39,x+15,35.0); arrow(x+15,23,x+15,18.6)
arrow(65.5,28.5,67.5,28.5); arrow(32.5,24,67.5,24)
ax.text(66.5,30.2,"risk tiers",fontsize=7,ha="center",color="#555555")
ax.text(50,0.8,"Hybrid framework: each ML result is backed by a matched parametric or non-parametric test",ha="center",fontsize=8,style="italic")
# Methods:
# 1. Schematic only: no data are plotted; boxes list the cleaning steps, models and statistical tests used in Studies 1–3.
# 2. Arrows show the order of analysis and that Study 3 uses Study 2's predicted risk tiers and Study 1's yield model.
fig.savefig("fig1_framework.png"); 
found = render_check(fig, final_width_in=7.2, min_pt=7); print({k:v for k,v in found.items() if v})
from PIL import Image
scratch = pathlib.Path(WORK)/".cache"; scratch.mkdir(exist_ok=True)
im=Image.open("fig1_framework.png"); w=720; im.resize((w, round(im.height*w/im.width))).save(scratch/"whole.png")
print(im.size)
plt.close(fig)

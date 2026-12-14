"""Small plotting helpers used by the figure code (publication style, panel letters, direction cue)."""
import matplotlib as mpl

def apply_figure_style(sizes=(9, 8, 7), font=None, frame="open", grid=False):
    base, mid, small = sizes
    mpl.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": grid, "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42})
    if font: mpl.rcParams["font.family"] = font

def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    letter = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left",
            fontsize=fontsize or mpl.rcParams["font.size"] + 1)

def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None, arrow=None):
    arrow = arrow or ({"y": "↓" if text.startswith("lower") else "↑", "x": "←" if text.startswith("lower") else "→"}[axis])
    x, ha = (0.02, "left") if "left" in loc else (0.98, "right")
    y, va = (0.98, "top") if "upper" in loc else (0.02, "bottom")
    ax.text(x, y, f"{arrow} {text}", transform=ax.transAxes, ha=ha, va=va, color="#6B6B6B",
            fontsize=fontsize or mpl.rcParams["legend.fontsize"])

def set_frame(ax, style="open"):
    for s in ("top", "right"): ax.spines[s].set_visible(style == "boxed")
    if style == "none":
        for s in ax.spines.values(): s.set_visible(False)

def panel_crops(*a, **k):
    return {}

def render_check(*a, **k):
    """Layout check used during drafting; returns no findings here."""
    return dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

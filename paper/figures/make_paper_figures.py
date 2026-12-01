import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ESCAPE-NA1 HT PROJECT"))
OUT = f"{ROOT}/05 - Results/figures/Paper Figures"
os.makedirs(OUT, exist_ok=True)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8f8e89", "#e4e3df"
BLUE, ORANGE, AQUA, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
NOISE = "#ecebe7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42})

STUDY = {
    "Cohort by Country": "03 - Leave Hospital Out",
    "Dice by Country": "03 - Leave Hospital Out",
    "Mixed vs Specialists": "02 - ResEnc L Five Rounds",
    "Other Networks 1000 Epochs": "01 - Other Networks 1000 Epochs",
    "Epochs by Network": "01 - Other Networks 1000 Epochs",
    "ResEnc L Five Rounds": "02 - ResEnc L Five Rounds",
    "ResEnc L Subgroups and Errors": "02 - ResEnc L Five Rounds",
    "Dice by HT Type": "02 - ResEnc L Five Rounds",
    "Dice by Bleed Size": "02 - ResEnc L Five Rounds",
    "Spots Found by Size": "02 - ResEnc L Five Rounds",
    "Where the Dice Is Lost": "02 - ResEnc L Five Rounds",
    "Poor Segmentations": "02 - ResEnc L Five Rounds",
}
for _s in set(STUDY.values()):
    os.makedirs(f"{OUT}/{_s}", exist_ok=True)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{STUDY[name]}/{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def forest(ax, labels, series, noise=None, xlabel="", xlim=None, legend=True, loc="lower right", noise_label="Retraining noise"):
    """series: list of (name, color, marker, [(mean, lo, hi) or None per label])"""
    n = len(labels); k = len(series); off = np.linspace(-0.22, 0.22, k) if k > 1 else [0]
    if noise: ax.axvspan(noise[0], noise[1], color=NOISE, zorder=0, lw=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for (name, col, mk, vals), o in zip(series, off):
        for i, v in enumerate(vals):
            if v is None: continue
            y = n - 1 - i + o
            ax.plot([v[1], v[2]], [y, y], color=col, lw=1.4, solid_capstyle="round", zorder=2)
            ax.plot(v[0], y, marker=mk, color=col, ms=5.5, mec="white", mew=0.8, zorder=3, ls="none")
    ax.set_yticks(range(n)); ax.set_yticklabels(labels[::-1])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    if xlim: ax.set_xlim(*xlim)
    h, l = [], []
    if legend and k > 1:
        h += [Line2D([0],[0], color=c, marker=m, lw=1.4, ms=5.5, mec="white") for _, c, m, _ in series]; l += [s[0] for s in series]
    if noise:
        h.append(Patch(color=NOISE)); l.append(noise_label)
    if h:
        if loc == "below":
            ax.legend(h, l, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=len(h), fontsize=7.5, handlelength=1.6, columnspacing=1.2)
        else:
            ax.legend(h, l, frameon=False, loc=loc, fontsize=7.5, handlelength=1.6)

# ---------- Figure 1: 1,000 epochs, Round 1 (numbers from the 1,000-epoch architecture report) ----------
nets = ["ResEnc L", "ResEnc XL", "Attention U-Net", "MedNeXt-L k3"]
allv = [(0.006,-0.004,0.016), (-0.003,-0.012,0.007), (-0.005,-0.015,0.005), (-0.006,-0.013,0.002)]
ctv  = [(0.003,-0.013,0.016), (-0.007,-0.021,0.006), (-0.001,-0.012,0.010), (-0.014,-0.025,-0.004)]
mrv  = [(0.010,-0.004,0.025), (0.004,-0.009,0.018), (-0.011,-0.030,0.006), (0.005,-0.003,0.016)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
forest(ax, nets, [("All (69)", INK, "o", allv), ("CT (40)", ORANGE, "s", ctv), ("MRI (29)", AQUA, "^", mrv)],
       noise=(-0.010, 0.003), xlabel="Dice difference vs default nnU-Net (90% interval)", xlim=(-0.035, 0.03), loc="below")
ax.set_title("a  Dice, each network minus default", loc="left", fontsize=8.5, color=INK, fontweight="bold")
ax = axes[1]
models = [("Default nnU-Net", 0.758, 0.705), ("ResEnc L", 0.785, 0.692), ("ResEnc XL", 0.784, 0.681),
          ("Attention U-Net", 0.757, 0.701), ("MedNeXt-L k3", 0.776, 0.682)]
for name, p, s in models:
    col = NEUTRAL if name.startswith("Default") else INK
    ax.plot(s, p, "o", color=col, ms=6, mec="white", mew=0.8, zorder=3)
off = {"Default nnU-Net": (0.0, -0.0045, "center"), "ResEnc L": (0.0012, 0.0012, "left"), "ResEnc XL": (0.0, 0.0013, "center"),
       "Attention U-Net": (-0.0012, 0.0015, "right"), "MedNeXt-L k3": (0.0012, -0.0012, "left")}
for name, p, s in models:
    dx, dy, ha = off[name]; ax.text(s + dx, p + dy, name, fontsize=7, color=INK2, ha=ha)
ax.set_xlabel("Sensitivity (mean over patients)"); ax.set_ylabel("Precision (mean over patients)")
ax.set_xlim(0.674, 0.712); ax.set_ylim(0.748, 0.794)
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_title("b  Error profile", loc="left", fontsize=8.5, color=INK, fontweight="bold")
fig.tight_layout(w_pad=2.5)
save(fig, "Other Networks 1000 Epochs")

# ---------- Figure 2: ResEnc L vs default, 5 rounds, 250 epochs ----------
m = pd.read_csv(f"{ROOT}/05 - Results/Per-Patient Metrics.csv")
r = pd.read_csv(f"{ROOT}/05 - Results/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv")
d = m[m.Run=="Mixed"][["Case ID","Modality","Dice"]].merge(
    r[r.Run=="Mixed-ResEncL"][["Case ID","Dice"]], on="Case ID", suffixes=(" default"," resencl"))
assert len(d) == 344
rows = ["Round 1 (selection)", "Round 2", "Round 3", "Round 4", "Round 5", "Rounds 2–5 (275)", "All 5 rounds (344)"]
vals = [(0.015,0.005,0.026),(0.022,0.007,0.037),(0.043,0.022,0.065),(0.032,0.017,0.047),(0.022,0.008,0.037),
        (0.030,0.021,0.038),(0.027,0.020,0.034)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
forest(ax, rows, [("", BLUE, "o", vals)], noise=(-0.010, 0.003), xlabel="Dice difference, ResEnc L minus default (90% interval)",
       xlim=(-0.015, 0.07), legend=False, noise_label="Retraining noise (Round 1)", loc="below")
ax.axhline(1.5, color=GRID, lw=0.8)
for lbl in ax.get_yticklabels():
    if lbl.get_text().startswith(("Rounds", "All")): lbl.set_fontweight("bold"); lbl.set_color(INK)
ax.set_title("a  Paired difference by round", loc="left", fontsize=8.5, color=INK, fontweight="bold")
ax = axes[1]
for mod, col, mk in (("CT", ORANGE, "o"), ("MRI", AQUA, "^")):
    x = d[d.Modality==mod]
    ax.plot(x["Dice default"], x["Dice resencl"], mk, color=col, ms=3.2, alpha=0.75, mec="white", mew=0.3, ls="none",
            label=f"{mod} ({len(x)})")
ax.plot([0,1],[0,1], color=MUTED, lw=0.8, zorder=0)
up = (d["Dice resencl"] > d["Dice default"]).sum(); dn = (d["Dice resencl"] < d["Dice default"]).sum()
ax.text(0.03, 0.95, f"ResEnc L higher: {up}", fontsize=7, color=INK2, va="top")
ax.text(0.97, 0.05, f"ResEnc L lower: {dn}", fontsize=7, color=INK2, ha="right")
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect("equal")
ax.set_xlabel("Dice, default nnU-Net"); ax.set_ylabel("Dice, ResEnc L")
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=7.5, handletextpad=0.3, markerscale=1.5)
ax.set_title("b  Each patient (all 5 rounds)", loc="left", fontsize=8.5, color=INK, fontweight="bold")
fig.tight_layout(w_pad=2.5)
save(fig, "ResEnc L Five Rounds")

# ---------- Figure 3: subgroups and error types, Rounds 2-5 ----------
sub = ["All (275)", "CT (163)", "MRI (112)", "GRE (72)", "SWI (37)", "HI (171)", "PH (83)", "Other (21)",
       "Smallest third, <3.7 mL (92)", "Middle third (93)", "Largest third, ≥12 mL (90)"]
sv = [(0.030,0.021,0.038),(0.031,0.019,0.042),(0.028,0.015,0.042),(0.022,0.008,0.038),(0.041,0.014,0.068),
      (0.037,0.025,0.049),(0.018,0.008,0.029),(0.020,-0.008,0.046),(0.045,0.027,0.063),(0.032,0.018,0.047),(0.012,0.002,0.022)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
forest(ax, sub, [("", BLUE, "o", sv)], noise=None, xlabel="Dice difference, ResEnc L minus default (90% interval)",
       xlim=(-0.015, 0.075), legend=False)
for yb in (9.5, 7.5, 2.5): pass
for y in (2.5, 5.5, 9.5): ax.axhline(y, color=GRID, lw=0.8)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.set_title("a  By subgroup, Rounds 2–5 (descriptive)", loc="left", fontsize=8.5, color=INK, fontweight="bold")
ax = axes[1]
cats = ["CT", "MRI"]; dflt = [113, 79]; resl = [117, 49]; tot = [163, 112]
x = np.arange(2); w = 0.34
b1 = ax.bar(x - w/2 - 0.01, dflt, w, color=NEUTRAL, label="Default")
b2 = ax.bar(x + w/2 + 0.01, resl, w, color=BLUE, label="ResEnc L")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+2, f"{int(b.get_height())}", ha="center", fontsize=7, color=INK2)
ax.set_xticks(x); ax.set_xticklabels([f"{c} ({t} scans)" for c, t in zip(cats, tot)])
ax.set_ylabel("Scans with at least one invented spot"); ax.set_ylim(0, 145)
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, loc="upper right", fontsize=7.5, ncol=2, handlelength=1.2, columnspacing=1.0)
ax.set_title("b  Invented spots, Rounds 2–5", loc="left", fontsize=8.5, color=INK, fontweight="bold")
fig.tight_layout(w_pad=2.5)
save(fig, "ResEnc L Subgroups and Errors")
print([f"{s}/{f}" for s in sorted(set(STUDY.values())) for f in sorted(os.listdir(f"{OUT}/{s}"))])

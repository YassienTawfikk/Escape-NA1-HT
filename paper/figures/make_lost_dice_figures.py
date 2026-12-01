"""Where the Dice is lost: four-part split of 1 - Dice, all 344 patients (office PC; reads only).
Figure 1: nnU-Net alone, by group (all, CT, MRI, HI, PH, other).
Figure 2: nnU-Net vs ResEnc L, each fold and all 344.
Data: step 9 (nnU-Net) and step 33 (ResEnc L) spot-error files; each part is a share of (mask + predicted) voxels,
averaged over patients, so the four parts add up to 1 - mean Dice."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

P = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ESCAPE-NA1 HT PROJECT"))
OUT = f"{P}/05 - Results/figures/Paper Figures/02 - ResEnc L Five Rounds"
EA = f"{P}/05 - Results/Error Analysis"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8f8e89", "#e4e3df"
PARTS = [("Missed: whole spot", "#4b3db5"), ("Missed: outline too small", "#b1a8ef"),
         ("Extra: false-positive spot", "#c93535"), ("Extra: outline too large", "#f3a5a4")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "pdf.fonttype": 42})

m = pd.read_csv(f"{P}/05 - Results/Per-Patient Metrics.csv"); m = m[m.Run == "Mixed"].set_index("Case ID")
s9 = pd.read_csv(f"{EA}/Spot Errors by Prediction.csv"); s9 = s9[s9.Run == "Mixed"].set_index("Case ID")
rl = pd.read_csv(f"{EA}/Spot Errors by Prediction - Mixed-ResEncL.csv").set_index("Case ID")
cases = pd.read_csv(f"{P}/02 - Tables/Cases.csv").set_index("Case ID")
assert len(s9) == len(rl) == len(m) == 344

def shares(df, M, Pv, cols):
    t = (M + Pv).astype(float)
    X = pd.DataFrame({name: df[c].astype(float) / t for (name, _), c in zip(PARTS, cols)})
    X["Fold"] = m.loc[X.index, "Round"].values; X["Modality"] = cases.loc[X.index, "Modality"].values
    X["Group"] = cases.loc[X.index, "Bleed Group"].values
    return X
D = shares(s9, m["Mask Voxels"], m["Predicted Voxels"], ["Missed In Whole Spots", "Missed At Edges", "Extra In Invented Spots", "Extra At Edges"])
R = shares(rl, rl["Mask Voxels"], rl["Predicted Voxels"], ["Missed In Whole Spots", "Missed At Edges", "Extra In False-Positive Spots", "Extra At Edges"])
names = [p for p, _ in PARTS]

def hbars(ax, rows, xmax):
    """rows: list of (label, values-of-4 or None for a gap)"""
    ax.set_xlim(0, xmax)
    ax.figure.canvas.draw()
    inch_per_unit = ax.get_window_extent().width / ax.figure.dpi / xmax   # how wide a segment is on paper
    y = 0
    yt, yl = [], []
    for lab, vals in rows:
        if vals is None:
            y -= 0.5; continue
        left = 0.0
        for (name, col), v in zip(PARTS, vals):
            ax.barh(y, v, left=left, height=0.72, color=col, edgecolor="white", linewidth=0.6, zorder=2)
            w_in = v * inch_per_unit
            if w_in >= 0.27:
                ax.text(left + v / 2, y, f"{v:.3f}", ha="center", va="center", fontsize=6.3 if w_in >= 0.36 else 5.6,
                        color="white" if col in ("#4b3db5", "#c93535") else INK, zorder=3)
            left += v
        ax.text(left + 0.006, y, f"{left:.3f}", ha="left", va="center", fontsize=7, color=INK, fontweight="bold")
        yt.append(y); yl.append(lab); y -= 1
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Lost Dice (1 − Dice), mean over patients")

def legend(fig, y):
    fig.legend(handles=[Patch(facecolor=c, label=n) for n, c in PARTS], loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=4, frameon=False, fontsize=7.2, handlelength=1.2, columnspacing=1.4)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Figure 1: nnU-Net by group
groups = [("All patients (344)", D.index == D.index), ("CT (203)", D.Modality == "CT"), ("MRI (141)", D.Modality == "MRI"),
          ("HI (214)", D.Group == "HI"), ("PH (103)", D.Group == "PH"), ("Other (27)", D.Group == "Other")]
rows = []
for i, (lab, sel) in enumerate(groups):
    if i in (1, 3):
        rows.append(("", None))
    rows.append((lab, D.loc[sel, names].mean().values))
fig, ax = plt.subplots(figsize=(6.5, 2.9))
hbars(ax, rows, 0.46)
legend(fig, -0.16)
save(fig, "Where the Dice Is Lost - nnU-Net")

# Figure 2: nnU-Net vs ResEnc L, each fold and all 344
rows = []
for k in range(1, 6):
    n = int((D.Fold == k).sum())
    rows += [(f"Fold {k} ({n})  nnU-Net", D.loc[D.Fold == k, names].mean().values),
             ("ResEnc L", R.loc[R.Fold == k, names].mean().values), ("", None)]
rows += [("All 344  nnU-Net", D[names].mean().values), ("ResEnc L", R[names].mean().values)]
fig, ax = plt.subplots(figsize=(6.5, 4.6))
hbars(ax, rows, 0.42)
legend(fig, -0.06)
save(fig, "Where the Dice Is Lost - nnU-Net vs ResEnc L")
print("saved")

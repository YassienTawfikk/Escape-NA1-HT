"""Where the Dice is lost, nnU-Net by group - Version 2 (office PC; reads only).
Same data and bars as Figure 1 of make_lost_dice_figures.py (which is left unchanged). Adds separator lines and a
header above each block ("By scan type (203 + 141 = 344)", "By HT group (214 + 103 + 27 = 344)") to show that both
blocks split the same 344 patients. Writes "Where the Dice Is Lost - nnU-Net - Version 2" (PNG, PDF)."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

P = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ESCAPE-NA1 HT PROJECT"))
OUT = f"{P}/05 - Results/figures/Paper Figures/02 - ResEnc L Five Rounds"
EA = f"{P}/05 - Results/Error Analysis"
NAME = "Where the Dice Is Lost - nnU-Net - Version 2"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8f8e89", "#e4e3df"
PARTS = [("Missed: whole spot", "#4b3db5"), ("Missed: outline too small", "#b1a8ef"),
         ("Extra: false-positive spot", "#c93535"), ("Extra: outline too large", "#f3a5a4")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "pdf.fonttype": 42})

m = pd.read_csv(f"{P}/05 - Results/Per-Patient Metrics.csv"); m = m[m.Run == "Mixed"].set_index("Case ID")
s9 = pd.read_csv(f"{EA}/Spot Errors by Prediction.csv"); s9 = s9[s9.Run == "Mixed"].set_index("Case ID")
cases = pd.read_csv(f"{P}/02 - Tables/Cases.csv").set_index("Case ID")
assert len(s9) == len(m) == 344
t = (m.loc[s9.index, "Mask Voxels"] + m.loc[s9.index, "Predicted Voxels"]).astype(float)
cols = ["Missed In Whole Spots", "Missed At Edges", "Extra In Invented Spots", "Extra At Edges"]
names = [n for n, _ in PARTS]
D = pd.DataFrame({n: s9[c].astype(float) / t for n, c in zip(names, cols)})
D["Modality"] = cases.loc[D.index, "Modality"].values
D["Group"] = cases.loc[D.index, "Bleed Group"].values

def n_of(sel):
    return int(sel.sum())
scan = [("CT", D.Modality == "CT"), ("MRI", D.Modality == "MRI")]
ht = [("HI", D.Group == "HI"), ("PH", D.Group == "PH"), ("Other", D.Group == "Other")]
assert sum(n_of(s) for _, s in scan) == 344 and sum(n_of(s) for _, s in ht) == 344
blocks = [(None, [("All patients (344)", D.index == D.index)]),
          (f"By scan type ({' + '.join(str(n_of(s)) for _, s in scan)} = 344)", [(f"{k} ({n_of(s)})", s) for k, s in scan]),
          (f"By HT group ({' + '.join(str(n_of(s)) for _, s in ht)} = 344)", [(f"{k} ({n_of(s)})", s) for k, s in ht])]

XMAX = 0.46
fig, ax = plt.subplots(figsize=(6.5, 3.35))
ax.set_xlim(0, XMAX)
fig.canvas.draw()
inch_per_unit = ax.get_window_extent().width / fig.dpi / XMAX
trans = blended_transform_factory(ax.transAxes, ax.transData)
y, yt, yl, seps, heads = 0.0, [], [], [], []
for bi, (head, rows) in enumerate(blocks):
    if bi > 0:
        seps.append(y + 0.3); heads.append((y - 0.15, head)); y -= 0.85
    for lab, sel in rows:
        left = 0.0
        for (name, col), v in zip(PARTS, D.loc[sel, names].mean().values):
            ax.barh(y, v, left=left, height=0.72, color=col, edgecolor="white", linewidth=0.6, zorder=2)
            w_in = v * inch_per_unit
            if w_in >= 0.27:
                ax.text(left + v / 2, y, f"{v:.3f}", ha="center", va="center", fontsize=6.3 if w_in >= 0.36 else 5.6,
                        color="white" if col in ("#4b3db5", "#c93535") else INK, zorder=3)
            left += v
        ax.text(left + 0.006, y, f"{left:.3f}", ha="left", va="center", fontsize=7, color=INK, fontweight="bold")
        yt.append(y); yl.append(lab); y -= 1
for ys in seps:
    ax.plot([-0.26, 1.0], [ys, ys], transform=trans, color=MUTED, lw=0.6, clip_on=False, zorder=1)
for yh, text in heads:
    ax.text(0.0, yh, text, ha="left", va="center", fontsize=7, style="italic", color=INK2,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=3)
ax.set_ylim(y + 0.45, 0.6)
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("Lost Dice (1 − Dice), mean over patients")
fig.legend(handles=[Patch(facecolor=c, label=n) for n, c in PARTS], loc="lower center", bbox_to_anchor=(0.5, -0.13),
           ncol=4, frameon=False, fontsize=7.2, handlelength=1.2, columnspacing=1.4)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/{NAME}.{ext}", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved", NAME)

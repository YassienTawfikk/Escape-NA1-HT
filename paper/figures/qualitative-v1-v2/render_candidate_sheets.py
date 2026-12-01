"""Local candidate sheets for visual review of the shortlist (office PC; reads only).
One PNG per figure row in 06 - Notebooks/Qualitative Figure Candidates/Candidate Sheets/. Real scans: keep local,
do not upload. Sheets show anonymous candidate codes only (the code-to-patient map is Shortlist.csv, local).
Resumes: skips sheets that exist; about 150 s per run."""
import os, sys, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qualitative_common as Q

COL = {"N": "#4B3CB5", "R": "#C93635"}; REF = "#FFFFFF"; ARROW = "#FFD21F"
TARGET = {"F1R1": lambda d: d["cat"]["N"] == 2, "F1R2": lambda d: d["cat"]["N"] == 3,
          "F1R3": lambda d: d["cat"]["N"] == 4, "F1R4": lambda d: d["cat"]["N"] == 5,
          "F2R1": lambda d: (d["cat"]["N"] == 5) & ~d["pred"]["R"], "F2R2": lambda d: (d["cat"]["N"] == 4) & ~d["pred"]["R"],
          "F2R3": lambda d: d["gt"], "F2R4": lambda d: (d["cat"]["R"] == 3) & d["pred"]["N"]}
OUT = f"{Q.LOCAL}/Candidate Sheets"


def panel(ax, img, win, box, aspect, ref=None, pred=None, color=None, arrow=None):
    ax.imshow(img, cmap="gray", vmin=win[0], vmax=win[1], origin="lower", interpolation="nearest", aspect=aspect)
    if pred is not None:
        rgba = np.zeros(pred.shape + (4,)); rgba[pred] = to_rgba(color, 0.40)
        ax.imshow(rgba, origin="lower", interpolation="nearest", aspect=aspect)
        ax.add_collection(LineCollection(Q.outline_segments(pred), colors=color, linewidths=0.9))
    if ref is not None:
        ax.add_collection(LineCollection(Q.outline_segments(ref), colors=REF, linewidths=0.7, alpha=0.9))
    if arrow is not None:
        (ty, tx), side = arrow, box[1] - box[0]
        ax.annotate("", xy=(tx, ty), xytext=(tx - 0.16 * side, ty + 0.16 * side),
                    arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.2, shrinkA=0, shrinkB=3))
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    sh = pd.read_csv(f"{Q.LOCAL}/Shortlist.csv"); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    for row, g in sh.groupby("Row", sort=False):
        name = f"{OUT}/{row} {g.Label.iloc[0]}.png"
        if os.path.exists(name):
            continue
        if time.time() - t0 > 120:
            break
        two = row.startswith("F2")
        cols = ["Image", "Reference", "nnU-Net"] + (["ResEnc L"] if two else [])
        fig, axes = plt.subplots(len(g), len(cols), figsize=(2.2 * len(cols) + 2.6, 2.3 * len(g)), squeeze=False)
        fig.patch.set_facecolor("white")
        for i, (_, r) in enumerate(g.iterrows()):
            d = Q.load_case(r["Case ID"], ("N", "R")); z = int(r.z)
            img = Q.slice2d(d["img"], z); gt = Q.slice2d(d["gt"], z)
            tg = Q.slice2d(TARGET[row](d), z)
            pn, pr = Q.slice2d(d["pred"]["N"], z), Q.slice2d(d["pred"]["R"], z)
            keep = gt | pn | (pr if two else False)
            box = Q.crop_box(tg, keep, d["zoom"]); aspect = d["zoom"][1] / d["zoom"][0]
            ys, xs = np.where(tg); arrow = (ys.mean(), xs.mean()) if len(ys) else None
            panel(axes[i, 0], img, d["window"], box, aspect)
            panel(axes[i, 1], img, d["window"], box, aspect, ref=gt)
            panel(axes[i, 2], img, d["window"], box, aspect, ref=gt, pred=pn, color=COL["N"], arrow=arrow)
            if two:
                panel(axes[i, 3], img, d["window"], box, aspect, ref=gt, pred=pr, color=COL["R"], arrow=arrow)
            fov = (box[1] - box[0]) * d["zoom"][0]
            txt = (f"{r.Code}\n{r.Modality} ({r.Sequence}), {r.HT}\nRef {r['Ref (mL)']:.1f} mL\n"
                   f"Dice nnU-Net {r['Dice nnU-Net']:.3f}\nDice ResEnc L {r['Dice ResEnc L']:.3f}\n"
                   f"Target {r['Target area (mm2)']:.0f} mm², purity {r.Purity:.2f}\nField of view {fov:.0f} mm")
            axes[i, 0].text(-0.06, 0.5, txt, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8)
        for j, cname in enumerate(cols):
            axes[0, j].set_title(cname, fontsize=10, fontweight="bold")
        fig.suptitle(f"{row} {g.Label.iloc[0]} - candidates (local review only)", fontsize=11, fontweight="bold")
        fig.subplots_adjust(left=0.24, right=0.99, top=0.94, bottom=0.01, wspace=0.03, hspace=0.06)
        fig.savefig(name, dpi=150, facecolor="white"); plt.close(fig)
        print("saved", os.path.basename(name))
    left = [r for r in sh.Row.unique() if not any(f.startswith(r + " ") for f in os.listdir(OUT))]
    print("remaining:", left if left else "none")


if __name__ == "__main__":
    main()

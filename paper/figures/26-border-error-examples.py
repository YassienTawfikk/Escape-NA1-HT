"""Step 26 - Border-error example figures, nnU-Net or ResEnc L (office PC; reads only, writes PNGs).

20 patients: 10 HI and 10 PH, spread evenly across each group's Dice range for the default Mixed nnU-Net
(from step 16's table). For each patient one slice: the slice where the radiologist's bleed is largest, so the
slice does not depend on the model. Left panel: the scan. Right panel: the model against the radiologist
(white = correct, blue = missed, orange = extra).

--model nnunet   reproduces the original figures (06 - Notebooks/Border Error Examples/).
--model resencl  the same patients, slices and crop window (the crop is fitted to the radiologist's mask and the
                 nnU-Net prediction, as in the originals), with the ResEnc L prediction instead; writes
                 06 - Notebooks/Border Error Examples - ResEnc L/. Reports any ResEnc L voxels outside the crop.

The figure titles and file names hold Case IDs: local only, never upload or commit the PNGs.
Runs for at most about 150 s and skips figures that already exist, so run it again until all 20 are saved.

Reads (office PC): 05 - Results/Error Analysis/Mixed Model Results by Patient.csv (step 16),
  05 - Results/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv (ResEnc L Dice, for the check),
  04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed/ imagesTr and labelsTr,
  05 - Results/Predictions/Mixed/round_<k>/ and Mixed-ResEncL/round_<k>/

Usage:
    python 26-border-error-examples.py --model resencl
    python 26-border-error-examples.py --model nnunet --out <folder>     (e.g. to check the originals are reproduced)
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C

RAW = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed"
PRED = C.RESULTS_DIR / "Predictions"
TABLE = C.RESULTS_DIR / "Error Analysis" / "Mixed Model Results by Patient.csv"
RESENC_METRICS = C.RESULTS_DIR / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv"
NOTEBOOKS = C.PROJECT_ROOT / "06 - Notebooks"
MODELS = {"nnunet": ("Mixed", "Model against the radiologist", "Border Error Examples"),
          "resencl": ("Mixed-ResEncL", "ResEnc L against the radiologist", "Border Error Examples - ResEnc L")}
WIN = {"CT": (-1.0, 3.0), "MRI": (-2.5, 2.5)}       # display windows, standardized units (CT bleed bright, MRI dark)
INK, INK2, MUTED = "#262626", "#52514e", "#6b6b6b"
MISSED, EXTRA = "#2a78d6", "#eb6834"
TIME_LIMIT = 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--out", help="output folder (default: the model's folder under 06 - Notebooks)")
    a = ap.parse_args()
    import numpy as np
    import nibabel as nib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    plt.rcParams["font.family"] = "Carlito"
    run, panel_title, folder = MODELS[a.model]
    out = a.out or str(NOTEBOOKS / folder)

    def las(img):
        x = np.asanyarray(img.dataobj).astype(np.float32)
        return x[::-1] if nib.aff2axcodes(img.affine)[0] == "R" else x

    def dice(g, p):
        n = g.sum() + p.sum()
        return 1.0 if n == 0 else 2 * (g & p).sum() / n

    rows = list(csv.DictReader(open(TABLE, encoding="utf-8")))
    picks = []
    for grp in ("HI", "PH"):
        sel = sorted((r for r in rows if r["Bleed Group"] == grp), key=lambda r: (float(r["Mixed Dice"]), r["Case ID"]))
        picks += [(grp, k + 1, sel[round(k * (len(sel) - 1) / 9)]) for k in range(10)]
    # the picks must be the patients of the original figures
    orig = NOTEBOOKS / MODELS["nnunet"][2]
    if orig.exists():
        have = {f[:-4].split(" - ")[-1] for f in os.listdir(orig) if f.endswith(".png")}
        if have and have != {r["Case ID"] for _, _, r in picks}:
            sys.exit("The selected patients differ from the original Border Error Examples; stopping.")
    ref = {}
    if run != "Mixed":
        ref = {r["Case ID"]: float(r["Dice"]) for r in csv.DictReader(open(RESENC_METRICS, encoding="utf-8"))
               if r["Run"] == run}

    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    for grp, k, r in picks:
        c, mod, rnd = r["Case ID"], r["Modality"], r["Test Round"]
        if any(f.startswith(f"{grp} {k:02d} - ") for f in os.listdir(out)):
            continue
        if time.time() - t0 > TIME_LIMIT:
            break
        lab = nib.load(str(RAW / "labelsTr" / f"{c}.nii.gz"))
        im = las(nib.load(str(RAW / "imagesTr" / f"{c}_0000.nii.gz")))
        gt = las(lab) > 0
        base = las(nib.load(str(PRED / "Mixed" / f"round_{rnd}" / f"{c}.nii.gz"))) > 0      # sets the crop
        pr = base if run == "Mixed" else las(nib.load(str(PRED / run / f"round_{rnd}" / f"{c}.nii.gz"))) > 0
        expect = float(r["Mixed Dice"]) if run == "Mixed" else ref[c]
        if abs(dice(gt, pr) - expect) > 1e-4:
            sys.exit(f"{grp} {k:02d}: Dice from the prediction does not match the results file")
        mm = float(lab.header.get_zooms()[0])
        z = int(gt.sum((0, 1)).argmax())                                       # largest bleed slice
        sl, g, p, b = im[:, :, z].T, gt[:, :, z].T, pr[:, :, z].T, base[:, :, z].T
        cat = np.zeros(g.shape, np.uint8); cat[g & p] = 1; cat[g & ~p] = 2; cat[~g & p] = 3
        ys, xs = np.where(g | b)
        side = max(max(np.ptp(ys), np.ptp(xs)) + 28, 30 / mm)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        y0, y1, x0, x1 = cy - side / 2, cy + side / 2, cx - side / 2, cx + side / 2
        qy, qx = np.where(p)
        outside = int(((qy < y0) | (qy > y1) | (qx < x0) | (qx > x1)).sum())
        fig = plt.figure(figsize=(7.8, 4.95), dpi=200)
        fig.text(0.5, 0.99, c, ha="center", va="top", fontsize=15, fontweight="bold", color=INK)
        fig.text(0.5, 0.925, f"{mod} · {r['Sequence']} · {r['Bleed Type']} · slice index {z} of {gt.shape[2]} (from 0)",
                 ha="center", va="top", fontsize=10.5, color=MUTED)
        over = ListedColormap([(0, 0, 0, 0), (1, 1, 1, 0.42), matplotlib.colors.to_rgba(MISSED, 0.95),
                               matplotlib.colors.to_rgba(EXTRA, 0.95)])
        for i, (title, overlay) in enumerate((("The scan", False), (panel_title, True))):
            ax = fig.add_axes([0.06 + i * 0.47, 0.205, 0.41, 0.62])
            ax.imshow(sl, cmap="gray", vmin=WIN[mod][0], vmax=WIN[mod][1], origin="lower", interpolation="nearest")
            if overlay:
                ax.imshow(cat, cmap=over, vmin=0, vmax=3, origin="lower", interpolation="nearest")
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(title, fontsize=12, fontweight="bold", color=INK, pad=6)
            if not overlay:
                bar = 5 if side * mm <= 60 else 10
                n = bar / mm; bx, by = x0 + side * 0.06, y0 + side * 0.06
                ax.add_patch(Rectangle((bx, by), n, side * 0.012, color="white"))
                ax.text(bx + n / 2, by + side * 0.03, f"{bar} mm", color="white", ha="center", va="bottom",
                        fontsize=10, fontweight="bold")
        lx = 0.155
        for label, col in (("Correct (both)", "#ffffff"), ("Missed by the model", MISSED), ("Extra (model only)", EXTRA)):
            fig.patches.append(Rectangle((lx, 0.112), 0.022, 0.032, transform=fig.transFigure, facecolor=col,
                                         edgecolor="#9a9a9a", lw=0.6))
            t = fig.text(lx + 0.03, 0.128, label, va="center", fontsize=11, color=INK2)
            fig.canvas.draw(); lx = t.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.04
        fig.text(0.5, 0.042, f"Dice on this slice: {dice(g, p):.2f}        Dice for the whole scan: {dice(gt, pr):.2f}",
                 ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
        name = f"{grp} {k:02d} - Dice {dice(gt, pr):.2f} - {c}.png"
        fig.savefig(os.path.join(out, name), dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        # printed without the Case ID
        print(f"saved {grp} {k:02d}: Dice slice {dice(g, p):.2f}, scan {dice(gt, pr):.2f}"
              + (f"; {outside} predicted voxels on this slice fall outside the crop" if outside else ""), flush=True)
    done = sum(1 for f in os.listdir(out) if f.endswith(".png"))
    print(f"{done} of {len(picks)} figures in {out}")


if __name__ == "__main__":
    main()

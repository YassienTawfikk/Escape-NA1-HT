"""Step 27 - Example figures where nnU-Net and ResEnc L differ most (office PC; reads only, writes PNGs).

Patients: the 12 largest ResEnc L gains and the 4 largest losses in whole-scan Dice (ResEnc L minus the default
Mixed nnU-Net, same patient, same round), spread over CT/MRI and bleed group (at most 3 per scan-and-group cell for
gains, 1 for losses), plus any patient given with --include.
Slice: among the slices that hold the radiologist's bleed, the one where the two models differ most. For a gain, the
slice where ResEnc L has the most fewer wrong voxels (missed + extra) than nnU-Net; for a loss, the reverse. The crop fits the radiologist's mask and both
predictions on that slice, so nothing is cut off.

Two layouts, both starting with the scan alone:
  Side by Side/  one figure: the scan | nnU-Net against the radiologist | ResEnc L against the radiologist
  Pairs/         two figures per patient in the Border Error Examples layout: the scan | one model
White = correct, blue = missed by the model, orange = extra (model only).

The figure titles and file names hold Case IDs: local only, never upload or commit the PNGs.
--version2: the scan panel shows the whole slice with a yellow box marking the zoomed area, and the zoomed scale bar
moves to the first model panel; writes 06 - Notebooks/Model Difference Examples - Version 2/ (version 1 untouched).

Runs for at most about 150 s and skips figures that already exist (unless --redo), so run it again until all are saved.

Reads (office PC): 05 - Results/Error Analysis/Mixed Model Results by Patient.csv (step 16),
  05 - Results/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv,
  04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed/ imagesTr and labelsTr,
  05 - Results/Predictions/Mixed/round_<k>/ and Mixed-ResEncL/round_<k>/
Writes 06 - Notebooks/Model Difference Examples/Side by Side/ and Pairs/

Usage:
    python 27-model-difference-examples.py [--include CASE_ID ...] [--redo] [--version2]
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
OUT = C.PROJECT_ROOT / "06 - Notebooks" / "Model Difference Examples"
N_GAIN, N_LOSS, CAP_GAIN, CAP_LOSS = 12, 4, 3, 1
WIN = {"CT": (-1.0, 3.0), "MRI": (-2.5, 2.5)}       # display windows, standardized units (CT bleed bright, MRI dark)
INK, INK2, MUTED = "#262626", "#52514e", "#6b6b6b"
MISSED, EXTRA = "#2a78d6", "#eb6834"
ZOOM_BOX = "#ffd21f"
TIME_LIMIT = 150


def pick(rows, include):
    """(label, row) for the gains, the losses and the included patients."""
    def spread(sel, n, cap):
        out, per = [], {}
        for r in sel:
            cell = (r["Modality"], r["Bleed Group"])
            if per.get(cell, 0) < cap:
                out.append(r); per[cell] = per.get(cell, 0) + 1
            if len(out) == n:
                break
        return out
    ranked = sorted(rows, key=lambda r: (-r["gain"], r["Case ID"]))
    gains = spread([r for r in ranked if r["gain"] > 0], N_GAIN, CAP_GAIN)
    losses = spread([r for r in reversed(ranked) if r["gain"] < 0], N_LOSS, CAP_LOSS)
    picks = [(f"Gain {i + 1:02d}", r) for i, r in enumerate(gains)] + [(f"Loss {i + 1:02d}", r) for i, r in enumerate(losses)]
    chosen = {r["Case ID"] for _, r in picks}
    by_id = {r["Case ID"]: r for r in rows}
    for k, c in enumerate(include or []):
        if c not in by_id:
            sys.exit("An --include patient is not in the results table.")
        if c not in chosen:
            picks.append((f"Requested {k + 1:02d}", by_id[c]))
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include", nargs="*", help="Case IDs to add to the selection")
    ap.add_argument("--redo", action="store_true", help="overwrite figures that already exist")
    ap.add_argument("--version2", action="store_true", help="whole slice in the scan panel; separate output folder")
    a = ap.parse_args()
    import numpy as np
    import nibabel as nib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle
    plt.rcParams["font.family"] = "Carlito"

    def las(img):
        x = np.asanyarray(img.dataobj).astype(np.float32)
        return x[::-1] if nib.aff2axcodes(img.affine)[0] == "R" else x

    def dice(g, p):
        n = g.sum() + p.sum()
        return 1.0 if n == 0 else 2 * (g & p).sum() / n

    resenc = {r["Case ID"]: float(r["Dice"]) for r in csv.DictReader(open(RESENC_METRICS, encoding="utf-8"))
              if r["Run"] == "Mixed-ResEncL"}
    rows = list(csv.DictReader(open(TABLE, encoding="utf-8")))
    if len(rows) != 344 or len(resenc) != 344:
        sys.exit("Expected 344 patients in both results files")
    for r in rows:
        r["D"], r["R"] = float(r["Mixed Dice"]), resenc[r["Case ID"]]
        r["gain"] = r["R"] - r["D"]
    picks = pick(rows, a.include)
    v2 = a.version2
    base_dir = OUT.with_name(OUT.name + " - Version 2") if v2 else OUT
    side_dir, pair_dir = base_dir / "Side by Side", base_dir / "Pairs"
    scan_title = "The scan (box: zoomed area)" if v2 else "The scan"
    os.makedirs(side_dir, exist_ok=True); os.makedirs(pair_dir, exist_ok=True)
    over = ListedColormap([(0, 0, 0, 0), (1, 1, 1, 0.42), matplotlib.colors.to_rgba(MISSED, 0.95),
                           matplotlib.colors.to_rgba(EXTRA, 0.95)])

    def panel(fig, rect, sl, cat, title, mod, box, mm, bar_on, full=False):
        """full=True (version 2): the whole slice, with a box marking the zoomed area."""
        y0, y1, x0, x1, side = box
        ax = fig.add_axes(rect)
        ax.imshow(sl, cmap="gray", vmin=WIN[mod][0], vmax=WIN[mod][1], origin="lower", interpolation="nearest")
        if cat is not None:
            ax.imshow(cat, cmap=over, vmin=0, vmax=3, origin="lower", interpolation="nearest")
        if full:
            H, W = sl.shape
            vx0, vy0, vside = -0.5, -0.5, max(H, W)
            ax.set_xlim(vx0, vx0 + W); ax.set_ylim(vy0, vy0 + H)
            ax.add_patch(Rectangle((x0, y0), side, side, fill=False, edgecolor=ZOOM_BOX, lw=1.8))
        else:
            vx0, vy0, vside = x0, y0, side
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=12, fontweight="bold", color=INK, pad=6)
        if bar_on:
            bar = (50 if vside * mm > 150 else 20) if full else (5 if side * mm <= 60 else 10)
            n = bar / mm; bx, by = vx0 + vside * 0.06, vy0 + vside * 0.06
            ax.add_patch(Rectangle((bx, by), n, vside * 0.012, color="white"))
            ax.text(bx + n / 2, by + vside * 0.03, f"{bar} mm", color="white", ha="center", va="bottom",
                    fontsize=10, fontweight="bold")

    def categories(g, p):
        cat = np.zeros(g.shape, np.uint8); cat[g & p] = 1; cat[g & ~p] = 2; cat[~g & p] = 3
        return cat

    t0 = time.time()
    for label, r in picks:
        c, mod, rnd = r["Case ID"], r["Modality"], r["Test Round"]
        have_side = any(f.startswith(label + " - ") for f in os.listdir(side_dir))
        have_pair = sum(f.startswith(label + " - ") for f in os.listdir(pair_dir)) == 2
        if a.redo:
            have_side = have_pair = False
        if have_side and have_pair:
            continue
        if time.time() - t0 > TIME_LIMIT:
            break
        lab = nib.load(str(RAW / "labelsTr" / f"{c}.nii.gz"))
        im = las(nib.load(str(RAW / "imagesTr" / f"{c}_0000.nii.gz")))
        gt = las(lab) > 0
        pd_ = las(nib.load(str(PRED / "Mixed" / f"round_{rnd}" / f"{c}.nii.gz"))) > 0
        pr_ = las(nib.load(str(PRED / "Mixed-ResEncL" / f"round_{rnd}" / f"{c}.nii.gz"))) > 0
        if abs(dice(gt, pd_) - r["D"]) > 1e-4 or abs(dice(gt, pr_) - r["R"]) > 1e-4:
            sys.exit(f"{label}: Dice from the predictions does not match the results files")
        err_d = (gt ^ pd_).sum((0, 1)).astype(int); err_r = (gt ^ pr_).sum((0, 1)).astype(int)
        better = err_d - err_r if r["gain"] >= 0 else err_r - err_d       # voxels the better model gets right
        area = gt.sum((0, 1))
        better = np.where(area > 0, better, -10**12)        # only slices with the radiologist's bleed
        z = int(np.lexsort((-area, -better))[0])                           # most different slice; ties: larger bleed
        mm = float(lab.header.get_zooms()[0])
        sl, g, p1, p2 = im[:, :, z].T, gt[:, :, z].T, pd_[:, :, z].T, pr_[:, :, z].T
        ys, xs = np.where(g | p1 | p2)
        side = max(max(np.ptp(ys), np.ptp(xs)) + 28, 30 / mm)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        box = (cy - side / 2, cy + side / 2, cx - side / 2, cx + side / 2, side)
        sub = f"{mod} · {r['Sequence']} · {r['Bleed Type']} · slice index {z} of {gt.shape[2]} (from 0)"
        legend = [Patch(facecolor=col, edgecolor="#9a9a9a", lw=0.6, label=t) for t, col in
                  (("Correct (both)", "#ffffff"), ("Missed by the model", MISSED), ("Extra (model only)", EXTRA))]

        if not have_side:
            fig = plt.figure(figsize=(11.4, 4.95), dpi=200)
            fig.text(0.5, 0.99, c, ha="center", va="top", fontsize=15, fontweight="bold", color=INK)
            fig.text(0.5, 0.925, sub, ha="center", va="top", fontsize=10.5, color=MUTED)
            for i, (title, cat) in enumerate((("The scan", None), ("nnU-Net against the radiologist", categories(g, p1)),
                                             ("ResEnc L against the radiologist", categories(g, p2)))):
                panel(fig, [0.03 + i * 0.325, 0.205, 0.29, 0.62], sl, cat, scan_title if i == 0 else title, mod, box,
                      mm, i == 0 or (v2 and i == 1), full=v2 and i == 0)
            fig.legend(handles=legend, loc="center", bbox_to_anchor=(0.5, 0.128), ncol=3, frameon=False, fontsize=11,
                       handlelength=1.3, handleheight=1.0, columnspacing=2.0, labelcolor=INK2)
            fig.text(0.5, 0.042, f"Dice on this slice: nnU-Net {dice(g, p1):.2f}, ResEnc L {dice(g, p2):.2f}"
                     f"        Whole scan: nnU-Net {r['D']:.2f}, ResEnc L {r['R']:.2f}",
                     ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
            fig.savefig(side_dir / f"{label} - nnU-Net {r['D']:.2f} vs ResEnc L {r['R']:.2f} - {c}.png", dpi=200,
                        facecolor="white", bbox_inches="tight", pad_inches=0.08)
            plt.close(fig)

        if not have_pair:
            for name, p, d in (("nnU-Net", p1, r["D"]), ("ResEnc L", p2, r["R"])):
                fig = plt.figure(figsize=(7.8, 4.95), dpi=200)
                fig.text(0.5, 0.99, c, ha="center", va="top", fontsize=15, fontweight="bold", color=INK)
                fig.text(0.5, 0.925, sub, ha="center", va="top", fontsize=10.5, color=MUTED)
                for i, (title, cat) in enumerate((("The scan", None), (f"{name} against the radiologist", categories(g, p)))):
                    panel(fig, [0.06 + i * 0.47, 0.205, 0.41, 0.62], sl, cat, scan_title if i == 0 else title, mod,
                          box, mm, True if v2 else i == 0, full=v2 and i == 0)
                fig.legend(handles=legend, loc="center", bbox_to_anchor=(0.5, 0.128), ncol=3, frameon=False,
                           fontsize=11, handlelength=1.3, handleheight=1.0, columnspacing=2.0, labelcolor=INK2)
                fig.text(0.5, 0.042, f"Dice on this slice: {dice(g, p):.2f}        Dice for the whole scan: {d:.2f}",
                         ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
                fig.savefig(pair_dir / f"{label} - {name} - Dice {d:.2f} - {c}.png", dpi=200, facecolor="white",
                            bbox_inches="tight", pad_inches=0.08)
                plt.close(fig)
        # printed without the Case ID
        print(f"saved {label}: {mod} {r['Bleed Group']}, whole scan {r['D']:.2f} -> {r['R']:.2f}, "
              f"slice {dice(g, p1):.2f} -> {dice(g, p2):.2f}, wrong voxels on slice {err_d[z]} -> {err_r[z]}", flush=True)
    n_side = sum(1 for f in os.listdir(side_dir) if f.endswith(".png"))
    print(f"{n_side} of {len(picks)} patients done ({len(picks)} picked)")


if __name__ == "__main__":
    main()

"""Step 36 - The two qualitative segmentation figures for the MIDL 2027 paper, Versions 3 to 5 (office PC; reads only).

(A) "Qualitative Segmentation Errors - nnU-Net": one column per error category - (a) missed component,
    (b) undersegmentation, (c) false-positive component, (d) oversegmentation; rows image, reference, nnU-Net.
(B) "Qualitative Comparison - nnU-Net vs ResEnc L": rows (a) CT improvement, (b) MRI improvement, (c) persistent
    HI-1 failure, (d) ResEnc L deterioration; columns image, reference, nnU-Net, ResEnc L.
Patients and slices: step 35 (Qualitative Figure Selection.csv, local). Predictions: out-of-fold, 250 epochs,
conventional 5-fold cross-validation. Error categories: 3D, 26-connected (step 35's categorise, as steps 9 and 33).

Display:
  Images: nnU-Net inputs (04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed/imagesTr), the same grid as the masks
  and predictions. CT back to Hounsfield units with the export's own standardisation (HU = value x SD + mean,
  Export Log.csv; exact inside the export clip of -20 to 120 HU), window level 40 HU, width 80 HU. MRI in the
  export's standardised units, fixed window -2.5 to +2.5 (blood stays dark). Radiological orientation (patient's
  left on the image right), anterior up, physical pixel aspect kept; nearest-neighbour display, outlines on voxel edges.
  Reference: white outline. Predictions: light fill (#B1A8EF nnU-Net, #F3A5A4 ResEnc L, alpha 0.45) with outline
  #4B3CB5 / #C93635. Arrows: aimed at the deepest pixel of the largest 2D region of the row's target error, ending
  where they meet it; of 8 directions, the one crossing the fewest other outlines. Window: centred on the reference
  and predictions of the slice, at least 70 mm wide (8 mm margin), at most 140 mm; if they span more, a 70-140 mm
  window centred on the target error. 10 mm scale bar with a black outline.
Labels: modality, HT type, reference volume (mask voxels x true voxel volume, as step 7), 3D Dice per model.
Checks: Dice from the 3D maps equals the per-patient metrics files; reference volume equals the metrics file;
target error present on the slice and inside the window; arrow tip on the target. Prints no identifiers.

Writes PDF and 600-dpi PNG (no identifiers) to --out (default 05 - Results/figures/Paper Figures/04 - Qualitative Figures).

Version 4 (30 Nov 2026, Roberto Souza: each case shown once): Figure A as one row of four panels - the image with
the reference outline, the nnU-Net prediction, the arrow and the scale bar; same cases, slices, windows and labels.

Version 5 (30 Nov 2026): Version 4 without the arrows (and without "Error highlighted" in the legend).

Usage:  python 36-qualitative-figures.py [--selection <csv>] [--out <folder>] [--version 3|4|5]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import os
import textwrap
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C
import numpy as np
import pandas as pd

RAW = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed"
RES = C.RESULTS_DIR
LOCAL = C.PROJECT_ROOT / "06 - Notebooks" / "Qualitative Figure Candidates"
OUT = RES / "figures" / "Paper Figures" / "04 - Qualitative Figures"
RUN = {"N": "Mixed", "R": "Mixed-ResEncL"}
METRICS = {"N": RES / "Per-Patient Metrics.csv",
           "R": RES / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv"}
CT_WINDOW, MRI_WINDOW = (0.0, 80.0), (-2.5, 2.5)
INK, INK2 = "#1a1a1a", "#52514e"
COL = {"N": "#4B3CB5", "R": "#C93635"}; TINT = {"N": "#B1A8EF", "R": "#F3A5A4"}
REF, ARROW = "#FFFFFF", "#FFD21F"
FILL_ALPHA, LW_PRED, LW_REF = 0.45, 0.8, 0.7
FIGS = {
 "A": {"name": "Qualitative Segmentation Errors - nnU-Net", "cols": ["Image", "Reference", "nnU-Net"],
       "rows": [("F1R1", "Missed component"), ("F1R2", "Undersegmentation"),
                ("F1R3", "False-positive component"), ("F1R4", "Oversegmentation")]},
 "B": {"name": "Qualitative Comparison - nnU-Net vs ResEnc L", "cols": ["Image", "Reference", "nnU-Net", "ResEnc L"],
       "rows": [("F2R1", "CT improvement"), ("F2R2", "MRI improvement"),
                ("F2R3", "Persistent HI-1 failure"), ("F2R4", "ResEnc L deterioration")]},
}
TARGET = {"F1R1": lambda d: d["cat"]["N"] == 2, "F1R2": lambda d: d["cat"]["N"] == 3,
          "F1R3": lambda d: d["cat"]["N"] == 4, "F1R4": lambda d: d["cat"]["N"] == 5,
          "F2R1": lambda d: (d["cat"]["N"] == 5) & ~d["pred"]["R"],
          "F2R2": lambda d: (d["cat"]["N"] == 4) & ~d["pred"]["R"],
          "F2R3": lambda d: d["gt"], "F2R4": lambda d: (d["cat"]["R"] == 3) & d["pred"]["N"]}

_spec = importlib.util.spec_from_file_location("step35", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                       "35-qualitative-case-selection.py"))
STEP35 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(STEP35)


def las(img):
    import nibabel as nib
    if nib.aff2axcodes(img.affine)[:2] != ("R", "A"):
        raise ValueError("unexpected orientation")
    return np.asanyarray(img.dataobj)[::-1]          # first axis now runs right-to-left of the patient


def load_case(c, log, rounds):
    import nibabel as nib
    im = nib.load(str(RAW / "imagesTr" / f"{c}_0000.nii.gz")); lab = nib.load(str(RAW / "labelsTr" / f"{c}.nii.gz"))
    if im.shape != lab.shape or not np.allclose(im.affine, lab.affine, atol=1e-3):
        raise ValueError("image and mask grids differ")
    mod = log.loc[c, "Modality"]; img = las(im).astype(np.float32)
    if mod == "CT":
        img = img * float(log.loc[c, "SD Inside Head"]) + float(log.loc[c, "Mean Inside Head"])
    gt = las(lab) > 0
    d = {"img": img, "gt": gt, "pred": {}, "cat": {}, "modality": mod,
         "zoom": tuple(float(v) for v in lab.header.get_zooms()[:3]), "window": CT_WINDOW if mod == "CT" else MRI_WINDOW}
    for k in ("N", "R"):
        pn = nib.load(str(RES / "Predictions" / RUN[k] / f"round_{int(rounds.loc[c])}" / f"{c}.nii.gz"))
        if pn.shape != lab.shape or not np.allclose(pn.affine, lab.affine, atol=1e-3):
            raise ValueError("prediction grid differs")
        p = las(pn) > 0
        d["pred"][k] = p; d["cat"][k] = STEP35.categorise(gt, p)[0]
    return d


def slice2d(vol, z):
    return vol[:, :, z].T                             # rows posterior->anterior, columns patient right->left


def outline_segments(mask):
    m = np.pad(mask, 1); segs = []
    for r, c in zip(*np.where(m[:, 1:] != m[:, :-1])):
        segs.append([(c - 0.5, r - 1 - 0.5), (c - 0.5, r - 1 + 0.5)])
    for r, c in zip(*np.where(m[1:, :] != m[:-1, :])):
        segs.append([(c - 1 - 0.5, r - 0.5), (c - 1 + 0.5, r - 0.5)])
    return segs


def crop_on_target(focus, keep, zoom, fov_mm=70.0, margin_mm=8.0, max_mm=140.0):
    px = zoom[0]; ys, xs = np.where(focus if focus.any() else keep)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    side = fov_mm / px; ky, kx = np.where(keep)
    if len(ky):
        need = 2 * max(abs(ky - cy).max(), abs(kx - cx).max()) + 2 * margin_mm / px
        side = min(max(side, need), max_mm / px)
    return cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2


def crop_window(tg, keep, zoom, fov_mm=70.0, margin_mm=8.0, max_mm=140.0):
    px = zoom[0]; ys, xs = np.where(keep)
    span = max(np.ptp(ys), np.ptp(xs)) * px + 2 * margin_mm
    if span > max_mm:
        return crop_on_target(tg, keep, zoom, fov_mm=fov_mm)
    side = max(fov_mm, span) / px
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    return cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2


def arrow_for(tg, box, clutter):
    from scipy import ndimage
    lab, n = ndimage.label(tg, np.ones((3, 3), bool))
    if n == 0:
        return None
    big = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    dist = ndimage.distance_transform_edt(big)
    dy, dx = np.unravel_index(np.argmax(dist), dist.shape)
    x0, x1, y0, y1 = box; L = 0.2 * (x1 - x0); m = 0.05 * (x1 - x0)
    other = clutter & ~big; best = None
    for rank, (sx, sy) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (0, 1), (-1, 0), (0, -1)]):
        norm = np.hypot(sx, sy); tx, ty = dx + sx * L / norm, dy + sy * L / norm
        if not (x0 + m <= tx <= x1 - m and y0 + m <= ty <= y1 - m):
            continue
        tip, crossed = None, 0
        for f in np.linspace(0, 1, 600):
            yy, xx = ty + f * (dy - ty), tx + f * (dx - tx)
            iy, ix = int(round(yy)), int(round(xx))
            if not (0 <= iy < tg.shape[0] and 0 <= ix < tg.shape[1]):
                continue
            if big[iy, ix]:
                tip = (yy, xx); break
            crossed += int(other[iy, ix])
        if tip is not None and (best is None or (crossed, rank) < best[0]):
            best = ((crossed, rank), tip, (ty, tx))
    return (best[1], best[2]) if best else ((float(dy), float(dx)), (dy + L, dx + L))


def panels_for(key, sel):
    log = pd.read_csv(C.NNUNET_DIR / "Export Log.csv").set_index("Case ID")
    cs = pd.read_csv(C.CASES_CSV).set_index("Case ID")
    pm = {k: pd.read_csv(f) for k, f in METRICS.items()}
    pm = {k: v[v.Run == RUN[k]].set_index("Case ID") for k, v in pm.items()}
    out = {}
    for code, _ in FIGS[key]["rows"]:
        c, z = sel.loc[code, "Case ID"], int(sel.loc[code, "z"])
        d = load_case(c, log, pm["N"]["Round"])
        img = slice2d(d["img"], z); gt = slice2d(d["gt"], z)
        pn, pr = slice2d(d["pred"]["N"], z), slice2d(d["pred"]["R"], z)
        tg = slice2d(TARGET[code](d), z)
        keep = gt | pn | (pr if key == "B" else np.zeros_like(pn))
        box = crop_window(tg, keep, d["zoom"])
        arrow = arrow_for(tg, box, keep)
        dice = {}
        for k in ("N", "R"):
            n_ok = int((d["cat"][k] == 1).sum()); denom = int(d["gt"].sum() + d["pred"][k].sum())
            dice[k] = 2 * n_ok / denom if denom else 1.0
            assert abs(dice[k] - float(pm[k].loc[c, "Dice"])) < 1e-4, f"{code}: Dice differs from the metrics file"
        vol = float(pm["N"].loc[c, "Mask Volume (mL)"])
        assert abs(float(d["gt"].sum()) * float(log.loc[c, "True Voxel Volume (mm3)"]) / 1000 - vol) < 0.01
        ys, xs = np.where(tg)
        assert len(ys) > 0, f"{code}: no target error on the slice"
        assert ((xs >= box[0]) & (xs <= box[1]) & (ys >= box[2]) & (ys <= box[3])).all(), f"{code}: target cut off"
        (ty, tx), _ = arrow
        assert tg[int(round(ty)), int(round(tx))], f"{code}: arrow tip not on the target"
        print(f"{code}: {d['modality']}, {cs.loc[c, 'Bleed Type']}, reference {vol:.2f} mL, 3D Dice "
              f"{dice['N']:.3f} / {dice['R']:.3f}, window {(box[1] - box[0]) * d['zoom'][0]:.0f} mm")
        out[code] = {"img": img, "win": d["window"], "aspect": d["zoom"][1] / d["zoom"][0], "px": d["zoom"][0],
                     "gt": gt, "pred": {"N": pn, "R": pr}, "box": box, "arrow": arrow, "dice": dice,
                     "meta": {"mod": d["modality"], "ht": cs.loc[c, "Bleed Type"], "vol": vol}}
    return out


def draw_panel(ax, p, ref=False, model=None, arrow=False):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
    ax.imshow(p["img"], cmap="gray", vmin=p["win"][0], vmax=p["win"][1], origin="lower", interpolation="nearest",
              aspect=p["aspect"])
    if model:
        m = p["pred"][model]
        rgba = np.zeros(m.shape + (4,)); rgba[m] = to_rgba(TINT[model], FILL_ALPHA)
        ax.imshow(rgba, origin="lower", interpolation="nearest", aspect=p["aspect"])
        ax.add_collection(LineCollection(outline_segments(m), colors=COL[model], linewidths=LW_PRED))
    if ref:
        ax.add_collection(LineCollection(outline_segments(p["gt"]), colors=REF, linewidths=LW_REF))
    x0, x1, y0, y1 = p["box"]
    if arrow and p.get("arrow") is not None:
        (ty, tx), (sy, sx) = p["arrow"]
        ax.annotate("", xy=(tx, ty), xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=ARROW, lw=0.9,
                                    shrinkA=0, shrinkB=0))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor("black")


def scale_bar(ax, p, mm=10):
    import matplotlib.patheffects as pe
    from matplotlib.patches import Rectangle
    x0, x1, y0, y1 = p["box"]; n = mm / p["px"]
    r = Rectangle((x0 + 0.06 * (x1 - x0), y0 + 0.06 * (y1 - y0)), n, 0.018 * (y1 - y0), color="white", lw=0)
    r.set_path_effects([pe.Stroke(linewidth=1.4, foreground="black"), pe.Normal()]); ax.add_patch(r)
    ax.text(x0 + 0.06 * (x1 - x0) + n / 2, y0 + 0.095 * (y1 - y0), f"{mm} mm", color="white", ha="center",
            va="bottom", fontsize=5.5, fontweight="bold", path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])


def legend_handles(with_r, arrow=True):
    import matplotlib.patheffects as pe
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ref = Line2D([], [], color=REF, lw=1.2, label="Reference outline",
                 path_effects=[pe.Stroke(linewidth=2.2, foreground="#555555"), pe.Normal()])
    def patch(k, name):
        return Patch(facecolor=to_rgba(TINT[k], 0.8), edgecolor=COL[k], lw=0.8, label=name)
    h = [ref, patch("N", "nnU-Net")] + ([patch("R", "ResEnc L")] if with_r else [])
    return h + ([Line2D([], [], color=ARROW, marker=">", lw=1.0, markersize=4, label="Error highlighted")] if arrow else [])


def save(fig, base):
    import matplotlib.pyplot as plt
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", facecolor="white")
    plt.close(fig)


def figure_by_column(panels, base):
    """Figure A: one column per error category; rows image, reference, nnU-Net."""
    import matplotlib.pyplot as plt
    spec = FIGS["A"]; cats = spec["rows"]; rows = spec["cols"]; nc, nr = len(cats), len(rows)
    W = 6.5; label_w = 0.72; gap = 0.035; pw = (W - label_w - 0.05 - gap * (nc - 1)) / nc
    head_h, dice_h, leg_h, rgap = 0.74, 0.14, 0.3, 0.035
    H = head_h + nr * pw + (nr - 1) * rgap + dice_h + leg_h
    fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor("white")
    for j, (code, label) in enumerate(cats):
        p = panels[code]; m = p["meta"]; xc = (label_w + j * (pw + gap) + pw / 2) / W
        fig.text(xc, 1 - 0.04 / H, textwrap.fill(f"({'abcd'[j]}) {label}", 18, break_long_words=False), ha="center",
                 va="top", fontsize=8, fontweight="bold", color=INK, linespacing=1.1)
        fig.text(xc, 1 - 0.47 / H, f"{m['mod']}, {m['ht']}\nReference volume {m['vol']:.1f} mL", ha="center",
                 va="center", fontsize=7, color=INK2, linespacing=1.25)
        for i, t in enumerate(rows):
            top = H - head_h - i * (pw + rgap)
            ax = fig.add_axes([(label_w + j * (pw + gap)) / W, (top - pw) / H, pw / W, pw / H])
            model = {"nnU-Net": "N", "ResEnc L": "R"}.get(t)
            draw_panel(ax, p, ref=(t != "Image"), model=model, arrow=model is not None)
            if t == "Image":
                scale_bar(ax, p)
            if model:
                fig.text(xc, (top - pw - 0.07) / H, f"3D Dice {p['dice'][model]:.3f}", ha="center", va="center",
                         fontsize=6.5, color=INK2)
    for i, t in enumerate(rows):
        top = H - head_h - i * (pw + rgap)
        fig.text(0.04 / W, (top - pw / 2) / H, t, ha="left", va="center", fontsize=8, fontweight="bold", color=INK)
    fig.legend(handles=legend_handles(False), loc="lower center", bbox_to_anchor=(0.5 + label_w / W / 2, 0.004),
               ncol=3, frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.6)
    save(fig, base)
    return W, H


def figure_by_row(panels, base):
    """Figure B: one row per example; columns image, reference, nnU-Net, ResEnc L."""
    import matplotlib.pyplot as plt
    spec = FIGS["B"]; nr, nc = len(spec["rows"]), len(spec["cols"])
    W = 6.5; label_w = 1.3; gap = 0.035; pw = (W - label_w - 0.05 - gap * (nc - 1)) / nc
    dice_h, head_h, leg_h, rgap = 0.13, 0.2, 0.32, 0.06
    H = head_h + nr * (pw + dice_h) + (nr - 1) * rgap + leg_h
    fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor("white")
    for j, t in enumerate(spec["cols"]):
        fig.text((label_w + j * (pw + gap) + pw / 2) / W, 1 - 0.1 / H, t, ha="center", va="center",
                 fontsize=8, fontweight="bold", color=INK)
    for i, (code, label) in enumerate(spec["rows"]):
        p = panels[code]; top = H - head_h - i * (pw + dice_h + rgap)
        for j, t in enumerate(spec["cols"]):
            ax = fig.add_axes([(label_w + j * (pw + gap)) / W, (top - pw) / H, pw / W, pw / H])
            model = {"nnU-Net": "N", "ResEnc L": "R"}.get(t)
            draw_panel(ax, p, ref=(t != "Image"), model=model, arrow=model is not None)
            if t == "Image":
                scale_bar(ax, p)
            if model:
                fig.text((label_w + j * (pw + gap) + pw / 2) / W, (top - pw - 0.065) / H,
                         f"3D Dice {p['dice'][model]:.3f}", ha="center", va="center", fontsize=6.5, color=INK2)
        m = p["meta"]
        fig.text(0.04 / W, (top - pw / 2 + 0.14) / H, textwrap.fill(f"({'abcd'[i]}) {label}", 15, break_long_words=False),
                 ha="left", va="bottom", fontsize=8, fontweight="bold", color=INK, linespacing=1.15)
        fig.text(0.04 / W, (top - pw / 2 + 0.06) / H, f"{m['mod']}, {m['ht']}\nReference volume\n{m['vol']:.1f} mL",
                 ha="left", va="top", fontsize=7, color=INK2, linespacing=1.3)
    handles = legend_handles(True)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5 + label_w / W / 2, 0.004),
               ncol=len(handles), frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.6)
    save(fig, base)
    return W, H


def figure_single_row(panels, base, arrows=True):
    """Figure A, Version 4 (Roberto Souza, 30 Nov 2026): each case shown once - one row of four panels, the image
    with the reference outline, the nnU-Net prediction, the arrow and the scale bar."""
    import matplotlib.pyplot as plt
    cats = FIGS["A"]["rows"]; nc = len(cats)
    W = 6.5; side = 0.05; gap = 0.06; pw = (W - 2 * side - gap * (nc - 1)) / nc
    head_h, dice_h, leg_h = 0.74, 0.16, 0.3
    H = head_h + pw + dice_h + leg_h
    fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor("white")
    top = H - head_h
    for j, (code, label) in enumerate(cats):
        p = panels[code]; m = p["meta"]; x0 = side + j * (pw + gap); xc = (x0 + pw / 2) / W
        fig.text(xc, 1 - 0.04 / H, textwrap.fill(f"({'abcd'[j]}) {label}", 18, break_long_words=False), ha="center",
                 va="top", fontsize=8, fontweight="bold", color=INK, linespacing=1.1)
        fig.text(xc, 1 - 0.47 / H, f"{m['mod']}, {m['ht']}\nReference volume {m['vol']:.1f} mL", ha="center",
                 va="center", fontsize=7, color=INK2, linespacing=1.25)
        ax = fig.add_axes([x0 / W, (top - pw) / H, pw / W, pw / H])
        draw_panel(ax, p, ref=True, model="N", arrow=arrows)
        scale_bar(ax, p)
        fig.text(xc, (top - pw - 0.08) / H, f"3D Dice {p['dice']['N']:.3f}", ha="center", va="center",
                 fontsize=6.5, color=INK2)
    handles = legend_handles(False, arrow=arrows)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.004),
               ncol=len(handles), frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.6)
    save(fig, base)
    return W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", help="selection CSV from step 35 (default: its file in the local candidates folder)")
    ap.add_argument("--out", help="output folder (default: Paper Figures/04 - Qualitative Figures)")
    ap.add_argument("--version", type=int, choices=(3, 4, 5), default=3,
                    help="3: both figures (Version 3); 4: Figure A only, one row of four panels (Version 4); "
                         "5: as 4 without the arrows (Version 5)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "savefig.dpi": 600})
    sel = pd.read_csv(a.selection or LOCAL / "Qualitative Figure Selection.csv").set_index("Row")
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    jobs = {3: (("A", figure_by_column), ("B", figure_by_row)), 4: (("A", figure_single_row),),
            5: (("A", lambda pn, b: figure_single_row(pn, b, arrows=False)),)}[a.version]
    for key, fn in jobs:
        base = out / f"{FIGS[key]['name']} - Version {a.version}"
        W, H = fn(panels_for(key, sel), base)
        print(f"saved {base.name} (PDF and PNG, {W:.2f} x {H:.2f} in)")


if __name__ == "__main__":
    main()

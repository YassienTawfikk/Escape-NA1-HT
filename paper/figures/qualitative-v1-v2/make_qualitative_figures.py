"""Qualitative segmentation figures for the MIDL 2027 paper (office PC; reads only).

Figure A (Section 4.1): nnU-Net error categories, 4 rows x 3 columns (image, reference, nnU-Net).
Figure B (Section 4.3): nnU-Net vs ResEnc L, 4 rows x 4 columns (image, reference, nnU-Net, ResEnc L).
All predictions: out-of-fold, 250 epochs, conventional 5-fold cross-validation. Display rules: qualitative_common.py.

  python make_qualitative_figures.py --synthetic   layout check with synthetic images (no patient data);
                                                    writes to 06 - Notebooks/Qualitative Figure Candidates/Layout Check/
  python make_qualitative_figures.py               real figures for the picks in PICKS (shortlist codes); writes the
                                                    local Final Selection.csv (Row, Case ID, z) and, to this folder,
                                                    PDF + 600-dpi PNG with no identifiers:
                                                    Version 1 = layout and colours as first specified (A 4 x 3 grid,
                                                    fills #4B3CB5 / #C93635); Version 2 = A as 3 x 4 grid, light fills
                                                    (#B1A8EF / #F3A5A4) with outlines in the specified colours."""
import os, sys, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

INK, INK2 = "#1a1a1a", "#52514e"
COL = {"N": "#4B3CB5", "R": "#C93635"}; TINT = {"N": "#B1A8EF", "R": "#F3A5A4"}   # tints: the lost-Dice palette
REF = "#FFFFFF"; ARROW = "#FFD21F"
V3 = {"on": False}                      # Version 3: letters, 3D Dice, reference volume label, outlined scale bar,
                                        # arrows ending at the error edge, crop centred on reference + predictions
FILL = {"style": "specified"}            # "specified": fill in COL; "tint": light fill in TINT, outline in COL
FILL_ALPHA, LW_PRED, LW_REF = 0.45, 0.8, 0.7
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "savefig.dpi": 600})
FIGS = {
 "A": {"name": "Qualitative Segmentation Errors - nnU-Net", "cols": ["Image", "Reference", "nnU-Net"],
       "rows": [("F1R1", "Missed component"), ("F1R2", "Undersegmentation"),
                ("F1R3", "False-positive component"), ("F1R4", "Oversegmentation")]},
 "B": {"name": "Qualitative Comparison - nnU-Net vs ResEnc L", "cols": ["Image", "Reference", "nnU-Net", "ResEnc L"],
       "rows": [("F2R1", "CT improvement"), ("F2R2", "MRI improvement"),
                ("F2R3", "Persistent HI-1 failure"), ("F2R4", "ResEnc L deterioration")]},
}


def draw_panel(ax, p, ref=False, model=None, arrow=False):
    ax.imshow(p["img"], cmap="gray", vmin=p["win"][0], vmax=p["win"][1], origin="lower", interpolation="nearest",
              aspect=p["aspect"])
    if model:
        m = p["pred"][model]
        fc = TINT[model] if FILL["style"] == "tint" else COL[model]
        rgba = np.zeros(m.shape + (4,)); rgba[m] = to_rgba(fc, FILL_ALPHA)
        ax.imshow(rgba, origin="lower", interpolation="nearest", aspect=p["aspect"])
        ax.add_collection(LineCollection(outline(m), colors=COL[model], linewidths=LW_PRED))
    if ref:
        ax.add_collection(LineCollection(outline(p["gt"]), colors=REF, linewidths=LW_REF))
    x0, x1, y0, y1 = p["box"]
    if arrow and V3["on"] and p.get("arrow3") is not None:
        (ty, tx), (sy, sx) = p["arrow3"]
        ax.annotate("", xy=(tx, ty), xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=ARROW, lw=0.9,
                                    shrinkA=0, shrinkB=0))
    elif arrow and p.get("arrow") is not None:
        ty, tx = p["arrow"]; s = x1 - x0
        ax.annotate("", xy=(tx, ty), xytext=(tx + 0.15 * s, ty + 0.15 * s),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=ARROW, lw=0.9,
                                    shrinkA=0, shrinkB=2.5))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor("black")


def scale_bar(ax, p, mm=10):
    x0, x1, y0, y1 = p["box"]; n = mm / p["px"]
    if V3["on"]:
        import matplotlib.patheffects as pe
        r = Rectangle((x0 + 0.06 * (x1 - x0), y0 + 0.06 * (y1 - y0)), n, 0.018 * (y1 - y0), color="white", lw=0)
        r.set_path_effects([pe.Stroke(linewidth=1.4, foreground="black"), pe.Normal()]); ax.add_patch(r)
        ax.text(x0 + 0.06 * (x1 - x0) + n / 2, y0 + 0.095 * (y1 - y0), f"{mm} mm", color="white", ha="center",
                va="bottom", fontsize=5.5, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
        return
    ax.add_patch(Rectangle((x0 + 0.06 * (x1 - x0), y0 + 0.06 * (y1 - y0)), n, 0.012 * (y1 - y0), color="white", lw=0))
    ax.text(x0 + 0.06 * (x1 - x0) + n / 2, y0 + 0.085 * (y1 - y0), f"{mm} mm", color="white", ha="center",
            va="bottom", fontsize=5.5)


def outline(mask):
    import qualitative_common as Q
    return Q.outline_segments(mask)


def figure(key, panels, out_base):
    spec = FIGS[key]; nr, nc = len(spec["rows"]), len(spec["cols"])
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
                         (f"3D Dice {p['dice'][model]:.3f}" if V3["on"] else f"Dice {p['dice'][model]:.3f}"), ha="center", va="center", fontsize=6.5, color=INK2)
        m = p["meta"]
        import textwrap
        if V3["on"]:
            label = f"({'abcd'[i]}) {label}"
        fig.text(0.04 / W, (top - pw / 2 + 0.14) / H, textwrap.fill(label, 15, break_long_words=False), ha="left", va="bottom", fontsize=8,
                 fontweight="bold", color=INK, linespacing=1.15)
        fig.text(0.04 / W, (top - pw / 2 + 0.06) / H, (f"{m['mod']}, {m['ht']}\nReference volume\n{m['vol']:.1f} mL" if V3["on"]
                                                  else f"{m['mod']}, {m['ht']}\nV = {m['vol']:.1f} mL"),
                 ha="left", va="top", fontsize=7, color=INK2, linespacing=1.3)
    handles = legend_handles("ResEnc L" in spec["cols"])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5 + label_w / W / 2, 0.02 / H * 0 + 0.004),
               ncol=len(handles), frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", facecolor="white")
    plt.close(fig)
    return W, H


def legend_handles(with_r):
    import matplotlib.patheffects as pe
    ref = Line2D([], [], color=REF, lw=1.2, label="Reference outline",
                 path_effects=[pe.Stroke(linewidth=2.2, foreground="#555555"), pe.Normal()])
    def patch(k, name):
        fc = TINT[k] if FILL["style"] == "tint" else COL[k]
        return Patch(facecolor=to_rgba(fc, 0.8), edgecolor=COL[k], lw=0.8, label=name)
    h = [ref, patch("N", "nnU-Net")] + ([patch("R", "ResEnc L")] if with_r else [])
    return h + [Line2D([], [], color=ARROW, marker=">", lw=1.0, markersize=4, label="Error highlighted")]


def figure_by_column(key, panels, out_base):
    """Transposed Figure A: one column per error category; rows image, reference, nnU-Net."""
    spec = FIGS[key]; cats = spec["rows"]; rows = spec["cols"]; nc, nr = len(cats), len(rows)
    W = 6.5; label_w = 0.72; gap = 0.035; pw = (W - label_w - 0.05 - gap * (nc - 1)) / nc
    head_h, dice_h, leg_h, rgap = 0.74, 0.14, 0.3, 0.035
    H = head_h + nr * pw + (nr - 1) * rgap + dice_h + leg_h
    fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor("white")
    for j, (code, label) in enumerate(cats):
        p = panels[code]; m = p["meta"]; xc = (label_w + j * (pw + gap) + pw / 2) / W
        import textwrap
        if V3["on"]:
            label = f"({'abcd'[j]}) {label}"
        fig.text(xc, 1 - 0.04 / H, textwrap.fill(label, 16 if not V3["on"] else 18, break_long_words=False), ha="center", va="top", fontsize=8,
                 fontweight="bold", color=INK, linespacing=1.1)
        fig.text(xc, 1 - 0.47 / H, (f"{m['mod']}, {m['ht']}\nReference volume {m['vol']:.1f} mL" if V3["on"]
                                    else f"{m['mod']}, {m['ht']}\nV = {m['vol']:.1f} mL"), ha="center", va="center",
                 fontsize=7, color=INK2, linespacing=1.25)
        for i, t in enumerate(rows):
            top = H - head_h - i * (pw + rgap)
            ax = fig.add_axes([(label_w + j * (pw + gap)) / W, (top - pw) / H, pw / W, pw / H])
            model = {"nnU-Net": "N", "ResEnc L": "R"}.get(t)
            draw_panel(ax, p, ref=(t != "Image"), model=model, arrow=model is not None)
            if t == "Image":
                scale_bar(ax, p)
            if model:
                fig.text(xc, (top - pw - 0.07) / H, (f"3D Dice {p['dice'][model]:.3f}" if V3["on"] else f"Dice {p['dice'][model]:.3f}"), ha="center", va="center",
                         fontsize=6.5, color=INK2)
    for i, t in enumerate(rows):
        top = H - head_h - i * (pw + rgap)
        fig.text(0.04 / W, (top - pw / 2) / H, t, ha="left", va="center", fontsize=8, fontweight="bold", color=INK)
    fig.legend(handles=legend_handles(False), loc="lower center", bbox_to_anchor=(0.5 + label_w / W / 2, 0.004),
               ncol=3, frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", facecolor="white")
    plt.close(fig)
    return W, H


PICKS = {"F1R1": "F1R1-1", "F1R2": "F1R2-1", "F1R3": "F1R3-2", "F1R4": "F1R4-2",
         "F2R1": "F2R1-3", "F2R2": "F2R2-1", "F2R3": "F2R3-2", "F2R4": "F2R4-3"}   # shortlist codes (proposal)
TARGET = {"F1R1": lambda d: d["cat"]["N"] == 2, "F1R2": lambda d: d["cat"]["N"] == 3,
          "F1R3": lambda d: d["cat"]["N"] == 4, "F1R4": lambda d: d["cat"]["N"] == 5,
          "F2R1": lambda d: (d["cat"]["N"] == 5) & ~d["pred"]["R"],
          "F2R2": lambda d: (d["cat"]["N"] == 4) & ~d["pred"]["R"],
          "F2R3": lambda d: d["gt"], "F2R4": lambda d: (d["cat"]["R"] == 3) & d["pred"]["N"]}
FOV_MM = 70.0


def arrow_tip(tg):
    """Target pixel nearest to the centre of the largest 2D target region (lies on the error itself)."""
    from scipy import ndimage
    lab, n = ndimage.label(tg)
    if n == 0:
        return None
    big = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    ys, xs = np.where(big); cy, cx = ys.mean(), xs.mean()
    k = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)
    return float(ys[k]), float(xs[k])


def crop_v3(tg, keep, zoom, fov_mm=70.0, margin_mm=8.0, max_mm=140.0):
    """Version 3 window: centred on the reference + predictions on the slice when they fit in max_mm (so the
    reference is never cut off); otherwise the Version 2 window centred on the target."""
    import qualitative_common as Q
    px = zoom[0]; ys, xs = np.where(keep)
    span = max(np.ptp(ys), np.ptp(xs)) * px + 2 * margin_mm
    if span > max_mm:
        return Q.crop_box(tg, keep, zoom, fov_mm=fov_mm)
    side = max(fov_mm, span) / px
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    return cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2


def arrow_v3(tg, box, clutter):
    """Arrow aimed at the deepest pixel of the largest 2D target region; it ends where it first meets that region,
    so the head touches the error without covering it. Of 8 directions (diagonals first), the one whose shaft
    crosses the fewest other reference or prediction pixels is used, with the tail kept inside the panel."""
    from scipy import ndimage
    lab, n = ndimage.label(tg, np.ones((3, 3), bool))
    if n == 0:
        return None
    big = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    dist = ndimage.distance_transform_edt(big)
    dy, dx = np.unravel_index(np.argmax(dist), dist.shape)
    x0, x1, y0, y1 = box; L = 0.2 * (x1 - x0); m = 0.05 * (x1 - x0)
    other = clutter & ~big
    best = None
    dirs = [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (0, 1), (-1, 0), (0, -1)]
    for rank, (sx, sy) in enumerate(dirs):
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


def real_panels(key, selection="Final Selection.csv"):
    import qualitative_common as Q
    sel = pd.read_csv(f"{Q.LOCAL}/{selection}").set_index("Row")
    pc = pd.read_csv(f"{Q.LOCAL}/Patient Check.csv").set_index("Case ID")
    pm = pd.read_csv(f"{Q.RES}/Per-Patient Metrics.csv"); pm = pm[pm.Run == "Mixed"].set_index("Case ID")
    cs = pd.read_csv(f"{Q.P}/02 - Tables/Cases.csv").set_index("Case ID")
    out = {}
    for code, _ in FIGS[key]["rows"]:
        c, z = sel.loc[code, "Case ID"], int(sel.loc[code, "z"])
        d = Q.load_case(c, ("N", "R"))
        img = Q.slice2d(d["img"], z); gt = Q.slice2d(d["gt"], z)
        pn, pr = Q.slice2d(d["pred"]["N"], z), Q.slice2d(d["pred"]["R"], z)
        tg = Q.slice2d(TARGET[code](d), z)
        keep = gt | pn | (pr if key == "B" else np.zeros_like(pn))
        box = crop_v3(tg, keep, d["zoom"]) if V3["on"] else Q.crop_box(tg, keep, d["zoom"], fov_mm=FOV_MM)
        tip = arrow_tip(tg)
        arrow3 = arrow_v3(tg, box, gt | pn | (pr if key == "B" else np.zeros_like(pn))) if V3["on"] else None
        dice = {"N": float(pc.loc[c, "DiceN"]), "R": float(pc.loc[c, "DiceR"])}
        vol = float(pm.loc[c, "Mask Volume (mL)"])
        seq = cs.loc[c, "Sequence Group"]
        mod = "CT" if d["modality"] == "CT" else ("MRI" if V3["on"] else f"MRI ({seq})")   # Version 3: no sequence
        # checks: target on the slice and inside the window; arrow tip on a target pixel; volume from the 3D mask
        ys, xs = np.where(tg)
        assert len(ys) > 0, f"{code}: no target on the slice"
        inside = ((xs >= box[0]) & (xs <= box[1]) & (ys >= box[2]) & (ys <= box[3])).mean()
        assert tip is not None and tg[int(tip[0]), int(tip[1])], f"{code}: arrow tip not on the target"
        v3d = float(d["gt"].sum()) * float(Q._log.loc[c, "True Voxel Volume (mm3)"]) / 1000   # project method (step 7)
        hdr = float(d["gt"].sum()) * np.prod(d["zoom"]) / 1000
        if abs(hdr - vol) > 0.01:
            print(f"  note {code}: header-spacing volume {hdr:.2f} mL differs; the true voxel volume is used")
        assert abs(v3d - vol) < 0.01, f"{code}: reference volume differs ({v3d:.3f} vs {vol:.3f})"
        print(f"{code}: {mod}, {cs.loc[c, 'Bleed Type']}, V {vol:.2f} mL, Dice N {dice['N']:.3f} R {dice['R']:.3f}, "
              f"target {len(ys)} px on slice, {inside:.0%} inside window, window {(box[1]-box[0])*d['zoom'][0]:.0f} mm")
        out[code] = {"img": img, "win": d["window"], "aspect": d["zoom"][1] / d["zoom"][0], "px": d["zoom"][0],
                     "gt": gt, "pred": {"N": pn, "R": pr}, "box": box, "arrow": tip, "arrow3": arrow3, "dice": dice,
                     "meta": {"mod": mod, "ht": cs.loc[c, "Bleed Type"], "vol": vol}}
    return out


def synthetic_panels(key):
    """Synthetic CT- and MRI-like slices with drawn masks: layout check only, no patient data."""
    rng = np.random.default_rng(7); n = 160; yy, xx = np.mgrid[:n, :n]
    out = {}
    for i, (code, label) in enumerate(FIGS[key]["rows"]):
        ct = i % 2 == 0
        head = ((yy - 80) / 70) ** 2 + ((xx - 80) / 58) ** 2 < 1
        skull = head & ~(((yy - 80) / 64) ** 2 + ((xx - 80) / 52) ** 2 < 1)
        img = np.where(head, 34.0, -20.0) if ct else np.where(head, 0.2, -2.5)
        img = img + rng.normal(0, 3 if ct else 0.25, img.shape)
        if ct:
            img[skull] = 120.0
        gt = ((yy - 95) / 9) ** 2 + ((xx - 90) / 12) ** 2 < 1
        gt |= ((yy - 70) / 3) ** 2 + ((xx - 60) / 3) ** 2 < 1
        img[gt] = 65.0 if ct else -2.2
        pn = gt.copy(); pr = gt.copy()
        if code in ("F1R1", "F2R3"):
            pn &= ~((yy - 70) ** 2 + (xx - 60) ** 2 < 16)
        if code in ("F1R2", "F2R4"):
            pn = ((yy - 95) / 6) ** 2 + ((xx - 90) / 8) ** 2 < 1; pr = ((yy - 95) / 5) ** 2 + ((xx - 90) / 6) ** 2 < 1
        if code in ("F1R3", "F2R2"):
            pn = gt | (((yy - 60) / 4) ** 2 + ((xx - 105) / 4) ** 2 < 1)
        if code in ("F1R4", "F2R1"):
            pn = ((yy - 95) / 13) ** 2 + ((xx - 90) / 16) ** 2 < 1
        if code == "F2R3":
            pn = ((yy - 110) / 3) ** 2 + ((xx - 70) / 4) ** 2 < 1; pr = ((yy - 112) / 3) ** 2 + ((xx - 66) / 3) ** 2 < 1
        tgt = pn ^ gt
        ys, xs = np.where(tgt if tgt.any() else gt)
        out[code] = {"img": img, "win": (0, 80) if ct else (-2.5, 2.5), "aspect": 1.0, "px": 0.5, "gt": gt,
                     "pred": {"N": pn, "R": pr}, "box": (35, 135, 35, 135), "arrow": (ys.mean(), xs.mean()),
                     "dice": {"N": 0.5, "R": 0.6},
                     "meta": {"mod": "CT" if ct else "MRI (GRE)", "ht": "HI-1", "vol": 3.5}}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--version3", action="store_true", help="Version 3 only: slices from Final Selection v3.csv "
                    "(refine_slices_v3.py), Version 2 layout and colours, Version 3 refinements"); a = ap.parse_args()
    import qualitative_common as Q
    if a.synthetic:
        out = f"{Q.LOCAL}/Layout Check"; os.makedirs(out, exist_ok=True)
        jobs = [("A (4 rows x 3)", "specified", lambda b: figure("A", synthetic_panels("A"), b)),
                ("A (3 rows x 4)", "specified", lambda b: figure_by_column("A", synthetic_panels("A"), b)),
                ("B (specified colours)", "specified", lambda b: figure("B", synthetic_panels("B"), b)),
                ("B (light fill)", "tint", lambda b: figure("B", synthetic_panels("B"), b))]
        for name, style, fn in jobs:
            FILL["style"] = style
            W, H = fn(f"{out}/Synthetic Layout {name}")
            print(f"Synthetic Layout {name}: {W:.2f} x {H:.2f} in")
        return
    if a.version3:
        V3["on"] = True; FILL["style"] = "tint"; here = f"{Q.RES}/figures/Paper Figures/04 - Qualitative Figures"   # figures stay with the results
        for key in FIGS:
            panels = real_panels(key, "Final Selection v3.csv")
            base = f"{here}/{FIGS[key]['name']} - Version 3"
            W, H = (figure_by_column if key == "A" else figure)(key, panels, base)
            print(f"saved {os.path.basename(base)} ({W:.2f} x {H:.2f} in)")
        return
    sh = pd.read_csv(f"{Q.LOCAL}/Shortlist.csv").set_index("Code")
    pd.DataFrame([{"Row": r, "Code": k, "Case ID": sh.loc[k, "Case ID"], "z": int(sh.loc[k, "z"])}
                  for r, k in PICKS.items()]).to_csv(f"{Q.LOCAL}/Final Selection.csv", index=False)
    here = f"{Q.RES}/figures/Paper Figures/04 - Qualitative Figures"   # figures stay with the results
    for key in FIGS:
        panels = real_panels(key)
        for ver, style in (("Version 1", "specified"), ("Version 2", "tint")):
            FILL["style"] = style
            base = f"{here}/{FIGS[key]['name']} - {ver}"
            if key == "A" and ver == "Version 2":
                W, H = figure_by_column(key, panels, base)
            else:
                W, H = figure(key, panels, base)
            print(f"saved {os.path.basename(base)} ({W:.2f} x {H:.2f} in)")


if __name__ == "__main__":
    main()

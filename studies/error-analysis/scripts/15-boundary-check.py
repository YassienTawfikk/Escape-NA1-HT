"""Step 15 - Boundary check: are the edge errors a thin rim at the radiologist's outline? (office PC; reads only)

Step 9 split each prediction's lost Dice four ways: whole bleed spots missed, missed parts of found spots, invented
spots and extra voxels around found spots. The two edge parts are errors on bleeds the model did find, but they could
be a thin band along the outline or a large chunk. This step measures every edge voxel within its slice, as the
radiologist outlines: its distance in mm (centre to centre) to the nearest voxel on the other side of her outline.
  missed edge voxel  (in the mask, not predicted): distance to the nearest voxel outside the mask
  extra edge voxel   (predicted, not in the mask): distance to the nearest mask voxel
On a slice where only one of the two has bleed (the model stops a slice early or goes a slice further), the voxel is
counted as a whole-slice error: the bleed's start or end, not a distance within the slice. In-plane voxels are about
0.45 mm on CT and 0.9 mm on MRI, so the outermost layer is 0.45 mm (CT) or 0.9 mm (MRI) from the outline.
Spots and their classes are found exactly as in step 9 (26-connected components); the voxel counts are checked
against step 7's scores and step 9's split.

Reads (office PC): 05 - Results/Per-Patient Metrics.csv, Error Analysis/Spot Errors by Prediction.csv,
  05 - Results/Predictions/<run>/round_<k>/<case>.nii.gz, 04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed/labelsTr/,
  02 - Tables/Cases.csv
Writes 05 - Results/Error Analysis/:
  Boundary Check by Prediction.csv   edge voxels by distance from the outline, one row per prediction (Case IDs)
  Boundary Check.md                  summary numbers only

Usage:
    python 15-boundary-check.py [--run Mixed] [--max-seconds 150]
Resumes where it stopped: run it again until it reports that every prediction is done.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import time
from datetime import datetime
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

OUT_DIR = C.RESULTS_DIR / "Error Analysis"
PRED_DIR = C.RESULTS_DIR / "Predictions"
LABELS_DIR = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed" / "labelsTr"
BY_PRED = OUT_DIR / "Boundary Check by Prediction.csv"
REPORT = OUT_DIR / "Boundary Check.md"
MARGIN = 4                      # voxels around the bleed and the prediction kept for the distance maps
BANDS = ("1 mm", "2 mm", "Further", "Whole Slice")      # up to 1 mm, over 1 to 2 mm, over 2 mm, slice-level
COLUMNS = ["Run", "Round", "Case ID", "Missed In Whole Spots", "Extra In Invented Spots"] + \
          [f"Missed At Edges, {k}" for k in BANDS] + [f"Extra At Edges, {k}" for k in BANDS]


def measure(gt, pr, spacing):
    """Edge voxels of one prediction by in-slice distance from the outline (step 9's spots and edges)."""
    import numpy as np
    import SimpleITK as sitk
    both = gt | pr
    if not gt.any() or not pr.any():
        return {"whole_missed": int(gt.sum()), "invented": int(pr.sum()), "missed": [0] * 4, "extra": [0] * 4}
    idx = np.argwhere(both)
    lo = np.maximum(idx.min(0) - MARGIN, 0); hi = np.minimum(idx.max(0) + MARGIN + 1, gt.shape)
    g, p = gt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], pr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    gl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(g.astype(np.uint8)), True))
    pl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(p.astype(np.uint8)), True))
    found = np.isin(gl, list(set(np.unique(gl[p]).tolist()) - {0}))           # voxels of bleed spots the model touched
    touching = np.isin(pl, list(set(np.unique(pl[g]).tolist()) - {0}))        # voxels of predicted spots on a bleed
    fn, fp = g & ~p & found, p & ~g & touching
    def to_region(region):                   # in-slice distance (mm) from every pixel to the nearest pixel of region
        im = sitk.GetImageFromArray(region.astype(np.uint8)); im.SetSpacing(spacing[:2])
        return sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(im, insideIsPositive=False, squaredDistance=False,
                                                                   useImageSpacing=True))
    missed, extra = [0] * 4, [0] * 4
    def add(counts, dist):
        counts[0] += int((dist <= 1.0).sum()); counts[1] += int(((dist > 1.0) & (dist <= 2.0)).sum())
        counts[2] += int((dist > 2.0).sum())
    for z in range(g.shape[0]):              # axis 0 of a SimpleITK array: the slices
        if fn[z].any():
            if not p[z].any():
                missed[3] += int(fn[z].sum())                  # the model has no bleed on this slice
            else:
                add(missed, to_region(~g[z])[fn[z]])           # distance to the nearest voxel outside the mask
        if fp[z].any():
            if not g[z].any():
                extra[3] += int(fp[z].sum())                   # the radiologist has no bleed on this slice
            else:
                add(extra, to_region(g[z])[fp[z]])             # distance to the nearest mask voxel
    return {"whole_missed": int((g & ~p & ~found).sum()), "invented": int((p & ~g & ~touching).sum()),
            "missed": missed, "extra": extra}


def main():
    ap = argparse.ArgumentParser(description="Step 15: distance of the edge errors from the radiologist's outline")
    ap.add_argument("--run", default="Mixed")
    ap.add_argument("--max-seconds", type=float, default=150)
    args = ap.parse_args()
    import SimpleITK as sitk

    rows = [r for r in C.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv") if r["Run"] == args.run]
    step9 = {r["Case ID"]: r for r in C.read_csv(OUT_DIR / "Spot Errors by Prediction.csv") if r["Run"] == args.run}
    old = BY_PRED.exists() and C.read_csv(BY_PRED) and list(C.read_csv(BY_PRED)[0].keys()) != COLUMNS
    done = set() if old or not BY_PRED.exists() else {r["Case ID"] for r in C.read_csv(BY_PRED) if r["Run"] == args.run}
    new, t0 = [], time.time()
    for r in rows:
        c = r["Case ID"]
        if c in done:
            continue
        if time.time() - t0 > args.max_seconds:
            break
        gt_img = sitk.ReadImage(str(LABELS_DIR / f"{c}.nii.gz"))
        gt = sitk.GetArrayFromImage(gt_img) > 0
        pr = sitk.GetArrayFromImage(sitk.ReadImage(str(PRED_DIR / args.run / f"round_{r['Round']}" / f"{c}.nii.gz"))) > 0
        if (int(gt.sum()), int(pr.sum()), int((gt & pr).sum())) != (int(r["Mask Voxels"]), int(r["Predicted Voxels"]),
                                                                    int(r["Overlap Voxels"])):
            sys.exit(f"{args.run} {c}: the files do not give the voxel counts scored in step 7")
        m = measure(gt, pr, gt_img.GetSpacing())
        s = step9[c]
        if (m["whole_missed"], sum(m["missed"]), m["invented"], sum(m["extra"])) != tuple(
                int(s[k]) for k in ("Missed In Whole Spots", "Missed At Edges", "Extra In Invented Spots", "Extra At Edges")):
            sys.exit(f"{args.run} {c}: the spot split differs from step 9's")
        new.append([args.run, r["Round"], c, m["whole_missed"], m["invented"], *m["missed"], *m["extra"]])
    path = C.guard_write(BY_PRED)
    first = old or not path.exists()                     # a file from an earlier version is replaced
    with open(path, "w" if old else "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if first:
            w.writerow(COLUMNS)
        w.writerows(new)
    n_done = len(done) + len(new)
    if n_done < len(rows):
        print(f"{n_done} of {len(rows)} predictions done; run again to continue")
        return
    write_report(args.run, rows)


def write_report(run, rows):
    cases = {r["Case ID"]: r for r in C.read_csv(C.CASES_CSV)}
    meas = {r["Case ID"]: r for r in C.read_csv(BY_PRED) if r["Run"] == run}
    def parts(c):
        r, m = next(x for x in rows if x["Case ID"] == c), meas[c]
        total = int(r["Mask Voxels"]) + int(r["Predicted Voxels"])
        if total == 0:
            return [0.0] * 4
        whole = int(m["Missed In Whole Spots"]) + int(m["Extra In Invented Spots"])
        band = [int(m[f"Missed At Edges, {k}"]) + int(m[f"Extra At Edges, {k}"]) for k in BANDS]
        return [whole / total] + [b / total for b in band]
    groups = [("All patients", lambda c: True)] + \
             [(g, lambda c, g=g: cases[c]["Bleed Group"] == g) for g in ("HI", "PH", "Other")] + \
             [(f"{g}, {mod}", lambda c, g=g, mod=mod: cases[c]["Bleed Group"] == g and cases[c]["Modality"] == mod)
              for g in ("HI", "PH") for mod in ("CT", "MRI")] + \
             [(mod, lambda c, mod=mod: cases[c]["Modality"] == mod) for mod in ("CT", "MRI")]
    L = [f"# Boundary Check: {run} model", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} by `studies/error-analysis/scripts/15-boundary-check.py`. Summary numbers only.", "",
         "Lost Dice (1 - Dice) split as in step 9, with the edge part split by each voxel's distance from the "
         "radiologist's outline within its slice (mm, centre to centre), and apart the whole-slice errors (the bleed's "
         "first or last slices, where only one of the two has bleed). Means over patients; the parts add up to the "
         "lost Dice.", "",
         "| Group | Patients | Lost Dice | Whole spots missed or invented | Edges, within 1 mm | Edges, 1 to 2 mm | "
         "Edges, over 2 mm | Edges, whole slices | Edge part within 2 mm |", "|---|---|---|---|---|---|---|---|---|"]
    for name, f in groups:
        cs = [r["Case ID"] for r in rows if f(r["Case ID"])]
        if not cs:
            continue
        p = [sum(parts(c)[i] for c in cs) / len(cs) for i in range(5)]
        edge = sum(p[1:])
        L.append(f"| {name} | {len(cs)} | {sum(p):.3f} | {p[0]:.3f} | {p[1]:.3f} | {p[2]:.3f} | {p[3]:.3f} | "
                 f"{p[4]:.3f} | {(p[1] + p[2]) / edge:.0%} |")
    C.write_text(REPORT, "\n".join(L) + "\n")
    print("\n".join(L[6:]))
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()

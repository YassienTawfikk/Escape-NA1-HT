"""Step 33 - Four-part lost-Dice split for any run, all 344 patients (office PC; reads only).

Same method as step 9's spot pass (26-connected components with SimpleITK): each prediction's lost Dice
(1 - Dice = (missed + extra) / (mask + predicted)) is split into missed voxels in whole missed bleed spots, missed
voxels at the edges of found spots, extra voxels in false-positive spots (predicted spots that touch no bleed) and
extra voxels at the edges of found spots. Step 9 did this for the default Mixed nnU-Net only; this step does it for
another run (default: Mixed-ResEncL, all 5 rounds).

--check N recomputes the first N Mixed (nnU-Net) patients and compares them with step 9's output, to show the
method is the same.

Reads (office PC): 05 - Results/Predictions/<run>/round_<k>/, labelsTr, Export Log.csv,
  05 - Results/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv (voxel counts, ResEnc L),
  05 - Results/Per-Patient Metrics.csv and Error Analysis/Spot Errors by Prediction.csv (for --check)
Writes 05 - Results/Error Analysis/Spot Errors by Prediction - <run>.csv (one row per patient; holds Case IDs,
  never put it in git). Resumable: run it again until it reports all patients done.

Usage:
    python 33-lost-dice-split.py [--run Mixed-ResEncL] [--check 10] [--max-seconds 150]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

PRED_DIR = C.RESULTS_DIR / "Predictions"
LABELS_DIR = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed" / "labelsTr"
EXPORT_LOG = C.NNUNET_DIR / "Export Log.csv"
OTHER_PPM = C.RESULTS_DIR / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv"
STEP9 = C.RESULTS_DIR / "Error Analysis" / "Spot Errors by Prediction.csv"
HEADER = ["Run", "Round", "Case ID", "Mask Voxels", "Predicted Voxels", "Overlap Voxels", "Bleed Spots", "Spots Found",
          "False-Positive Spots", "Missed In Whole Spots", "Missed At Edges", "Extra In False-Positive Spots",
          "Extra At Edges"]


def split(run, rnd, case):
    import numpy as np
    import SimpleITK as sitk
    gt = sitk.GetArrayFromImage(sitk.ReadImage(str(LABELS_DIR / f"{case}.nii.gz"))) > 0
    pr = sitk.GetArrayFromImage(sitk.ReadImage(str(PRED_DIR / run / f"round_{rnd}" / f"{case}.nii.gz"))) > 0
    gl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(gt.astype(np.uint8)), True))
    pl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(pr.astype(np.uint8)), True))
    g_sizes, p_sizes = np.bincount(gl.ravel()), np.bincount(pl.ravel())
    g_found = set(np.unique(gl[pr]).tolist()) - {0}
    p_touch = set(np.unique(pl[gt]).tolist()) - {0}
    M, P, O = int(gt.sum()), int(pr.sum()), int((gt & pr).sum())
    missed_whole = sum(int(g_sizes[k]) for k in range(1, len(g_sizes)) if k not in g_found)
    fp = [k for k in range(1, len(p_sizes)) if k not in p_touch]
    fp_vox = sum(int(p_sizes[k]) for k in fp)
    return [run, rnd, case, M, P, O, len(g_sizes) - 1, len(g_found), len(fp), missed_whole, (M - O) - missed_whole,
            fp_vox, (P - O) - fp_vox]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Mixed-ResEncL")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=150)
    a = ap.parse_args()
    if a.check:
        ref = {r["Case ID"]: r for r in C.read_csv(STEP9) if r["Run"] == "Mixed"}
        rounds = {r["Case ID"]: r["Round"] for r in C.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv") if r["Run"] == "Mixed"}
        bad = 0
        for case in sorted(ref)[: a.check]:
            row = split("Mixed", rounds[case], case)
            got = dict(zip(HEADER, row))
            for k_new, k_old in (("Missed In Whole Spots", "Missed In Whole Spots"), ("Missed At Edges", "Missed At Edges"),
                                 ("Extra In False-Positive Spots", "Extra In Invented Spots"), ("Extra At Edges", "Extra At Edges")):
                bad += int(got[k_new]) != int(ref[case][k_old])
        print(f"check: {a.check} Mixed patients recomputed, {bad} values differ from step 9")
        return
    ppm = [r for r in C.read_csv(OTHER_PPM) if r["Run"] == a.run]
    out = C.RESULTS_DIR / "Error Analysis" / f"Spot Errors by Prediction - {a.run}.csv"
    done = {r["Case ID"] for r in C.read_csv(out)} if out.exists() else set()
    todo = [r for r in ppm if r["Case ID"] not in done]
    new, t0 = [], time.time()
    for r in todo:
        if time.time() - t0 > a.max_seconds:
            break
        row = split(a.run, r["Round"], r["Case ID"])
        if (row[3], row[4], row[5]) != (int(r["Mask Voxels"]), int(r["Predicted Voxels"]), int(r["Overlap Voxels"])):
            sys.exit(f"{a.run}: a prediction does not match its scored voxel counts (patient {len(done) + len(new) + 1})")
        new.append(row)
    path = C.guard_write(out)
    first = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if first:
            w.writerow(HEADER)
        w.writerows(new)
    total = len(done) + len(new)
    print(f"{a.run}: {total} of {len(ppm)} patients done" + ("" if total == len(ppm) else "; run again to continue"))


if __name__ == "__main__":
    main()

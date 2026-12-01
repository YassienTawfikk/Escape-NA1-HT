"""Step 16 - One table of the Mixed model's result for every patient, for review (office PC; reads only).

Joins, per patient: the case (Cases.csv), the Mixed model's scores (step 7), the error split into missed and extra
voxels and into whole spots and border (steps 9 and 15), the single-scan model's score on the same patient, and the
two Round 1 checks (the retraining and the 1000-epoch training). The Dice of the 1000-epoch run is computed here from
its predictions, the same way step 7 scores.

Reads (office PC): 02 - Tables/Cases.csv, 05 - Results/Per-Patient Metrics.csv, 05 - Results/Summary.json,
  05 - Results/Error Analysis/Spot Errors by Prediction.csv and Boundary Check by Prediction.csv,
  05 - Results/Predictions/Mixed-1000epochs/round_1/ and the radiologist's masks (labelsTr)
Writes 05 - Results/Error Analysis/Mixed Model Results by Patient.csv   (one row per patient; Case IDs: not for git)

Usage:
    python 16-patient-table.py
"""
import sys
sys.dont_write_bytecode = True
import json
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C

OUT = C.RESULTS_DIR / "Error Analysis" / "Mixed Model Results by Patient.csv"
LABELS_DIR = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed" / "labelsTr"
PRED_DIR = C.RESULTS_DIR / "Predictions"
FAIL_DICE = 0.5
COLUMNS = [
    "Case ID", "Hospital", "Modality", "Sequence", "Session", "Voxel Size (mm)", "Slice Thickness (mm)",
    "Gantry Tilt (deg)", "Uneven Slice Spacing", "Data-Cleaning Flag",
    "Bleed Type", "Bleed Group", "Single Or Multiple Bleeds", "Bleed Volume (mL)", "Bleed Size Third", "Mask Voxels",
    "Bleed Spots",
    "Test Round", "Mixed Dice", "Dice Percentile Within Bleed Group", "Dice Below 0.5", "Bleed Completely Missed",
    "Predicted Volume (mL)", "Predicted Voxels", "Overlap Voxels", "Volume Ratio (Predicted / Mask)",
    "Share Of Bleed Found", "Share Of Prediction Correct", "Spots Found", "Invented Spots",
    "Lost Dice", "Lost Dice From Missed Voxels", "Lost Dice From Extra Voxels",
    "Lost Dice: Border Within 2 mm", "Lost Dice: Border Over 2 mm", "Lost Dice: Border First Or Last Slices",
    "Lost Dice: Whole Spots Missed", "Lost Dice: Invented Spots", "Main Error",
    "Single-Scan Model", "Single-Scan Dice", "Mixed Minus Single-Scan",
    "Mixed Retrained Dice (Round 1)", "Mixed 1000 Epochs Dice (Round 1)",
    "Image File", "Mask File", "Mixed Prediction File"]


def mask_status(s):                     # the same groups as step 9's data-cleaning flag
    if "ID reassigned" in s:
        return "Moved to the right patient"
    if "partial" in s:
        return "Rebuilt from a partial mask"
    if "visually confirmed" in s:
        return "Flip checked visually"
    return "No cleaning flag"


def f(x, d=4):
    return "" if x is None else f"{x:.{d}f}"


def main():
    import numpy as np
    import SimpleITK as sitk
    cases = {c["Case ID"]: c for c in C.read_csv(C.CASES_CSV)}
    scores = {}
    for r in C.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv"):
        scores.setdefault(r["Run"], {})[r["Case ID"]] = r
    mixed = scores["Mixed"]
    spots = {r["Case ID"]: r for r in C.read_csv(C.RESULTS_DIR / "Error Analysis" / "Spot Errors by Prediction.csv")
             if r["Run"] == "Mixed"}
    border = {r["Case ID"]: r for r in C.read_csv(C.RESULTS_DIR / "Error Analysis" / "Boundary Check by Prediction.csv")
              if r["Run"] == "Mixed"}
    if not (len(mixed) == len(spots) == len(border) == 344):
        sys.exit(f"Expected 344 Mixed-model patients in every input (got {len(mixed)}, {len(spots)}, {len(border)})")
    cuts = json.loads((C.RESULTS_DIR / "Summary.json").read_text(encoding="utf-8"))["bleed_size_cuts_ml"]

    # the 1000-epoch run (Round 1): Dice from its predictions, scored as step 7 does
    long_dice = {}
    for c, r in mixed.items():
        p = PRED_DIR / "Mixed-1000epochs" / "round_1" / f"{c}.nii.gz"
        if r["Round"] == "1" and p.exists():
            g = sitk.GetArrayFromImage(sitk.ReadImage(str(LABELS_DIR / f"{c}.nii.gz"))) > 0
            q = sitk.GetArrayFromImage(sitk.ReadImage(str(p))) > 0
            n = int(g.sum()) + int(q.sum())
            long_dice[c] = 1.0 if n == 0 else 2 * int((g & q).sum()) / n

    by_group = {}
    for c, r in mixed.items():
        by_group.setdefault(cases[c]["Bleed Group"], []).append(float(r["Dice"]))
    rows = []
    for c in sorted(mixed):
        r, k, s, b = mixed[c], cases[c], spots[c], border[c]
        M, P, O = int(r["Mask Voxels"]), int(r["Predicted Voxels"]), int(r["Overlap Voxels"])
        dice, total = float(r["Dice"]), M + P
        part = lambda n: n / total if total else 0.0
        band = lambda name: int(b[f"Missed At Edges, {name}"]) + int(b[f"Extra At Edges, {name}"])
        near, far, ends = part(band("1 mm") + band("2 mm")), part(band("Further")), part(band("Whole Slice"))
        whole, invented = part(int(s["Missed In Whole Spots"])), part(int(s["Extra In Invented Spots"]))
        if abs((near + far + ends + whole + invented) - (1 - dice)) > 1e-4:
            sys.exit(f"{c}: the error parts do not add up to 1 - Dice")
        main_error = "None" if dice == 1 else ("Border" if near + far + ends > whole + invented else "Whole spots")
        single = "CT" if r["Modality"] == "CT" else "MRI"
        sd = float(scores[single][c]["Dice"]) if c in scores.get(single, {}) else None
        rep = scores.get("Mixed-repeat", {}).get(c)
        v = float(k["Bleed Volume (mL)"])
        third = "Smallest" if v < cuts[0] else "Middle" if v < cuts[1] else "Largest"
        group = by_group[k["Bleed Group"]]
        rows.append({
            "Case ID": c, "Hospital": k["Hospital"], "Modality": r["Modality"], "Sequence": k["Sequence"],
            "Session": k["Session"], "Voxel Size (mm)": k["Voxel Size (mm)"],
            "Slice Thickness (mm)": k["Voxel Size (mm)"].split("x")[-1], "Gantry Tilt (deg)": k["Gantry Tilt (deg)"],
            "Uneven Slice Spacing": k["Uneven Slice Spacing"], "Data-Cleaning Flag": mask_status(k["Mask Status"]),
            "Bleed Type": k["Bleed Type"], "Bleed Group": k["Bleed Group"],
            "Single Or Multiple Bleeds": k["Single Or Multiple Bleeds"], "Bleed Volume (mL)": k["Bleed Volume (mL)"],
            "Bleed Size Third": f"{third} (cuts {cuts[0]:.1f} and {cuts[1]:.1f} mL)", "Mask Voxels": M,
            "Bleed Spots": s["Bleed Spots"], "Test Round": r["Round"], "Mixed Dice": f(dice),
            "Dice Percentile Within Bleed Group": f"{100 * sum(x < dice for x in group) / len(group):.0f}",
            "Dice Below 0.5": "Yes" if dice < FAIL_DICE else "No", "Bleed Completely Missed": "Yes" if O == 0 and M else "No",
            "Predicted Volume (mL)": r["Predicted Volume (mL)"], "Predicted Voxels": P, "Overlap Voxels": O,
            "Volume Ratio (Predicted / Mask)": f(P / M, 3) if M else "",
            "Share Of Bleed Found": f(O / M, 3) if M else "", "Share Of Prediction Correct": f(O / P, 3) if P else "",
            "Spots Found": s["Spots Found"], "Invented Spots": s["Invented Spots"],
            "Lost Dice": f(1 - dice), "Lost Dice From Missed Voxels": f(part(M - O)),
            "Lost Dice From Extra Voxels": f(part(P - O)),
            "Lost Dice: Border Within 2 mm": f(near), "Lost Dice: Border Over 2 mm": f(far),
            "Lost Dice: Border First Or Last Slices": f(ends), "Lost Dice: Whole Spots Missed": f(whole),
            "Lost Dice: Invented Spots": f(invented), "Main Error": main_error,
            "Single-Scan Model": f"{single}-only", "Single-Scan Dice": f(sd),
            "Mixed Minus Single-Scan": f(dice - sd) if sd is not None else "",
            "Mixed Retrained Dice (Round 1)": f(float(rep["Dice"])) if rep else "",
            "Mixed 1000 Epochs Dice (Round 1)": f(long_dice[c]) if c in long_dice else "",
            "Image File": k["Image File"], "Mask File": k["Mask File"],
            "Mixed Prediction File": f"05 - Results/Predictions/Mixed/round_{r['Round']}/{c}.nii.gz"})
    C.write_csv(OUT, rows, COLUMNS)

    def count(fn, g=None):
        return sum(1 for x in rows if (g is None or x["Bleed Group"] == g) and fn(x))
    print(f"Wrote {OUT} ({len(rows)} patients, {len(COLUMNS)} columns)")
    for g in (None, "HI", "PH", "Other"):
        print(f"  {g or 'All':<5} patients {count(lambda x: True, g):>3}  Dice 0 {count(lambda x: x['Bleed Completely Missed'] == 'Yes', g):>2}"
              f"  below 0.5 {count(lambda x: x['Dice Below 0.5'] == 'Yes', g):>2}  main error border {count(lambda x: x['Main Error'] == 'Border', g):>3}")
    print(f"  1000-epoch Dice computed for {len(long_dice)} Round 1 patients; retrained Dice for "
          f"{sum(1 for x in rows if x['Mixed Retrained Dice (Round 1)'])}")


if __name__ == "__main__":
    main()

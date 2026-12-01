"""Step 9 - Error analysis: where the Dice is lost (on the office PC; no training, nothing is changed).

Splits each prediction's error into missed voxels (in the radiologist's mask, not predicted) and extra voxels
(predicted, not in the mask). Because 1 - Dice = (missed + extra) / (mask + predicted), the share of the lost
Dice that each part causes is exact. It then shows where the lost Dice sits: by bleed type, bleed size, scan type,
MRI sequence, session, slice thickness, hospital, scan flags and data-cleaning flags.
With the prediction masks copied from ARC it also finds the bleed spots (26-connected components) and splits
the lost Dice four ways: whole spots missed, missed parts of found spots, invented spots (predicted spots that
overlap no bleed) and extra voxels around found spots. It first checks that each copied prediction gives exactly the
voxel counts scored in step 7.

Reads (office PC):
  05 - Results/Per-Patient Metrics.csv     voxel counts per prediction (step 7 on ARC, copied back)
  05 - Results/Summary.json                the bleed-size thirds (step 8), so groups match the Results Report
  02 - Tables/Cases.csv                    scan and bleed details per case
  05 - Results/Predictions/<run>/round_<k>/<case>.nii.gz   optional: the prediction masks, copied from ARC
  04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed/labelsTr/<case>.nii.gz   the radiologist's masks
  04 - nnU-Net Inputs/Export Log.csv       true voxel volume per case (spot sizes in mL)
Writes 05 - Results/Error Analysis/:
  Error Analysis Report.md        summary tables only (no Case IDs)
  Error Analysis by Patient.csv   one row per prediction (holds Case IDs: never put it in git)
  Worst Cases for Review.csv      the lowest Mixed-model Dice scores, for review with the radiologist (Case IDs)
  Bleed Spots.csv                 one row per bleed spot, when the predictions are present (Case IDs)

Usage:
    python 09-error-analysis.py [--worst 30] [--max-seconds 150]
The spot pass resumes where it stopped: run it again until it reports that every prediction is done.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import json
import os
import re
import statistics as st
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # common.py
import common as C

MAIN_RUNS = ("Mixed", "CT", "MRI")
FAIL_DICE = 0.5
OUT_DIR = C.RESULTS_DIR / "Error Analysis"
PRED_DIR = C.RESULTS_DIR / "Predictions"
LABELS_DIR = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed" / "labelsTr"
EXPORT_LOG = C.NNUNET_DIR / "Export Log.csv"
SPOTS_CSV = OUT_DIR / "Bleed Spots.csv"
SPOT_STATS_CSV = OUT_DIR / "Spot Errors by Prediction.csv"
FLIP_CSV = OUT_DIR / "Flip Check.csv"
SPOT_BINS = [(0, 0.1, "below 0.1 mL"), (0.1, 0.5, "0.1 to 0.5 mL"), (0.5, 2, "0.5 to 2 mL"),
             (2, 10, "2 to 10 mL"), (10, float("inf"), "10 mL or more")]
VOLUME_BINS = [(0, 1, "below 1 mL"), (1, 3.657, "1 to 3.7 mL"), (3.657, 11.8, "3.7 to 12 mL"),
               (11.8, 30, "12 to 30 mL"), (30, float("inf"), "30 mL or more")]


# ---- inputs ----

def load_inputs():
    ppm = [r for r in C.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv") if r["Run"] in MAIN_RUNS]
    cases = {c["Case ID"]: c for c in C.read_csv(C.CASES_CSV)}
    cuts = json.loads((C.RESULTS_DIR / "Summary.json").read_text(encoding="utf-8"))["bleed_size_cuts_ml"]
    rows = []
    for r in ppm:
        m, p, o = int(r["Mask Voxels"]), int(r["Predicted Voxels"]), int(r["Overlap Voxels"])
        missed, extra = m - o, p - o
        dice = float(r["Dice"])
        lost = 1.0 - dice
        both = missed + extra
        rows.append({**r, "case": cases[r["Case ID"]], "M": m, "P": p, "O": o, "missed": missed, "extra": extra,
                     "dice": dice, "lost": lost,
                     "lost_missed": lost * missed / both if both else 0.0,
                     "lost_extra": lost * extra / both if both else 0.0,
                     "recall": o / m if m else 1.0, "precision": o / p if p else None,
                     "ratio": p / m if m else None})
    for r in rows:   # 1 - Dice = (missed + extra) / (mask + predicted): check the split adds up
        if r["M"] + r["P"] and abs(r["lost"] - (r["missed"] + r["extra"]) / (r["M"] + r["P"])) > 1e-4:
            sys.exit(f"Voxel counts do not give the stored Dice for {r['Run']} {r['Case ID']}")
    return rows, cases, cuts


# ---- groups ----

def size_third(c, cuts):
    v = float(c["Bleed Volume (mL)"])
    if v < cuts[0]:
        return f"Smallest third (below {cuts[0]:.1f} mL)"
    if v < cuts[1]:
        return f"Middle third ({cuts[0]:.1f} to {cuts[1]:.0f} mL)"
    return f"Largest third ({cuts[1]:.0f} mL or more)"


def binned(value, bins):
    for lo, hi, name in bins:
        if lo <= value < hi:
            return name
    return bins[-1][2]


def slice_thickness(c):
    z = float(c["Voxel Size (mm)"].split("x")[-1])
    return "under 3 mm" if z < 3 else "3 to under 5 mm" if z < 5 else "5 mm or more"


def mask_status(c):
    s = c["Mask Status"]
    if "ID reassigned" in s:
        return "Moved to the right patient"
    if "partial" in s:
        return "Rebuilt from a partial mask"
    if "visually confirmed" in s:
        return "Flip checked visually"
    return "No cleaning flag"


def factors(cuts, cases):
    hospitals = {}
    for c in cases.values():
        hospitals[c["Hospital"]] = hospitals.get(c["Hospital"], 0) + 1
    big = sorted((h for h, n in hospitals.items() if n >= 15), key=lambda h: -hospitals[h])
    return [
        ("Bleed type", lambda c: {"HI": "HI (haemorrhagic infarction)", "PH": "PH (parenchymal haematoma)"}.get(
            c["Bleed Group"], "Other types"), ["HI (haemorrhagic infarction)", "PH (parenchymal haematoma)", "Other types"]),
        ("Bleed size, thirds", lambda c: size_third(c, cuts),
         [size_third({"Bleed Volume (mL)": v}, cuts) for v in (0, cuts[0], cuts[1])]),
        ("Bleed volume, finer", lambda c: binned(float(c["Bleed Volume (mL)"]), VOLUME_BINS),
         [b[2] for b in VOLUME_BINS]),
        ("Single or multiple bleeds", lambda c: c["Single Or Multiple Bleeds"], ["Single", "Multiple", "Not recorded"]),
        ("Scan", lambda c: c["Modality"], ["CT", "MRI"]),
        ("MRI sequence", lambda c: c["Sequence Group"] if c["Modality"] == "MRI" else None, ["GRE", "SWI", "Other MRI"]),
        ("Session", lambda c: c["Session"], ["24h", "Follow-Up"]),
        ("Slice thickness", slice_thickness, ["under 3 mm", "3 to under 5 mm", "5 mm or more"]),
        ("Hospital (15 or more cases)", lambda c: f"Hospital {c['Hospital']}" if c["Hospital"] in big else "Other hospitals",
         [f"Hospital {h}" for h in big] + ["Other hospitals"]),
        ("Uneven slice spacing (CT)", lambda c: c["Uneven Slice Spacing"] if c["Modality"] == "CT" else None, ["No", "Yes"]),
        ("Gantry tilt (CT)", lambda c: ("Tilted" if float(c["Gantry Tilt (deg)"] or 0) != 0 else "Not tilted")
         if c["Modality"] == "CT" else None, ["Not tilted", "Tilted"]),
        ("Data-cleaning flag", mask_status, ["No cleaning flag", "Moved to the right patient", "Flip checked visually",
                                             "Rebuilt from a partial mask"]),
    ]


# ---- small helpers ----

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in body]
    return "\n".join(out)


def write_csv(path, header, body):
    path = C.guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(body)


# ---- bleed spots (needs the predictions) ----

def spot_pass(rows, max_seconds):
    """Connected components of mask and prediction for every main-run prediction. Resumable."""
    import numpy as np
    import SimpleITK as sitk
    vox = {r["Case ID"]: float(r["True Voxel Volume (mm3)"]) for r in C.read_csv(EXPORT_LOG)}
    done = set()
    if SPOT_STATS_CSV.exists():
        done = {(r["Run"], r["Case ID"]) for r in C.read_csv(SPOT_STATS_CSV)}
    todo = [r for r in rows if (r["Run"], r["Case ID"]) not in done]
    missing = [r for r in todo if not (PRED_DIR / r["Run"] / f"round_{r['Round']}" / f"{r['Case ID']}.nii.gz").exists()]
    if missing:
        return f"{len(missing)} predictions not found under {PRED_DIR} (copy them from ARC first)", False
    new_spots, new_stats, t0 = [], [], time.time()
    for r in todo:
        if time.time() - t0 > max_seconds:
            break
        gt_img = sitk.ReadImage(str(LABELS_DIR / f"{r['Case ID']}.nii.gz"))
        pr_img = sitk.ReadImage(str(PRED_DIR / r["Run"] / f"round_{r['Round']}" / f"{r['Case ID']}.nii.gz"))
        gt = sitk.GetArrayFromImage(gt_img) > 0
        pr = sitk.GetArrayFromImage(pr_img) > 0
        if gt.shape != pr.shape or int(pr.sum()) != r["P"] or int((gt & pr).sum()) != r["O"] or int(gt.sum()) != r["M"]:
            sys.exit(f"Prediction {r['Run']} {r['Case ID']} does not match the scored voxel counts: re-copy it")
        ml = vox[r["Case ID"]] / 1000.0
        gl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(gt.astype(np.uint8)), True))
        pl = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(pr.astype(np.uint8)), True))
        g_sizes = np.bincount(gl.ravel())
        g_found = set(np.unique(gl[pr]).tolist()) - {0}
        g_cover = np.bincount(gl[pr].ravel(), minlength=len(g_sizes))
        p_sizes = np.bincount(pl.ravel())
        p_touch = set(np.unique(pl[gt]).tolist()) - {0}
        missed_whole = sum(int(g_sizes[k]) for k in range(1, len(g_sizes)) if k not in g_found)
        invented = [k for k in range(1, len(p_sizes)) if k not in p_touch]
        invented_vox = sum(int(p_sizes[k]) for k in invented)
        for k in range(1, len(g_sizes)):
            new_spots.append([r["Run"], r["Round"], r["Case ID"], k, int(g_sizes[k]), round(int(g_sizes[k]) * ml, 4),
                              "Yes" if k in g_found else "No", round(int(g_cover[k]) / int(g_sizes[k]), 4)])
        new_stats.append([r["Run"], r["Round"], r["Case ID"], len(g_sizes) - 1, len(g_found), len(invented),
                          round(invented_vox * ml, 4), missed_whole, r["missed"] - missed_whole, invented_vox,
                          r["extra"] - invented_vox])
    for path, header, body in (
            (SPOTS_CSV, ["Run", "Round", "Case ID", "Spot", "Spot Voxels", "Spot Volume (mL)", "Found", "Share Covered"],
             new_spots),
            (SPOT_STATS_CSV, ["Run", "Round", "Case ID", "Bleed Spots", "Spots Found", "Invented Spots",
                              "Invented Volume (mL)", "Missed In Whole Spots", "Missed At Edges", "Extra In Invented Spots",
                              "Extra At Edges"], new_stats)):
        path = C.guard_write(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        first = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if first:
                w.writerow(header)
            w.writerows(body)
    left = len(todo) - len(new_stats)
    if left:
        return f"Spot pass: {len(done) + len(new_stats)} of {len(rows)} predictions done; run again to continue", False
    return f"Spot pass: all {len(rows)} predictions done", True


def spot_sections(rows):
    stats = {(r["Run"], r["Case ID"]): r for r in C.read_csv(SPOT_STATS_CSV)}
    spots = C.read_csv(SPOTS_CSV)
    mod = {r["Case ID"]: r["Modality"] for r in rows}
    subsets = [("Mixed, all patients", "Mixed", None), ("Mixed on CT", "Mixed", "CT"), ("CT-only on CT", "CT", "CT"),
               ("Mixed on MRI", "Mixed", "MRI"), ("MRI-only on MRI", "MRI", "MRI")]
    out = ["## 3. Bleed spots: missed whole, outlined at the edges, or invented", "",
           "Each bleed is split into its separate spots (26-connected). A spot is found when the prediction overlaps "
           "it; an invented spot is a predicted spot that overlaps no bleed. The lost Dice is split four ways; the "
           "parts add up to 1 - Dice.", ""]
    body = []
    for label, run, m in subsets:
        rr = [r for r in rows if r["Run"] == run and (m is None or r["Modality"] == m)]
        parts = {"Missed In Whole Spots": 0.0, "Missed At Edges": 0.0, "Extra In Invented Spots": 0.0,
                 "Extra At Edges": 0.0}
        for r in rr:
            st_ = stats[(run, r["Case ID"])]
            denom = r["M"] + r["P"]
            for k in parts:
                parts[k] += (int(st_[k]) / denom if denom else 0.0)
        n = len(rr)
        found = sum(int(stats[(run, r["Case ID"])]["Spots Found"]) for r in rr)
        total = sum(int(stats[(run, r["Case ID"])]["Bleed Spots"]) for r in rr)
        inv = [int(stats[(run, r["Case ID"])]["Invented Spots"]) for r in rr]
        body.append([label, n, f3(mean([r["lost"] for r in rr])), f3(parts["Missed In Whole Spots"] / n),
                     f3(parts["Missed At Edges"] / n), f3(parts["Extra In Invented Spots"] / n),
                     f3(parts["Extra At Edges"] / n), f"{found} of {total} ({pct(found / total)})",
                     pct(sum(1 for x in inv if x) / n)])
    out.append(table(["Model and patients", "Patients", "Lost Dice", "Spots missed whole", "Missed part of found bleeds",
                      "Invented spots", "Extra around found bleeds", "Spots found", "Scans with an invented spot"], body))
    out += ["", "Spots found, by spot size:", ""]
    body = []
    for lo, hi, name in SPOT_BINS:
        line = [name]
        for label, run, m in subsets:
            ss = [x for x in spots if x["Run"] == run and (m is None or mod[x["Case ID"]] == m)
                  and lo <= float(x["Spot Volume (mL)"]) < hi]
            f = sum(1 for x in ss if x["Found"] == "Yes")
            line.append(f"{f} of {len(ss)} ({pct(f / len(ss))})" if ss else "-")
        body.append(line)
    out.append(table(["Spot size"] + [lab for lab, _, _ in subsets], body))
    return out


def flip_check(rows):
    """Masks whose flip was checked by eye only: does the flip the contrast preferred fit the predictions better?

    The contrast's choice and the applied flips come from CURATED Labels.csv (read only). Both are flips of the
    source mask, so the other choice = the current mask mirrored along the axes where the two differ. The export
    to RAS only flipped axes (no transposes), so a mirror along an axis means the same thing in the exported grid.
    """
    import numpy as np
    import SimpleITK as sitk
    labels = {x["Subject ID"]: x for x in C.read_csv(C.CURATED_ROOT / "02 - Tables" / "Labels.csv")
              if x["Use"] == "In use" and x["Label"] == "Hemorrhage"}
    axis = {"X": 2, "Y": 1, "Z": 0}   # a SimpleITK array is ordered (z, y, x)
    flips = lambda t: set() if t.strip() in ("", "No flip") else set(t.strip().split("+"))
    dice = lambda a, b: 2 * int((a & b).sum()) / (int(a.sum()) + int(b.sum())) if int(a.sum()) + int(b.sum()) else 1.0
    out = []
    for r in rows:
        if mask_status(r["case"]) != "Flip checked visually":
            continue
        lab = labels[r["Case ID"]]
        m = re.search(r"image contrast prefers ([A-Za-z+ ]+?);", lab["Alignment Decision"])
        if not m:
            continue
        rel = sorted(flips(lab["Axis Flips Applied"]) ^ flips(m.group(1)))
        gt = sitk.GetArrayFromImage(sitk.ReadImage(str(LABELS_DIR / f"{r['Case ID']}.nii.gz"))) > 0
        pr = sitk.GetArrayFromImage(sitk.ReadImage(
            str(PRED_DIR / r["Run"] / f"round_{r['Round']}" / f"{r['Case ID']}.nii.gz"))) > 0
        alt = np.flip(gt, axis=tuple(axis[a] for a in rel)) if rel else gt
        out.append([r["Run"], r["Case ID"], "+".join(rel) or "none", round(dice(gt, pr), 4), round(dice(alt, pr), 4)])
    write_csv(FLIP_CSV, ["Run", "Case ID", "Mirror Axes", "Dice With Mask As Used", "Dice With Other Flip"], out)
    return out


def flip_section(out):
    lines = ["## 5. Flip check: masks checked by eye only", "",
             "For the masks where the header and the image contrast chose different flips (the header was used), "
             "each model's prediction is compared with the mask as used and with the mask mirrored to the "
             "contrast's choice.", ""]
    body = []
    for label, runs in (("Mixed model", ("Mixed",)), ("Single-scan model", ("CT", "MRI"))):
        rr = [x for x in out if x[0] in runs]
        if not rr:
            continue
        better = sum(1 for x in rr if x[4] > x[3] + 0.05)
        body.append([label, len(rr), f3(mean([x[3] for x in rr])), f3(mean([x[4] for x in rr])),
                     f"{better} of {len(rr)}"])
    lines.append(table(["Prediction", "Masks", "Dice with mask as used", "Dice with the other flip",
                        "Other flip better by more than 0.05"], body))
    return lines + [""]


# ---- report ----

def build_report(rows, cases, cuts, worst_n, spots_ready, spot_note, flips_out=None):
    mixed = [r for r in rows if r["Run"] == "Mixed"]
    spec = {r["Case ID"]: r for r in rows if r["Run"] in ("CT", "MRI")}
    lost_all = sum(r["lost"] for r in mixed)
    lines = ["# Error Analysis", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `src/evaluate/09-error-analysis.py` from "
             "`Per-Patient Metrics.csv` and `Cases.csv`. Failure = Dice below 0.5. Summary numbers only; "
             "the per-patient files hold Case IDs and stay out of git.", ""]
    m_miss = mean([r["lost_missed"] for r in mixed])
    m_extra = mean([r["lost_extra"] for r in mixed])
    lines += ["## Answer", "",
              f"The Mixed model loses {f3(lost_all / len(mixed))} Dice per patient on average: "
              f"{f3(m_miss)} from bleed voxels it misses and {f3(m_extra)} from voxels it adds "
              f"({pct(m_miss / (m_miss + m_extra))} missed, {pct(m_extra / (m_miss + m_extra))} extra).", ""]
    hi = [r for r in mixed if r["case"]["Bleed Group"] == "HI"]
    tiny = [r for r in mixed if float(r["case"]["Bleed Volume (mL)"]) < 1]
    flip = [r for r in mixed if mask_status(r["case"]) == "Flip checked visually"]
    lines += [f"- HI bleeds are {pct(len(hi) / len(mixed))} of the patients and hold "
              f"{pct(sum(r['lost'] for r in hi) / lost_all)} of the lost Dice.",
              f"- Bleeds below 1 mL ({len(tiny)} patients) score {f3(mean([r['dice'] for r in tiny]))} and lose "
              f"{f3(mean([r['lost_extra'] for r in tiny]))} to extra voxels against "
              f"{f3(mean([r['lost_missed'] for r in tiny]))} to missed ones."]
    for mod, run in (("CT", "CT"), ("MRI", "MRI")):
        a = [r for r in mixed if r["Modality"] == mod]
        b = [spec[r["Case ID"]] for r in a]
        d_extra = mean([r["lost_extra"] for r in a]) - mean([r["lost_extra"] for r in b])
        d_miss = mean([r["lost_missed"] for r in a]) - mean([r["lost_missed"] for r in b])
        lines.append(f"- On {mod}, the Mixed model's gap to the {run}-only model ({f3(mean([r['dice'] for r in a]) - mean([r['dice'] for r in b]))}) "
                     f"comes from extra voxels ({d_extra:+.3f} lost Dice), partly offset by fewer missed voxels ({d_miss:+.3f}).")
    lines.append(f"- The {len(flip)} masks whose flip was checked by eye after the header and the contrast disagreed score "
                 f"{f3(mean([r['dice'] for r in flip]))} ({sum(1 for r in flip if r['dice'] < FAIL_DICE)} of {len(flip)} "
                 "below 0.5): check their alignment with the radiologist first.")
    lines += ["", "## 1. Missed or extra voxels", "",
              "1 - Dice = (missed + extra) / (mask + predicted), so the two parts add up to the lost Dice.", ""]
    body = []
    for run in MAIN_RUNS:
        rr = [r for r in rows if r["Run"] == run]
        n = len(rr)
        body.append([run, n, f3(mean([r["dice"] for r in rr])), f3(mean([r["lost_missed"] for r in rr])),
                     f3(mean([r["lost_extra"] for r in rr])), sum(1 for r in rr if r["P"] == 0),
                     sum(1 for r in rr if r["P"] > 0 and r["O"] == 0), f3(median([r["recall"] for r in rr])),
                     f3(median([r["precision"] for r in rr])), f3(median([r["ratio"] for r in rr]))])
    lines.append(table(["Model", "Patients", "Mean Dice", "Lost to missed voxels", "Lost to extra voxels",
                        "Nothing predicted", "Predicted only elsewhere", "Median share of bleed found",
                        "Median share of prediction correct", "Median volume ratio"], body))
    lines += ["", "Mixed model against the single-scan model on the same patients:", ""]
    body = []
    for mod, run in (("CT", "CT"), ("MRI", "MRI")):
        a = [r for r in mixed if r["Modality"] == mod]
        b = [spec[r["Case ID"]] for r in a]
        for label, rr in ((f"Mixed on {mod}", a), (f"{run}-only on {mod}", b)):
            body.append([label, len(rr), f3(mean([r["dice"] for r in rr])), f3(mean([r["lost_missed"] for r in rr])),
                         f3(mean([r["lost_extra"] for r in rr])), f3(median([r["ratio"] for r in rr]))])
    lines.append(table(["Model and patients", "Patients", "Mean Dice", "Lost to missed voxels", "Lost to extra voxels",
                        "Median volume ratio"], body))
    lines += ["", "## 2. Where the lost Dice sits (Mixed model)", "",
              "Share of lost Dice = the group's part of all the Dice the Mixed model loses. Specialist = the CT-only or "
              "MRI-only model on the same patients.", ""]
    for name, fn, order in factors(cuts, cases):
        groups = {}
        for r in mixed:
            g = fn(r["case"])
            if g is not None:
                groups.setdefault(g, []).append(r)
        keys = order if order else sorted(groups)
        body = []
        for g in keys:
            rr = groups.get(g)
            if not rr:
                continue
            sp = [spec[r["Case ID"]]["dice"] for r in rr]
            body.append([g, len(rr), f3(mean([r["dice"] for r in rr])), f3(mean(sp)),
                         pct(sum(1 for r in rr if r["dice"] < FAIL_DICE) / len(rr)),
                         pct(sum(r["lost"] for r in rr) / lost_all), f3(mean([r["lost_missed"] for r in rr])),
                         f3(mean([r["lost_extra"] for r in rr])), f3(median([r["ratio"] for r in rr]))])
        lines += [f"**{name}**", "", table(["Group", "Patients", "Mixed Dice", "Specialist Dice", "Failures",
                                             "Share of lost Dice", "Lost to missed", "Lost to extra",
                                             "Median volume ratio"], body), ""]
    if spots_ready:
        lines += spot_sections(rows) + [""]
    else:
        lines += ["## 3. Bleed spots", "", f"Not done yet: {spot_note}.", ""]
    lines += ["## 4. Cases for review", "",
              f"`Worst Cases for Review.csv` lists the {worst_n} lowest Mixed-model Dice scores, the masks whose flip "
              "was checked by eye only and the 10 MRI scans where the Mixed model invents the most bleed volume, with "
              "their scan, bleed and error facts and the file paths for 3D Slicer. Review them with the radiologist: "
              "model error, mask error, a bleed too faint to call, or (for invented spots) what the model mistook "
              "for blood.", ""]
    if flips_out:
        lines += flip_section(flips_out)
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worst", type=int, default=30)
    ap.add_argument("--max-seconds", type=float, default=150)
    args = ap.parse_args()
    rows, cases, cuts = load_inputs()

    # spot pass first (it may need several runs)
    spots_ready, spot_note = False, f"no predictions under {PRED_DIR}"
    flips_out = None
    if PRED_DIR.exists():
        spot_note, spots_ready = spot_pass(rows, args.max_seconds)
        print(spot_note)
        if spots_ready:
            flips_out = flip_check(rows)

    header = ["Run", "Round", "Case ID", "Modality", "Sequence Group", "Bleed Type", "Bleed Volume (mL)",
              "Predicted Volume (mL)", "Dice", "Mask Voxels", "Predicted Voxels", "Overlap Voxels", "Missed Voxels",
              "Extra Voxels", "Lost Dice From Missed", "Lost Dice From Extra", "Share Of Bleed Found",
              "Share Of Prediction Correct"]
    body = [[r["Run"], r["Round"], r["Case ID"], r["Modality"], r["case"]["Sequence Group"], r["case"]["Bleed Type"],
             r["case"]["Bleed Volume (mL)"], r["Predicted Volume (mL)"], f"{r['dice']:.4f}", r["M"], r["P"], r["O"],
             r["missed"], r["extra"], f"{r['lost_missed']:.4f}", f"{r['lost_extra']:.4f}", f"{r['recall']:.4f}",
             "" if r["precision"] is None else f"{r['precision']:.4f}"] for r in rows]
    write_csv(OUT_DIR / "Error Analysis by Patient.csv", header, body)

    spec = {r["Case ID"]: r for r in rows if r["Run"] in ("CT", "MRI")}
    ranked = sorted((r for r in rows if r["Run"] == "Mixed"), key=lambda r: (r["dice"], -r["M"]))
    lowest = {r["Case ID"] for r in ranked[:args.worst]}
    flipped = {r["Case ID"] for r in ranked if mask_status(r["case"]) == "Flip checked visually"}
    invented = set()
    if spots_ready:   # the MRI scans where the Mixed model invents the most bleed volume (what are those spots?)
        inv = {x["Case ID"]: float(x["Invented Volume (mL)"]) for x in C.read_csv(SPOT_STATS_CSV) if x["Run"] == "Mixed"}
        mri = sorted((r for r in ranked if r["Modality"] == "MRI" and inv.get(r["Case ID"], 0) > 0),
                     key=lambda r: -inv[r["Case ID"]])
        invented = {r["Case ID"] for r in mri[:10]}
    body = []
    for r in (r for r in ranked if r["Case ID"] in lowest | flipped | invented):
        why = " and ".join(w for w, s in ((f"lowest {args.worst} Dice", lowest), ("flip checked by eye only", flipped),
                                          ("most invented volume on MRI", invented)) if r["Case ID"] in s)
        c = r["case"]
        kind = ("nothing predicted" if r["P"] == 0 else "predicted only elsewhere" if r["O"] == 0 else
                "mostly missed" if r["missed"] >= r["extra"] else "mostly extra")
        body.append([r["Case ID"], why, r["Round"], c["Modality"], c["Sequence"], c["Bleed Type"], c["Bleed Volume (mL)"],
                     r["Predicted Volume (mL)"], f"{r['dice']:.3f}", f"{spec[r['Case ID']]['dice']:.3f}", kind,
                     c["Single Or Multiple Bleeds"], c["Session"], c["Mask Status"], c["Uneven Slice Spacing"],
                     c["Gantry Tilt (deg)"], c["Image File"], c["Mask File"],
                     f"05 - Results/Predictions/Mixed/round_{r['Round']}/{r['Case ID']}.nii.gz"])
    write_csv(OUT_DIR / "Worst Cases for Review.csv",
              ["Case ID", "Why Review", "Round", "Modality", "Sequence", "Bleed Type", "Bleed Volume (mL)",
               "Mixed Predicted Volume (mL)", "Mixed Dice", "Specialist Dice", "Error Kind", "Single Or Multiple Bleeds",
               "Session", "Mask Status", "Uneven Slice Spacing", "Gantry Tilt (deg)", "Image File", "Mask File",
               "Mixed Prediction File"], body)

    report = C.guard_write(OUT_DIR / "Error Analysis Report.md")
    report.write_text(build_report(rows, cases, cuts, args.worst, spots_ready, spot_note, flips_out), encoding="utf-8")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()

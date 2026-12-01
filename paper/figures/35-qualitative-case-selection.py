"""Step 35 - Case and slice selection for the two qualitative figures (office PC; reads only).

Figures (built by step 36): (A) nnU-Net error categories - missed component, undersegmentation, false-positive
component, oversegmentation; (B) nnU-Net vs ResEnc L - CT improvement, MRI improvement, persistent HI-1 failure,
ResEnc L deterioration. All predictions: out-of-fold, 250 epochs, conventional 5-fold cross-validation
(05 - Results/Predictions/Mixed and Mixed-ResEncL). Exploratory; cases are illustrative, not representative samples.

1. 3D error maps for all 344 patients and both models. Connected components are found in the whole 3D volume with
   26-connectivity (as steps 9 and 33); every voxel gets one category: correct, missed whole spot, missed outline
   (undersegmentation), false-positive spot, extra outline (oversegmentation). Checks per patient: mask and
   predictions on the same grid; Dice equals the per-patient metrics file; the four error counts equal step 9
   (nnU-Net) and step 33 (ResEnc L) exactly. Any mismatch stops the run. Counts are kept per axial slice.
2. Shortlist per figure row:
   a. mechanism group: patients whose largest lost-Dice part (A) or largest change in a part, ResEnc L minus
      nnU-Net (B), is the row's target (CT only for "CT improvement", MRI only for "MRI improvement");
   b. typical: Dice (A) or Dice change (B) inside the group's interquartile range (not for the persistent failure
      row: all 8 patients with Dice 0 for both models);
   c. 24-hour scan and HT type recorded; Figure A excludes Dice 0;
   d. clear slice: target >= 70% of the slice's error voxels (A) or of the slice's absolute changes in the four
      parts (B), target area >= 20 mm^2;
   e. ranking: reference volume closest to the group median (log scale); persistent failure row: both predictions
      non-empty first, then a wrong prediction on the reference slice. Top 3 per modality.
3. Picks: the shortlist codes in PICKS (proposed from the numbers, approved by Yassien after visual review).
4. Version 3 slice refinement, same patients (all categories from the 3D maps):
   oversegmentation: extra-outline voxels >= 20 mm^2 and >= 70% of the slice's errors, correct overlap on the slice,
     and every 2D island of the prediction touches the reference on that slice;
   MRI improvement: nnU-Net false-positive voxels not predicted by ResEnc L >= 10 mm^2, no ResEnc L false-positive
     voxels, both models overlap the reference, ResEnc L keeps >= 80% of nnU-Net's correct voxels, reference and
     target span <= 90 mm; ranked by the smaller of the two areas;
   ResEnc L deterioration: reference voxels missed by ResEnc L but found by nnU-Net >= 20 mm^2, ResEnc L overlaps
     >= 30% of the slice's reference, no ResEnc L false-positive voxels and no ResEnc L island away from the reference.

Writes to --out (default 06 - Notebooks/Qualitative Figure Candidates; local only, holds Case IDs):
  Patient Check.csv, Slice Error Counts.csv, Shortlist.csv, Qualitative Figure Selection.csv (Row, Code, Case ID, z).
Prints summary numbers only. Step 1 runs for about 150 s per call and resumes: run again until it finishes.

Usage:  python 35-qualitative-case-selection.py [--out <folder>]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import os
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C
import numpy as np
import pandas as pd

RAW = C.NNUNET_DIR / "nnUNet_raw" / "Dataset801_HTMixed"
RES = C.RESULTS_DIR
LOCAL = C.PROJECT_ROOT / "06 - Notebooks" / "Qualitative Figure Candidates"
RUNS = {"N": ("Mixed", RES / "Per-Patient Metrics.csv", RES / "Error Analysis" / "Spot Errors by Prediction.csv",
              ["Missed In Whole Spots", "Missed At Edges", "Extra In Invented Spots", "Extra At Edges"]),
        "R": ("Mixed-ResEncL", RES / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv",
              RES / "Error Analysis" / "Spot Errors by Prediction - Mixed-ResEncL.csv",
              ["Missed In Whole Spots", "Missed At Edges", "Extra In False-Positive Spots", "Extra At Edges"])}
CATS = ["ok", "mw", "me", "fp", "ee"]          # correct, missed whole, missed outline, false-positive spot, extra outline
E = ["mw", "me", "fp", "ee"]
PICKS = {"F1R1": "F1R1-1", "F1R2": "F1R2-1", "F1R3": "F1R3-2", "F1R4": "F1R4-2",
         "F2R1": "F2R1-3", "F2R2": "F2R2-1", "F2R3": "F2R3-2", "F2R4": "F2R4-3"}
TIME_LIMIT = 150


def categorise(g, p):
    """3D category map (uint8): 0 background, 1 correct, 2 missed whole spot, 3 missed outline, 4 false-positive
    spot, 5 extra outline; 26-connected components. Also the largest missed-whole and false-positive sizes (voxels)."""
    from scipy import ndimage
    s26 = np.ones((3, 3, 3), bool)
    gl, ng = ndimage.label(g, s26); pl, npc = ndimage.label(p, s26)
    g_found = np.zeros(ng + 1, bool); g_found[np.unique(gl[p & g])] = True; g_found[0] = False
    p_touch = np.zeros(npc + 1, bool); p_touch[np.unique(pl[p & g])] = True; p_touch[0] = False
    m = np.zeros(g.shape, np.uint8)
    m[g & p] = 1
    fn = g & ~p; fp = p & ~g
    m[fn & ~g_found[gl]] = 2; m[fn & g_found[gl]] = 3
    m[fp & ~p_touch[pl]] = 4; m[fp & p_touch[pl]] = 5
    gs = np.bincount(gl.ravel(), minlength=ng + 1); ps = np.bincount(pl.ravel(), minlength=npc + 1)
    max_mw = int(gs[1:][~g_found[1:]].max()) if (ng and (~g_found[1:]).any()) else 0
    max_fp = int(ps[1:][~p_touch[1:]].max()) if (npc and (~p_touch[1:]).any()) else 0
    return m, max_mw, max_fp


def load_runs():
    meta = {}
    for k, (run, pmf, sef, cols) in RUNS.items():
        pm = pd.read_csv(pmf); pm = pm[pm.Run == run].set_index("Case ID")
        se = pd.read_csv(sef); se = se[se.Run == run].set_index("Case ID")
        meta[k] = (run, pm, se, cols)
    return meta


def load_masks(c, meta):
    import nibabel as nib
    lab = nib.load(str(RAW / "labelsTr" / f"{c}.nii.gz")); g = np.asanyarray(lab.dataobj) > 0
    preds = {}
    for k, (run, pm, _, _) in meta.items():
        pimg = nib.load(str(RES / "Predictions" / run / f"round_{int(pm.loc[c, 'Round'])}" / f"{c}.nii.gz"))
        if pimg.shape != g.shape or not np.allclose(pimg.affine, lab.affine, atol=1e-3):
            sys.exit(f"grid mismatch ({k}); stopping")
        preds[k] = np.asanyarray(pimg.dataobj) > 0
    return lab, g, preds


def step1_error_maps(out, meta):
    check, slices = out / "Patient Check.csv", out / "Slice Error Counts.csv"
    cases = list(meta["N"][1].index)
    done = set(pd.read_csv(check)["Case ID"]) if check.exists() else set()
    t0 = time.time(); n_new = 0
    for c in cases:
        if c in done:
            continue
        if time.time() - t0 > TIME_LIMIT:
            break
        lab, g, preds = load_masks(c, meta)
        vox_ml = float(np.prod(lab.header.get_zooms()[:3])) / 1000
        rec = {"Case ID": c}; per_slice = {}
        for k, (run, pm, se, cols) in meta.items():
            p = preds[k]; m, max_mw, max_fp = categorise(g, p)
            counts = np.bincount(m.ravel(), minlength=6)
            d = 2 * counts[1] / (g.sum() + p.sum()) if (g.sum() + p.sum()) else 1.0
            if abs(d - float(pm.loc[c, "Dice"])) > 1e-4:
                sys.exit(f"Dice mismatch ({k}); stopping")
            if list(map(int, counts[2:6])) != [int(se.loc[c, col]) for col in cols]:
                sys.exit(f"error decomposition mismatch ({k}); stopping")
            rec.update({f"Dice{k}": d, f"MaxMissedSpot{k} (mL)": max_mw * vox_ml, f"MaxFPSpot{k} (mL)": max_fp * vox_ml})
            for z in np.where((m > 0).any(axis=(0, 1)))[0]:
                b = np.bincount(m[:, :, z].ravel(), minlength=6)
                per_slice.setdefault(int(z), {}).update({f"{cat}{k}": int(b[i + 1]) for i, cat in enumerate(CATS)})
        rec["Voxel (mL)"] = vox_ml; rec["In-plane (mm)"] = float(lab.header.get_zooms()[0])
        rows = []
        for z, v in sorted(per_slice.items()):
            row = {"Case ID": c, "z": z, "ref": int(g[:, :, z].sum())}
            row.update({f"{cat}{k}": v.get(f"{cat}{k}", 0) for k in RUNS for cat in CATS})
            rows.append(row)
        pd.DataFrame(rows).to_csv(slices, mode="a", header=not slices.exists(), index=False)
        pd.DataFrame([rec]).to_csv(check, mode="a", header=not check.exists(), index=False)
        n_new += 1
    total = len(done) + n_new
    print(f"step 1: {n_new} patients this run; {total} of {len(cases)} done")
    return total == len(cases)


def step2_shortlist(out):
    cs = pd.read_csv(C.CASES_CSV).set_index("Case ID")
    pc = pd.read_csv(out / "Patient Check.csv").set_index("Case ID")
    sl = pd.read_csv(out / "Slice Error Counts.csv")
    tot = sl.groupby("Case ID").sum(numeric_only=True)
    D = pd.DataFrame(index=pc.index)
    for k in "NR":
        denom = 2 * tot[f"ok{k}"] + tot[[f"{e}{k}" for e in E]].sum(axis=1)       # mask + predicted voxels
        for e in E:
            D[f"{e}{k}"] = tot[f"{e}{k}"] / denom
        D[f"Dice{k}"] = pc[f"Dice{k}"]
    D["dDice"] = D.DiceR - D.DiceN
    for e in E:
        D[f"d{e}"] = D[f"{e}R"] - D[f"{e}N"]
    D = D.join(cs[["Modality", "Bleed Type", "Session", "Sequence Group", "Bleed Volume (mL)"]])
    D["mm2"] = pc["In-plane (mm)"] ** 2
    D["largestN"] = D[[f"{e}N" for e in E]].idxmax(axis=1).str[:-1]
    D["largest_drop"] = (-D[[f"d{e}" for e in E]]).idxmax(axis=1).str[1:]
    D["largest_rise"] = D[[f"d{e}" for e in E]].idxmax(axis=1).str[1:]
    sl = sl.join(D[["mm2"]], on="Case ID")
    rows_spec = [
     ("F1R1", "Missed component", "N", "mw", None, lambda d: (d.largestN == "mw") & (d.DiceN > 0)),
     ("F1R2", "Undersegmentation", "N", "me", None, lambda d: (d.largestN == "me") & (d.DiceN > 0)),
     ("F1R3", "False-positive component", "N", "fp", None, lambda d: (d.largestN == "fp") & (d.DiceN > 0)),
     ("F1R4", "Oversegmentation", "N", "ee", None, lambda d: (d.largestN == "ee") & (d.DiceN > 0)),
     ("F2R1", "CT improvement (less oversegmentation)", "drop", "ee", "CT",
      lambda d: (d.dDice > 0) & (d.largest_drop == "ee")),
     ("F2R2", "MRI improvement (false-positive components removed)", "drop", "fp", "MRI",
      lambda d: (d.dDice > 0) & (d.largest_drop == "fp")),
     ("F2R3", "Persistent HI-1 failure", "both0", "mw", None, lambda d: (d.DiceN == 0) & (d.DiceR == 0)),
     ("F2R4", "ResEnc L deterioration (more undersegmentation)", "rise", "me", None,
      lambda d: (d.dDice < 0) & (d.largest_rise == "me"))]
    out_rows = []
    print("step 2: row | mechanism group | in IQR | 24 h + type recorded | shortlisted")
    for code, label, mode, tgt, mod, rule in rows_spec:
        g = D[rule(D)]
        if mod:
            g = g[g.Modality == mod]
        n_group = len(g)
        stat = g.DiceN if code.startswith("F1") else g.dDice
        if code != "F2R3":
            q1, q3 = stat.quantile([0.25, 0.75]); g = g[(stat >= q1) & (stat <= q3)]
        pref = g[(g.Session == "24h") & (g["Bleed Type"] != "Not recorded")]
        s = sl[sl["Case ID"].isin(pref.index)].copy()
        if mode == "N":
            errs = s[[f"{e}N" for e in E]].sum(axis=1); s["target"] = s[f"{tgt}N"]
            s["purity"] = np.where(errs > 0, s.target / errs.replace(0, np.nan), 0)
        elif mode in ("drop", "rise"):
            sign = -1 if mode == "drop" else 1
            diffs = pd.concat([s[f"{e}R"] - s[f"{e}N"] for e in E], axis=1).abs().sum(axis=1)
            s["target"] = sign * (s[f"{tgt}R"] - s[f"{tgt}N"])
            s["purity"] = np.where(diffs > 0, s.target / diffs.replace(0, np.nan), 0)
        else:
            s["target"] = s["ref"]; s["purity"] = np.where((s.fpN + s.fpR) > 0, 1.0, 0.5)
        s["area_mm2"] = s.target * s.mm2
        ok = s[(s.purity >= (0.5 if code == "F2R3" else 0.7)) & (s.area_mm2 >= 20)]
        best = ok.sort_values(["purity", "area_mm2"], ascending=False).drop_duplicates("Case ID").set_index("Case ID")
        med = g["Bleed Volume (mL)"].median()
        best["closeness"] = np.abs(np.log(D.loc[best.index, "Bleed Volume (mL)"] / med))
        best["Modality"] = D.loc[best.index, "Modality"]
        if code == "F2R3":
            nonempty = (pc.loc[best.index, "MaxFPSpotN (mL)"] > 0) & (pc.loc[best.index, "MaxFPSpotR (mL)"] > 0)
            best = best.assign(k1=~nonempty, k2=-best.purity).sort_values(["k1", "k2", "closeness"])
        else:
            best = best.sort_values("closeness")
        best = best.groupby("Modality", group_keys=False).head(3).reset_index()
        print(f"  {code} {label}: {n_group} | {len(g)} | {len(pref)} | {len(best)}")
        for i, (_, r) in enumerate(best.iterrows(), 1):
            c = r["Case ID"]; d = D.loc[c]
            out_rows.append({"Row": code, "Label": label, "Code": f"{code}-{i}", "Case ID": c, "z": int(r.z),
                             "Modality": d.Modality, "HT": d["Bleed Type"], "Sequence": d["Sequence Group"],
                             "Ref (mL)": d["Bleed Volume (mL)"], "Dice nnU-Net": d.DiceN, "Dice ResEnc L": d.DiceR,
                             "Target area (mm2)": r.area_mm2, "Purity": r.purity,
                             **{f"{e} N": d[f"{e}N"] for e in E}, **{f"{e} R": d[f"{e}R"] for e in E}})
    sh = pd.DataFrame(out_rows); sh.to_csv(out / "Shortlist.csv", index=False)
    return sh


def islands(pred, gt):
    from scipy import ndimage
    lab, n = ndimage.label(pred, np.ones((3, 3), bool))
    return [lab == k for k in range(1, n + 1) if not (gt & (lab == k)).any()]


def span_mm(mask, px):
    ys, xs = np.where(mask)
    return max(np.ptp(ys), np.ptp(xs)) * px if len(ys) else 0


def step3_4_select(out, sh, meta):
    sh = sh.set_index("Code")
    sel = pd.DataFrame([{"Row": r, "Code": k, "Case ID": sh.loc[k, "Case ID"], "z": int(sh.loc[k, "z"])}
                        for r, k in PICKS.items()]).set_index("Row")
    assert sel["Case ID"].nunique() == len(sel), "the picks must be distinct patients"
    for row in ["F1R4", "F2R2", "F2R4"]:
        c = sel.loc[row, "Case ID"]; lab, g3, preds = load_masks(c, meta)
        cat = {k: categorise(g3, preds[k])[0] for k in preds}
        px = float(lab.header.get_zooms()[0]); a = px * px
        cand = []
        for z in range(g3.shape[2]):
            g = g3[:, :, z]; pn = preds["N"][:, :, z]; pr = preds["R"][:, :, z]
            cn = cat["N"][:, :, z]; cr = cat["R"][:, :, z]
            if row == "F1R4":
                t = cn == 5
                ok = (t.sum() * a >= 20 and t.sum() >= 0.7 * (cn >= 2).sum() and (cn == 1).any()
                      and not islands(pn, g))
            elif row == "F2R2":
                t = (cn == 4) & ~pr
                ok = (t.sum() * a >= 10 and not (cr == 4).any() and (cn == 1).any() and (cr == 1).any()
                      and (cr == 1).sum() >= 0.8 * (cn == 1).sum() and span_mm(t | g, px) <= 90)
            else:
                t = (cr == 3) & pn
                ok = (t.sum() * a >= 20 and (cr == 1).sum() >= 0.3 * g.sum() and not (cr == 4).any()
                      and not islands(pr, g))
            if ok:
                score = min(t.sum(), (cr == 1).sum()) * a if row == "F2R2" else t.sum() * a
                cand.append((score, z))
        cand.sort(reverse=True)
        print(f"step 4: {row}: {len(cand)} slices pass; shown slice offset from the shortlist slice: "
              f"{(cand[0][1] - int(sel.loc[row, 'z'])) if cand else 'none (kept)'}")
        if cand:
            sel.loc[row, "z"] = cand[0][1]
    sel.reset_index().to_csv(out / "Qualitative Figure Selection.csv", index=False)
    print(f"wrote {out / 'Qualitative Figure Selection.csv'} (local; holds Case IDs)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="output folder (default: 06 - Notebooks/Qualitative Figure Candidates)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else LOCAL
    out.mkdir(parents=True, exist_ok=True)
    meta = load_runs()
    if not step1_error_maps(out, meta):
        print("run again to continue step 1"); return
    sh = step2_shortlist(out)
    step3_4_select(out, sh, meta)


if __name__ == "__main__":
    main()

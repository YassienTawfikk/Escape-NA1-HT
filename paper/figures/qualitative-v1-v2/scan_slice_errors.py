"""Stage B of the qualitative figures: 3D error maps for every patient, both models, summarised per axial slice
(office PC; reads only; writes local CSVs with Case IDs to 06 - Notebooks/Qualitative Figure Candidates/).

For each patient: reference mask (nnUNet_raw labelsTr) and the out-of-fold predictions of nnU-Net (Predictions/Mixed)
and ResEnc L (Predictions/Mixed-ResEncL), 250 epochs, conventional 5-fold CV. Connected components are found in the
whole 3D volume with 26-connectivity (as step 9), and every voxel gets one category:
  correct (reference and prediction), missed whole spot (reference component touching no prediction),
  missed outline (missed voxel of a detected reference component), false-positive spot (predicted component
  touching no reference), extra outline (extra voxel of a predicted component touching the reference).
Checks per patient: same grid for mask and predictions; Dice equals the per-patient metrics file; the four error
counts equal step 9 (nnU-Net) and step 33 (ResEnc L) exactly. Any mismatch stops the run.
Runs for about 150 s and resumes; run again until it prints "all 344 done"."""
import os, sys, time
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage

P = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "ESCAPE-NA1 HT PROJECT"))
R = f"{P}/05 - Results"; RAW = f"{P}/04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed"
LOCAL = f"{P}/06 - Notebooks/Qualitative Figure Candidates"
CHECK, SLICES = f"{LOCAL}/Patient Check.csv", f"{LOCAL}/Slice Error Counts.csv"
RUNS = {"N": ("Mixed", f"{R}/Per-Patient Metrics.csv", f"{R}/Error Analysis/Spot Errors by Prediction.csv",
              ["Missed In Whole Spots", "Missed At Edges", "Extra In Invented Spots", "Extra At Edges"]),
        "R": ("Mixed-ResEncL", f"{R}/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv",
              f"{R}/Error Analysis/Spot Errors by Prediction - Mixed-ResEncL.csv",
              ["Missed In Whole Spots", "Missed At Edges", "Extra In False-Positive Spots", "Extra At Edges"])}
S26 = np.ones((3, 3, 3), bool)
CATS = ["ok", "mw", "me", "fp", "ee"]


def categorise(g, p):
    """uint8 map: 0 background, 1 correct, 2 missed whole, 3 missed outline, 4 false-positive spot, 5 extra outline;
    also the largest missed-whole and false-positive component sizes (voxels)."""
    gl, ng = ndimage.label(g, S26); pl, npc = ndimage.label(p, S26)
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


def main():
    os.makedirs(LOCAL, exist_ok=True)
    meta = {}
    for k, (run, pmf, sef, cols) in RUNS.items():
        pm = pd.read_csv(pmf); pm = pm[pm.Run == run].set_index("Case ID")
        se = pd.read_csv(sef); se = se[se.Run == run].set_index("Case ID") if "Run" in se else se.set_index("Case ID")
        meta[k] = (run, pm, se, cols)
    cases = list(meta["N"][1].index)
    done = set(pd.read_csv(CHECK)["Case ID"]) if os.path.exists(CHECK) else set()
    t0 = time.time(); n_new = 0
    for c in cases:
        if c in done:
            continue
        if time.time() - t0 > 150:
            break
        lab = nib.load(f"{RAW}/labelsTr/{c}.nii.gz"); g = np.asanyarray(lab.dataobj) > 0
        vox_ml = float(np.prod(lab.header.get_zooms()[:3])) / 1000
        rec = {"Case ID": c}; per_slice = {}
        for k, (run, pm, se, cols) in meta.items():
            rnd = int(pm.loc[c, "Round"])
            pimg = nib.load(f"{R}/Predictions/{run}/round_{rnd}/{c}.nii.gz"); p = np.asanyarray(pimg.dataobj) > 0
            if p.shape != g.shape or not np.allclose(pimg.affine, lab.affine, atol=1e-3):
                sys.exit(f"grid mismatch ({k}) for a patient; stopping")
            m, max_mw, max_fp = categorise(g, p)
            counts = np.bincount(m.ravel(), minlength=6)
            d = 2 * counts[1] / (g.sum() + p.sum()) if (g.sum() + p.sum()) else 1.0
            if abs(d - float(pm.loc[c, "Dice"])) > 1e-4:
                sys.exit(f"Dice mismatch ({k}); stopping")
            ref = [int(se.loc[c, col]) for col in cols]
            if list(map(int, counts[2:6])) != ref:
                sys.exit(f"error decomposition mismatch ({k}): {list(counts[2:6])} vs {ref}; stopping")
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
        pd.DataFrame(rows).to_csv(SLICES, mode="a", header=not os.path.exists(SLICES), index=False)
        pd.DataFrame([rec]).to_csv(CHECK, mode="a", header=not os.path.exists(CHECK), index=False)
        n_new += 1
    total = len(done) + n_new
    print(f"processed {n_new} this run; {total} of {len(cases)} done" + ("; all 344 done" if total == len(cases) else ""))


if __name__ == "__main__":
    main()

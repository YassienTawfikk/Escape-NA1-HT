"""Version 3 slice refinement for the qualitative figures (office PC; reads only). Same patients as Version 2;
only the displayed slice changes, by these rules (all error categories come from the 3D, 26-connected maps):
  F1R4 Oversegmentation   : extra-outline voxels >= 20 mm2 and >= 70% of the slice's errors; nnU-Net correct
                            overlap on the slice; every 2D island of the prediction on the slice touches the reference
                            on that slice (so no extra voxels look like a separate false-positive spot).
  F2R2 MRI improvement    : nnU-Net false-positive voxels that ResEnc L does not predict >= 10 mm2; no ResEnc L
                            false-positive voxels on the slice; both models overlap the reference on the slice, ResEnc L
                            keeps >= 80% of nnU-Net's correct voxels; reference and target span <= 90 mm (shown in a wider window).
  F2R4 ResEnc L deterioration: reference voxels missed by ResEnc L but found by nnU-Net >= 20 mm2; ResEnc L still
                            overlaps >= 30% of the slice's reference (undersegmentation, not a miss on the slice);
                            no ResEnc L false-positive voxels and no 2D island of ResEnc L away from the reference.
Ranked by target area (F2R2: by the smaller of the removed false-positive area and ResEnc L's correct area). Also reports, for every row, prediction islands that look separate on the shown slice and
their 3D category. Writes Final Selection v3.csv (local). Prints no identifiers."""
import os, sys
import numpy as np, pandas as pd
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qualitative_common as Q

S8 = np.ones((3, 3), bool)
CATN = {1: "correct", 2: "missed whole", 3: "missed outline", 4: "false-positive spot", 5: "extra outline"}


def islands(pred, gt):
    lab, n = ndimage.label(pred, S8)
    return [lab == k for k in range(1, n + 1) if not (gt & (lab == k)).any()]


def span_mm(mask, px):
    ys, xs = np.where(mask)
    return max(np.ptp(ys), np.ptp(xs)) * px if len(ys) else 0


if __name__ != "__main__":
    raise ImportError("run as a script")
sel = pd.read_csv(f"{Q.LOCAL}/Final Selection.csv").set_index("Row")
new = sel.copy()
for row in ["F1R4", "F2R2", "F2R4"]:
    c = sel.loc[row, "Case ID"]; d = Q.load_case(c, ("N", "R")); px = d["zoom"][0]; a = px * px
    rows = []
    for z in range(d["gt"].shape[2]):
        g = d["gt"][:, :, z]; pn = d["pred"]["N"][:, :, z]; pr = d["pred"]["R"][:, :, z]
        cn = d["cat"]["N"][:, :, z]; cr = d["cat"]["R"][:, :, z]
        if row == "F1R4":
            t = cn == 5; err = (cn >= 2).sum()
            ok = t.sum() * a >= 20 and t.sum() >= 0.7 * err and (cn == 1).any() and not islands(pn, g)
        elif row == "F2R2":
            t = (cn == 4) & ~pr
            ok = (t.sum() * a >= 10 and not (cr == 4).any() and (cn == 1).any() and (cr == 1).any()
                  and (cr == 1).sum() >= 0.8 * (cn == 1).sum() and span_mm(t | g, px) <= 90)
        else:
            t = (cr == 3) & pn
            ok = (t.sum() * a >= 20 and (cr == 1).sum() >= 0.3 * g.sum() and not (cr == 4).any()
                  and not islands(pr, g))
        if ok:
            score = min(t.sum(), (cr == 1).sum()) * a if row == "F2R2" else t.sum() * a   # F2R2: both must be visible
            rows.append((score, z, int(g.sum()) * a))
    rows.sort(reverse=True)
    old = int(sel.loc[row, "z"])
    print(f"{row}: {len(rows)} slices pass; Version 2 slice passes: {any(z == old for _, z, _ in rows)}")
    for area, z, ref in rows[:3]:
        print(f"   score {area:6.1f} mm2, reference on slice {ref:6.1f} mm2, slice offset from Version 2: {z - old:+d}")
    if rows:
        new.loc[row, "z"] = rows[0][1]
new.reset_index().to_csv(f"{Q.LOCAL}/Final Selection v3.csv", index=False)

print("\n2D look vs 3D category on the Version 3 slices (prediction islands not touching the reference on the slice):")
for row, r in new.iterrows():
    d = Q.load_case(r["Case ID"], ("N", "R")); z = int(r.z); g = d["gt"][:, :, z]
    for k in ("N", "R"):
        if row.startswith("F1") and k == "R":
            continue
        isl = islands(d["pred"][k][:, :, z], g)
        cats = [CATN[int(np.bincount(d["cat"][k][:, :, z][m]).argmax())] for m in isl]
        if cats:
            print(f"   {row} {'nnU-Net' if k == 'N' else 'ResEnc L'}: {len(cats)} island(s): {', '.join(cats)}")
print("done")

"""Make a small synthetic project: fake CT and MRI head scans, each with a known 'bleed' mask.

It has the same layout and tables as ESCAPE-NA1 HT PROJECT (01 - Cases, 02 - Tables/Cases.csv), so the
real pipeline (folds, export, nnU-Net, evaluation) can be tested end to end without any patient data.
The fake scans copy the features that matter: CT in Hounsfield units with -32768 outside the scan circle,
bright CT bleeds and dark MRI bleeds, LAS and RAS orientations, one tilted CT, multiple bleeds.

Usage:
    python src/tests/make-synthetic-project.py <output folder> [--ct 36] [--mri 24] [--seed 0]
Then run the pipeline on it with ESCAPE_PROJECT=<output folder>.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np
import nibabel as nib

HERE = Path(__file__).resolve().parent


def build_columns():
    spec = importlib.util.spec_from_file_location("build_cases", HERE.parents[1] / "preprocessing/scripts/01-build-cases.py")
    sys.path.insert(0, str(HERE.parent))   # src: common.py
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COLUMNS


def ellipsoid(shape, center, radii):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return ((z - center[0]) / radii[0]) ** 2 + ((y - center[1]) / radii[1]) ** 2 + ((x - center[2]) / radii[2]) ** 2 <= 1


def fake_case(rng, modality, shape=(64, 64, 20)):
    """Returns image (x, y, z), mask, bleed type."""
    sx, sy, sz = shape
    c = (sx / 2, sy / 2, sz / 2)
    head = ellipsoid(shape, c, (sx * 0.38, sy * 0.44, sz * 0.42))
    brain = ellipsoid(shape, c, (sx * 0.34, sy * 0.40, sz * 0.36))
    skull = head & ~brain
    mask = np.zeros(shape, bool)
    btype = rng.choice(["HI-1", "HI-2", "PH-1", "PH-2", "Non-parenchymal"])
    for _ in range(1 if btype.startswith("PH") else int(rng.integers(1, 4))):
        r = rng.uniform(2, 6) if btype.startswith("PH") else rng.uniform(1.2, 2.5)
        bc = [c[i] + rng.uniform(-0.15, 0.15) * shape[i] for i in range(3)]
        mask |= ellipsoid(shape, bc, (r, r, max(r / 2, 1.0))) & brain
    if not mask.any():
        mask[int(c[0]), int(c[1]), int(c[2])] = True
    if modality == "CT":
        img = np.full(shape, -1000.0)
        yy, xx = np.ogrid[:sx, :sy]
        outside_fov = ((yy - c[0]) ** 2 + (xx - c[1]) ** 2) > (0.49 * sx) ** 2
        img[outside_fov] = -32768
        img[skull] = 1000 + rng.normal(0, 50, skull.sum())
        img[brain] = 32 + rng.normal(0, 4, brain.sum())
        img[mask] = (45 if btype.startswith("HI") else 70) + rng.normal(0, 4, mask.sum())
    else:
        img = 20 + np.abs(rng.normal(0, 8, shape))
        img[skull] = 250 + rng.normal(0, 30, skull.sum())
        img[brain] = 1000 + rng.normal(0, 60, brain.sum())
        img[mask] = 300 + rng.normal(0, 40, mask.sum())
    return np.round(img).astype(np.int16), mask.astype(np.uint8), btype


def affine(spacing, ras, tilt_deg=0.0):
    a = np.diag([spacing[0] if ras else -spacing[0], spacing[1], spacing[2], 1.0])
    a[:3, 3] = [-100.0 if ras else 100.0, -100.0, -50.0]
    if tilt_deg:                       # gantry tilt: slices shifted along y as z grows (a shear)
        a[1, 2] = spacing[2] * np.tan(np.radians(tilt_deg))
    return a


def save(arr, aff, path, rigid=None):
    img = nib.Nifti1Image(arr, aff)
    img.set_sform(aff, code=1)
    img.set_qform(aff if rigid is None else rigid, code=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ct", type=int, default=36)
    ap.add_argument("--mri", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Output folder is not empty: {out}")
    rng = np.random.default_rng(args.seed)
    columns, rows = build_columns(), []
    spacing = {"CT": (3.0, 3.0, 5.0), "MRI": (3.5, 3.5, 5.0)}
    plan = [("CT", i) for i in range(args.ct)] + [("MRI", i) for i in range(args.mri)]
    for n, (modality, i) in enumerate(plan, 1):
        cid = f"90-{n:03d}"
        img, mask, btype = fake_case(rng, modality)
        ras = modality == "MRI" and i % 3 == 0                 # a third of the MRIs stored RAS, the rest LAS
        tilt = 12.0 if (modality == "CT" and i == 0) else 0.0   # one tilted CT
        aff = affine(spacing[modality], ras, tilt)
        rigid = affine(spacing[modality], ras) if tilt else None
        seq = "NCCT" if modality == "CT" else ("SWI" if i % 2 else "GRE")
        session = "CT 24h" if modality == "CT" else "MRI 24h"
        folder = out / "01 - Cases" / cid
        img_path, msk_path = folder / f"{cid} - {session} - {seq}.nii.gz", folder / f"{cid} - {session} - {seq} - Hemorrhage Mask.nii.gz"
        save(img, aff, img_path, rigid)
        save(mask, aff, msk_path, rigid)
        vox = float(abs(np.linalg.det(aff[:3, :3])))
        rows.append({
            "Case ID": cid, "Hospital": "90", "Modality": modality, "Session": "24h", "Sequence": seq,
            "Sequence Group": seq, "Bleed Type": btype,
            "Bleed Group": "HI" if btype.startswith("HI") else "PH" if btype.startswith("PH") else "Other",
            "Single Or Multiple Bleeds": "Single", "Bleed Volume (mL)": f"{mask.sum() * vox / 1000:.4f}",
            "Bleed Voxels": int(mask.sum()), "Shape": "x".join(str(s) for s in img.shape),
            "Voxel Size (mm)": "x".join(f"{s:g}" for s in spacing[modality]), "Orientation": "RAS" if ras else "LAS",
            "Gantry Tilt (deg)": f"{tilt:g}" if modality == "CT" else "", "Uneven Slice Spacing": "No",
            "Repeated Slice Positions": "No", "Mask Status": "Ready",
            "Image File": img_path.relative_to(out).as_posix(), "Mask File": msk_path.relative_to(out).as_posix(),
            "Source Image": "synthetic", "Source Mask": "synthetic",
            "Image MD5": md5(img_path), "Mask MD5": md5(msk_path)})
    table = out / "02 - Tables" / "Cases.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Synthetic project with {len(rows)} cases ({args.ct} CT, {args.mri} MRI) written to {out}")


if __name__ == "__main__":
    main()

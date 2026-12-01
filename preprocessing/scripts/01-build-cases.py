"""Step 1 - Build '01 - Cases' and '02 - Tables/Cases.csv' from ESCAPE-NA1 CURATED.

Takes every bleed (haemorrhage) mask in use and the image it was drawn on, copies both byte for byte into
01 - Cases/<Case ID>/ under the same file names as in CURATED, checks every copy by MD5, checks that image
and mask share the same grid, and writes one row per case to Cases.csv. CURATED is only read.

One case = one patient (each patient has exactly one bleed mask), so Case ID = Subject ID.

Usage:
    python 01-build-cases.py                     copy what is missing, then write Cases.csv
    python 01-build-cases.py --max-seconds 150   stop copying after about 150 s; run again to continue
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C

COLUMNS = ["Case ID", "Hospital", "Modality", "Session", "Sequence", "Sequence Group",
           "Bleed Type", "Bleed Group", "Single Or Multiple Bleeds", "Bleed Volume (mL)", "Bleed Voxels",
           "Shape", "Voxel Size (mm)", "Orientation", "Gantry Tilt (deg)", "Uneven Slice Spacing",
           "Repeated Slice Positions", "Mask Status",
           "Image File", "Mask File", "Source Image", "Source Mask", "Image MD5", "Mask MD5"]

# Cache of verified copies, kept outside the project folder; if it is lost the copies are simply redone.
CACHE = Path(os.environ.get("ESCAPE_BUILD_CACHE", Path(tempfile.gettempdir()) / "escape-na1-ht-build-cache.json"))


def bleed_type(clin):
    """Bleed type from the trial's imaging core lab (24-hour scan reading)."""
    if clin.get("cl_hemtype_24h"):
        return clin["cl_hemtype_24h"]                       # HI-1, HI-2, PH-1, PH-2, rPH-1, rPH-2
    if clin.get("cl_hemscan_24h") == "yes/true" and clin.get("cl_hemparench_24h") == "no/false":
        return "Non-parenchymal"                            # bleed seen, but not inside the brain tissue
    return "Not recorded"


def select_cases(cfg):
    t = C.CURATED_ROOT / "02 - Tables"
    labels = [r for r in C.read_csv(t / "Labels.csv")
              if r["Label"] == cfg["data"]["label"] and r["Use"] == cfg["data"]["use"]]
    images = {r["Curated File"]: r for r in C.read_csv(t / "Images.csv")}
    clinical = {r["Subject ID"]: r for r in C.read_csv(t / "Clinical.csv")}
    ids = [r["Subject ID"] for r in labels]
    if len(ids) != len(set(ids)):
        sys.exit("A subject has more than one bleed mask: the one-case-per-patient rule does not hold")
    cases = []
    for r in sorted(labels, key=lambda r: r["Subject ID"]):
        sid, im = r["Subject ID"], images[r["Paired Image"]]
        clin = clinical.get(sid, {})
        modality = "CT" if r["Session"].startswith("CT") else "MRI"
        seq = im["Sequence Class"]
        if modality == "CT":
            group = "NCCT"
        else:
            group = "GRE" if seq.startswith("GRE") else "SWI" if seq.startswith("SWI") else "Other MRI"
        btype = bleed_type(clin)
        case_dir = Path("01 - Cases") / sid
        cases.append({
            "Case ID": sid,
            "Hospital": sid.split("-")[0],
            "Modality": modality,
            "Session": "24h" if r["Session"].endswith("24h") else "Follow-Up",
            "Sequence": seq,
            "Sequence Group": group,
            "Bleed Type": btype,
            "Bleed Group": "HI" if btype.startswith("HI") else "PH" if btype.startswith("PH") else "Other",
            "Single Or Multiple Bleeds": {"single": "Single", "multiple": "Multiple"}.get(clin.get("cl_hemnumb_24h", ""), "Not recorded"),
            "Bleed Volume (mL)": r["Volume (mL)"],
            "Bleed Voxels": r["Voxel Count"],
            "Shape": im["Shape"],
            "Voxel Size (mm)": im["Voxel Size (mm)"],
            "Orientation": im["Orientation"],
            "Gantry Tilt (deg)": im["Gantry Tilt (deg)"] if modality == "CT" else "",
            "Uneven Slice Spacing": im["Variable Slice Spacing"] or "No",
            "Repeated Slice Positions": im["Repeated Slice Positions"] or "No",
            "Mask Status": r["Status"],
            "Image File": (case_dir / Path(r["Paired Image"]).name).as_posix(),
            "Mask File": (case_dir / Path(r["Label File"]).name).as_posix(),
            "Source Image": r["Paired Image"],
            "Source Mask": r["Label File"],
        })
    return cases


def copy_all(cases, deadline):
    """Copy every image and mask; skip copies already verified (cache). Returns False if time ran out."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    copied = 0
    for c in cases:
        for kind in ("Image", "Mask"):
            src, rel = C.CURATED_ROOT / c[f"Source {kind}"], c[f"{kind} File"]
            dst = C.PROJECT_ROOT / rel
            s, hit = src.stat(), cache.get(rel)
            if dst.exists() and hit:
                d = dst.stat()
                if hit[:4] == [d.st_size, d.st_mtime_ns, s.st_size, s.st_mtime_ns]:
                    c[f"{kind} MD5"] = hit[4]
                    continue
            if deadline and time.time() > deadline:
                return False, copied
            md5 = C.copy_with_md5(src, dst)
            d = dst.stat()
            cache[rel] = [d.st_size, d.st_mtime_ns, s.st_size, s.st_mtime_ns, md5]
            CACHE.write_text(json.dumps(cache))
            c[f"{kind} MD5"] = md5
            copied += 1
    return True, copied


def check_grids(cases):
    """Image and mask must share exactly the same grid (shape and position in space)."""
    import nibabel as nib
    import numpy as np
    bad = []
    for c in cases:
        a, b = nib.load(C.PROJECT_ROOT / c["Image File"]), nib.load(C.PROJECT_ROOT / c["Mask File"])
        if a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-4):
            bad.append(c["Case ID"])
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()
    deadline = time.time() + args.max_seconds if args.max_seconds else None
    cfg = C.load_config()
    cases = select_cases(cfg)
    print(f"Cases selected: {len(cases)}")
    finished, copied = copy_all(cases, deadline)
    remaining = sum(1 for c in cases if not (c.get("Image MD5") and c.get("Mask MD5")))
    print(f"Files copied and verified in this run: {copied}; cases still to copy: {remaining}")
    if not finished:
        print("Time limit reached: run again to continue.")
        return
    bad = check_grids(cases)
    if bad:
        sys.exit(f"Image and mask grids differ for: {', '.join(bad)}")
    C.write_csv(C.CASES_CSV, cases, COLUMNS)
    for d in (C.SPLITS_DIR, C.NNUNET_DIR, C.RESULTS_DIR):
        C.guard_write(d).mkdir(parents=True, exist_ok=True)
    print(f"All {len(cases)} cases copied and verified; grids match; wrote {C.CASES_CSV.relative_to(C.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

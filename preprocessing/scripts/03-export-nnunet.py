"""Step 3 - Export the cases to nnU-Net: '04 - nnU-Net Inputs'.

For every case in Cases.csv (read from 01 - Cases, which is never changed):
  1. Load the image and its bleed mask.
  2. Use the scanner's rigid geometry (for tilted CTs this drops the tilt from the header, as nnU-Net would
     anyway) and turn image and mask to RAS orientation: axis flips only, no resampling, no value changes.
  3. Clip: CT to the CT window (-20..120 HU); MRI only at its 99.5th percentile inside the head (very bright
     outliers). The dark end of MRI is not clipped: blood is dark on GRE/SWI and must stay darker than tissue.
  4. Standardize: (value - mean) / standard deviation, using the head's soft tissue: CT voxels inside the
     window (no air, no bone); MRI voxels above an Otsu threshold. Brain tissue ends up near 0 on CT and MRI.
  5. Save the image (float32) and the mask (0/1) under nnU-Net's names in the Mixed dataset.

Then it writes, in 04 - nnU-Net Inputs:
  nnUNet_raw/<Mixed>/   imagesTr, labelsTr, dataset.json (all cases)
  nnUNet_raw/<CT>/      dataset.json only: points to the Mixed files of the CT cases
  nnUNet_raw/<MRI>/     dataset.json only: points to the Mixed files of the MRI cases
  splits/<dataset>/splits_final.json   our rounds for nnU-Net (fold 0 = Round 1): train and validation lists
  splits/<dataset>/test_cases.json     each round's test cases (never in splits_final.json)
  Export Log.csv, Export Report.md
and checks it all against Cases.csv and Folds.csv.

Usage:
    python 03-export-nnunet.py [--workers 2] [--max-seconds 150]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import collections
import hashlib
import json
import math
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C

EXPORT_VERSION = "2"            # change when the export method changes, so cached cases are redone
BIG_VOXELS = 50_000_000         # cases this large are exported one at a time (memory)
RAW_DIR = C.NNUNET_DIR / "nnUNet_raw"
SPLIT_DIR = C.NNUNET_DIR / "splits"
CACHE = Path(os.environ.get("ESCAPE_EXPORT_CACHE", Path(tempfile.gettempdir()) / "escape-na1-ht-export-cache.json"))
LOG_COLUMNS = ["Case ID", "Modality", "Axes Flipped", "Tilt Removed From Header", "Head Voxels", "Head Share",
               "Clip Low", "Clip High", "Mean Inside Head", "SD Inside Head", "Output Shape",
               "Output Voxel Size (mm)", "True Voxel Volume (mm3)", "Mask Voxels",
               "Image File", "Mask File", "Image MD5", "Mask MD5"]


def settings(cfg):
    p = cfg["preprocessing"]
    return {"version": EXPORT_VERSION, "orientation": p["orientation"].strip(),
            "ct_window": C.numbers(p["ct_window_hu"]), "mri_upper_percentile": float(p["mri_upper_clip_percentile"]),
            "mixed": cfg["nnunet"]["mixed"].strip()}


def otsu_threshold(values, bins=256):
    """Brightness that best splits the values into two groups (dark background vs head)."""
    import numpy as np
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist).astype(np.float64)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * centers)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[int(np.argmax(between[:-1]))])


def masked_mean_sd(x, m):
    """Mean and SD of x where m is True, slice by slice (keeps memory low for very large scans)."""
    import numpy as np
    n, s1, s2 = 0, 0.0, 0.0
    for k in range(x.shape[2]):
        v = x[:, :, k][m[:, :, k]].astype(np.float64)
        n += v.size
        s1 += float(v.sum())
        s2 += float((v * v).sum())
    mean = s1 / n
    return mean, max(s2 / n - mean * mean, 0.0) ** 0.5, n


def export_case(c, s):
    import numpy as np
    import nibabel as nib
    from nibabel import orientations as ornt
    cid = c["Case ID"]
    img, msk = nib.load(C.PROJECT_ROOT / c["Image File"]), nib.load(C.PROJECT_ROOT / c["Mask File"])
    if img.shape != msk.shape or not np.allclose(img.affine, msk.affine, atol=1e-4):
        raise ValueError(f"{cid}: image and mask grids differ")
    hdr = img.header
    sform = hdr.get_sform()
    rigid = hdr.get_qform() if int(hdr["qform_code"]) > 0 else sform
    sheared = not np.allclose(rigid, sform, atol=1e-3)
    true_voxel = abs(float(np.linalg.det(sform[:3, :3])))
    data = np.asarray(img.dataobj, dtype=np.float32)
    mask = (np.asarray(msk.dataobj) > 0).astype(np.uint8)
    n_mask = int(mask.sum())
    # 2. orientation: flips only
    tr = ornt.ornt_transform(ornt.io_orientation(rigid), ornt.axcodes2ornt(tuple(s["orientation"])))
    if [int(a) for a in tr[:, 0]] != [0, 1, 2]:
        raise ValueError(f"{cid}: axes would be permuted, not just flipped")
    flipped = "".join(n for n, f in zip("xyz", tr[:, 1]) if f < 0) or "none"
    data = np.ascontiguousarray(ornt.apply_orientation(data, tr))
    mask = np.ascontiguousarray(ornt.apply_orientation(mask, tr))
    affine = rigid @ ornt.inv_ornt_aff(tr, img.shape)
    if nib.aff2axcodes(affine) != tuple(s["orientation"]):
        raise ValueError(f"{cid}: not {s['orientation']} after reorientation")
    # 3-4. clip and standardize (in place, to keep memory low)
    if c["Modality"] == "CT":
        lo, hi = s["ct_window"]
        head = (data > lo) & (data < hi)                 # soft tissue: no air, no bone
    else:
        sample = data[::2, ::2, :].ravel()
        a, b = np.percentile(sample, [0.5, 99.5])
        head = data > otsu_threshold(np.clip(sample, a, b))
        lo, hi = None, float(np.percentile(data[head], s["mri_upper_percentile"]))
    np.clip(data, lo, hi, out=data)
    mean, sd, n_head = masked_mean_sd(data, head)
    if not (sd > 0 and math.isfinite(sd)):
        raise ValueError(f"{cid}: no spread inside the head")
    data -= mean
    data /= sd
    if not np.isfinite(data).all() or int(mask.sum()) != n_mask:
        raise ValueError(f"{cid}: export check failed")
    # 5. save under nnU-Net names
    out_img = RAW_DIR / s["mixed"] / "imagesTr" / f"{cid}_0000.nii.gz"
    out_msk = RAW_DIR / s["mixed"] / "labelsTr" / f"{cid}.nii.gz"
    for arr, path in ((data, out_img), (mask, out_msk)):
        o = nib.Nifti1Image(arr, affine)
        o.set_qform(affine, code=1)
        o.set_sform(affine, code=1)
        o.header.set_xyzt_units("mm", "sec")
        o.header["descrip"] = b"ESCAPE-NA1 HT export"
        C.guard_write(path).parent.mkdir(parents=True, exist_ok=True)
        nib.save(o, str(path))
    zooms = [float(z) for z in nib.affines.voxel_sizes(affine)]
    return {"Case ID": cid, "Modality": c["Modality"], "Axes Flipped": flipped,
            "Tilt Removed From Header": "Yes" if sheared else "No",
            "Head Voxels": n_head, "Head Share": f"{n_head / data.size:.3f}",
            "Clip Low": "none" if lo is None else f"{lo:.4g}", "Clip High": f"{hi:.4g}",
            "Mean Inside Head": f"{mean:.4g}", "SD Inside Head": f"{sd:.4g}",
            "Output Shape": "x".join(str(v) for v in data.shape),
            "Output Voxel Size (mm)": "x".join(f"{z:.4g}" for z in zooms),
            "True Voxel Volume (mm3)": f"{true_voxel:.6g}", "Mask Voxels": n_mask,
            "Image File": out_img.relative_to(C.NNUNET_DIR).as_posix(),
            "Mask File": out_msk.relative_to(C.NNUNET_DIR).as_posix(),
            "Image MD5": C.md5_file(out_img), "Mask MD5": C.md5_file(out_msk)}


def voxels(c):
    return math.prod(int(v) for v in c["Shape"].split("x"))


def fingerprint(c, s):
    return hashlib.sha256(json.dumps([s, c["Image MD5"], c["Mask MD5"]], sort_keys=True).encode()).hexdigest()


def still_valid(entry, fp):
    if not entry or entry.get("fp") != fp:
        return False
    for key in ("Image File", "Mask File"):
        p = C.NNUNET_DIR / entry["row"][key]
        if not p.exists() or [p.stat().st_size, p.stat().st_mtime_ns] != entry[key]:
            return False
    return True


def remember(cache, row, fp):
    cache[row["Case ID"]] = {"fp": fp, "row": row,
                             **{k: [(C.NNUNET_DIR / row[k]).stat().st_size, (C.NNUNET_DIR / row[k]).stat().st_mtime_ns]
                                for k in ("Image File", "Mask File")}}
    CACHE.write_text(json.dumps(cache))


def export_all(cases, s, workers, deadline):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [c for c in cases if not still_valid(cache.get(c["Case ID"]), fingerprint(c, s))]
    big = sorted((c for c in todo if voxels(c) > BIG_VOXELS), key=voxels, reverse=True)
    rest = sorted((c for c in todo if voxels(c) <= BIG_VOXELS), key=voxels, reverse=True)
    done = 0
    for c in big:                                     # very large scans: one at a time
        if deadline and time.time() > deadline:
            return cache, done
        remember(cache, export_case(c, s), fingerprint(c, s))
        done += 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running, queue = {}, list(rest)
        while queue or running:
            while queue and len(running) < workers and not (deadline and time.time() > deadline):
                c = queue.pop(0)
                running[pool.submit(export_case, c, s)] = c
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                c = running.pop(f)
                remember(cache, f.result(), fingerprint(c, s))
                done += 1
    return cache, done


def dataset_json(name, n, description, files=None):
    d = {"name": name, "description": description,
         "channel_names": {"0": "noNorm"},
         "labels": {"background": 0, "hemorrhage": 1},
         "numTraining": n, "file_ending": ".nii.gz",
         "overwrite_image_reader_writer": "SimpleITKIO"}
    if files is not None:
        d["dataset"] = files
    return d


def write_json(path, obj):
    C.write_text(path, json.dumps(obj, indent=2) + "\n")


def build_datasets_and_splits(cfg, cases, folds, rows):
    n_folds = cfg.getint("folds", "n_folds")
    names = {"Mixed": cfg["nnunet"]["mixed"].strip(), "CT": cfg["nnunet"]["ct"].strip(), "MRI": cfg["nnunet"]["mri"].strip()}
    keep = {"Mixed": ("CT", "MRI"), "CT": ("CT",), "MRI": ("MRI",)}
    mod = {c["Case ID"]: c["Modality"] for c in cases}
    summary = {}
    for model, name in names.items():
        ids = sorted(cid for cid in mod if mod[cid] in keep[model])
        if model == "Mixed":
            write_json(RAW_DIR / name / "dataset.json",
                       dataset_json(name, len(ids), "ESCAPE-NA1 haemorrhagic transformation, CT and MRI together (modality-agnostic model)"))
        else:
            files = {cid: {"images": [f"../{names['Mixed']}/imagesTr/{cid}_0000.nii.gz"],
                           "label": f"../{names['Mixed']}/labelsTr/{cid}.nii.gz"} for cid in ids}
            write_json(RAW_DIR / name / "dataset.json",
                       dataset_json(name, len(ids), f"ESCAPE-NA1 haemorrhagic transformation, {model} only (uses the {names['Mixed']} files)", files))
        splits, tests = [], []
        for k in range(1, n_folds + 1):
            role = {cid: folds[cid][f"Round {k}"] for cid in ids}
            tr = [cid for cid in ids if role[cid] == "train"]
            va = [cid for cid in ids if role[cid] == "validation"]
            te = [cid for cid in ids if role[cid] == "test"]
            assert not (set(tr) & set(va)) and not (set(te) & (set(tr) | set(va))) and len(tr) + len(va) + len(te) == len(ids)
            assert set(te) == {cid for cid in ids if folds[cid]["Fold"] == str(k)}
            splits.append({"train": tr, "val": va})
            tests.append({"round": k, "nnunet_fold": k - 1, "test": te})
        tested = collections.Counter(cid for t in tests for cid in t["test"])
        assert set(tested) == set(ids) and set(tested.values()) == {1}, f"{name}: not every case tested exactly once"
        write_json(SPLIT_DIR / name / "splits_final.json", splits)
        write_json(SPLIT_DIR / name / "test_cases.json", tests)
        summary[model] = (name, ids, splits, tests)
    return summary


def check_outputs(cases, rows, summary):
    by = {r["Case ID"]: r for r in rows}
    assert set(by) == {c["Case ID"] for c in cases}, "not every case exported"
    for c in cases:
        r = by[c["Case ID"]]
        assert int(r["Mask Voxels"]) == int(c["Bleed Voxels"]), f"{c['Case ID']}: mask voxel count changed"
        assert (C.NNUNET_DIR / r["Image File"]).exists() and (C.NNUNET_DIR / r["Mask File"]).exists()
    for model, (name, ids, _, _) in summary.items():
        d = json.loads((RAW_DIR / name / "dataset.json").read_text(encoding="utf-8"))
        assert d["numTraining"] == len(ids)
        for cid, f in d.get("dataset", {}).items():
            assert (RAW_DIR / name / f["images"][0]).resolve().exists() and (RAW_DIR / name / f["label"]).resolve().exists()
    return True


def report(cfg, s, rows, summary):
    import statistics
    n_folds = cfg.getint("folds", "n_folds")
    total = sum((C.NNUNET_DIR / r[k]).stat().st_size for r in rows for k in ("Image File", "Mask File"))
    ct = [r for r in rows if r["Modality"] == "CT"]
    mr = [r for r in rows if r["Modality"] == "MRI"]
    med = lambda rs, k: statistics.median(float(r[k]) for r in rs)
    L = ["# Export Report", "",
         "Generated by `ESCAPE-NA1 HT CODE/preprocessing/scripts/03-export-nnunet.py`. Do not edit by hand.", "",
         "## What was done to every case", "",
         f"1. Rigid scanner geometry kept; for {sum(r['Tilt Removed From Header'] == 'Yes' for r in rows)} tilted CTs the tilt was dropped from the header (nnU-Net ignores it anyway). Voxels untouched.",
         f"2. Turned to {s['orientation']}: {sum(r['Axes Flipped'] != 'none' for r in rows)} cases flipped along x, {sum(r['Axes Flipped'] == 'none' for r in rows)} already {s['orientation']}. No resampling.",
         f"3. Clipped: CT to {s['ct_window'][0]:g}..{s['ct_window'][1]:g} HU; MRI only at its {s['mri_upper_percentile']:g}th percentile inside the head (dark end kept: blood is dark on GRE/SWI).",
         "4. Standardized: (value - mean) / SD over the head's soft tissue (CT: inside the window, no air or bone; MRI: above an Otsu threshold), so brain tissue is near 0 on both.",
         "5. Saved as float32 image + 0/1 mask; every mask kept exactly its voxel count.", "",
         "Medians across cases: " + f"CT mean {med(ct, 'Mean Inside Head'):.1f} HU, SD {med(ct, 'SD Inside Head'):.1f} HU, head share {med(ct, 'Head Share'):.2f}; "
         + f"MRI head share {med(mr, 'Head Share'):.2f}.", "",
         f"Files: {2 * len(rows)} ({total / 1e9:.2f} GB). Per-case details: `Export Log.csv`.", "",
         "## Datasets", "",
         "| Model | nnU-Net dataset | Cases | Files |", "|---|---|---|---|"]
    for model, (name, ids, _, _) in summary.items():
        L.append(f"| {model} | `{name}` | {len(ids)} | " + ("its own `imagesTr`, `labelsTr`" if model == "Mixed" else f"points to the `{summary['Mixed'][0]}` files") + " |")
    L += ["", "All three use `channel_names: noNorm`, so nnU-Net does not normalize again.", "",
          "## Rounds", "",
          "nnU-Net fold *k-1* = Round *k*. `splits_final.json` lists the train and validation cases; the test cases are only in `test_cases.json`.", "",
          "| Round | nnU-Net fold | " + " | ".join(f"{m}: train / val / test" for m in summary) + " |",
          "|---|---|" + "---|" * len(summary)]
    for k in range(n_folds):
        cells = [f"{len(sp[k]['train'])} / {len(sp[k]['val'])} / {len(te[k]['test'])}" for (_, _, sp, te) in summary.values()]
        L.append(f"| {k + 1} | {k} | " + " | ".join(cells) + " |")
    L += ["", "## Checks", "",
          "- Every case exported once; mask voxel counts identical to `Cases.csv`; all values finite; orientation " + s["orientation"] + ".",
          "- Each dataset: case count matches `dataset.json`; every referenced file exists.",
          "- Each round: train, validation and test do not overlap and together hold every case; test = that round's fold in `Folds.csv`.",
          "- Every case is tested exactly once in each dataset.", "",
          "## On the cluster", "",
          "1. Copy `nnUNet_raw` and `splits` to a folder without spaces (for example `~/ensf620-ht/`).",
          "2. Set `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` to folders there.",
          "3. Run nnU-Net's planning and preprocessing for the three dataset IDs, then copy each `splits/<dataset>/splits_final.json` into `nnUNet_preprocessed/<dataset>/` before training.", ""]
    C.write_text(C.NNUNET_DIR / "Export Report.md", "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()
    deadline = time.time() + args.max_seconds if args.max_seconds else None
    cfg = C.load_config()
    s = settings(cfg)
    cases = C.read_csv(C.CASES_CSV)
    folds = {r["Case ID"]: r for r in C.read_csv(C.FOLDS_CSV)}
    if set(folds) != {c["Case ID"] for c in cases}:
        sys.exit("Cases.csv and Folds.csv list different cases")
    cache, done = export_all(cases, s, args.workers, deadline)
    left = [c["Case ID"] for c in cases if not still_valid(cache.get(c["Case ID"]), fingerprint(c, s))]
    print(f"Exported in this run: {done}; still to export: {len(left)}")
    if left:
        print("Time limit reached: run again to continue.")
        return
    rows = [cache[c["Case ID"]]["row"] for c in cases]
    C.write_csv(C.NNUNET_DIR / "Export Log.csv", rows, LOG_COLUMNS)
    summary = build_datasets_and_splits(cfg, cases, folds, rows)
    check_outputs(cases, rows, summary)
    report(cfg, s, rows, summary)
    print("All cases exported; datasets, splits and test lists written; all checks passed.")


if __name__ == "__main__":
    main()

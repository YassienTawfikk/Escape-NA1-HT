"""Known-answer tests of step 24 (studies/hospital-grouped-cv/scripts/24-setup-hospital-out.py) on a synthetic ARC folder: no patient data.

Builds a fake ~/ensf620/ESCAPE-NA1-HT with the study's preprocessed data (unpacked), improve's copy with the ResEnc L
plans, both runs' saved plans, and the hospital-out folds and split lists, then runs the setup on it in scenarios
with known answers:
  identical       improve's .npz saved again, its gt masks compressed differently (other bytes, same image), one
                  case without .npy (its .npz array is compared): passes; the links
                  lead to the right files; splits_final.json is its own byte-identical copy; setup.ok holds the
                  SHA-256; a second run changes nothing; the study's and improve's folders are untouched
  one image / one mask / one gt mask / one properties file different: stops, reports exactly 1 of that kind
  ResEnc L preprocessing settings differ; improve's plans differ from the plans its run trained with: stops (plans)
  a case missing from improve's copy: stops
  the study's data not unpacked; the CSV not matching its .sha256; split lists not made from the CSV; a link that
  points elsewhere; a different splits_final.json already in place: stops
Every stop must link nothing new, and no output may hold a Case ID (all synthetic IDs start with "SYN").

Usage (venv active: needs numpy and nibabel):   python studies/hospital-grouped-cv/tests/hospital-out-setup-tests.py
Ends with "HOSPITAL-OUT SETUP TEST PASSED" (under a minute). studies/hospital-grouped-cv/slurm/23-setup-hospital-out.sbatch runs it first.
"""
import sys
sys.dont_write_bytecode = True
import gzip
import hashlib
import importlib.util
import json
import pickle
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import nibabel as nib

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
SETUP = SCRIPTS / "24-setup-hospital-out.py"
sys.path.insert(0, str(HERE.parents[2] / "src"))
spec = importlib.util.spec_from_file_location("step23", SCRIPTS / "23-make-hospital-out-folds.py")
S23 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S23)
import common as C

DS, TRAINER = "Dataset801_HTMixed", "nnUNetTrainer_250epochs_WandB"
CASES = [f"SYNH{h}-{i:03d}" for h in range(1, 6) for i in range(1, 5)]          # 20 cases, 5 hospitals
FAILED = []


def expect(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        FAILED.append(what)


def plans(name, patch, spacing=(2.5, 0.469, 0.469)):
    return {"dataset_name": DS, "plans_name": name, "image_reader_writer": "NibabelIOWithReorient",
            "transpose_forward": [0, 1, 2], "transpose_backward": [0, 1, 2],
            "original_median_spacing_after_transp": [2.5, 0.469, 0.469],
            "foreground_intensity_properties_per_channel": {"0": {"mean": 0.25, "std": 1.0}},
            "configurations": {"3d_fullres": {
                "data_identifier": "nnUNetPlans_3d_fullres", "preprocessor_name": "DefaultPreprocessor",
                "spacing": list(spacing), "normalization_schemes": ["NoNormalization"], "use_mask_for_norm": [False],
                "resampling_fn_data": "resample_data_or_seg_to_shape", "resampling_fn_seg": "resample_data_or_seg_to_shape",
                "resampling_fn_data_kwargs": {"order": 3}, "resampling_fn_seg_kwargs": {"order": 1},
                "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
                "resampling_fn_probabilities_kwargs": {"order": 1}, "patch_size": list(patch), "batch_size": 2}}}


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def gt_bytes(seg, level):
    img = nib.Nifti1Image(seg.astype(np.uint8), np.diag([0.47, 0.47, 2.5, 1.0]))
    img.header.set_xyzt_units("mm")
    return gzip.compress(img.to_bytes(), compresslevel=level, mtime=0)


def build(root):
    """The fake ARC folder; returns nothing. Study and improve hold the same arrays."""
    rng = np.random.default_rng(0)
    study = root / "nnUNet_preprocessed" / DS
    data = study / "nnUNetPlans_3d_fullres"
    data.mkdir(parents=True)
    (study / "gt_segmentations").mkdir()
    write_json(study / "dataset.json", {"name": DS, "file_ending": ".nii.gz", "channel_names": {"0": "noNorm"},
                                        "labels": {"background": 0, "bleed": 1}, "numTraining": len(CASES)})
    write_json(study / "dataset_fingerprint.json", {"spacings": [[2.5, 0.47, 0.47]] * 3})
    write_json(study / "nnUNetPlans.json", plans("nnUNetPlans", (32, 256, 224)))
    for c in CASES:
        img = rng.normal(size=(1, 4, 8, 8)).astype(np.float32)
        seg = (rng.random((1, 4, 8, 8)) > 0.8).astype(np.int8)
        np.savez_compressed(data / f"{c}.npz", data=img, seg=seg)
        np.save(data / f"{c}.npy", img)
        np.save(data / f"{c}_seg.npy", seg)
        with open(data / f"{c}.pkl", "wb") as f:
            pickle.dump({"spacing": [2.5, 0.47, 0.47], "bbox_used_for_cropping": [[0, 4], [0, 8], [0, 8]],
                         "class_locations": {1: np.argwhere(seg[0] > 0)}}, f)
        (study / "gt_segmentations" / f"{c}.nii.gz").write_bytes(gt_bytes(seg[0], 9))
    write_json(root / "nnUNet_results" / DS / f"{TRAINER}__nnUNetPlans__3d_fullres" / "plans.json",
               plans("nnUNetPlans", (32, 256, 224)))
    # improve: a copy made later (step 11), with the ResEnc L plans
    improve = root / "improve" / "nnUNet_preprocessed" / DS
    shutil.copytree(study, improve)
    (improve / "nnUNetPlans.json").unlink()
    write_json(improve / "nnUNetResEncUNetLPlans.json", plans("nnUNetResEncUNetLPlans", (40, 320, 320)))
    write_json(root / "improve" / "nnUNet_results" / DS / f"{TRAINER}__nnUNetResEncUNetLPlans__3d_fullres" / "plans.json",
               plans("nnUNetResEncUNetLPlans", (40, 320, 320)))
    idata = improve / "nnUNetPlans_3d_fullres"
    for c in CASES:
        with np.load(data / f"{c}.npz") as z:
            np.savez_compressed(idata / f"{c}.npz", data=z["data"], seg=z["seg"])
        seg = np.load(data / f"{c}_seg.npy")
        (improve / "gt_segmentations" / f"{c}.nii.gz").write_bytes(gt_bytes(seg[0], 1))
    (idata / f"{CASES[0]}.npy").unlink()                  # improve not unpacked for one case: the .npz array is compared
    # hospital-out folds and split lists, as step 23 writes them
    fold = {c: int(c[4]) for c in CASES}
    role = {c: {k: "test" if fold[c] == k else ("validation" if c.endswith("-001") else "train") for k in range(1, 6)}
            for c in CASES}
    rows = [{"Case ID": c, "Hospital": c.split("-")[0], "Country": "Canada", "Region": "North America",
             "Modality": "CT", "Fold Group": "CT HI", "Fold": fold[c], **{f"Round {k}": role[c][k] for k in range(1, 6)}}
            for c in CASES]
    text = C.csv_text(rows, ["Case ID", "Hospital", "Country", "Region", "Modality", "Fold Group", "Fold"] +
                      [f"Round {k}" for k in range(1, 6)])
    tables = root / "hospout" / "tables"
    tables.mkdir(parents=True)
    (tables / "Hospital-Out Folds.csv").write_text(text, encoding="utf-8")
    (tables / "Hospital-Out Folds.sha256").write_text(
        hashlib.sha256(text.encode()).hexdigest() + "  Hospital-Out Folds.csv\n", encoding="utf-8")
    sp, te = S23.nnunet_splits(fold, role, 5)
    splits = root / "hospout" / "inputs" / "splits" / DS
    splits.mkdir(parents=True)
    (splits / "splits_final.json").write_text(sp, encoding="utf-8")
    (splits / "test_cases.json").write_text(te, encoding="utf-8")


def snapshot(root):
    out = {}
    for top in (root / "nnUNet_preprocessed", root / "nnUNet_results", root / "improve"):
        for p in sorted(top.rglob("*")):
            if p.is_file():
                out[str(p)] = (p.stat().st_mtime_ns, hashlib.md5(p.read_bytes()).hexdigest())
    return out


def run(root):
    r = subprocess.run([sys.executable, "-B", str(SETUP), "--root", str(root), "--workers", "2"],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def scenario(base, name, change, needle):
    """Copy the base folder, apply a change, run: must stop with needle in the output, link nothing, show no IDs."""
    root = base.parent / name.replace(" ", "-")
    shutil.copytree(base, root, symlinks=True)
    change(root)
    before = sorted(str(p) for p in (root / "hospout").rglob("*"))
    rc, out = run(root)
    after = sorted(str(p) for p in (root / "hospout").rglob("*"))
    ok = rc != 0 and "STOPPED" in out and needle in out and "SYN" not in out and before == after
    expect(ok, f"{name}: stops with '{needle}', links nothing, no IDs")
    if not ok:
        print("\n".join("        | " + x for x in out.splitlines()[-12:]))
    shutil.rmtree(root)


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base"
        build(base)

        print("Identical copies (zip bytes and gt compression differ, arrays the same):", flush=True)
        good = Path(tmp) / "good"
        shutil.copytree(base, good, symlinks=True)
        snap = snapshot(good)
        rc, out = run(good)
        expect(rc == 0 and "images: 20 identical, 0 different" in out and "gt masks: 20 identical, 0 different" in out
               and "plans and dataset files: 7 identical, 0 different" in out, "setup passes; every kind identical")
        if rc:
            print("\n".join("        | " + x for x in out.splitlines()[-15:]))
        dst = good / "hospout" / "nnUNet_preprocessed" / DS
        gS, gI = good / "nnUNet_preprocessed" / DS, good / "improve" / "nnUNet_preprocessed" / DS
        want = {"dataset.json": gS / "dataset.json", "dataset_fingerprint.json": gS / "dataset_fingerprint.json",
                "nnUNetPlans.json": gS / "nnUNetPlans.json", "nnUNetPlans_3d_fullres": gS / "nnUNetPlans_3d_fullres",
                "gt_segmentations": gS / "gt_segmentations",
                "nnUNetResEncUNetLPlans.json": gI / "nnUNetResEncUNetLPlans.json"}
        expect(all((dst / k).is_symlink() and (dst / k).resolve() == v.resolve() for k, v in want.items()),
               "links lead to the study's data and plans, and to improve's ResEnc L plans")
        sp = dst / "splits_final.json"
        expect(sp.is_file() and not sp.is_symlink() and sp.read_bytes() ==
               (good / "hospout" / "inputs" / "splits" / DS / "splits_final.json").read_bytes(),
               "splits_final.json is its own byte-identical copy")
        sha = (good / "hospout" / "tables" / "Hospital-Out Folds.sha256").read_text().split()[0]
        expect((good / "hospout" / "setup.ok").read_text().split()[0] == sha and
               (good / "hospout" / "Setup Report.md").is_file(), "setup.ok holds the folds' SHA-256; report written")
        rep = (good / "hospout" / "Setup Report.md").read_text()
        expect("SYN" not in out and "SYN" not in rep, "output and report hold no Case ID")
        rc2, out2 = run(good)
        expect(rc2 == 0 and "0 new, 7 already in place" in out2, "a second run changes nothing")
        expect(snapshot(good) == snap, "the study's and improve's folders are untouched")

        print("Differences (each must stop; option B not applied):", flush=True)
        c = CASES[3]

        def change_npy(suffix):
            def f(root):
                p = root / "improve" / "nnUNet_preprocessed" / DS / "nnUNetPlans_3d_fullres" / f"{c}{suffix}"
                a = np.load(p)
                a.flat[0] = a.flat[0] + 1
                np.save(p, a)
            return f

        def change_gt(root):
            p = root / "improve" / "nnUNet_preprocessed" / DS / "gt_segmentations" / f"{c}.nii.gz"
            seg = np.asanyarray(nib.load(str(p)).dataobj).copy()
            seg.flat[0] = 1 - seg.flat[0]
            p.write_bytes(gt_bytes(seg, 9))

        def change_pkl(root):
            p = root / "improve" / "nnUNet_preprocessed" / DS / "nnUNetPlans_3d_fullres" / f"{c}.pkl"
            props = pickle.loads(p.read_bytes())
            props["spacing"] = [2.5, 0.47, 0.48]
            p.write_bytes(pickle.dumps(props))

        def change_plans_spacing(root):
            for p in (root / "improve" / "nnUNet_preprocessed" / DS / "nnUNetResEncUNetLPlans.json",
                      root / "improve" / "nnUNet_results" / DS / f"{TRAINER}__nnUNetResEncUNetLPlans__3d_fullres" / "plans.json"):
                write_json(p, plans("nnUNetResEncUNetLPlans", (40, 320, 320), spacing=(2.5, 0.5, 0.5)))

        def change_run_plans(root):
            write_json(root / "improve" / "nnUNet_results" / DS / f"{TRAINER}__nnUNetResEncUNetLPlans__3d_fullres" / "plans.json",
                       plans("nnUNetResEncUNetLPlans", (48, 320, 320)))

        scenario(base, "one image different", change_npy(".npy"), "images: 19 identical, 1 different")
        scenario(base, "one mask different", change_npy("_seg.npy"), "masks: 19 identical, 1 different")
        scenario(base, "one gt mask different", change_gt, "gt masks: 19 identical, 1 different")
        scenario(base, "one properties file different", change_pkl, "properties: 19 identical, 1 different")
        scenario(base, "ResEnc L preprocessing different", change_plans_spacing, "differ in spacing")
        scenario(base, "improve's plans not the ones its run used", change_run_plans,
                 "nnUNetResEncUNetLPlans.json vs the plans its cross-validation trained with: differ in configurations")
        scenario(base, "case missing from improve", lambda r: (r / "improve" / "nnUNet_preprocessed" / DS /
                 "nnUNetPlans_3d_fullres" / f"{c}.pkl").unlink(), "cases missing from improve's copy: 1")
        print("Inputs and locks:", flush=True)
        scenario(base, "study data not unpacked", lambda r: (r / "nnUNet_preprocessed" / DS / "nnUNetPlans_3d_fullres" /
                 f"{c}_seg.npy").unlink(), "not complete or not unpacked")
        scenario(base, "CSV not matching its sha256", lambda r: (r / "hospout" / "tables" / "Hospital-Out Folds.csv")
                 .write_text((r / "hospout" / "tables" / "Hospital-Out Folds.csv").read_text() + "\n"), "does not match")
        scenario(base, "split lists not from the CSV", lambda r: (r / "hospout" / "inputs" / "splits" / DS /
                 "test_cases.json").write_text("[]\n"), "is not what step 23 makes")

        def wrong_link(root):
            d = root / "hospout" / "nnUNet_preprocessed" / DS
            d.mkdir(parents=True)
            (d / "nnUNetPlans_3d_fullres").symlink_to(root / "improve" / "nnUNet_preprocessed" / DS / "nnUNetPlans_3d_fullres")

        def other_splits(root):
            d = root / "hospout" / "nnUNet_preprocessed" / DS
            d.mkdir(parents=True)
            (d / "splits_final.json").write_text("[]\n")

        scenario(base, "a link pointing elsewhere", wrong_link, "points to")
        scenario(base, "a different splits_final.json in place", other_splits, "locked")

    print(f"({time.time() - t0:.0f} s)")
    if FAILED:
        sys.exit(f"HOSPITAL-OUT SETUP TEST FAILED: {len(FAILED)} check(s)")
    print("HOSPITAL-OUT SETUP TEST PASSED")


if __name__ == "__main__":
    main()

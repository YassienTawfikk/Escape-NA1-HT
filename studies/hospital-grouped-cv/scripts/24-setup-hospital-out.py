"""Step 24 - Set up the hospital-out rounds on ARC (CPU): checks, then links. Run by studies/hospital-grouped-cv/slurm/23-setup-hospital-out.sbatch.

The hospital-out trainings (step 23's folds) reuse the existing preprocessed data and plans, in their own folders, so
the study's and the earlier runs' folders are only ever read:
    hospout/inputs/splits/<Mixed>/        splits_final.json, test_cases.json   copied from the PC (03 - Splits)
    hospout/tables/                       Hospital-Out Folds.csv and .sha256   copied from the PC (03 - Splits)
    hospout/nnUNet_preprocessed/<Mixed>/  made here: links to the existing files, plus its own splits_final.json
    hospout/nnUNet_results/, predictions/, results/   made here (empty); filled by the trainings and the evaluation

Option B (decided by Yassien, 17 Nov 2026): one preprocessed root for both models, linking the STUDY's data. The
ResEnc L plans read the same data folder name (nnUNetPlans_3d_fullres) as the default plans, but ResEnc L's
cross-validation was trained on improve's own copy (made by step 11). So before anything is linked, improve's copy
is checked against the study's; if anything differs, the script stops and reports how many and which kind. It never
falls back to option A (two roots) by itself.

In order (any failure stops the script before step 5; the printed output has counts only, no Case IDs):
  1. The locked folds: the CSV's SHA-256 equals Hospital-Out Folds.sha256, and splits_final.json / test_cases.json
     are exactly what step 23 makes from that CSV (no test case in its round's training or validation).
  2. The study's data are complete and already unpacked: every case has .npz, .pkl, .npy and _seg.npy, and a ground
     truth mask. (nnU-Net trains from the .npy files and writes them only if missing; with all present, the trainings
     write nothing into the linked study folder.)
  3. Plans:
       - each plans file is the one its cross-validation run trained with (the plans.json nnU-Net saved in the run's
         model folder): the study's nnUNetPlans and improve's nnUNetResEncUNetLPlans;
       - both use the data folder nnUNetPlans_3d_fullres and the same preprocessing settings (spacing,
         normalization, resampling, transposition, intensity properties);
       - improve's dataset.json and dataset_fingerprint.json equal the study's.
  4. Data, improve's copy against the study's, for every case (MD5, in parallel):
       images  the image arrays (.npy files, which nnU-Net trains from; the .npz array if improve has no .npy)
       masks   the segmentation arrays (_seg.npy, or the .npz array) and the gt_segmentations files
       properties  the .pkl files (crop box, spacing, foreground locations used for sampling)
     Images and masks are compared as arrays (data type, shape and values), so the file format cannot cause a false
     difference; gt masks first by bytes, then, if the bytes differ, by image and affine.
  5. Links (made once; checked on every later run): in hospout/nnUNet_preprocessed/<Mixed>/
       dataset.json, dataset_fingerprint.json, nnUNetPlans.json, nnUNetPlans_3d_fullres/, gt_segmentations/
                                         -> the study's files
       nnUNetResEncUNetLPlans.json       -> improve's file
       splits_final.json                 a copy of hospout/inputs/splits/<Mixed>/splits_final.json (locked: an existing
                                         different file is refused)
  6. Writes hospout/Setup Report.md and hospout/setup.ok (the CSV's SHA-256; the training jobs refuse to start
     without it or if the folds changed since).

Usage (after 'source code/config/arc.env' and activating the venv):
    python 24-setup-hospital-out.py [--root ~/ensf620/ESCAPE-NA1-HT] [--workers 8]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import pickle
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C


def sibling(filename):
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S23 = sibling("23-make-hospital-out-folds.py")
CONFIGURATION_KEYS = ["data_identifier", "preprocessor_name", "spacing", "normalization_schemes", "use_mask_for_norm",
                      "resampling_fn_data", "resampling_fn_seg", "resampling_fn_data_kwargs",
                      "resampling_fn_seg_kwargs", "resampling_fn_probabilities", "resampling_fn_probabilities_kwargs"]
PLANS_KEYS = ["dataset_name", "image_reader_writer", "transpose_forward", "transpose_backward",
              "original_median_spacing_after_transp", "foreground_intensity_properties_per_channel"]
DATA_FOLDER = "nnUNetPlans_3d_fullres"
DEFAULT_PLANS, RESENCL_PLANS = "nnUNetPlans", "nnUNetResEncUNetLPlans"
KINDS = ["images", "masks", "gt masks", "properties"]


def stop(lines):
    sys.exit("\n".join(["STOPPED:"] + ["  " + x for x in lines]))


def say(text):
    print(text, flush=True)


# ---- hashing ---------------------------------------------------------------------------------------------------------
def md5_bytes(path, chunk=1 << 23):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def md5_array(a):
    import numpy as np
    a = np.ascontiguousarray(a)
    h = hashlib.md5(f"{a.dtype.str}|{a.shape}|".encode())
    flat = a.reshape(-1).view(np.uint8)
    step = 1 << 26
    for i in range(0, flat.size, step):
        h.update(flat[i:i + step].tobytes())
    return h.hexdigest()


def array_md5(folder, case, suffix, key):
    """MD5 of the array nnU-Net trains from: the .npy file if there, else the array inside the .npz."""
    import numpy as np
    npy = folder / f"{case}{suffix}"
    if npy.is_file():
        return md5_array(np.load(npy, mmap_mode="r"))
    with np.load(folder / f"{case}.npz") as z:
        return md5_array(z[key])


def same_object(a, b):
    import numpy as np
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_object(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same_object(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def same_gt(a, b):
    if md5_bytes(a) == md5_bytes(b):
        return True
    import nibabel as nib
    import numpy as np
    ia, ib = nib.load(str(a)), nib.load(str(b))
    return np.allclose(ia.affine, ib.affine) and np.array_equal(np.asarray(ia.dataobj), np.asarray(ib.dataobj))


def compare_case(job):
    """{kind: True if improve's copy equals the study's} for one case."""
    case, study_data, improve_data, study_gt, improve_gt, ending = job
    out = {"images": array_md5(study_data, case, ".npy", "data") == array_md5(improve_data, case, ".npy", "data"),
           "masks": array_md5(study_data, case, "_seg.npy", "seg") == array_md5(improve_data, case, "_seg.npy", "seg"),
           "gt masks": same_gt(study_gt / f"{case}{ending}", improve_gt / f"{case}{ending}")}
    a, b = study_data / f"{case}.pkl", improve_data / f"{case}.pkl"
    if md5_bytes(a) == md5_bytes(b):
        out["properties"] = True
    else:
        with open(a, "rb") as fa, open(b, "rb") as fb:
            out["properties"] = same_object(pickle.load(fa), pickle.load(fb))
    return out


# ---- steps -----------------------------------------------------------------------------------------------------------
def read_locked_folds(tables, n_folds):
    csv_path, sha_path = tables / "Hospital-Out Folds.csv", tables / "Hospital-Out Folds.sha256"
    for p in (csv_path, sha_path):
        if not p.is_file():
            stop([f"{p} not found: copy it from '03 - Splits' on the PC first"])
    text = csv_path.read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if sha_path.read_text(encoding="utf-8").split()[0] != sha:
        stop(["Hospital-Out Folds.csv does not match Hospital-Out Folds.sha256: copy both again from the PC"])
    rows = list(csv.DictReader(io.StringIO(text)))
    fold = {r["Case ID"]: int(r["Fold"]) for r in rows}
    role = {r["Case ID"]: {k: r[f"Round {k}"] for k in range(1, n_folds + 1)} for r in rows}
    if len(fold) != len(rows):
        stop(["Hospital-Out Folds.csv: a Case ID appears more than once"])
    return fold, role, sha


def check_splits(splits_dir, fold, role, n_folds):
    expected_splits, expected_tests = S23.nnunet_splits(fold, role, n_folds)
    for name, expected in (("splits_final.json", expected_splits), ("test_cases.json", expected_tests)):
        p = splits_dir / name
        if not p.is_file():
            stop([f"{p} not found: copy 'Hospital-Out nnU-Net Splits' from '03 - Splits' on the PC first"])
        if p.read_text(encoding="utf-8") != expected:
            stop([f"{p.name} is not what step 23 makes from the locked Hospital-Out Folds.csv: copy both again"])


def load_json(p):
    if not p.is_file():
        stop([f"not found: {p}"])
    return json.loads(p.read_text(encoding="utf-8"))


def check_plans(study_pre, improve_pre, study_run_plans, improve_run_plans, configuration):
    """Returns (number of plans checks, list of differences as short texts without IDs)."""
    diffs, n = [], 0
    pairs = [(f"study {DEFAULT_PLANS}.json vs the plans its cross-validation trained with",
              study_pre / f"{DEFAULT_PLANS}.json", study_run_plans),
             (f"improve {RESENCL_PLANS}.json vs the plans its cross-validation trained with",
              improve_pre / f"{RESENCL_PLANS}.json", improve_run_plans),
             ("dataset.json: improve vs study", improve_pre / "dataset.json", study_pre / "dataset.json"),
             ("dataset_fingerprint.json: improve vs study", improve_pre / "dataset_fingerprint.json",
              study_pre / "dataset_fingerprint.json")]
    for what, a, b in pairs:
        n += 1
        ja, jb = load_json(a), load_json(b)
        if ja != jb:
            keys = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
            diffs.append(f"{what}: differ in {', '.join(keys)}")
    default = load_json(study_pre / f"{DEFAULT_PLANS}.json")
    resencl = load_json(improve_pre / f"{RESENCL_PLANS}.json")
    for name, plans in ((DEFAULT_PLANS, default), (RESENCL_PLANS, resencl)):
        n += 1
        ident = plans["configurations"][configuration].get("data_identifier")
        if ident != DATA_FOLDER:
            diffs.append(f"{name}: data folder is {ident}, not {DATA_FOLDER}")
    n += 1
    cd, cr = default["configurations"][configuration], resencl["configurations"][configuration]
    keys = [k for k in CONFIGURATION_KEYS if cd.get(k) != cr.get(k)] + \
           [k for k in PLANS_KEYS if default.get(k) != resencl.get(k)]
    if keys:
        diffs.append(f"preprocessing settings of {RESENCL_PLANS} vs {DEFAULT_PLANS} differ in {', '.join(keys)}")
    return n, diffs


def make_links(ho, dst, links, splits_src, protected):
    """Makes (or checks) the links and the own splits_final.json in dst. Returns how many entries were made."""
    for p in (ho, dst.parent, dst):
        if p.is_symlink():
            stop([f"{p} is a link; the hospital-out folders must be real folders"])
    dst.mkdir(parents=True, exist_ok=True)
    real = dst.resolve()
    if any(real == q or q in real.parents for q in protected):
        stop([f"{dst} lies inside a folder that is only read"])
    expected = set(links) | {"splits_final.json"}
    other = [p.name for p in dst.iterdir() if p.name not in expected]
    if other:
        stop([f"{dst} holds {len(other)} unexpected entries: {', '.join(sorted(other))}"])
    # first check everything already there, then make what is missing (a stop never leaves a half-made folder)
    for name, target in links.items():
        p = dst / name
        if p.is_symlink():
            if Path(os.readlink(p)) != target:
                stop([f"{p} points to {os.readlink(p)}, not {target}"])
        elif p.exists():
            stop([f"{p} exists and is not a link"])
    sp = dst / "splits_final.json"
    if sp.is_symlink():
        stop([f"{sp} is a link; it must be its own file"])
    if sp.exists() and sp.read_bytes() != splits_src.read_bytes():
        stop([f"{sp} exists and differs from {splits_src}: the hospital-out rounds are locked"])
    made = 0
    for name, target in links.items():
        p = dst / name
        if not p.is_symlink():
            p.symlink_to(target, target_is_directory=target.is_dir())
            made += 1
    if not sp.exists():
        shutil.copyfile(splits_src, sp)
        made += 1
    for name, target in links.items():
        if (dst / name).resolve() != target.resolve():
            stop([f"{dst / name} does not lead to {target}"])
    return made


def main():
    ap = argparse.ArgumentParser(description="Step 24: set up the hospital-out rounds (checks, then links)")
    ap.add_argument("--root", default=os.environ.get("ENSF_ROOT") or str(Path.home() / "ensf620" / "ESCAPE-NA1-HT"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK") or 4))
    args = ap.parse_args()
    t0 = time.time()
    cfg = C.load_config()
    n_folds = cfg.getint("folds", "n_folds")
    dataset = cfg["nnunet"]["mixed"].strip()
    trainer = cfg["training"]["trainer"].strip()
    configuration = cfg["training"]["nnunet_configuration"].strip()

    root = Path(args.root).expanduser().resolve()
    ho = root / "hospout"
    study_pre, improve_pre = root / "nnUNet_preprocessed" / dataset, root / "improve" / "nnUNet_preprocessed" / dataset
    study_run_plans = root / "nnUNet_results" / dataset / f"{trainer}__{DEFAULT_PLANS}__{configuration}" / "plans.json"
    improve_run_plans = root / "improve" / "nnUNet_results" / dataset / f"{trainer}__{RESENCL_PLANS}__{configuration}" / "plans.json"
    splits_dir = ho / "inputs" / "splits" / dataset
    say(f"Hospital-out setup in {ho}  ({time.strftime('%Y-%m-%d %H:%M:%S')})")

    say("1/5 Locked folds and split lists")
    fold, role, sha = read_locked_folds(ho / "tables", n_folds)
    check_splits(splits_dir, fold, role, n_folds)
    cases = sorted(fold)
    say(f"    Hospital-Out Folds.csv SHA-256 {sha}: {len(cases)} cases in {n_folds} folds; "
        f"splits_final.json and test_cases.json match it")

    say("2/5 The study's data: complete and unpacked")
    study_data, improve_data = study_pre / DATA_FOLDER, improve_pre / DATA_FOLDER
    ending = load_json(study_pre / "dataset.json").get("file_ending", ".nii.gz")
    study_gt, improve_gt = study_pre / "gt_segmentations", improve_pre / "gt_segmentations"
    lacking = {s: sum(not (study_data / f"{c}{s}").is_file() for c in cases) for s in (".npz", ".pkl", ".npy", "_seg.npy")}
    lacking["gt mask"] = sum(not (study_gt / f"{c}{ending}").is_file() for c in cases)
    if any(lacking.values()):
        stop(["the study's data are not complete or not unpacked (cases lacking each file): " +
              ", ".join(f"{k} {v}" for k, v in lacking.items() if v),
              "nnU-Net would then write into the study's folder. Nothing linked."])
    extra = len({p.stem for p in study_data.glob("*.pkl")} - set(cases))
    say(f"    {len(cases)} cases with .npz, .pkl, .npy, _seg.npy and a ground truth mask"
        + (f" ({extra} more cases in the folder, not in the folds)" if extra else ""))

    say("3/5 Plans (option B: one root, the study's data)")
    n_plans, plan_diffs = check_plans(study_pre, improve_pre, study_run_plans, improve_run_plans, configuration)
    say(f"    {n_plans} checks, {len(plan_diffs)} different")

    say(f"4/5 improve's ResEnc L data against the study's, {len(cases)} cases ({args.workers} workers)")
    missing = sum(not (improve_data / f"{c}.pkl").is_file() or not ((improve_data / f"{c}.npy").is_file()
                  or (improve_data / f"{c}.npz").is_file()) or not (improve_gt / f"{c}{ending}").is_file()
                  for c in cases)
    different = {k: 0 for k in KINDS}
    if not missing:
        jobs = [(c, study_data, improve_data, study_gt, improve_gt, ending) for c in cases]
        with Pool(max(1, args.workers)) as pool:
            for i, out in enumerate(pool.imap(compare_case, jobs, chunksize=1), 1):
                for k in KINDS:
                    different[k] += not out[k]
                if i % 50 == 0 or i == len(jobs):
                    say(f"    {i} of {len(jobs)} cases compared ({time.time() - t0:.0f} s)")
    lines = [f"{k}: {len(cases) - different[k]} identical, {different[k]} different" for k in KINDS] + \
            [f"plans and dataset files: {n_plans - len(plan_diffs)} identical, {len(plan_diffs)} different"]
    if missing:
        lines.insert(0, f"cases missing from improve's copy: {missing}")
    for x in lines:
        say("    " + x)
    if missing or plan_diffs or any(different.values()):
        stop(["improve's ResEnc L data or plans differ from the study's (counts per kind):"] +
             ["  " + x for x in lines] + ["  " + d for d in plan_diffs] +
             ["Option B not applied: nothing linked. Not switching to option A."])

    say("5/5 Links")
    links = {"dataset.json": study_pre / "dataset.json",
             "dataset_fingerprint.json": study_pre / "dataset_fingerprint.json",
             f"{DEFAULT_PLANS}.json": study_pre / f"{DEFAULT_PLANS}.json",
             DATA_FOLDER: study_data,
             "gt_segmentations": study_gt,
             f"{RESENCL_PLANS}.json": improve_pre / f"{RESENCL_PLANS}.json"}
    links = {k: v.resolve() for k, v in links.items()}
    dst = ho / "nnUNet_preprocessed" / dataset
    protected = [p.resolve() for p in (study_pre, improve_pre, root / "nnUNet_results", root / "improve")]
    made = make_links(ho, dst, links, splits_dir / "splits_final.json", protected)
    for sub in ("nnUNet_results", "predictions", "results"):
        (ho / sub).mkdir(parents=True, exist_ok=True)
    say(f"    {made} new, {len(links) + 1 - made} already in place")

    def rel(p):
        return os.path.relpath(p, root)

    report = ["# Hospital-Out Setup Report", "",
              f"Made by `studies/hospital-grouped-cv/scripts/24-setup-hospital-out.py` on {time.strftime('%Y-%m-%d %H:%M:%S')}. Counts only.", "",
              f"- `Hospital-Out Folds.csv` SHA-256: `{sha}` ({len(cases)} cases, {n_folds} folds)",
              "- Option B: one preprocessed root for both models, linking the study's data.", "",
              "## improve's ResEnc L data against the study's", ""] + ["- " + x for x in lines] + \
             ["", "## hospout/nnUNet_preprocessed", "", "| Entry | Leads to |", "|---|---|"] + \
             [f"| `{k}` | `{rel(v)}` |" for k, v in links.items()] + \
             ["| `splits_final.json` | own copy of `hospout/inputs/splits/" + dataset + "/splits_final.json` |", ""]
    (ho / "Setup Report.md").write_text("\n".join(report), encoding="utf-8")
    (ho / "setup.ok").write_text(f"{sha}  Hospital-Out Folds.csv\n", encoding="utf-8")
    say(f"Setup report: {rel(ho / 'Setup Report.md')}; marker hospout/setup.ok ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

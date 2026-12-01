"""End-to-end test of step 21 (studies/network-comparison/scripts/21-compare-architectures.py) on synthetic data: predictions made by hand.

  make     writes the study's runs ($ENSF_STUDY_PREDICTIONS: Mixed, Mixed-repeat, Mixed-1000epochs) and the new runs
           ($ENSF_PREDICTIONS: every 250- and 1,000-epoch network except MedNeXt, left unfinished), Round 1 only;
           the study's Summary.json (bleed-size cuts); a fake model folder for Mixed-ResEncL (cost table)
  expect   reads step 14's report and prints the --expect arguments for step 21's reproduction check
  check    compares step 21's summary, report and figures with the known answers; no Case ID in any output

Kinds of prediction, from each synthetic mask:
  Mixed                 shifted one voxel along the first array axis       (study)
  Mixed-repeat          shifted one voxel along the second axis            (study)
  Mixed-1000epochs      dilated by one voxel: nothing missed               (study)
  Mixed-ResEncL         perfect                                            (+ fake cost records)
  Mixed-ResEncXL        perfect plus one invented 2 x 2 x 2 spot; the first patient: nothing predicted
  Mixed-AttentionUNet   eroded by one voxel: nothing extra
  Mixed-ResEncL1000, Mixed-AttentionUNet1000   perfect
  Mixed-ResEncXL1000    shifted one voxel along the third axis
  Mixed-MedNeXt1000BF16 absent (an unfinished run)
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "src"))
import common as C

spec = importlib.util.spec_from_file_location("ka", CODE / "src/tests/evaluation-known-answers.py")
KA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(KA)
spec = importlib.util.spec_from_file_location("step21", CODE / "studies/network-comparison/scripts/21-compare-architectures.py")
S21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S21)

STUDY_TRAINER = "nnUNetTrainer_250epochs_WandB"
LONG = "nnUNetTrainer_1000epochs_WandB"
RUNS = {   # run: (study or improve, trainer, plans, kind)
    "Mixed": ("study", STUDY_TRAINER, None, "shift0"),
    "Mixed-repeat": ("study", STUDY_TRAINER, None, "shift1"),
    "Mixed-1000epochs": ("study", LONG, None, "dilate"),
    "Mixed-ResEncL": ("improve", STUDY_TRAINER, "nnUNetResEncUNetLPlans", "same"),
    "Mixed-ResEncXL": ("improve", STUDY_TRAINER, "nnUNetResEncUNetXLPlans", "invent"),
    "Mixed-AttentionUNet": ("improve", "nnUNetTrainer_250epochs_WandB_AttentionUNet", None, "erode"),
    "Mixed-ResEncL1000": ("improve", LONG, "nnUNetResEncUNetLPlans", "same"),
    "Mixed-ResEncXL1000": ("improve", LONG, "nnUNetResEncUNetXLPlans", "shift2"),
    "Mixed-AttentionUNet1000": ("improve", "nnUNetTrainer_1000epochs_WandB_AttentionUNet", None, "same"),
}
CASE_ID = re.compile(r"\b90-\d{3}\b")      # the synthetic Case IDs


def env(var):
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set (run this through studies/network-comparison/tests/run-architecture-evaluation-test.sh)")
    return Path(value)


def shift(g, axis):
    p = np.zeros_like(g)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    src[axis], dst[axis] = slice(0, -1), slice(1, None)
    p[tuple(dst)] = g[tuple(src)]
    return p


def predict(kind, g, first):
    if kind == "same":
        return g.copy()
    if kind.startswith("shift"):
        return shift(g, int(kind[-1]))
    if kind == "dilate":
        return ndimage.binary_dilation(g, structure=S21.FACE)
    if kind == "erode":
        return ndimage.binary_erosion(g, structure=S21.FACE, border_value=0)
    if kind == "invent":
        if first:
            return np.zeros_like(g)
        p = g.copy()
        near = ndimage.binary_dilation(g, structure=np.ones((3, 3, 3), bool), iterations=2)
        for corner in [(1, 1, 1), (1, 1, -3), (1, -3, 1), (-3, 1, 1), (-3, -3, -3)]:
            sl = tuple(slice(c, c + 2) if c > 0 else slice(c, c + 2 if c + 2 < 0 else None) for c in corner)
            if not near[sl].any():
                p[sl] = True
                return p
        raise RuntimeError("no room for an invented spot")
    raise ValueError(kind)


def make():
    cfg = C.load_config()
    inputs = env("ENSF_INPUTS")
    folders = {"study": env("ENSF_STUDY_PREDICTIONS"), "improve": env("ENSF_PREDICTIONS")}
    dataset = cfg["nnunet"]["mixed"].strip()
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    test = next(t for t in json.loads((inputs / "splits" / dataset / "test_cases.json").read_text()) if t["round"] == 1)
    cases = sorted(test["test"])
    for run, (where, trainer, plans, kind) in RUNS.items():
        out = folders[where] / run / "round_1"
        out.mkdir(parents=True)
        for i, c in enumerate(cases):
            ref = nib.load(str(inputs / log[c]["Mask File"]))
            KA.save(predict(kind, np.asarray(ref.dataobj) > 0, i == 0), ref, out / f"{c}.nii.gz")
        info = {"model": "Mixed", "dataset": dataset, "round": 1, "nnunet_fold": test["nnunet_fold"],
                "trainer": trainer, "configuration": "3d_fullres", "checkpoint": "checkpoint_final.pth",
                "device": "cpu", "seconds": 2 * len(cases) if run == "Mixed-ResEncL" else 0, "cases": test["test"]}
        if plans:
            info["plans"] = plans
        (out / "cases.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    # the study's Summary.json: cuts deliberately not those of step 8, so the source can be checked
    volume = [int(r["Mask Voxels"]) * float(r["True Voxel Volume (mm3)"]) / 1000 for r in log.values()]
    cuts = [float(x) * 1.01 for x in S21.STEP8.size_cuts(volume)]
    results = env("ENSF_STUDY_RESULTS")
    results.mkdir(parents=True, exist_ok=True)
    (results / "Summary.json").write_text(json.dumps({"bleed_size_cuts_ml": cuts}) + "\n", encoding="utf-8")

    # a model folder for Mixed-ResEncL, with known costs
    import torch
    fold = (inputs.parent / "improve" / "nnUNet_results" / dataset /
            f"{STUDY_TRAINER}__nnUNetResEncUNetLPlans__3d_fullres" / f"fold_{test['nnunet_fold']}")
    fold.mkdir(parents=True)
    shared = torch.zeros(10, 10)            # listed twice, as nnU-Net's decoder.encoder.* repeats the encoder
    torch.save({"network_weights": {"a": shared, "decoder.encoder.a": shared, "b": torch.zeros(5)}},
               fold / "checkpoint_final.pth")
    (fold / "training_log_1.txt").write_text("Epoch time: 99.0 s\nEpoch time: 5.0 s\nEpoch time: 5.0 s\n"
                                             "Epoch time: 5.0 s\nPeak GPU memory during training: 12.3 GB\n")
    (fold / "training_log_2.txt").write_text("Epoch time: 77.0 s\nEpoch time: 7.0 s\nEpoch time: 7.0 s\n"
                                             "Peak GPU memory during training: 14.1 GB\n")
    (fold / "ensf_runs.jsonl").write_text(json.dumps({"gpu": "NVIDIA H100", "seconds": 3600}) + "\n" +
                                          json.dumps({"gpu": "NVIDIA H100", "seconds": 1800}) + "\n")
    print(f"Made {len(RUNS)} runs of {len(cases)} Round 1 patients; cuts {cuts[0]:.3f} and {cuts[1]:.3f} mL")


def expect(report):
    """The all-patient, CT and MRI rows of step 14's report -> step 21's --expect arguments."""
    rows = {}
    for line in Path(report).read_text(encoding="utf-8").splitlines():
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) >= 6 and cells[0] in ("All patients", "CT", "MRI") and cells[0] not in rows:
            lo, _, hi = cells[5].partition(" to ")
            rows[cells[0]] = (cells[4], lo, hi)
    if set(rows) != {"All patients", "CT", "MRI"}:
        sys.exit(f"Could not read step 14's rows from {report}")
    a = rows["All patients"]
    print(f"--expect all={a[0]},{a[1]},{a[2]} --expect CT={rows['CT'][0]} --expect MRI={rows['MRI'][0]}")


def check(mode):
    inputs = env("ENSF_INPUTS")
    out = env("ENSF_RESULTS")
    S = json.loads((out / S21.SUMMARY).read_text(encoding="utf-8"))
    log = {r["Case ID"]: r for r in C.read_csv(inputs / "Export Log.csv")}
    scored = {}
    for path in (env("ENSF_STUDY_RESULTS") / "Per-Patient Metrics.csv", out / "Per-Patient Metrics.csv"):
        for r in C.read_csv(path):
            scored.setdefault(r["Run"], {})[r["Case ID"]] = r
    failures = []

    def ok(name, cond, detail=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f": {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    def near(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) <= tol

    print(f"Step 21, {mode} epochs")
    expected_runs = [r for r in S21.RUNS_OF[mode] if r in RUNS]
    ok("finished runs", S["runs"] == expected_runs, f"{S['runs']}")
    ok("MedNeXt listed as not finished" if mode == "1000" else "nothing listed as not finished",
       list(S["unfinished"]) == (["Mixed-MedNeXt1000BF16"] if mode == "1000" else []), f"{S['unfinished']}")
    ok("sections", list(S["comparisons"]) == S21.SECTIONS_OF[mode])
    if mode == "1000":
        notdone = [c for c in S["comparisons"]["1000"] if not c["finished"]]
        ok("MedNeXt comparisons not computed (2)", len(notdone) == 2 and all(c["network"] == "Mixed-MedNeXt1000BF16"
                                                                             for c in notdone))
    cuts = json.loads((env("ENSF_STUDY_RESULTS") / "Summary.json").read_text())["bleed_size_cuts_ml"]
    ok("bleed-size cuts from the study's Summary.json", S["size_cuts"] == cuts)
    n = S["patients"]["All"]
    ok("patients: CT + MRI = all", S["patients"]["CT"] + S["patients"]["MRI"] == n and n > 0)

    for run in S["runs"]:
        m = S["models"][run]["All"]
        rows = scored[run]
        vml = {c: float(log[c]["True Voxel Volume (mm3)"]) / 1000 for c in rows}
        dice = [float(r["Dice"]) for r in rows.values()]
        fp = np.mean([(int(r["Predicted Voxels"]) - int(r["Overlap Voxels"])) * vml[c] for c, r in rows.items()])
        fn = np.mean([(int(r["Mask Voxels"]) - int(r["Overlap Voxels"])) * vml[c] for c, r in rows.items()])
        ok(f"{run}: mean Dice equals step 7's", near(m["dice"]["mean"], np.mean(dice)))
        ok(f"{run}: false-positive and false-negative volume from step 7's counts", near(m["fp_ml"]["mean"], fp)
           and near(m["fn_ml"]["mean"], fn))
        parts = sum(m[k]["mean"] for k in S21.LOST_PARTS)
        ok(f"{run}: the four lost-Dice parts add up to 1 - Dice (step 7 writes Dice to 6 decimals)",
           near(parts, 1 - m["dice"]["mean"], 1e-6))
        kind = RUNS[run][3]
        total = m["spots_total"]
        if kind == "same":
            ok(f"{run} (perfect): Dice 1, NSD 1, HD95 0, no FP/FN, all spots found, none invented",
               near(m["dice"]["mean"], 1) and near(m["nsd2"]["mean"], 1) and near(m["hd95"]["mean"], 0)
               and m["fp_ml"]["mean"] == 0 and m["fn_ml"]["mean"] == 0 and m["spots_found"]["total"] == total
               and m["invented_spots"]["total"] == 0 and near(m["precision"]["mean"], 1)
               and near(m["sensitivity"]["mean"], 1) and m["bland_altman"]["bias"] == 0)
        if kind == "invent":
            ok(f"{run}: 1 empty prediction, {n - 1} scans with one invented spot of 8 voxels",
               m["empty"]["total"] == 1 and m["invented_spots"]["total"] == n - 1 and m["any_invented"]["total"] == n - 1
               and m["hd95"]["n"] == n - 1 and m["precision"]["n"] == n - 1 and m["dice0"]["total"] == 1
               and near(m["invented_ml"]["total"], sum(8 * vml[c] for c in sorted(rows)[1:])))
            ok(f"{run}: NSD 0 for the empty prediction is included (n = {n})", m["nsd2"]["n"] == n)
        if kind == "dilate":
            ok(f"{run} (dilated): nothing missed, sensitivity 1", m["fn_ml"]["mean"] == 0
               and near(m["sensitivity"]["mean"], 1) and m["spots_found"]["total"] == total)
        if kind == "erode":
            ok(f"{run} (eroded): nothing extra, no invented spot", m["fp_ml"]["mean"] == 0
               and m["invented_spots"]["total"] == 0 and m["lost_edge_extra"]["mean"] == 0)
        if kind.startswith("shift"):
            axis = int(kind[-1])            # a one-voxel shift moves every surface voxel by one voxel step
            step = max(float(nib.load(str(inputs / log[c]["Mask File"])).header.get_zooms()[axis]) for c in rows)
            ok(f"{run} (shifted one voxel): HD95 at most one voxel step ({step:g} mm), all {n} computed",
               m["hd95"]["n"] == n and m["hd95"]["mean"] <= step + 1e-9 and m["hd95"]["mean"] > 0, f"{m['hd95']}")

    # the paired comparisons
    def comp(net, ref):
        for sec in S["comparisons"].values():
            for c in sec:
                if c["network"] == net and c["reference"] == ref:
                    return c
        return None
    c = comp("Mixed-ResEncL", "Mixed")
    r = c["metrics"]["All"]["dice"]
    d = np.mean([float(scored["Mixed-ResEncL"][x]["Dice"]) - float(scored["Mixed"][x]["Dice"]) for x in scored["Mixed"]])
    ok("ResEnc L minus default: Dice difference", near(r["mean_difference"], d) and r["n"] == n)
    ok("ResEnc L minus default: subgroup 'All patients' is the same comparison",
       c["subgroups"]["All patients"]["mean_difference"] == r["mean_difference"]
       and c["subgroups"]["All patients"]["ci_low"] == r["ci_low"])
    ok("count metric: interval of the total = n x interval of the mean", all(
        near(c["metrics"]["All"][k]["total_ci_low"], n * c["metrics"]["All"][k]["ci_low"]) for k in ("spots_found", "dice0")))
    z = S["noise_floor"]
    ok("noise floor: Mixed-repeat minus Mixed", z["network"] == "Mixed-repeat" and z["reference"] == "Mixed"
       and z["metrics"]["All"]["dice"]["n"] == n)
    if mode == "1000":
        c = comp("Mixed-ResEncXL1000", "Mixed-ResEncL1000")
        ok("1,000: XL minus L, L perfect: every Dice difference <= 0", c["metrics"]["All"]["dice"]["better"] == 0)
        c = comp("Mixed-1000epochs", "Mixed")
        ok("epoch effect of the default network present", c is not None and c["finished"])

    cost = S["cost"].get("Mixed-ResEncL")
    ok("cost of Mixed-ResEncL: 105 parameters, 1.5 h, epochs 205 s in all, 5.8 s per epoch, 14.1 peak, 2.0 s per scan, 2 jobs on H100",
       cost["parameters"] == 105 and near(cost["training_h"], 1.5) and near(cost["s_per_epoch"], 5.8)
       and near(cost["peak_gpu_gb"], 14.1) and near(cost["epoch_time_total_h"], 205 / 3600)
       and not cost["training_h_incomplete"] and near(cost["prediction_s_per_scan"], 2.0) and cost["jobs"] == 2
       and cost["gpus"] == ["NVIDIA H100"], f"{cost}")
    ok("cost: a weight tensor listed twice is counted once (105, not 205)", cost["parameters"] == 105)
    ok("cost not recorded for a run without a model folder", S["cost"]["Mixed"]["parameters"] is None)

    files = [out / S21.REPORT, out / S21.SUMMARY, out / S21.PAIRS, out / "Architecture Forest Plot.png",
             out / "Spot Detection by Size.png", out / "False Positive and False Negative Volume.png"]
    ok("every output written", all(f.is_file() and f.stat().st_size > 0 for f in files))
    report = (out / S21.REPORT).read_text(encoding="utf-8")
    for heading in ["## Runs", "## Per-model summary", "## Paired comparisons", "## Error breakdown",
                    "## Spot detection by size band", "## Subgroups", "## Deviations and gaps"]:
        ok(f"report has '{heading}'", heading in report)
    ok("report: no verdict words", not re.search(r"\b(winner|superior|significant|better than|worse than|"
                                                 r"No clear gain|Clear gain)\b", report, re.I))
    ok("report states the cuts' source", "Summary.json" in report)
    texts = [f.read_text(encoding="utf-8") for f in files[:3]]
    texts += [f.read_text(encoding="utf-8") for f in (out / "spot-reports").glob("*.md")]
    ok(f"no Case ID in the report, summary, pairs list or {len(texts) - 3} step 19 reports",
       not any(CASE_ID.search(t) for t in texts))
    print()
    if failures:
        print(f"ARCHITECTURE EVALUATION CHECK FAILED ({mode}): {len(failures)}: " + "; ".join(failures))
        sys.exit(1)
    print(f"ARCHITECTURE EVALUATION CHECK PASSED ({mode})")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "make":
        make()
    elif what == "expect":
        expect(sys.argv[2])
    elif what == "check":
        check(sys.argv[2])
    else:
        sys.exit("usage: make | expect <step 14 report> | check 250|1000")

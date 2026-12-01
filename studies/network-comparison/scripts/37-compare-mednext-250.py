"""Step 37 - MedNeXt-L k3 (bfloat16) at 250 epochs, Mixed model, Round 1 (69 test patients): the missing 250-epoch
cell of the architecture comparison (Study 1). Exploratory, internal cross-validation (Round 1 only).

Run after step 7 (src/evaluate/07-evaluate.py, unchanged) has scored improve/predictions/ into $ENSF_RESULTS;
studies/network-comparison/slurm/27-evaluate-mednext-250.sbatch does both.

Reads   $ENSF_RESULTS/Per-Patient Metrics.csv          step 7's scores of the runs in improve/predictions/
        $ENSF_STUDY_RESULTS/Per-Patient Metrics.csv    the study's nnU-Net (Mixed) and its retraining (Mixed-repeat)
Checks (the job stops if one fails):
  - Mixed-MedNeXtBF16 has all Round 1 test patients, the same ones as the study's nnU-Net;
  - reproduction on the new scores: ResEnc L at 250 epochs has mean Dice 0.714 and differs from nnU-Net by +0.015
    (90% interval +0.005 to +0.026); MedNeXt-L k3 at 1,000 epochs has mean Dice 0.699 (earlier evaluations).
Computes on the Round 1 patients:
  - per network at 250 epochs (nnU-Net, ResEnc L, ResEnc XL, Attention U-Net, MedNeXt-L k3): mean Dice +- SD (all,
    CT, MRI), Dice 0 and Dice below 0.5, precision (mean over patients with a prediction) and sensitivity; the paired
    difference from nnU-Net with its 90% percentile bootstrap interval (step 14's compare: 10,000 resamples, seed
    620, label "variant <run> vs Mixed", as step 21), better/worse counts and the Wilcoxon signed-rank p;
  - MedNeXt 1,000 minus 250 epochs, paired, same interval method;
  - the retraining noise (Mixed-repeat minus Mixed), as the yardstick;
  - Friedman test across the five networks at 250 epochs, then Wilcoxon against nnU-Net with Bonferroni (x4), as
    paper/significance/31-friedman-tests.py. Additional analysis, not pre-specified.
Writes  $ENSF_RESULTS/MedNeXt 250 Report.md and MedNeXt 250 Summary.json (summary numbers only, no Case IDs).

Usage (after 'source code/config/arc.env', the venv, ENSF_RESULTS and ENSF_STUDY_RESULTS set):
    python 37-compare-mednext-250.py
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import os
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C
import numpy as np
import pandas as pd

ROUND = 1
RUNS = [("Mixed", "nnU-Net"), ("Mixed-ResEncL", "ResEnc L"), ("Mixed-ResEncXL", "ResEnc XL"),
        ("Mixed-AttentionUNet", "Attention U-Net"), ("Mixed-MedNeXtBF16", "MedNeXt-L k3 (bfloat16)")]
NEW, OLD1000 = "Mixed-MedNeXtBF16", "Mixed-MedNeXt1000BF16"
EXPECT = {"resencl_mean": 0.714, "resencl_diff": (0.015, 0.005, 0.026), "mednext1000_mean": 0.699}


def sibling(filename):
    spec = importlib.util.spec_from_file_location("step" + filename[:2], C.step_path(filename))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


STEP14 = sibling("14-compare-variant.py")      # paired difference and bootstrap interval (step 8's functions)


def env_path(var):
    v = os.environ.get(var)
    if not v:
        sys.exit(f"{var} is not set (the job script sets it)")
    return Path(v)


def load(path, runs):
    df = pd.read_csv(path)
    df = df[df.Run.isin(runs) & (df.Round.astype(int) == ROUND)]
    out = {}
    for run, g in df.groupby("Run"):
        out[run] = {r["Case ID"]: {"dice": float(r["Dice"]), "modality": r["Modality"],
                                   "M": int(r["Mask Voxels"]), "P": int(r["Predicted Voxels"]),
                                   "O": int(r["Overlap Voxels"])} for _, r in g.iterrows()}
    return out


def describe(s, ps):
    d = np.array([s[c]["dice"] for c in ps])
    prec = [s[c]["O"] / s[c]["P"] for c in ps if s[c]["P"] > 0]
    sens = [s[c]["O"] / s[c]["M"] for c in ps]
    by = {}
    for mod in ("CT", "MRI"):
        x = np.array([s[c]["dice"] for c in ps if s[c]["modality"] == mod])
        by[mod] = {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1))}
    return {"n": len(ps), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "median": float(np.median(d)),
            "dice0": int((d == 0).sum()), "below_0_5": int((d < 0.5).sum()),
            "precision": float(np.mean(prec)), "precision_n": len(prec), "sensitivity": float(np.mean(sens)),
            "by_modality": by}


def main():
    from scipy import stats
    cfg = C.load_config()
    a = cfg["analysis"]
    st = {"resamples": int(a["bootstrap_resamples"]), "confidence": float(a["confidence"]),
          "seed": cfg.getint("analysis", "bootstrap_seed", fallback=cfg.getint("folds", "seed"))}
    new_res, study_res = env_path("ENSF_RESULTS"), env_path("ENSF_STUDY_RESULTS")
    S = load(study_res / "Per-Patient Metrics.csv", ["Mixed", "Mixed-repeat"])
    S.update(load(new_res / "Per-Patient Metrics.csv", [r for r, _ in RUNS[1:]] + [OLD1000]))
    ps = sorted(S["Mixed"])
    for run in [r for r, _ in RUNS] + [OLD1000, "Mixed-repeat"]:
        if run not in S or sorted(S[run]) != ps:
            sys.exit(f"{run}: Round {ROUND} patients missing or different from the study's nnU-Net; stopping")

    # reproduction checks on the new scores
    rl = STEP14.compare(S["Mixed-ResEncL"], S["Mixed"], ps, "variant Mixed-ResEncL vs Mixed", st)
    got = {"resencl_mean": round(rl["variant"], 3),
           "resencl_diff": (round(rl["difference"], 3), round(rl["ci_low"], 3), round(rl["ci_high"], 3)),
           "mednext1000_mean": round(float(np.mean([S[OLD1000][c]["dice"] for c in ps])), 3)}
    if got != EXPECT:
        sys.exit(f"REPRODUCTION CHECK FAILED: expected {EXPECT}, got {got}; stopping")
    print(f"Reproduction check passed: {got}")

    out = {"round": ROUND, "patients": len(ps), "settings": st, "networks": {}, "vs_nnunet": {}}
    for run, name in RUNS:
        out["networks"][run] = {"name": name, **describe(S[run], ps)}
    for run, name in RUNS[1:]:
        r = STEP14.compare(S[run], S["Mixed"], ps, f"variant {run} vs Mixed", st)
        diff = np.array([S[run][c]["dice"] - S["Mixed"][c]["dice"] for c in ps])
        r["wilcoxon_p"] = float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        r["bonferroni_p"] = min(1.0, 4 * r["wilcoxon_p"])
        for mod in ("CT", "MRI"):
            pm = [c for c in ps if S["Mixed"][c]["modality"] == mod]
            m = STEP14.compare(S[run], S["Mixed"], pm, f"variant {run} vs Mixed, {mod}", st)
            r[mod] = {k: m[k] for k in ("patients", "difference", "ci_low", "ci_high")}
        out["vs_nnunet"][run] = r
    e = STEP14.compare(S[OLD1000], S[NEW], ps, f"variant {OLD1000} vs {NEW}", st)
    out["mednext_1000_minus_250"] = e
    out["retraining_noise"] = STEP14.compare(S["Mixed-repeat"], S["Mixed"], ps, "repeat Mixed-repeat vs Mixed", st)
    mat = np.array([[S[r][c]["dice"] for r, _ in RUNS] for c in ps])
    fr = stats.friedmanchisquare(*mat.T)
    ranks = np.apply_along_axis(lambda x: stats.rankdata(-x), 1, mat).mean(axis=0)
    out["friedman"] = {"chi2": float(fr.statistic), "df": len(RUNS) - 1, "p": float(fr.pvalue),
                       "kendall_w": float(fr.statistic / (len(ps) * (len(RUNS) - 1))),
                       "mean_rank": {r: float(k) for (r, _), k in zip(RUNS, ranks)}}

    f3 = lambda x: f"{x:.3f}"
    sg = lambda x: f"{x:+.3f}"
    pv = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
    L = ["# MedNeXt-L k3 at 250 epochs (Round 1)", "",
         f"Mixed model, Round {ROUND} test patients ({len(ps)}: "
         f"{out['networks']['Mixed']['by_modality']['CT']['n']} CT, {out['networks']['Mixed']['by_modality']['MRI']['n']} MRI). "
         "Every network trained for 250 epochs on the same Round 1 training patients; nnU-Net is the study's model. "
         "Exploratory. Summary numbers only (no Case IDs). Made by studies/network-comparison/scripts/37-compare-mednext-250.py.", "",
         f"Reproduction check passed: ResEnc L {got['resencl_mean']}, difference {sg(got['resencl_diff'][0])} "
         f"({sg(got['resencl_diff'][1])} to {sg(got['resencl_diff'][2])}); MedNeXt at 1,000 epochs {got['mednext1000_mean']}.", "",
         "| Network (250 epochs) | Mean Dice +- SD | CT +- SD | MRI +- SD | Difference from nnU-Net (90% interval) | "
         "Better / worse | Precision | Sensitivity | Dice 0 | Dice < 0.5 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for run, name in RUNS:
        n = out["networks"][run]; ct, mr = n["by_modality"]["CT"], n["by_modality"]["MRI"]
        if run == "Mixed":
            dtxt, bw = "reference", ""
        else:
            v = out["vs_nnunet"][run]; dtxt = f"{sg(v['difference'])} ({sg(v['ci_low'])} to {sg(v['ci_high'])})"
            bw = f"{v['better']} / {v['worse']}"
        L.append(f"| {name} | {f3(n['mean'])} +- {f3(n['sd'])} | {f3(ct['mean'])} +- {f3(ct['sd'])} | "
                 f"{f3(mr['mean'])} +- {f3(mr['sd'])} | {dtxt} | {bw} | {f3(n['precision'])} | {f3(n['sensitivity'])} | "
                 f"{n['dice0']} | {n['below_0_5']} |")
    L += ["", "Difference by modality (network minus nnU-Net, 90% interval):", ""]
    for run, name in RUNS[1:]:
        v = out["vs_nnunet"][run]
        L.append(f"- {name}: CT {sg(v['CT']['difference'])} ({sg(v['CT']['ci_low'])} to {sg(v['CT']['ci_high'])}); "
                 f"MRI {sg(v['MRI']['difference'])} ({sg(v['MRI']['ci_low'])} to {sg(v['MRI']['ci_high'])})")
    nz = out["retraining_noise"]
    L += ["", f"Retraining noise (nnU-Net retrained, new random start, 250 epochs): {sg(nz['difference'])} "
          f"({sg(nz['ci_low'])} to {sg(nz['ci_high'])}).", "",
          f"MedNeXt-L k3, 1,000 minus 250 epochs: {f3(e['study'])} -> {f3(e['variant'])}, {sg(e['difference'])} "
          f"({sg(e['ci_low'])} to {sg(e['ci_high'])}), better / worse {e['better']} / {e['worse']}.", "",
          "## Additional analysis: Friedman test and Wilcoxon post hoc (not pre-specified)", "",
          f"Friedman across the five networks at 250 epochs: chi2 = {out['friedman']['chi2']:.2f}, "
          f"df = {out['friedman']['df']}, p = {pv(out['friedman']['p'])}; Kendall's W = {out['friedman']['kendall_w']:.3f}.", "",
          "| Network vs nnU-Net | Wilcoxon p | Bonferroni p (x4) | Mean rank (1 = best) |", "|---|---|---|---|"]
    for run, name in RUNS[1:]:
        v = out["vs_nnunet"][run]
        L.append(f"| {name} | {pv(v['wilcoxon_p'])} | {pv(v['bonferroni_p'])} | {out['friedman']['mean_rank'][run]:.2f} |")
    L += [f"| nnU-Net (reference) | | | {out['friedman']['mean_rank']['Mixed']:.2f} |", "",
          "Intervals: paired percentile bootstrap over patients, "
          f"{st['resamples']:,} resamples, seed {st['seed']}, one random stream per comparison (step 8's method). "
          "Precision: overlap / predicted voxels, mean over patients with a prediction; sensitivity: overlap / "
          "reference voxels. MedNeXt runs in bfloat16 (the other networks in fp16), AdamW as published."]
    (new_res / "MedNeXt 250 Report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (new_res / "MedNeXt 250 Summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(L))
    print(f"\nWrote {new_res / 'MedNeXt 250 Report.md'} and MedNeXt 250 Summary.json")


if __name__ == "__main__":
    main()

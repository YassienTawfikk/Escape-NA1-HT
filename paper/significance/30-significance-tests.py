"""Step 30 - Wilcoxon signed-rank tests for Studies 1-3 (office PC; reads only; additional analysis, not pre-specified).

The study's pre-specified analysis is the 90% bootstrap CI against the +/-0.05 equivalence margin (config/study.ini,
step 8). This step adds Wilcoxon signed-rank p-values on the same per-patient paired differences:

  Study 1  Mixed vs CT-only (CT patients) and Mixed vs MRI-only (MRI patients), default nnU-Net, 250 epochs, 5 rounds.
           Also an equivalence p-value from two one-sided Wilcoxon tests against +/-0.05.     Holm across the 2.
  Study 2  ResEnc L, ResEnc XL, Attention U-Net, MedNeXt-L k3 vs nnU-Net, 1000 epochs, Round 1 (69).
                                                                                             Holm across the 4.
  Study 3  ResEnc L vs nnU-Net, 250 epochs, 5 rounds. Main: all 344 patients, and Rounds 2-5 (the fair test; ResEnc L
           was chosen on Round 1); no correction. Secondary (one family, Holm): CT, MRI, each HT type with at least
           10 patients, precision and sensitivity.

Every row: difference = second model minus the reference, per patient. Reported: mean difference with its 90%
percentile bootstrap CI (10,000 resamples, seed 620 with one stream per row, np.random.default_rng([620, crc32(row)])),
median difference, patients better / worse / tied, the two-sided Wilcoxon p (scipy, zero differences dropped), and the
Holm-adjusted p within the row's family.

Reads (office PC): 05 - Results/Per-Patient Metrics.csv, 02 - Tables/Cases.csv,
  05 - Results/Error Analysis/Mixed Model Results by Patient.csv (step 16; nnU-Net 1000-epoch Dice),
  05 - Results/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv (ResEnc L and the other networks)
Writes 05 - Results/Significance Tests/Significance Tests.csv and Significance Tests.md (summary numbers only).
Needs scipy.

Usage:
    python 30-significance-tests.py
"""
import sys
sys.dont_write_bytecode = True
import os
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C

OUT_DIR = C.RESULTS_DIR / "Significance Tests"
OTHER = C.RESULTS_DIR / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv"
TABLE = C.RESULTS_DIR / "Error Analysis" / "Mixed Model Results by Patient.csv"
MARGIN, B, ALPHA, MIN_N = 0.05, 10000, 0.05, 10
NETWORKS_1000 = [("ResEnc L", "Mixed-ResEncL1000"), ("ResEnc XL", "Mixed-ResEncXL1000"),
                 ("Attention U-Net", "Mixed-AttentionUNet1000"), ("MedNeXt-L k3", "Mixed-MedNeXt1000BF16")]


def main():
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    def boot_ci(x, label):
        rng = np.random.default_rng([620, zlib.crc32(label.encode())])
        means = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
        return np.percentile(means, [5, 95])

    def wp(x, alternative="two-sided"):
        x = x[x != 0]
        return float(wilcoxon(x, zero_method="wilcox", alternative=alternative).pvalue) if len(x) else float("nan")

    rows = []

    def test(study, family, comparison, patients, ref, new, ref_name, new_name, equivalence=False):
        ref, new = np.asarray(ref, float), np.asarray(new, float)
        ok = ~(np.isnan(ref) | np.isnan(new))
        ref, new = ref[ok], new[ok]
        d = new - ref
        lo, hi = boot_ci(d, f"{study} | {comparison}")
        r = {"Study": study, "Family": family, "Comparison": comparison, "Patients": patients if ok.all() else
             f"{patients} ({int(ok.sum())} with a value)", "n": int(ok.sum()),
             "Reference": ref_name, "Compared": new_name, "Reference Mean": ref.mean(), "Compared Mean": new.mean(),
             "Mean Difference": d.mean(), "90% CI Low": lo, "90% CI High": hi, "Median Difference": float(np.median(d)),
             "Better": int((d > 0).sum()), "Worse": int((d < 0).sum()), "Tied": int((d == 0).sum()),
             "Wilcoxon p": wp(d)}
        if equivalence:   # two one-sided Wilcoxon tests against the +/-margin
            r["Equivalence p (TOST Wilcoxon)"] = max(wp(d + MARGIN, "greater"), wp(d - MARGIN, "less"))
        rows.append(r)

    cases = C.read_csv(C.CASES_CSV)
    cases = pd.DataFrame(cases)[["Case ID", "Bleed Type", "Modality"]]
    m = pd.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv")
    o = pd.read_csv(OTHER)
    t16 = pd.read_csv(TABLE)
    run = lambda df, name: df[df.Run == name].set_index("Case ID")

    # ---- Study 1 ----
    mixed = run(m, "Mixed")
    for mod in ("CT", "MRI"):
        spec = run(m, mod)
        ids = spec.index
        if len(ids) != {"CT": 203, "MRI": 141}[mod]:
            sys.exit(f"Study 1: unexpected number of {mod} patients")
        test("1", "Study 1 (Holm, 2)", f"Mixed vs {mod}-only, {mod} patients", f"{len(ids)} {mod}",
             spec.loc[ids, "Dice"], mixed.loc[ids, "Dice"], f"{mod}-only", "Mixed", equivalence=True)

    # ---- Study 2 ----
    base = t16.set_index("Case ID")["Mixed 1000 Epochs Dice (Round 1)"].dropna()
    if len(base) != 69:
        sys.exit("Study 2: expected 69 Round 1 patients with a 1000-epoch nnU-Net Dice")
    for name, rn in NETWORKS_1000:
        net = run(o, rn)
        ids = base.index
        if not set(ids) <= set(net.index):
            sys.exit(f"Study 2: {name} is missing Round 1 patients")
        test("2", "Study 2 (Holm, 4)", f"{name} vs nnU-Net, 1000 epochs, Round 1", "69 (40 CT / 29 MRI)",
             base.loc[ids], net.loc[ids, "Dice"], "nnU-Net", name)

    # ---- Study 3 ----
    a, b = run(m, "Mixed"), run(o, "Mixed-ResEncL")
    if len(a) != 344 or len(b) != 344 or set(a.index) != set(b.index):
        sys.exit("Study 3: expected the same 344 patients for both models")
    ids = a.index
    d = pd.DataFrame({"D": a.loc[ids, "Dice"], "R": b.loc[ids, "Dice"], "Round": a.loc[ids, "Round"],
                      "Modality": a.loc[ids, "Modality"]}, index=ids)
    d = d.join(cases.set_index("Case ID")["Bleed Type"])
    d["Type"] = d["Bleed Type"].replace({"rPH-1": "rPH", "rPH-2": "rPH"})
    for lbl in ("D", "R"):
        src = a if lbl == "D" else b
        M, P, O = (src.loc[ids, k].astype(float) for k in ("Mask Voxels", "Predicted Voxels", "Overlap Voxels"))
        d[f"prec_{lbl}"] = np.where(P > 0, O / P.where(P > 0, 1), np.nan)
        d[f"sens_{lbl}"] = np.where(M > 0, O / M.where(M > 0, 1), np.nan)
    main = "Study 3 main (no correction)"
    test("3", main, "ResEnc L vs nnU-Net, all 5 rounds", "344 (203 CT / 141 MRI)", d.D, d.R, "nnU-Net", "ResEnc L")
    g = d[d.Round != 1]
    test("3", main, "ResEnc L vs nnU-Net, Rounds 2-5", f"{len(g)}", g.D, g.R, "nnU-Net", "ResEnc L")
    sec = "Study 3 secondary (Holm)"
    for mod in ("CT", "MRI"):
        g = d[d.Modality == mod]
        test("3", sec, f"ResEnc L vs nnU-Net, {mod} patients", f"{len(g)}", g.D, g.R, "nnU-Net", "ResEnc L")
    for tp in ["HI-1", "HI-2", "PH-1", "PH-2", "Non-parenchymal", "rPH", "Not recorded"]:
        g = d[d.Type == tp]
        if len(g) >= MIN_N:
            test("3", sec, f"ResEnc L vs nnU-Net, {tp}", f"{len(g)}", g.D, g.R, "nnU-Net", "ResEnc L")
        else:
            rows.append({"Study": "3", "Family": "not tested", "Comparison": f"ResEnc L vs nnU-Net, {tp}",
                         "Patients": f"{len(g)}", "n": len(g), "Reference Mean": g.D.mean(), "Compared Mean": g.R.mean(),
                         "Mean Difference": (g.R - g.D).mean(), "Note": f"fewer than {MIN_N} patients; not tested"})
    test("3", sec, "ResEnc L vs nnU-Net, precision", "344", d.prec_D, d.prec_R, "nnU-Net", "ResEnc L")
    test("3", sec, "ResEnc L vs nnU-Net, sensitivity", "344", d.sens_D, d.sens_R, "nnU-Net", "ResEnc L")

    # ---- Holm within each family ----
    res = pd.DataFrame(rows)
    res["Holm p"] = np.nan
    for fam, idx in res.groupby("Family").groups.items():
        if "Holm" not in fam:
            continue
        p = res.loc[idx, "Wilcoxon p"].astype(float)
        order = p.sort_values().index
        adj, running = {}, 0.0
        for k, i in enumerate(order):
            running = max(running, min(1.0, (len(p) - k) * p[i]))
            adj[i] = running
        res.loc[list(adj), "Holm p"] = pd.Series(adj)
    res["Significant (p < 0.05)"] = np.where(res["Holm p"].notna(), res["Holm p"] < ALPHA,
                                             np.where(res["Wilcoxon p"].notna(), res["Wilcoxon p"] < ALPHA, None))
    os.makedirs(OUT_DIR, exist_ok=True)
    res.to_csv(OUT_DIR / "Significance Tests.csv", index=False, float_format="%.6g")

    def fmt_p(p):
        return "" if pd.isna(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")
    lines = ["# Significance Tests (Studies 1-3)", "",
             "Additional analysis, not pre-specified. Wilcoxon signed-rank, two-sided, on per-patient paired differences "
             "(compared minus reference), zero differences dropped. Mean difference with 90% percentile bootstrap CI "
             "(10,000 resamples, seed 620). Holm correction within each family. Written by paper/significance/30-significance-tests.py.",
             "", "| Study | Comparison | n | Mean difference (90% CI) | Median | Better / worse / tied | Wilcoxon p | Holm p |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        if r["Family"] == "not tested":
            lines.append(f"| {r['Study']} | {r['Comparison']} | {r['n']} | {r['Mean Difference']:+.3f} | | | not tested (n < {MIN_N}) | |")
            continue
        lines.append(f"| {r['Study']} | {r['Comparison']} | {r['n']} | {r['Mean Difference']:+.3f} "
                     f"({r['90% CI Low']:+.3f} to {r['90% CI High']:+.3f}) | {r['Median Difference']:+.3f} | "
                     f"{int(r['Better'])} / {int(r['Worse'])} / {int(r['Tied'])} | {fmt_p(r['Wilcoxon p'])} | {fmt_p(r['Holm p'])} |")
    eq = res[res.get("Equivalence p (TOST Wilcoxon)", pd.Series(dtype=float)).notna()] if "Equivalence p (TOST Wilcoxon)" in res else []
    if len(eq):
        lines += ["", "Study 1, equivalence at +/-0.05 from two one-sided Wilcoxon tests (p < 0.05 = equivalent):", ""]
        for _, r in eq.iterrows():
            lines.append(f"- {r['Comparison']}: p = {fmt_p(r['Equivalence p (TOST Wilcoxon)'])}")
    (OUT_DIR / "Significance Tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

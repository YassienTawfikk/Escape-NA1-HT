"""Step 31 - Friedman test with Wilcoxon post hoc and Bonferroni correction (office PC; reads only).

Additional analysis, not pre-specified (requested by Roberto Souza, 22 Nov 2026).

Study 1 (networks at 1000 epochs, Round 1, 69 patients): Friedman test across the 5 networks (nnU-Net, ResEnc L,
  ResEnc XL, Attention U-Net, MedNeXt-L k3) on per-patient Dice, with Kendall's W and mean ranks. Post hoc: Wilcoxon
  signed-rank of each network against nnU-Net (4 tests, Bonferroni x4), and all 10 pairs (Bonferroni x10).
Study 2 (ResEnc L vs nnU-Net, 250 epochs, 5 rounds): only two models, so Friedman does not apply (with 2 related
  groups it reduces to a sign test); the Wilcoxon signed-rank test is the direct test. Per round (5 tests, Bonferroni
  x5), all 344 patients (one test), and the secondary family (CT, MRI, HT types with >= 10 patients, precision,
  sensitivity: Bonferroni x9).

Wilcoxon: two-sided, zero differences dropped (scipy). Difference = second model minus the first, per patient.

Reads (office PC): 05 - Results/Per-Patient Metrics.csv, 02 - Tables/Cases.csv,
  05 - Results/Error Analysis/Mixed Model Results by Patient.csv (nnU-Net 1000-epoch Dice, step 16),
  05 - Results/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv
Writes 05 - Results/Significance Tests/Friedman and Bonferroni.csv and .md (summary numbers only). Needs scipy.

Usage:
    python 31-friedman-tests.py
"""
import sys
sys.dont_write_bytecode = True
import itertools
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C

OUT_DIR = C.RESULTS_DIR / "Significance Tests"
OTHER = C.RESULTS_DIR / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv"
TABLE = C.RESULTS_DIR / "Error Analysis" / "Mixed Model Results by Patient.csv"
NETS = [("ResEnc L", "Mixed-ResEncL1000"), ("ResEnc XL", "Mixed-ResEncXL1000"),
        ("Attention U-Net", "Mixed-AttentionUNet1000"), ("MedNeXt-L k3", "Mixed-MedNeXt1000BF16")]
MIN_N = 10


def main():
    import numpy as np
    import pandas as pd
    from scipy.stats import friedmanchisquare, wilcoxon, rankdata

    def wp(x):
        x = np.asarray(x, float); x = x[x != 0]
        return float(wilcoxon(x, zero_method="wilcox").pvalue)

    rows, lines = [], []
    fmt = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"

    # ---- Study 1: Friedman across 5 networks ----
    m = pd.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv")
    o = pd.read_csv(OTHER)
    base = pd.read_csv(TABLE).set_index("Case ID")["Mixed 1000 Epochs Dice (Round 1)"].dropna()
    if len(base) != 69:
        sys.exit("Study 1: expected 69 Round 1 patients")
    D = pd.DataFrame({"nnU-Net": base})
    for name, rn in NETS:
        D[name] = o[o.Run == rn].set_index("Case ID")["Dice"].reindex(D.index)
    if D.isna().any().any():
        sys.exit("Study 1: a network is missing Round 1 patients")
    chi2, p_f = friedmanchisquare(*[D[c].values for c in D.columns])
    n, k = D.shape
    W = chi2 / (n * (k - 1))
    ranks = np.apply_along_axis(lambda r: rankdata(-r), 1, D.values).mean(0)   # rank 1 = best Dice
    lines += ["# Friedman test with Wilcoxon post hoc and Bonferroni correction", "",
              "Additional analysis, not pre-specified. Written by paper/significance/31-friedman-tests.py.", "",
              "## Study 1: networks at 1,000 epochs (Round 1, 69 patients)", "",
              f"Friedman test across the 5 networks: chi-square = {chi2:.2f}, df = {k - 1}, p = {fmt(p_f)}; "
              f"Kendall's W = {W:.3f}.", "",
              "| Network | Mean Dice | Mean rank (1 = best) |", "|---|---|---|"]
    for c, r in zip(D.columns, ranks):
        lines.append(f"| {c} | {D[c].mean():.3f} | {r:.2f} |")
    rows.append({"Study": "1", "Test": "Friedman, 5 networks", "n": n, "Statistic": chi2, "df": k - 1, "p": p_f,
                 "Kendall W": W})
    lines += ["", "Post hoc Wilcoxon signed-rank, each network vs nnU-Net (Bonferroni x4):", "",
              "| Comparison | Mean difference | Better / worse | Wilcoxon p | Bonferroni p |", "|---|---|---|---|---|"]
    for name, _ in NETS:
        d = D[name] - D["nnU-Net"]; p = wp(d)
        rows.append({"Study": "1", "Test": f"{name} vs nnU-Net (post hoc)", "n": n, "Mean Difference": d.mean(),
                     "p": p, "Bonferroni p": min(1, 4 * p)})
        lines.append(f"| {name} vs nnU-Net | {d.mean():+.3f} | {(d > 0).sum()} / {(d < 0).sum()} | {fmt(p)} | {fmt(min(1, 4 * p))} |")
    lines += ["", "All 10 pairs (Bonferroni x10):", "", "| Pair | Mean difference | Wilcoxon p | Bonferroni p |",
              "|---|---|---|---|"]
    for a, b in itertools.combinations(D.columns, 2):
        d = D[b] - D[a]; p = wp(d)
        rows.append({"Study": "1", "Test": f"{b} vs {a} (all pairs)", "n": n, "Mean Difference": d.mean(), "p": p,
                     "Bonferroni p": min(1, 10 * p)})
        lines.append(f"| {b} vs {a} | {d.mean():+.3f} | {fmt(p)} | {fmt(min(1, 10 * p))} |")

    # ---- Study 2: ResEnc L vs nnU-Net, Wilcoxon with Bonferroni ----
    a = m[m.Run == "Mixed"].set_index("Case ID"); b = o[o.Run == "Mixed-ResEncL"].set_index("Case ID")
    if len(a) != 344 or set(a.index) != set(b.index):
        sys.exit("Study 2: expected the same 344 patients")
    ids = a.index
    cases = pd.DataFrame(C.read_csv(C.CASES_CSV)).set_index("Case ID")
    d2 = pd.DataFrame({"D": a.loc[ids, "Dice"], "R": b.loc[ids, "Dice"], "Round": a.loc[ids, "Round"],
                       "Modality": a.loc[ids, "Modality"]}, index=ids)
    d2["Type"] = cases.loc[ids, "Bleed Type"].replace({"rPH-1": "rPH", "rPH-2": "rPH"})
    for lbl, src in (("D", a), ("R", b)):
        M, P, O = (src.loc[ids, k_].astype(float) for k_ in ("Mask Voxels", "Predicted Voxels", "Overlap Voxels"))
        d2[f"prec_{lbl}"] = np.where(P > 0, O / P.where(P > 0, 1), np.nan)
        d2[f"sens_{lbl}"] = np.where(M > 0, O / M.where(M > 0, 1), np.nan)
    lines += ["", "## Study 2: ResEnc L vs nnU-Net, 250 epochs, 5 rounds", "",
              "Two models only: the Friedman test does not apply (with two related groups it reduces to a sign test); "
              "the Wilcoxon signed-rank test is the direct test.", "",
              "| Round | n | Mean difference | Better / worse / tied | Wilcoxon p | Bonferroni p (x5) |", "|---|---|---|---|---|---|"]
    for r_, g in d2.groupby("Round"):
        dd = g.R - g.D; p = wp(dd)
        rows.append({"Study": "2", "Test": f"Round {r_}", "n": len(g), "Mean Difference": dd.mean(), "p": p,
                     "Bonferroni p": min(1, 5 * p)})
        lines.append(f"| {r_} | {len(g)} | {dd.mean():+.3f} | {(dd > 0).sum()} / {(dd < 0).sum()} / {(dd == 0).sum()} | {fmt(p)} | {fmt(min(1, 5 * p))} |")
    dd = d2.R - d2.D; p = wp(dd)
    rows.append({"Study": "2", "Test": "All 344", "n": 344, "Mean Difference": dd.mean(), "p": p})
    lines.append(f"| All 344 | 344 | {dd.mean():+.3f} | {(dd > 0).sum()} / {(dd < 0).sum()} / {(dd == 0).sum()} | {fmt(p)} | — (one test) |")
    fam = []
    for mod in ("CT", "MRI"):
        g = d2[d2.Modality == mod]; fam.append((f"{mod} patients", g.R - g.D))
    for tp in ["HI-1", "HI-2", "PH-1", "PH-2", "Non-parenchymal"]:
        g = d2[d2.Type == tp]
        if len(g) >= MIN_N:
            fam.append((tp, g.R - g.D))
    fam.append(("Precision", (d2.prec_R - d2.prec_D).dropna()))
    fam.append(("Sensitivity", (d2.sens_R - d2.sens_D).dropna()))
    lines += ["", f"Secondary (Bonferroni x{len(fam)}):", "",
              "| Comparison | n | Mean difference | Wilcoxon p | Bonferroni p |", "|---|---|---|---|---|"]
    for name, dd in fam:
        p = wp(dd)
        rows.append({"Study": "2", "Test": f"Secondary: {name}", "n": len(dd), "Mean Difference": dd.mean(), "p": p,
                     "Bonferroni p": min(1, len(fam) * p)})
        lines.append(f"| {name} | {len(dd)} | {dd.mean():+.3f} | {fmt(p)} | {fmt(min(1, len(fam) * p))} |")

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "Friedman and Bonferroni.csv", index=False, float_format="%.6g")
    (OUT_DIR / "Friedman and Bonferroni.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

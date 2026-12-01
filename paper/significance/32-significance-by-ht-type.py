"""Step 32 - Friedman / Wilcoxon / Bonferroni by HT type (office PC; reads only; additional analysis, not pre-specified).

Study 1 (networks at 1000 epochs, Round 1): within each HT type with at least 10 Round 1 patients, a Friedman test
  across the 5 networks; post hoc Wilcoxon of each network vs nnU-Net (Bonferroni x4 within the type). Friedman
  p-values across the HT types are Bonferroni-corrected for the number of types tested.
Study 2 (ResEnc L vs nnU-Net, 250 epochs, all 5 rounds): within each HT type with at least 10 patients, the Wilcoxon
  signed-rank test (two models, so no Friedman), Bonferroni across the HT types tested.

Reads the same files as step 31. Writes 05 - Results/Significance Tests/By HT Type.md (summary numbers only).

Usage:
    python 32-significance-by-ht-type.py
"""
import sys
sys.dont_write_bytecode = True
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # common.py
import common as C

OUT_DIR = C.RESULTS_DIR / "Significance Tests"
OTHER = C.RESULTS_DIR / "Improvement Checks" / "ResEnc L Five Rounds" / "Per-Patient Metrics.csv"
TABLE = C.RESULTS_DIR / "Error Analysis" / "Mixed Model Results by Patient.csv"
NETS = [("ResEnc L", "Mixed-ResEncL1000"), ("ResEnc XL", "Mixed-ResEncXL1000"),
        ("Attention U-Net", "Mixed-AttentionUNet1000"), ("MedNeXt-L k3", "Mixed-MedNeXt1000BF16")]
TYPES = ["HI-1", "HI-2", "PH-1", "PH-2", "Non-parenchymal", "rPH", "Not recorded"]
MIN_N = 10


def main():
    import numpy as np
    import pandas as pd
    from scipy.stats import friedmanchisquare, wilcoxon

    def wp(x):
        x = np.asarray(x, float); x = x[x != 0]
        return float(wilcoxon(x, zero_method="wilcox").pvalue)
    fmt = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"

    cases = pd.DataFrame(C.read_csv(C.CASES_CSV)).set_index("Case ID")
    htype = cases["Bleed Type"].replace({"rPH-1": "rPH", "rPH-2": "rPH"})
    m = pd.read_csv(C.RESULTS_DIR / "Per-Patient Metrics.csv")
    o = pd.read_csv(OTHER)
    lines = ["# Significance by HT type", "", "Additional analysis, not pre-specified. Written by paper/significance/32-significance-by-ht-type.py.", ""]

    # ---- Study 1 ----
    base = pd.read_csv(TABLE).set_index("Case ID")["Mixed 1000 Epochs Dice (Round 1)"].dropna()
    D = pd.DataFrame({"nnU-Net": base})
    for name, rn in NETS:
        D[name] = o[o.Run == rn].set_index("Case ID")["Dice"].reindex(D.index)
    D["Type"] = htype.reindex(D.index)
    tested = [t for t in TYPES if (D.Type == t).sum() >= MIN_N]
    lines += ["## Study 1: networks at 1,000 epochs, Round 1 (69 patients)", "",
              f"Friedman test across the 5 networks within each HT type; Bonferroni x{len(tested)} across the types tested.", "",
              "| HT type | n | nnU-Net | ResEnc L | ResEnc XL | Attention U-Net | MedNeXt-L k3 | Friedman p | Bonferroni p |",
              "|---|---|---|---|---|---|---|---|---|"]
    post = []
    for t in TYPES:
        g = D[D.Type == t]
        means = " | ".join(f"{g[c].mean():.3f}" for c in ["nnU-Net"] + [n for n, _ in NETS])
        if len(g) >= MIN_N:
            p = friedmanchisquare(*[g[c].values for c in ["nnU-Net"] + [n for n, _ in NETS]]).pvalue
            lines.append(f"| {t} | {len(g)} | {means} | {fmt(p)} | {fmt(min(1, len(tested) * p))} |")
            for n_, _ in NETS:
                q = wp(g[n_] - g["nnU-Net"])
                post.append((t, n_, (g[n_] - g["nnU-Net"]).mean(), q, min(1, 4 * q)))
        elif len(g):
            lines.append(f"| {t} | {len(g)} | {means} | not tested (n < {MIN_N}) | |")
    lines += ["", "Post hoc (for completeness), each network vs nnU-Net within the type, Bonferroni x4:", "",
              "| HT type | Network vs nnU-Net | Mean difference | Wilcoxon p | Bonferroni p |", "|---|---|---|---|---|"]
    for t, n_, md, q, qb in post:
        lines.append(f"| {t} | {n_} | {md:+.3f} | {fmt(q)} | {fmt(qb)} |")

    # ---- Study 2 ----
    a = m[m.Run == "Mixed"].set_index("Case ID")["Dice"]; b = o[o.Run == "Mixed-ResEncL"].set_index("Case ID")["Dice"]
    d2 = pd.DataFrame({"D": a, "R": b.reindex(a.index)}); d2["Type"] = htype.reindex(d2.index)
    if len(d2) != 344 or d2.R.isna().any():
        sys.exit("Study 2: expected 344 patients for both models")
    tested2 = [t for t in TYPES if (d2.Type == t).sum() >= MIN_N]
    lines += ["", "## Study 2: ResEnc L vs nnU-Net, 250 epochs, all 5 rounds (344 patients)", "",
              f"Wilcoxon signed-rank within each HT type (two models, so no Friedman); Bonferroni x{len(tested2)} across the types tested.", "",
              "| HT type | n | nnU-Net | ResEnc L | Mean difference | Better / worse / tied | Wilcoxon p | Bonferroni p |",
              "|---|---|---|---|---|---|---|---|"]
    for t in TYPES:
        g = d2[d2.Type == t]; dd = g.R - g.D
        if len(g) >= MIN_N:
            p = wp(dd)
            lines.append(f"| {t} | {len(g)} | {g.D.mean():.3f} | {g.R.mean():.3f} | {dd.mean():+.3f} | {(dd > 0).sum()} / {(dd < 0).sum()} / {(dd == 0).sum()} | {fmt(p)} | {fmt(min(1, len(tested2) * p))} |")
        elif len(g):
            lines.append(f"| {t} | {len(g)} | {g.D.mean():.3f} | {g.R.mean():.3f} | {dd.mean():+.3f} | {(dd > 0).sum()} / {(dd < 0).sum()} / {(dd == 0).sum()} | not tested (n < {MIN_N}) | |")
    os.makedirs(OUT_DIR, exist_ok=True)
    (OUT_DIR / "By HT Type.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

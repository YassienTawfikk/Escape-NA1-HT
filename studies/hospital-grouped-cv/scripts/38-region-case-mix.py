"""Step 38 - Why does one region score higher? Case mix, acquisition and standardised Dice by region (office PC;
reads only; prints summary numbers only). Exploratory; answers a co-author question about Australia (27 Nov 2026).

For each region (Australia, Korea, Europe, North America) against the rest of the cohort:
  - case mix: CT/MRI, MRI sequence, 24-hour vs follow-up scan, HT type, bleed volume, reference components;
  - acquisition: manufacturer, MRI field strength, slice thickness and in-plane voxel size (CURATED Images.csv);
  - Dice under conventional 5-fold cross-validation (nnU-Net and ResEnc L, 250 epochs), overall and per modality;
  - standardised comparison: each patient's expected Dice = the mean Dice of the patients outside the region in the
    same stratum; observed minus expected, averaged over the region, with a 90% percentile bootstrap interval over
    patients (10,000 resamples, seed 620). Strata: modality x HT type (HI-1, HI-2, PH-1, PH-2, other), and
    modality x bleed-volume third (cuts from the whole cohort).
Hospital-grouped (held-out) Dice per patient is on ARC only, so this uses the conventional cross-validation scores.
Reads: 05 - Results/Country Analysis/Country Analysis by Patient.csv, 02 - Tables/Cases.csv,
       05 - Results/Error Analysis/Spot Errors by Prediction.csv, CURATED 02 - Tables/Images.csv.
"""
import sys
sys.dont_write_bytecode = True
import os
import zlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # common.py
import common as C
import numpy as np
import pandas as pd

REGION = {"Canada": "North America", "US": "North America", "Germany": "Europe", "Ireland": "Europe",
          "Sweden": "Europe", "UK (N. Ireland)": "Europe", "Korea": "Korea", "Australia": "Australia"}


def boot_ci(x, label, n=10000, seed=620):
    rng = np.random.default_rng([seed, zlib.crc32(label.encode())])
    x = np.asarray(x, float); m = np.empty(n)
    for s in range(0, n, 1000):
        idx = rng.integers(0, len(x), size=(min(1000, n - s), len(x))); m[s:s + len(idx)] = x[idx].mean(axis=1)
    return np.quantile(m, [0.05, 0.95])


def main():
    ca = pd.read_csv(C.RESULTS_DIR / "Country Analysis" / "Country Analysis by Patient.csv").set_index("Case ID")
    cs = pd.read_csv(C.CASES_CSV).set_index("Case ID")
    im = pd.read_csv(C.CURATED_ROOT / "02 - Tables" / "Images.csv").drop_duplicates("Curated File").set_index("Curated File")
    se = pd.read_csv(C.RESULTS_DIR / "Error Analysis" / "Spot Errors by Prediction.csv")
    se = se[se.Run == "Mixed"].set_index("Case ID")
    D = ca[["Country", "Modality", "Sequence Group", "Bleed Type", "Bleed Group", "Bleed Volume (mL)",
            "Default Dice", "ResEnc L Dice"]].copy()
    D["Region"] = D.Country.map(REGION)
    assert D.Region.notna().all() and len(D) == 344
    D["Session"] = cs.loc[D.index, "Session"]
    src = cs.loc[D.index, "Source Image"]
    for col in ["Manufacturer", "Field Strength (T)", "Slice Thickness (mm)", "Voxel Size (mm)"]:
        D[col] = im.reindex(src.values)[col].values
    D["In-plane (mm)"] = D["Voxel Size (mm)"].astype(str).str.split("x").str[0].astype(float)
    D["Components"] = se.loc[D.index, "Bleed Spots"]
    D["HT5"] = np.where(D["Bleed Type"].isin(["HI-1", "HI-2", "PH-1", "PH-2"]), D["Bleed Type"], "Other")
    cuts = D["Bleed Volume (mL)"].quantile([1 / 3, 2 / 3]).values
    D["VolThird"] = np.digitize(D["Bleed Volume (mL)"], cuts)
    pct = lambda s, v: f"{(s == v).mean():.0%}"
    rows = []
    for reg in ["Australia", "Korea", "Europe", "North America"]:
        A, B = D[D.Region == reg], D[D.Region != reg]
        r = {"Region": reg, "n": len(A), "CT / MRI": f"{(A.Modality == 'CT').sum()} / {(A.Modality == 'MRI').sum()}",
             "MRI share": f"{(A.Modality == 'MRI').mean():.0%} (rest {(B.Modality == 'MRI').mean():.0%})"}
        for name, df in (("region", A), ("rest", B)):
            m = df[df.Modality == "MRI"]
            r[f"MRI GRE/SWI/other ({name})"] = "/".join(str(int((m['Sequence Group'] == g).sum())) for g in ("GRE", "SWI", "Other MRI"))
            r[f"MRI 3 T share ({name})"] = f"{(m['Field Strength (T)'].astype(float) >= 2.9).mean():.0%}" if len(m) else "-"
        r["24 h share"] = f"{(A.Session == '24h').mean():.0%} (rest {(B.Session == '24h').mean():.0%})"
        r["PH share"] = f"{(A['Bleed Group'] == 'PH').mean():.0%} (rest {(B['Bleed Group'] == 'PH').mean():.0%})"
        r["HI-1 share"] = f"{(A['Bleed Type'] == 'HI-1').mean():.0%} (rest {(B['Bleed Type'] == 'HI-1').mean():.0%})"
        q = lambda s: f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})"
        r["Bleed volume mL, median (IQR)"] = f"{q(A['Bleed Volume (mL)'])} (rest {q(B['Bleed Volume (mL)'])})"
        r["Components, median"] = f"{A.Components.median():.0f} (rest {B.Components.median():.0f})"
        for mod in ("CT", "MRI"):
            a, b = A[A.Modality == mod], B[B.Modality == mod]
            r[f"{mod} slice mm, median"] = (f"{a['Slice Thickness (mm)'].astype(float).median():.1f} "
                                            f"(rest {b['Slice Thickness (mm)'].astype(float).median():.1f})") if len(a) else "-"
            r[f"{mod} in-plane mm, median"] = (f"{a['In-plane (mm)'].median():.2f} (rest {b['In-plane (mm)'].median():.2f})"
                                               if len(a) else "-")
            r[f"{mod} vendors"] = ", ".join(f"{k} {v}" for k, v in a.Manufacturer.value_counts().items()) if len(a) else "-"
        for model, col in (("nnU-Net", "Default Dice"), ("ResEnc L", "ResEnc L Dice")):
            r[f"{model} Dice (CV)"] = f"{A[col].mean():.3f} (rest {B[col].mean():.3f})"
            for mod in ("CT", "MRI"):
                a, b = A[A.Modality == mod][col], B[B.Modality == mod][col]
                r[f"{model} {mod} Dice"] = f"{a.mean():.3f} (n {len(a)}; rest {b.mean():.3f})" if len(a) else "-"
        for strat, keys in (("modality x HT type", ["Modality", "HT5"]), ("modality x volume third", ["Modality", "VolThird"])):
            means = B.groupby(keys)["Default Dice"].mean()
            exp = np.array([means.get(tuple(A.loc[c, keys]), np.nan) for c in A.index])
            ok = ~np.isnan(exp); diff = A["Default Dice"].values[ok] - exp[ok]
            lo, hi = boot_ci(diff, f"{reg} {strat}")
            r[f"Observed - expected, {strat} (nnU-Net)"] = (f"{diff.mean():+.3f} (90% CI {lo:+.3f} to {hi:+.3f}); "
                                                           f"expected {exp[ok].mean():.3f}, n {ok.sum()}")
        rows.append(r)
    for r in rows:
        print(f"\n== {r.pop('Region')}")
        for k, v in r.items():
            print(f"  {k}: {v}")
    print(f"\nVolume-third cuts: {cuts[0]:.2f} and {cuts[1]:.2f} mL")


if __name__ == "__main__":
    main()

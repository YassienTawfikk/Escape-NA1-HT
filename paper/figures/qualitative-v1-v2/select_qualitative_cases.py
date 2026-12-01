"""Stage A of the qualitative figures: rule-based candidate pools from the existing per-patient error decomposition
(office PC; reads only). No images are read here.

Inputs (all 250 epochs, conventional 5-fold cross-validation, out-of-fold, 344 patients):
  nnU-Net : 05 - Results/Per-Patient Metrics.csv (Run = Mixed); Error Analysis/Spot Errors by Prediction.csv (step 9)
  ResEnc L: Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv (Run = Mixed-ResEncL);
            Error Analysis/Spot Errors by Prediction - Mixed-ResEncL.csv (step 33, same method as step 9)
  02 - Tables/Cases.csv (modality, HT type, session, sequence); Error Analysis/Bleed Spots.csv (nnU-Net spot sizes)
Each part of the lost Dice is a share of (mask + predicted voxels), as in the "Where the Dice Is Lost" figures.

Writes (local only, holds Case IDs): 06 - Notebooks/Qualitative Figure Candidates/Candidate Pools.csv
Prints summary numbers only, with anonymous candidate codes (no Case IDs)."""
import os
import numpy as np
import pandas as pd

P = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "ESCAPE-NA1 HT PROJECT"))
R = f"{P}/05 - Results"
LOCAL = f"{P}/06 - Notebooks/Qualitative Figure Candidates"
PARTS = ["mw", "me", "fp", "ee"]            # missed whole, missed edges (under), false-positive spots, extra edges (over)

cs = pd.read_csv(f"{P}/02 - Tables/Cases.csv").set_index("Case ID")
pm = pd.read_csv(f"{R}/Per-Patient Metrics.csv"); pn = pm[pm.Run == "Mixed"].set_index("Case ID")
pr = pd.read_csv(f"{R}/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv")
pr = pr[pr.Run == "Mixed-ResEncL"].set_index("Case ID")
sn = pd.read_csv(f"{R}/Error Analysis/Spot Errors by Prediction.csv"); sn = sn[sn.Run == "Mixed"].set_index("Case ID")
sr = pd.read_csv(f"{R}/Error Analysis/Spot Errors by Prediction - Mixed-ResEncL.csv").set_index("Case ID")
spots = pd.read_csv(f"{R}/Error Analysis/Bleed Spots.csv"); spots = spots[spots.Run == "Mixed"]
assert len(pn) == len(pr) == len(sn) == len(sr) == 344

D = pd.DataFrame(index=pn.index)
D["Modality"] = cs.loc[D.index, "Modality"]; D["HT"] = cs.loc[D.index, "Bleed Type"]
D["Session"] = cs.loc[D.index, "Session"]; D["Seq"] = cs.loc[D.index, "Sequence Group"]
D["Fold"] = pn["Round"]; D["RefmL"] = pn["Mask Volume (mL)"]
for k, pmx, sx, fpcol in (("N", pn, sn, "Extra In Invented Spots"), ("R", pr, sr, "Extra In False-Positive Spots")):
    M, Pv, O = pmx["Mask Voxels"].astype(float), pmx["Predicted Voxels"].astype(float), pmx["Overlap Voxels"].astype(float)
    t = M + Pv
    D[f"Dice{k}"] = pmx["Dice"]
    D[f"Prec{k}"] = np.where(Pv > 0, O / Pv.replace(0, np.nan), np.nan); D[f"Sens{k}"] = O / M
    D[f"PredmL{k}"] = pmx["Predicted Volume (mL)"]
    for p, c in zip(PARTS, ["Missed In Whole Spots", "Missed At Edges", fpcol, "Extra At Edges"]):
        D[f"{p}{k}"] = sx.loc[D.index, c].astype(float) / t
    D[f"FPspots{k}"] = sx.loc[D.index, "Invented Spots" if k == "N" else "False-Positive Spots"]
    D[f"Found{k}"] = sx.loc[D.index, "Spots Found"]
    lost = D[[f"{p}{k}" for p in PARTS]].sum(axis=1)
    assert np.allclose(lost, 1 - D[f"Dice{k}"], atol=1e-6), f"{k}: parts do not add up to 1 - Dice"
    for p in PARTS:
        D[f"f_{p}{k}"] = np.where(lost > 0, D[f"{p}{k}"] / lost.replace(0, np.nan), np.nan)
D["Spots"] = sn["Bleed Spots"]
miss = spots[spots.Found == "No"].groupby("Case ID")["Spot Volume (mL)"].max()
D["MaxMissedSpotmL"] = miss.reindex(D.index).fillna(0.0)
D["dDice"] = D.DiceR - D.DiceN
for p in PARTS:
    D[f"d{p}"] = D[f"{p}R"] - D[f"{p}N"]

rules = {
 "F1 R1 Missed component (nnU-Net)":
   (D.DiceN > 0) & (D.FoundN >= 1) & (D.mwN >= 0.05) & (D.f_mwN >= 0.5) & (D.MaxMissedSpotmL >= 0.1),
 "F1 R2 Undersegmentation (nnU-Net)":
   (D.meN >= 0.15) & (D.f_meN >= 0.7) & (D.mwN <= 0.02) & (D.fpN <= 0.02) & (D.PrecN >= 0.85),
 "F1 R3 False-positive component (nnU-Net)":
   (D.fpN >= 0.05) & (D.f_fpN >= 0.5) & (D.mwN <= 0.02),
 "F1 R4 Oversegmentation (nnU-Net)":
   (D.eeN >= 0.15) & (D.f_eeN >= 0.7) & (D.mwN <= 0.02) & (D.fpN <= 0.02) & (D.SensN >= 0.85),
 "F2 R1 CT improvement, less oversegmentation":
   (D.Modality == "CT") & (D.dDice >= 0.05) & (-D.dee >= 0.05) & (-D.dee >= 0.7 * D.dDice)
   & (D.dmw.abs() <= 0.02) & (D.dfp.abs() <= 0.02) & (D.dme <= 0.02),
 "F2 R2 MRI improvement, false-positive components removed":
   (D.Modality == "MRI") & (D.dDice >= 0.03) & (D.fpN >= 0.05) & (D.FPspotsR == 0)
   & (D.dmw <= 0.01) & (D.dme <= 0.02),
 "F2 R3 Persistent HI-1 failure (both Dice 0)":
   (D.DiceN == 0) & (D.DiceR == 0),
 "F2 R4 ResEnc L deterioration, more undersegmentation":
   (D.dDice <= -0.05) & (D.dme >= 0.05) & (D.dme >= 0.7 * -D.dDice) & (D.dfp <= 0.01),
}
score = {   # ranking inside each pool: purity of the target error times its size (higher = clearer)
 "F1 R1": D.f_mwN * D.mwN, "F1 R2": D.f_meN * D.meN, "F1 R3": D.f_fpN * D.fpN, "F1 R4": D.f_eeN * D.eeN,
 "F2 R1": -D.dee, "F2 R2": D.fpN - D.fpR, "F2 R3": D.RefmL, "F2 R4": D.dme}
rows = []
for name, sel in rules.items():
    key = name[:5]
    pool = D[sel].assign(score=score[key][sel]).sort_values("score", ascending=False)
    for i, (cid, r) in enumerate(pool.iterrows(), 1):
        rows.append({"Row": name, "Code": f"{key.replace(' ', '')}-{i:02d}", "Case ID": cid, **r.to_dict()})
out = pd.DataFrame(rows)
os.makedirs(LOCAL, exist_ok=True)
out.to_csv(f"{LOCAL}/Candidate Pools.csv", index=False)

# context: how typical is each Figure 2 mechanism among the relevant patients?
ct_better = D[(D.Modality == "CT") & (D.dDice > 0)]; mri_better = D[(D.Modality == "MRI") & (D.dDice > 0)]
worse = D[D.dDice < 0]
main = lambda df, cols: df[cols].idxmax(axis=1)
print("Context (all 344, ResEnc L minus nnU-Net):")
print(f"  CT patients better with ResEnc L: {len(ct_better)}; largest drop in lost Dice is oversegmentation in "
      f"{(main(-ct_better[['dmw','dme','dfp','dee']], ['dmw','dme','dfp','dee']) == 'dee').sum()}")
print(f"  MRI patients better: {len(mri_better)}; largest drop is false-positive components in "
      f"{(main(-mri_better[['dmw','dme','dfp','dee']], ['dmw','dme','dfp','dee']) == 'dfp').sum()}")
print(f"  Patients worse with ResEnc L: {len(worse)}; largest rise is undersegmentation in "
      f"{(main(worse[['dmw','dme','dfp','dee']], ['dmw','dme','dfp','dee']) == 'dme').sum()}")
show = ["Modality", "HT", "Session", "Seq", "RefmL", "DiceN", "DiceR", "mwN", "meN", "fpN", "eeN", "mwR", "meR", "fpR", "eeR",
        "PrecN", "SensN", "PrecR", "SensR", "FPspotsN", "FPspotsR", "MaxMissedSpotmL"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for name in rules:
    sub = out[out.Row == name]
    print(f"\n{name}: pool {len(sub)} (CT {int((sub.Modality=='CT').sum())}, MRI {int((sub.Modality=='MRI').sum())})")
    if len(sub):
        print(sub.head(6).set_index("Code")[show].round(3).to_string())

"""Stage C of the qualitative figures: reproducible shortlist per figure row (office PC; reads only).

Rule per row:
 1. Mechanism group: patients whose largest lost-Dice part (Figure 1, nnU-Net) or largest change in a part between
    models (Figure 2, ResEnc L minus nnU-Net) is the row's target. Shares are of (mask + predicted voxels).
 2. Representative: keep patients whose Dice (Figure 1) or Dice change (Figure 2) lies inside the group's
    interquartile range. Not applied to the persistent HI-1 failure row (all 8 patients with Dice 0 for both).
 3. Preferred: 24-hour scan (HT type read on the same scan), HT type recorded; Figure 1 excludes Dice 0
    (total failures are shown in Figure 2).
 4. Clear slice: target >= 70% of the slice's error voxels (Figure 1) or of the slice's absolute changes in the four
    error parts (Figure 2), and target area >= 20 mm^2; the patient's best slice is the largest such target area.
 5. Ranking: reference volume closest to the group's median (log scale), so the shown bleed is of typical size.
    Persistent failure row: both predictions non-empty first, then a wrong prediction on the reference slice.
 Top 3 per modality are written for visual review.
Writes 06 - Notebooks/Qualitative Figure Candidates/Shortlist.csv (local, Case IDs); prints anonymous codes only."""
import os
import numpy as np, pandas as pd

P = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "ESCAPE-NA1 HT PROJECT"))
L = f"{P}/06 - Notebooks/Qualitative Figure Candidates"
cs = pd.read_csv(f"{P}/02 - Tables/Cases.csv").set_index("Case ID")
pc = pd.read_csv(f"{L}/Patient Check.csv").set_index("Case ID")
sl = pd.read_csv(f"{L}/Slice Error Counts.csv")
assert pc.index.nunique() == 344
E = ["mw", "me", "fp", "ee"]
# patient-level shares from the slice table (sums over slices = 3D counts, already checked against steps 9 and 33)
tot = sl.groupby("Case ID").sum(numeric_only=True)
D = pd.DataFrame(index=pc.index)
for k in "NR":
    denom = 2 * tot[f"ok{k}"] + tot[[f"{e}{k}" for e in E]].sum(axis=1)       # mask + predicted voxels
    for e in E:
        D[f"{e}{k}"] = tot[f"{e}{k}"] / denom
    D[f"Dice{k}"] = pc[f"Dice{k}"]
D["dDice"] = D.DiceR - D.DiceN
for e in E:
    D[f"d{e}"] = D[f"{e}R"] - D[f"{e}N"]
D = D.join(cs[["Modality", "Bleed Type", "Session", "Sequence Group", "Bleed Volume (mL)"]])
D["mm2"] = pc["In-plane (mm)"] ** 2
D["largestN"] = D[[f"{e}N" for e in E]].idxmax(axis=1).str[:-1]
D["largest_drop"] = (-D[[f"d{e}" for e in E]]).idxmax(axis=1).str[1:]
D["largest_rise"] = D[[f"d{e}" for e in E]].idxmax(axis=1).str[1:]
sl = sl.join(D[["mm2"]], on="Case ID")

ROWS = [  # code, label, model or comparison, target, modality filter, patient filter (mechanism group)
 ("F1R1", "Missed component", "N", "mw", None, lambda d: (d.largestN == "mw") & (d.DiceN > 0)),
 ("F1R2", "Undersegmentation", "N", "me", None, lambda d: (d.largestN == "me") & (d.DiceN > 0)),
 ("F1R3", "False-positive component", "N", "fp", None, lambda d: (d.largestN == "fp") & (d.DiceN > 0)),
 ("F1R4", "Oversegmentation", "N", "ee", None, lambda d: (d.largestN == "ee") & (d.DiceN > 0)),
 ("F2R1", "CT improvement (less oversegmentation)", "drop", "ee", "CT", lambda d: (d.dDice > 0) & (d.largest_drop == "ee")),
 ("F2R2", "MRI improvement (false-positive components removed)", "drop", "fp", "MRI",
  lambda d: (d.dDice > 0) & (d.largest_drop == "fp")),
 ("F2R3", "Persistent HI-1 failure", "both0", "mw", None, lambda d: (d.DiceN == 0) & (d.DiceR == 0)),
 ("F2R4", "ResEnc L deterioration (more undersegmentation)", "rise", "me", None,
  lambda d: (d.dDice < 0) & (d.largest_rise == "me")),
]
out, report = [], []
for code, label, mode, tgt, mod, rule in ROWS:
    g = D[rule(D)]
    if mod:
        g = g[g.Modality == mod]
    n_group = len(g)
    stat = g.DiceN if code.startswith("F1") else g.dDice
    if code != "F2R3":
        q1, q3 = stat.quantile([0.25, 0.75]); g = g[(stat >= q1) & (stat <= q3)]
    else:
        q1 = q3 = np.nan
    pref = g[(g.Session == "24h") & (g["Bleed Type"] != "Not recorded")]
    s = sl[sl["Case ID"].isin(pref.index)].copy()
    if mode == "N":
        errs = s[[f"{e}N" for e in E]].sum(axis=1); s["target"] = s[f"{tgt}N"]
        s["purity"] = np.where(errs > 0, s.target / errs.replace(0, np.nan), 0)
    elif mode in ("drop", "rise"):
        sign = -1 if mode == "drop" else 1
        diffs = pd.concat([s[f"{e}R"] - s[f"{e}N"] for e in E], axis=1).abs().sum(axis=1)
        s["target"] = sign * (s[f"{tgt}R"] - s[f"{tgt}N"])
        s["purity"] = np.where(diffs > 0, s.target / diffs.replace(0, np.nan), 0)
    else:   # both Dice 0: reference on the slice, bonus when a wrong prediction is on the same slice
        s["target"] = s["ref"]; s["purity"] = np.where((s.fpN + s.fpR) > 0, 1.0, 0.5)
    s["area_mm2"] = s.target * s.mm2
    ok = s[(s.purity >= (0.5 if code == "F2R3" else 0.7)) & (s.area_mm2 >= 20)]
    best = ok.sort_values(["purity", "area_mm2"], ascending=False).drop_duplicates("Case ID").set_index("Case ID")
    med = g["Bleed Volume (mL)"].median()
    best["closeness"] = np.abs(np.log(D.loc[best.index, "Bleed Volume (mL)"] / med))
    best["Modality"] = D.loc[best.index, "Modality"]
    if code == "F2R3":
        nonempty = (pc.loc[best.index, "MaxFPSpotN (mL)"] > 0) & (pc.loc[best.index, "MaxFPSpotR (mL)"] > 0)
        best = best.assign(k1=~nonempty, k2=-best.purity).sort_values(["k1", "k2", "closeness"])
    else:
        best = best.sort_values("closeness")
    best = best.groupby("Modality", group_keys=False).head(3).reset_index()
    report.append((code, label, n_group, q1, q3, len(g), len(pref), len(best), med))
    for i, (_, r) in enumerate(best.iterrows(), 1):
        c = r["Case ID"]; d = D.loc[c]
        out.append({"Row": code, "Label": label, "Code": f"{code}-{i}", "Case ID": c, "z": int(r.z),
                    "Modality": d.Modality, "HT": d["Bleed Type"], "Sequence": d["Sequence Group"],
                    "Ref (mL)": d["Bleed Volume (mL)"], "Dice nnU-Net": d.DiceN, "Dice ResEnc L": d.DiceR,
                    "Target area (mm2)": r.area_mm2, "Purity": r.purity,
                    **{f"{e} N": d[f"{e}N"] for e in E}, **{f"{e} R": d[f"{e}R"] for e in E}})
sh = pd.DataFrame(out); sh.to_csv(f"{L}/Shortlist.csv", index=False)
print("Row | mechanism group | IQR of Dice (F1) or dDice (F2) | in IQR | 24 h + type recorded | shortlisted")
for code, label, n, q1, q3, n_iqr, n_pref, n_best, med in report:
    print(f"{code} {label}: {n} | {q1:.3f} to {q3:.3f} | {n_iqr} | {n_pref} | {n_best} (median ref {med:.1f} mL)")
cols = ["Code", "Modality", "HT", "Sequence", "Ref (mL)", "Dice nnU-Net", "Dice ResEnc L", "Target area (mm2)", "Purity"]
pd.set_option("display.width", 200)
print(sh[cols].round(3).to_string(index=False))

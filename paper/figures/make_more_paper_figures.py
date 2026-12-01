import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))   # ESCAPE-NA1
P = f"{ROOT}/ESCAPE-NA1 HT PROJECT"
OUT = f"{P}/05 - Results/figures/Paper Figures"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8f8e89", "#e4e3df"
BLUE, ORANGE, AQUA, NEUTRAL, LIGHTBLUE = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993", "#9cc3ef"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "pdf.fonttype": 42})
rng = np.random.default_rng(620)

STUDY = {
    "Cohort by Country": "03 - Leave Hospital Out",
    "Dice by Country": "03 - Leave Hospital Out",
    "Mixed vs Specialists": "02 - ResEnc L Five Rounds",
    "Other Networks 1000 Epochs": "01 - Other Networks 1000 Epochs",
    "Epochs by Network": "01 - Other Networks 1000 Epochs",
    "ResEnc L Five Rounds": "02 - ResEnc L Five Rounds",
    "ResEnc L Subgroups and Errors": "02 - ResEnc L Five Rounds",
    "Dice by HT Type": "02 - ResEnc L Five Rounds",
    "Dice by Bleed Size": "02 - ResEnc L Five Rounds",
    "Spots Found by Size": "02 - ResEnc L Five Rounds",
    "Where the Dice Is Lost": "02 - ResEnc L Five Rounds",
    "Poor Segmentations": "02 - ResEnc L Five Rounds",
}
for _s in set(STUDY.values()):
    os.makedirs(f"{OUT}/{_s}", exist_ok=True)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{STUDY[name]}/{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def ci(x, B=10000):
    x = np.asarray(x, float)
    if len(x) < 10: return None
    i = rng.integers(0, len(x), (B, len(x))); m = x[i].mean(1)
    return np.percentile(m, [2.5, 97.5])

def style(ax, ylabel, ylim=(0, 1)):
    ax.set_ylabel(ylabel); ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)

def grouped(ax, groups, series, labels_n=None, value_fmt="{:.2f}", show_values=True, width=0.8, err=True):
    """series: list of (name, color, list of arrays per group)"""
    k = len(series); w = width / k; x = np.arange(len(groups))
    for j, (name, col, arrs) in enumerate(series):
        pos = x - width/2 + w*(j+0.5)
        means = [np.mean(a) if len(a) else np.nan for a in arrs]
        ax.bar(pos, means, w*0.92, color=col, label=name, zorder=2)
        for p, a, mval in zip(pos, arrs, means):
            if not len(a): continue
            c = ci(a) if err else None
            top = mval
            if c is not None:
                ax.plot([p, p], c, color=INK, lw=0.9, zorder=3); top = c[1]
            if show_values:
                ax.text(p, top + 0.015, value_fmt.format(mval), ha="center", va="bottom", fontsize=6.3, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(groups, labels_n)] if labels_n else groups)

# ---------- data ----------
cases = pd.read_csv(f"{P}/02 - Tables/Cases.csv")
m = pd.read_csv(f"{P}/05 - Results/Per-Patient Metrics.csv")
r = pd.read_csv(f"{P}/05 - Results/Improvement Checks/ResEnc L Five Rounds/Per-Patient Metrics.csv")
clin = pd.read_csv(f"{ROOT}/ESCAPE-NA1 CURATED/02 - Tables/Clinical.csv", skipinitialspace=True, low_memory=False)[["Subject ID","country"]]
def run(df, name, col):
    return df[df.Run==name][["Case ID","Dice"]].rename(columns={"Dice": col})
d = cases.merge(run(m,"Mixed","Default"), on="Case ID").merge(run(r,"Mixed-ResEncL","ResEncL"), on="Case ID")
d = d.merge(clin, left_on="Case ID", right_on="Subject ID", how="left")
d["Country"] = d["country"].replace({"UK(N Ireland)": "UK"})
spec = pd.concat([run(m,"CT","Specialist"), run(m,"MRI","Specialist")])
d = d.merge(spec, on="Case ID", how="left")
assert len(d) == 344 and d.Specialist.notna().all()
MOD = {"Default": ("Default nnU-Net", NEUTRAL), "ResEncL": ("ResEnc L", BLUE)}

# ---------- 4. Cohort by country ----------
order = ["Canada", "US", "Germany", "Korea", "Australia", "Ireland", "Sweden", "UK"]
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ct = [((d.Country==c)&(d.Modality=="CT")).sum() for c in order]; mr = [((d.Country==c)&(d.Modality=="MRI")).sum() for c in order]
hosp = [d[d.Country==c].Hospital.nunique() for c in order]
x = np.arange(len(order))
ax.bar(x, ct, 0.62, color=ORANGE, label="CT", zorder=2)
ax.bar(x, mr, 0.62, bottom=ct, color=AQUA, label="MRI", zorder=2, edgecolor="white", linewidth=1.0)
for i in range(len(order)):
    ax.text(i, ct[i]+mr[i]+3, f"{ct[i]+mr[i]}", ha="center", fontsize=7, color=INK)   # total (CT + MRI)
    if ct[i] >= 12:   # CT count inside the orange part
        ax.text(i, ct[i]/2, f"{ct[i]}", ha="center", va="center", fontsize=7, color="white", zorder=3)
    else:             # orange part too thin: CT count just right of it
        ax.text(i + 0.35, ct[i]/2, f"{ct[i]}", ha="left", va="center", fontsize=7, color="#b8481a", zorder=3)
ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{h} hosp." for c, h in zip(order, hosp)])
style(ax, "Patients", (0, 160)); ax.legend(frameon=False, fontsize=7.5)
ax.set_title("Study cohort: 344 patients from 44 hospitals in 8 countries", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Cohort by Country")

# ---------- 5. Dice by HT type ----------
types = ["HI-1", "HI-2", "PH-1", "PH-2", "rPH", "Non-parenchymal"]
bt = d["Bleed Type"].replace({"rPH-1": "rPH", "rPH-2": "rPH"})
fig, ax = plt.subplots(figsize=(6.5, 3.0))
grouped(ax, types, [(MOD[k][0], MOD[k][1], [d.loc[bt==t, k].values for t in types]) for k in ("Default", "ResEncL")],
        labels_n=[(bt==t).sum() for t in types])
style(ax, "Mean Dice (95% interval)"); ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
ax.set_title("Dice by HT type (core-lab reading), all 5 rounds", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Dice by HT Type")

# ---------- 6. Dice by bleed size ----------
v = d["Bleed Volume (mL)"]
bins = [("< 1 mL", v < 1), ("1 to 3.7 mL", (v >= 1) & (v < 3.7)), ("3.7 to 11.8 mL", (v >= 3.7) & (v < 11.8)), ("≥ 11.8 mL", v >= 11.8)]
fig, ax = plt.subplots(figsize=(6.5, 3.0))
grouped(ax, [b[0] for b in bins], [(MOD[k][0], MOD[k][1], [d.loc[msk, k].values for _, msk in bins]) for k in ("Default", "ResEncL")],
        labels_n=[int(msk.sum()) for _, msk in bins])
style(ax, "Mean Dice (95% interval)"); ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
ax.set_title("Dice by total bleed volume, all 5 rounds", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Dice by Bleed Size")

# ---------- 7. Dice by country ----------
fig, ax = plt.subplots(figsize=(6.8, 3.0))
grouped(ax, order, [(MOD[k][0], MOD[k][1], [d.loc[d.Country==c, k].values for c in order]) for k in ("Default", "ResEncL")],
        labels_n=[(d.Country==c).sum() for c in order])
style(ax, "Mean Dice (95% interval where n ≥ 10)"); ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
ax.set_title("Dice by country, all 5 rounds (raw means reflect each country's case mix)", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Dice by Country")

# ---------- 8. Mixed vs specialists ----------
fig, ax = plt.subplots(figsize=(5.2, 3.0))
mods = ["CT", "MRI"]
series = [("Specialist (CT-only / MRI-only)", ORANGE, [d.loc[d.Modality==mo, "Specialist"].values for mo in mods]),
          ("Mixed, default nnU-Net", NEUTRAL, [d.loc[d.Modality==mo, "Default"].values for mo in mods]),
          ("Mixed, ResEnc L", BLUE, [d.loc[d.Modality==mo, "ResEncL"].values for mo in mods])]
grouped(ax, mods, series, labels_n=[(d.Modality==mo).sum() for mo in mods], value_fmt="{:.3f}", width=0.75)
style(ax, "Mean Dice (95% interval)"); ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.set_title("One mixed model vs specialists, all 5 rounds", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Mixed vs Specialists")

# ---------- 9. Failures ----------
fig, ax = plt.subplots(figsize=(5.2, 2.8))
cats = ["CT", "MRI"]; x = np.arange(2); w = 0.36
for j, k in enumerate(("Default", "ResEncL")):
    lt = [((d.Modality==c) & (d[k] < 0.5)).sum() for c in cats]
    bars = ax.bar(x - w/2 + j*w, lt, w*0.92, color=MOD[k][1], label=MOD[k][0], zorder=2)
    for b, n in zip(bars, lt): ax.text(b.get_x()+b.get_width()/2, n+1, str(n), ha="center", fontsize=7, color=INK2)
ax.set_xticks(x); ax.set_xticklabels([f"{c} (n={(d.Modality==c).sum()})" for c in cats])
style(ax, "Patients with Dice below 0.5", (0, 60)); ax.legend(frameon=False, fontsize=7.5)
ax.set_title("Poor segmentations (Dice < 0.5), all 5 rounds", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Poor Segmentations")

# ---------- 10. Where the Dice is lost (Rounds 2-5, ResEnc L five-round report) ----------
parts = ["Spots missed whole", "Missed part of found bleeds", "Invented spots", "Extra around found bleeds"]
vals = {"Default nnU-Net": [0.068, 0.123, 0.052, 0.100], "ResEnc L": [0.063, 0.129, 0.037, 0.085]}
cols = ["#4b3db5", "#b1a8ef", "#c93535", "#f3a5a4"]
fig, ax = plt.subplots(figsize=(6.5, 1.9))
for i, (name, vs) in enumerate(vals.items()):
    left = 0
    for v_, c in zip(vs, cols):
        ax.barh(i, v_, left=left, color=c, height=0.55, edgecolor="white", linewidth=1.2, zorder=2)
        ax.text(left + v_/2, i, f"{v_:.3f}", ha="center", va="center", fontsize=6.8, color="white" if c in ("#4b3db5", "#c93535") else INK)
        left += v_
    ax.text(left + 0.004, i, f"total {left:.3f}", va="center", fontsize=7, color=INK2)
ax.set_yticks([0, 1]); ax.set_yticklabels(list(vals.keys())); ax.invert_yaxis()
ax.set_xlim(0, 0.40); ax.set_xlabel("Lost Dice per patient (1 − Dice), mean")
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.legend([Patch(color=c) for c in cols], ["Missed: whole spots", "Missed: edges of found bleeds", "Extra: invented spots", "Extra: edges of found bleeds"],
          frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.38))
ax.set_title("Where the Dice is lost, Rounds 2–5 (275 patients)", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Where the Dice Is Lost")

# ---------- 11. Spot detection by size (all 5 rounds, report) ----------
bands = ["< 0.1 mL", "0.1 to 0.5", "0.5 to 2", "2 to 10", "≥ 10 mL"]
tot = [1064, 830, 337, 198, 112]; dflt = [215, 388, 271, 190, 112]; resl = [223, 411, 271, 190, 112]
fig, ax = plt.subplots(figsize=(6.5, 2.8)); x = np.arange(5); w = 0.36
for j, (name, col, found) in enumerate((("Default nnU-Net", NEUTRAL, dflt), ("ResEnc L", BLUE, resl))):
    pct = [100*f/t for f, t in zip(found, tot)]
    bars = ax.bar(x - w/2 + j*w, pct, w*0.92, color=col, label=name, zorder=2)
    for b, p_ in zip(bars, pct): ax.text(b.get_x()+b.get_width()/2, p_+1.5, f"{p_:.0f}%", ha="center", fontsize=6.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n({t} spots)" for b, t in zip(bands, tot)])
style(ax, "Radiologist's spots found (%)", (0, 112)); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.set_title("Bleed spots found, by spot size, all 5 rounds (2,541 spots)", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Spots Found by Size")

# ---------- 12. 250 vs 1,000 epochs, Round 1 ----------
r1 = set(m[(m.Run=="Mixed") & (m.Round==1)]["Case ID"])
def mean_r1(df, name): 
    x = df[(df.Run==name) & (df["Case ID"].isin(r1))]; assert len(x)==69, (name, len(x)); return x.Dice.mean()
nets = ["Default nnU-Net", "ResEnc L", "ResEnc XL", "Attention U-Net", "MedNeXt-L k3"]
e250 = [mean_r1(m, "Mixed"), mean_r1(r, "Mixed-ResEncL"), mean_r1(r, "Mixed-ResEncXL"), mean_r1(r, "Mixed-AttentionUNet"), np.nan]
e1000 = [0.7046, mean_r1(r, "Mixed-ResEncL1000"), mean_r1(r, "Mixed-ResEncXL1000"), mean_r1(r, "Mixed-AttentionUNet1000"), mean_r1(r, "Mixed-MedNeXt1000BF16")]
fig, ax = plt.subplots(figsize=(6.5, 2.9)); x = np.arange(5); w = 0.36
for j, (name, col, vs) in enumerate((("250 epochs", LIGHTBLUE, e250), ("1,000 epochs", BLUE, e1000))):
    bars = ax.bar(x - w/2 + j*w, np.nan_to_num(vs), w*0.92, color=col, label=name, zorder=2)
    for b, v_ in zip(bars, vs):
        ax.text(b.get_x()+b.get_width()/2, (0 if np.isnan(v_) else v_) + 0.015, "not run" if np.isnan(v_) else f"{v_:.3f}",
                ha="center", fontsize=6.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(nets)
style(ax, "Mean Dice, Round 1 (69 patients)", (0, 0.9)); ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
ax.set_title("Training length by network, Round 1 (exploratory)", loc="left", fontsize=8.5, color=INK, fontweight="bold")
save(fig, "Epochs by Network")
print("e250", [round(v,4) for v in e250]); print("e1000", [round(v,4) for v in e1000])
print([p for p in [f"{s}/{f}" for s in sorted(set(STUDY.values())) for f in sorted(os.listdir(f"{OUT}/{s}"))] if p.endswith(".png")])

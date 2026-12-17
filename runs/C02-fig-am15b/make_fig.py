"""AM-15 part B (exploratory, signed): per-table regret of the selected arm against the best arm; always-T and always-G beside. Reads runs/ only.
Run from project root: C:/Users/Shlok/envs/prp4-lattice312/Scripts/python.exe -I runs/C02-fig-am15b/make_fig.py"""
import csv, hashlib, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/C02-fig-am15b"; FIG = ROOT / "paper/c02_kbs/figures"
INP = [ROOT / "runs/C02-am15-rule/analysis.json", ROOT / "runs/C02-fig-h1-per-table/per_table.csv"]
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
an = json.loads(INP[0].read_text(encoding="utf-8"))
NAMES = {r["table"]: r["name"] for r in csv.DictReader(open(INP[1], encoding="utf-8"))}
pt = an["per_table"]; assert len(pt) == an["m"] == 9
assert abs(an["thresholds"]["1_percent"] - math.log(1.01)) < 1e-12
THR = an["thresholds"]["1_percent"]
order = sorted(pt, key=lambda t: pt[t]["regret"])            # ascending; top of axis = highest regret
OUT.mkdir(exist_ok=True)
with open(OUT / "plotted_values.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["table", "name", "oracle", "regret_selected", "always_T", "always_G"])
    for t in order: w.writerow([t, NAMES.get(t, ""), pt[t]["oracle"], pt[t]["regret"], pt[t]["always_T"], pt[t]["always_G"]])
    w.writerow([]); w.writerow(["pooled_HL", "est", "lo", "hi"])
    for k in ("regret", "always_T", "always_G"):
        b = an["beside"][k]; w.writerow([k, b["est"], b["lo"], b["hi"]])

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORG, GRN = "#0072B2", "#D55E00", "#009E73"
mm = 25.4
fig, (ax, bx) = plt.subplots(2, 1, figsize=(140 / mm, 118 / mm), sharex=True, gridspec_kw=dict(height_ratios=[9, 3.4], hspace=0.12))
for a in (ax, bx):
    a.axvline(0, color="#777777", lw=0.8, zorder=1)
    a.axvline(THR, color="black", lw=1.0, ls=(0, (4, 3)), zorder=1)
    a.grid(axis="x", color="#e5e5e5", lw=0.6); a.set_axisbelow(True)
dy = 0.22
for i, t in enumerate(order):
    p = pt[t]
    ax.plot(p["always_G"], i + dy, "^", ms=5, color=GRN, zorder=3)
    ax.plot(p["always_T"], i - dy, "s", ms=4.6, color=ORG, mfc="white", mew=1.2, zorder=3)
    ax.plot(p["regret"], i, "o", ms=5.5, color=BLUE, zorder=4)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{t} {NAMES.get(t, '')}".replace("credit_card_clients_default", "credit_card") + (" \u2020" if pt[t]["oracle"] == "G" else "") for t in order])
ax.set_ylim(-0.7, len(order) - 0.3)
rows = [("regret", "Selected arm", BLUE, "o", BLUE), ("always_T", "Always foundation model", ORG, "s", "white"), ("always_G", "Always tree", GRN, "^", GRN)]
for j, (k, lab, c, m, mf) in enumerate(rows):
    b = an["beside"][k]; y = 2 - j
    bx.errorbar(b["est"], y, xerr=[[b["est"] - b["lo"]], [b["hi"] - b["est"]]], fmt=m, ms=5.5, color=c, mfc=mf, mew=1.2, ecolor=c, elinewidth=1.2, capsize=2.5, zorder=3)
bx.set_yticks([2, 1, 0]); bx.set_yticklabels(["Pooled: selected", "Pooled: always T", "Pooled: always tree"])
bx.set_ylim(-0.6, 2.6)
bx.set_xlim(-0.006, 0.082)
bx.set_xlabel("Regret in log loss against the better fixed arm of the table")
h = [Line2D([], [], marker="o", color=BLUE, ls="", ms=5.5, label="Selected arm"),
     Line2D([], [], marker="s", color=ORG, mfc="white", mew=1.2, ls="", ms=5, label="Always foundation model (T)"),
     Line2D([], [], marker="^", color=GRN, ls="", ms=5, label="Always tree"),
     Line2D([], [], color="black", ls=(0, (4, 3)), lw=1.0, label=f"1 %% cost, log(1.01) = {THR:.4f}".replace("%%", "%"))]
ax.legend(handles=h, loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", borderpad=0.5)
fig.subplots_adjust(left=0.30, right=0.97, top=0.98, bottom=0.10)
FIG.mkdir(parents=True, exist_ok=True)
for d in (OUT, FIG):
    fig.savefig(d / "am15b_regret.pdf"); fig.savefig(d / "am15b_regret.png", dpi=600)
lines = ["# SOURCE: am15b_regret", "", f"Script: runs/C02-fig-am15b/make_fig.py (md5 {md5(__file__)})", "", "Inputs (md5):"]
lines += [f"- {p.relative_to(ROOT).as_posix()}  {md5(p)}" for p in INP]
lines += ["", "Plotted: analysis.json per_table[*].regret, always_T, always_G (9 plan tables; 982 and 46929 excluded by the plan reproduction rule); pooled rows: beside.regret / always_T / always_G (HL estimate, two-sided 0.902 interval [lo, hi]).",
          "log(1.01) taken from thresholds.1_percent (asserted equal to math.log(1.01)). Dagger marks tables whose fixed oracle is the tree (1590, 46919).", "Table names from per_table.csv. Plotted values: runs/C02-fig-am15b/plotted_values.csv"]
(OUT / "SOURCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("ok")

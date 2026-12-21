"""AM-19 figure for the C02 paper (fig:am16): per-table violation pair rate of TabPFN-3.5 (A1), LimiX-2 (A25, confirmatory H1x),
TabICLv2 (A13, exploratory) and, since S41 (merge of the former Figure 2 into this figure), unconstrained LightGBM (A3). Extends runs/C02-fig-am17/make_fig.py with a third marker set; reads runs/ only, writes to paper/c02_kbs/figures.
Run from the project root:  C:/Users/Shlok/envs/prp4-lattice312/Scripts/python.exe -I paper/c02_kbs/make_am19_figure.py
Inputs: runs/C02-am19-analysis/h1x.json (per_table a25, a1, a13), runs/C02-fig-am17/plotted_values.csv (14 tables, TabPFN-3.5 and TabICLv2; names)."""
import csv, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "paper/c02_kbs/figures"
INP = [ROOT / "runs/C02-am19-analysis/h1x.json", ROOT / "runs/C02-fig-am17/plotted_values.csv", ROOT / "runs/C02-fig-h1-per-table/per_table.csv"]
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()

h1x = json.loads(INP[0].read_text(encoding="utf-8"))
assert h1x["ladder"]["word"] == "SUPPORT" and h1x["dropped"] == [] and len(h1x["evaluable"]) == 13
pt = h1x["per_table"]
old = {r["table"]: r for r in csv.DictReader(open(INP[1], encoding="utf-8"))}
lgb = {r["table"]: float(r["rate"]) for r in csv.DictReader(open(INP[2], encoding="utf-8")) if r["model"] == "LightGBM"}
data = []
for t, r in old.items():
    pf = float(r["tabpfn35_vpr"]) if r["tabpfn35_vpr"] else None
    icl = float(r["tabicl_v2_vpr"])
    lx = None
    if t in pt:
        lx = pt[t]["a25"]
        assert abs(pt[t]["a1"] - pf) < 5e-7, t           # signed A1 file holds 6 decimals
        assert abs(pt[t]["a13"] - icl) < 1e-12, t
        assert abs(pt[t]["a3"] - lgb[t]) < 5e-7, t        # LightGBM value of the H1 figure file, 6 decimals
    lg = pt[t]["a3"] if t in pt else None
    data.append((t, r["name"], pf, lx, icl, lg))
assert sum(1 for d in data if d[3] is not None) == 13 and all(d[3] > 0.05 for d in data if d[3] is not None)
data.sort(key=lambda d: (d[2] is None, d[2] if d[2] is not None else 0))   # ascending TabPFN-3.5; UCI-304 last
SHORT = {"polish_companies_bankruptcy": "polish_bankr.", "GiveMeSomeCredit": "GiveMeCredit", "credit_card_clients_default": "credit_card", "compas-two-years": "compas"}
RERUN = {"196", "982", "46929", "46950"}; RR = "\u2020"

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
                     "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORG, GRN, PUR = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
mm = 25.4
fig, ax = plt.subplots(figsize=(150 / mm, 82 / mm))
ax.axhline(0.05, color="black", lw=1.0, ls=(0, (4, 3)), zorder=1)
for i, (t, nm, pf, lx, icl, lg) in enumerate(data):
    vals = [v for v in (pf, lx, icl, lg) if v is not None]
    ax.plot([i, i], [min(vals), max(vals)], color="#777777", lw=0.9, zorder=2)
    if pf is not None:
        ax.plot(i, pf, "o", ms=5.5, color=BLUE, zorder=3)
    if lx is not None:
        ax.plot(i, lx, "D", ms=5, color=GRN, zorder=4)
    ax.plot(i, icl, "s", ms=5, color=ORG, mfc="white", mew=1.3, zorder=3)
    if lg is not None:
        ax.plot(i, lg, "^", ms=5, color=PUR, zorder=3)
ax.set_xticks(range(len(data)))
ax.set_xticklabels([f"{t}{RR if t in RERUN else ''} {SHORT.get(nm, nm)}" for t, nm, *_ in data], rotation=50, ha="right", rotation_mode="anchor", fontsize=7)
ax.set_xlim(-0.6, len(data) - 0.2); ax.set_ylim(-0.02, 0.86)
ax.set_ylabel("Violation pair rate of the table"); ax.set_xlabel("OpenML table id and name (ordered by TabPFN-3.5 rate; \u2020 AM-17 rerun of TabICLv2)")
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
h = [Line2D([], [], marker="o", color=BLUE, ls="", ms=5.5, label="TabPFN-3.5"),
     Line2D([], [], marker="D", color=GRN, ls="", ms=5, label="LimiX-2 (H1x)"),
     Line2D([], [], marker="s", color=ORG, mfc="white", mew=1.3, ls="", ms=5, label="TabICLv2"),
     Line2D([], [], marker="^", color=PUR, ls="", ms=5, label="LightGBM"),
     Line2D([], [], color="black", ls=(0, (4, 3)), lw=1.0, label="Anchor 0.05")]
ax.legend(handles=h, loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc", ncol=3, columnspacing=0.9, handletextpad=0.3)
fig.tight_layout()
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "am19_vpr.pdf"); fig.savefig(FIG / "am19_vpr.png", dpi=600)
with open(FIG / "am19_vpr_plotted_values.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["table", "name", "tabpfn35_a1", "limix2_a25", "tabiclv2_a13", "lightgbm_a3"])
    for t, nm, pf, lx, icl, lg in data:
        w.writerow([t, nm, "" if pf is None else pf, "" if lx is None else lx, icl, "" if lg is None else lg])
lines = ["# SOURCE: am19_vpr", "", f"Script: paper/c02_kbs/make_am19_figure.py (md5 {md5(__file__)})", "", "Inputs (md5):"]
lines += [f"- {p.relative_to(ROOT).as_posix()}  {md5(p)}" for p in INP]
lines += ["", "Asserted: H1x class word SUPPORT, no dropped table, 13 evaluable tables, all A25 values above 0.05; A1 values equal the signed per-table file to 6 decimals; A13 values equal runs/C02-am17 per_table A13; A3 values equal the LightGBM rate of runs/C02-fig-h1-per-table/per_table.csv to 6 decimals (S41 merge of the former Figure 2).",
          "UCI-304 has no signed TabPFN-3.5 value and no LimiX-2 unit (tier-A table dropped from H1 and H1x by the missing-arm rule): TabICLv2 only.",
          "No intervals plotted (point values only). Plotted values: paper/c02_kbs/figures/am19_vpr_plotted_values.csv"]
(FIG / "am19_vpr.SOURCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("ok", len(data))

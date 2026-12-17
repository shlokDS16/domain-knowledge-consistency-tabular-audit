"""AM-17 (exploratory): per-table violation pair rate of TabPFN-3.5 and TabICLv2. Reads runs/ only.
Run from project root: C:/Users/Shlok/envs/prp4-lattice312/Scripts/python.exe -I runs/C02-fig-am17/make_fig.py"""
import csv, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/C02-fig-am17"; FIG = ROOT / "paper/c02_kbs/figures"
INP = [ROOT / "runs/C02-am17/am17_figure.csv", ROOT / "runs/C02-am17/am17.json", ROOT / "runs/C02-fig-h1-per-table/per_table.csv"]
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()

fig_rows = {r["table"]: r for r in csv.DictReader(open(INP[0], encoding="utf-8"))}
am = json.loads(INP[1].read_text(encoding="utf-8"))
pt = {r["table"]: r for r in csv.DictReader(open(INP[2], encoding="utf-8")) if r["model"] == "TabPFN-3.5"}
NAMES = {t: r["name"] for t, r in pt.items()}; NAMES["UCI-304"] = "BlogFeedback"   # name from data/cards/c02_UCI-304.md
SHORT = {"polish_companies_bankruptcy": "polish_bankr.", "GiveMeSomeCredit": "GiveMeCredit", "credit_card_clients_default": "credit_card", "compas-two-years": "compas"}
assert am.get("not_evaluable", []) == []
data = []
for t, r in fig_rows.items():
    if t in am.get("not_evaluable", []):
        continue
    icl = float(r["tabicl_v2_vpr"]); assert abs(icl - am["per_table"]["A13"][t]) < 1e-12
    pf = float(r["tabpfn35_vpr"]) if r["tabpfn35_vpr"] else None
    if pf is not None:
        assert abs(pf - float(pt[t]["rate"])) < 5e-7, t          # per_table.csv holds 6 decimals
    data.append((t, pf, icl))
data.sort(key=lambda d: (d[1] is None, d[1] if d[1] is not None else 0))   # ascending TabPFN-3.5; UCI-304 last
OUT.mkdir(exist_ok=True)
with open(OUT / "plotted_values.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["table", "name", "tabpfn35_vpr", "tabicl_v2_vpr"])
    for t, pf, icl in data: w.writerow([t, NAMES[t], "" if pf is None else pf, icl])

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
RERUN = {"196", "982", "46929", "46950"}; RR = "†"
BLUE, ORG = "#0072B2", "#D55E00"
mm = 25.4
fig, ax = plt.subplots(figsize=(140 / mm, 80 / mm))
ax.axhline(0.05, color="black", lw=1.0, ls=(0, (4, 3)), zorder=1)
for i, (t, pf, icl) in enumerate(data):
    if pf is not None:
        ax.plot([i, i], [pf, icl], color="#777777", lw=0.9, zorder=2)
        ax.plot(i, pf, "o", ms=5.5, color=BLUE, zorder=3)
    ax.plot(i, icl, "s", ms=5, color=ORG, mfc="white", mew=1.3, zorder=3)
ax.set_xticks(range(len(data)))
ax.set_xticklabels([f"{t}{RR if t in RERUN else ''} {SHORT.get(NAMES[t], NAMES[t])}" for t, pf, _ in data], rotation=50, ha="right", rotation_mode="anchor", fontsize=7)

ax.set_xlim(-0.6, len(data) - 0.2); ax.set_ylim(-0.02, 0.76)
ax.set_ylabel("Violation pair rate of the table"); ax.set_xlabel("OpenML table id and name (ordered by TabPFN-3.5 rate; † AM-17 rerun)")
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
h = [Line2D([], [], marker="o", color=BLUE, ls="", ms=5.5, label="TabPFN-3.5"),
     Line2D([], [], marker="s", color=ORG, mfc="white", mew=1.3, ls="", ms=5, label="TabICLv2"),
     Line2D([], [], color="black", ls=(0, (4, 3)), lw=1.0, label="Anchor 0.05")]
ax.legend(handles=h, loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc", ncol=3, columnspacing=1.0, handletextpad=0.3)
fig.tight_layout()
FIG.mkdir(parents=True, exist_ok=True)
for d in (OUT, FIG):
    fig.savefig(d / "am17_vpr.pdf"); fig.savefig(d / "am17_vpr.png", dpi=600)
lines = ["# SOURCE: am17_vpr", "", f"Script: runs/C02-fig-am17/make_fig.py (md5 {md5(__file__)})", "", "Inputs (md5):"]
lines += [f"- {p.relative_to(ROOT).as_posix()}  {md5(p)}" for p in INP]
lines += ["", "Checks asserted in script: TabICLv2 values equal am17.json per_table.A13; TabPFN-3.5 values equal per_table.csv (model == TabPFN-3.5) to 6 decimals; am17.json not_evaluable is empty (42192 included); tick labels shortened for polish_companies_bankruptcy and GiveMeSomeCredit; dagger marks AM-17 rerun tables 196, 982, 46929, 46950.",
          "UCI-304 has no signed TabPFN-3.5 value (empty in am17_figure.csv): TabICLv2 only.", "Plotted values: runs/C02-fig-am17/plotted_values.csv", "No intervals plotted (point values only)."]
(OUT / "SOURCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("ok", len(data))

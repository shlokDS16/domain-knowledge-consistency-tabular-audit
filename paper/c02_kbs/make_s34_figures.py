"""PG8 figures s34_h1c_grid and s34_flips_table. Reads only signed run files; no fits, no statistics.
Run: python -I make_s34_figures.py   (from anywhere). Output: figures/s34_*.pdf and .png (300 dpi).
Width 5.2 in = 0.8 x 468 pt (elsarticle review/3p \\textwidth), so printed text size = font size here."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#555555"   # Okabe-Ito
W = 468 * 0.8 / 72.27                                   # inches
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)

def hl_row(ax, y, est, lo, hi, color, marker="o", filled=True):
    ax.plot([lo, hi], [y, y], color=color, lw=1.4, solid_capstyle="butt", zorder=3)
    ax.plot([est], [y], marker, ms=5.5, color=color, mfc=color if filled else "white", mew=1.1, zorder=4)

# ---------------- figure 1: H1c by grid ----------------
e = json.load(open(ROOT / "runs/C02-am11-e1sens/e1_sens.json"))
ov = json.load(open(ROOT / "runs/C02-am11-overlay/analysis.json"))
main_t = e["matched"]["i_marginal_grid"]["H1c"]["tables"]        # main grid, same 12 tables
marg_t = e["sensitivities"]["i_marginal_grid"]["H1c"]["tables"]  # sensitivity (i), 12 tables
assert set(main_t) == set(marg_t) and len(main_t) == 12
hl_main13 = ov["hypotheses"]["H1c"]["primary"]
hl_main12 = e["matched"]["i_marginal_grid"]["H1c"]["est"]
hl_marg = e["sensitivities"]["i_marginal_grid"]["H1c"]["est"]
order = sorted(main_t, key=lambda t: main_t[t])

fig = plt.figure(figsize=(W, 4.5))
gs = fig.add_gridspec(2, 1, height_ratios=[12, 4.8], hspace=0.28, left=0.19, right=0.985, top=0.9, bottom=0.115)
ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax)
ys = range(len(order))
for y, t in zip(ys, order):
    ax.plot([main_t[t], marg_t[t]], [y, y], color="#bbbbbb", lw=0.9, zorder=1)
ax.scatter([main_t[t] for t in order], list(ys), s=22, color=BLUE, zorder=3, label="Main probe grid")
ax.scatter([marg_t[t] for t in order], list(ys), s=22, marker="s", facecolor="white", edgecolor=ORANGE, linewidths=1.1,
           zorder=3, label="Marginal grid (i)")
ax.axvline(0, color="black", lw=0.8, zorder=0)
ax.set_yticks(list(ys)); ax.set_yticklabels(order); ax.set_ylim(-0.7, len(order) - 0.3)
ax.set_ylabel("OpenML table"); ax.tick_params(labelbottom=False)
ax.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.2)
ax.text(0.0, 1.03, "Per table", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
ax.text(0.99, 1.03, "difference to the left of 0 = LightGBM violates more", transform=ax.transAxes, fontsize=7, ha="right", va="bottom", color=GREY)

rows = [(2, "Main, 13 tables\n(registered)", hl_main13, BLUE, "o", True),
        (1, "Main, same\n12 tables", hl_main12, BLUE, "o", True),
        (0, "Grid (i),\n12 tables", hl_marg, ORANGE, "s", False)]
for y, lab, h, c, m, f in rows:
    hl_row(ax2, y, h["est"], h["lo"], h["hi"], c, m, f)
ax2.axvline(0, color="black", lw=0.8, zorder=0)
ax2.set_yticks([r[0] for r in rows]); ax2.set_yticklabels([r[1] for r in rows], fontsize=7); ax2.set_ylim(-0.7, 2.7)
ax2.text(0.0, 1.06, "Hodges\u2013Lehmann median, exact 95% interval", transform=ax2.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
ax2.set_xlabel("Violation pair rate, TabPFN-3.5 minus LightGBM")
ax.set_xlim(-0.25, 0.47)
save(fig, "s34_h1c_grid")

# ---------------- figure 2: decision flips per table ----------------
f = json.load(open(ROOT / "runs/C02-am15-flips/flips.json"))
a1, a3 = f["A1"]["dfr"], f["A3"]["dfr"]
d_prim = f["A2_difference"]["dfr"]["values"]
sv = f["sensitivity_table_values"]
alt = sv["('base', 'beside', 0.001)"]
prim = sv["('base', 'primary', 0.001)"]
tabs = list(a1)
# cross-check: sensitivity table at base grid, primary threshold, tol 1e-3 equals the headline per-table values
for t in tabs:
    assert abs(prim["A1"][t]["dfr"] - a1[t]) < 1e-12 and abs(prim["A3"][t]["dfr"] - a3[t]) < 1e-12
d_alt = {t: alt["A1"][t]["dfr"] - alt["A3"][t]["dfr"] for t in tabs}
order = sorted(tabs, key=lambda t: d_prim[t])
hl_p = f["A2_difference"]["dfr"]["hl95"]
# alternative-threshold HL: sign-off table values only; recorded in FIGURES_S34.md (STAT_SIGNOFF_AM15A_S31.md, "Beside")
hl_a = dict(est=0.0056, lo=-0.0012, hi=0.0166)

fig = plt.figure(figsize=(W, 3.7))
gs = fig.add_gridspec(2, 2, height_ratios=[13, 2.6], width_ratios=[1, 1.15], hspace=0.28, wspace=0.08,
                      left=0.115, right=0.985, top=0.9, bottom=0.12)
axl = fig.add_subplot(gs[0, 0]); axr = fig.add_subplot(gs[0, 1], sharey=axl)
axb = fig.add_subplot(gs[1, 1], sharex=axr)
ys = list(range(len(order)))
for y, t in zip(ys, order):
    axl.plot([a3[t], a1[t]], [y, y], color="#bbbbbb", lw=0.9, zorder=1)
axl.scatter([a1[t] for t in order], ys, s=22, color=BLUE, zorder=3, label="TabPFN-3.5")
axl.scatter([a3[t] for t in order], ys, s=22, marker="s", facecolor="white", edgecolor=ORANGE, linewidths=1.1, zorder=3, label="LightGBM")
axl.set_yticks(ys); axl.set_yticklabels(order); axl.set_ylim(-0.7, len(order) - 0.3)
axl.set_ylabel("OpenML table"); axl.set_xlabel("Decision-flip rate")
axl.set_xlim(-0.01, 0.25); axl.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.2)
axl.text(0.0, 1.03, "Per table", transform=axl.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
axr.scatter([d_prim[t] for t in order], ys, s=22, color=BLUE, zorder=3, label="Training prevalence or median")
axr.scatter([d_alt[t] for t in order], ys, s=22, marker="D", facecolor="white", edgecolor=GREY, linewidths=1.0, zorder=3, label="0.5 or training mean")
for y, t in zip(ys, order):
    axr.plot([d_alt[t], d_prim[t]], [y, y], color="#dddddd", lw=0.8, zorder=1)
axr.axvline(0, color="black", lw=0.8, zorder=0); axr.tick_params(labelleft=False, labelbottom=False)
axr.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.2)
axr.text(0.0, 1.03, "TabPFN-3.5 minus LightGBM", transform=axr.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
hl_row(axb, 1, hl_p["est"], hl_p["lo"], hl_p["hi"], BLUE, "o", True)
hl_row(axb, 0, hl_a["est"], hl_a["lo"], hl_a["hi"], GREY, "D", False)
axb.axvline(0, color="black", lw=0.8, zorder=0)
axb.set_yticks([1, 0]); axb.set_yticklabels(["primary", "alternative"], fontsize=7); axb.set_ylim(-0.8, 1.8)
axb.set_xlabel("Difference in decision-flip rate"); axb.set_xlim(-0.04, 0.22)
axb.text(0.0, 1.1, "Hodges\u2013Lehmann median, exact 95% interval", transform=axb.transAxes, fontsize=7, va="bottom")
save(fig, "s34_flips_table")
print("ok", W)

# ---------------- S34 controller: plotted values to run directories (provenance rule) ----------------
import csv
d1 = ROOT / "runs/C02-fig-s34-h1c-grid"; d1.mkdir(parents=True, exist_ok=True)
with open(d1 / "values.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["table", "h1c_main_grid", "h1c_marginal_grid_i"])
    for t in sorted(main_t): w.writerow([t, main_t[t], marg_t[t]])
    for lab, h in [("HL_main_13_registered", hl_main13), ("HL_main_same_12", hl_main12), ("HL_marginal_i_12", hl_marg)]:
        w.writerow([lab, h["est"], f'{h["lo"]};{h["hi"]}'])
(d1 / "MANIFEST.md").write_text("Figure s34_h1c_grid (PRP4-S34). Script paper/c02_kbs/make_s34_figures.py. Sources: runs/C02-am11-e1sens/e1_sens.json "
    "matched.i_marginal_grid.H1c and sensitivities.i_marginal_grid.H1c; runs/C02-am11-overlay/analysis.json hypotheses.H1c.primary. "
    "Signed: STAT_SIGNOFF_S25.md sections C, E items 1 and 7. Caption: paper/c02_kbs/FIGURES_S34.md.\n", encoding="utf-8")
d2 = ROOT / "runs/C02-fig-s34-flips"; d2.mkdir(parents=True, exist_ok=True)
with open(d2 / "values.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["table", "dfr_tabpfn_A1", "dfr_lightgbm_A3", "diff_primary", "diff_alternative"])
    for t in sorted(tabs): w.writerow([t, a1[t], a3[t], d_prim[t], d_alt[t]])
    w.writerow(["HL_primary", hl_p["est"] if isinstance(hl_p, dict) else hl_p, str(hl_p), "", ""])
    w.writerow(["HL_alternative_from_signoff", hl_a["est"], f'{hl_a["lo"]};{hl_a["hi"]}', "", ""])
(d2 / "MANIFEST.md").write_text("Figure s34_flips_table (PRP4-S34). Script paper/c02_kbs/make_s34_figures.py. Sources: runs/C02-am15-flips/flips.json "
    "(A1.dfr, A3.dfr, A2_difference.dfr, sensitivity_table_values base/beside/primary 0.001). Alternative-threshold HL 0.0056 [-0.0012, 0.0166] "
    "is typed from research/revamp/audits/STAT_SIGNOFF_AM15A_S31.md ('Beside' line); not stored in flips.json. Caption: paper/c02_kbs/FIGURES_S34.md.\n", encoding="utf-8")
print("values written")

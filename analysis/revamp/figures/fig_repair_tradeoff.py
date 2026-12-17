"""Figure B: loss price (E2, exploratory) against prediction-time multiple (E4, descriptive) of each post-hoc repair of TabPFN-3.5, CPU and GPU panels, strata never pooled.
Reads only: runs/C02-am11-overlay/secondary.json (H2 ranking table: per-table price values, Hodges-Lehmann median and exact interval per arm),
runs/C02-am13-e4/e4_multiples.csv (CPU), runs/C02-am14-e4-gpu/e4_multiples_gpu.csv (GPU). Stratum B >= 128 only.
Nothing is re-estimated: the y value of an arm is the stored HL median (and exact 95% interval) over the tables that entered the price; the x value is the median of the stored
per-table multiples of the timed tables (AM-13 convention: TFM-family drift cells kept, LightGBM-family drift cells dropped). Faint markers are the per-table pairs (price, multiple)
of tables that have both. Native monotone LightGBM (A4) has a CPU multiple only against plain LightGBM (A3), not against TabPFN-3.5; it is drawn in the CPU panel with its own reference.
A6 and A17 have no timing in runs/ and are omitted.
Run from the project root:  python -I analysis/revamp/figures/fig_repair_tradeoff.py   (needs numpy, matplotlib; env prp4-lattice312 works)"""
import csv, hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEC = ROOT / "runs/C02-am11-overlay/secondary.json"
CPU = ROOT / "runs/C02-am13-e4/e4_multiples.csv"
GPU = ROOT / "runs/C02-am14-e4-gpu/e4_multiples_gpu.csv"
OUT = ROOT / "runs/C02-fig-repair-tradeoff"
FIG = ROOT / "paper/c02_kbs/figures"
STRATUM = "B>=128"
# plot key -> (timing arm in e4 csv, price key in secondary.json, group in secondary.json, label)
ARMS = [("A2", "A2", "A2", "TabPFN/TabICLv2", "A2 grid isotonic projection"),
        ("A8a", "A8a", "A8a", "TabPFN/TabICLv2", "A8a rearrangement"),
        ("A15a", "A15a", "A15a", "TabPFN/TabICLv2", "A15a prediction rule reshaping"),
        ("A16a_a01", "A16a", "A16a_a01", "A16 (tolerance-based, own column, not ranked against the others)", "A16a conformal alignment, a01"),
        ("A16a_a05", "A16a", "A16a_a05", "A16 (tolerance-based, own column, not ranked against the others)", "A16a conformal alignment, a05")]
NATIVE = ("A4", "A4", "LightGBM")
STYLE = {"A2": ("o", "#0072B2"), "A8a": ("s", "#D55E00"), "A15a": ("^", "#009E73"), "A16a_a01": ("D", "#CC79A7"), "A16a_a05": ("v", "#E69F00"), "A4": ("P", "#000000")}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_times(path, drop_drift):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["stratum"] != STRATUM:
            continue
        if drop_drift(r["arm"]) and r["drift"] == "True":
            continue
        out.setdefault(r["arm"], {})[r["table"]] = float(r["multiple"])
    return out


def load_prices():
    d = json.loads(SEC.read_text(encoding="utf-8"))
    h2 = [s for s in d["sections"] if s["title"].startswith("H2 ranking table")][0]["items"]
    return h2


def build():
    h2 = load_prices()
    times = {"CPU": load_times(CPU, lambda a: a in ("A4", "A5", "A8b", "A15b", "A16b")), "GPU": load_times(GPU, lambda a: False)}
    rows, summ = [], []
    for dev in ("CPU", "GPU"):
        for key, tarm, pkey, grp, label in ARMS:
            pr = h2[grp]["arms"][pkey]
            tm = times[dev].get(tarm, {})
            if not tm:
                continue
            both = [t for t in tm if t in pr["values"]]
            for t in sorted(tm):
                rows.append(dict(device=dev, arm=key, table=t, multiple=tm[t], price=pr["values"].get(t, ""), has_price=int(t in pr["values"])))
            summ.append(dict(device=dev, arm=key, timing_arm=tarm, reference="plain LightGBM (A3)" if key == "A4" else "plain TabPFN-3.5 (A1)",
                             n_timed=len(tm), median_multiple=float(np.median(list(tm.values()))), n_timed_with_price=len(both),
                             price_hl=pr["est"], price_lo=pr["lo"], price_hi=pr["hi"], price_m=pr["m"], price_base=pr["base"]))
    return rows, summ


def plot(rows, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    mm = 25.4
    NL = chr(10)
    OFF = {"A2": 0.92, "A8a": 1.08, "A16a_a01": 0.92, "A16a_a05": 1.08}   # horizontal offset (factor on log x) so that arms at the same multiple stay visible
    fig, axs = plt.subplots(1, 2, figsize=(190 / mm, 92 / mm), sharey=True)
    for ax, dev in zip(axs, ("CPU", "GPU")):
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
        ax.axhline(0, color="#777777", lw=0.8, zorder=1)
        ax.axvline(1, color="#777777", lw=0.8, ls=(0, (4, 3)), zorder=1)
        for s in [s for s in summ if s["device"] == dev]:
            mk, col = STYLE[s["arm"]]
            native = s["arm"] == "A4"
            f = OFF.get(s["arm"], 1.0)
            pts = [r for r in rows if r["device"] == dev and r["arm"] == s["arm"] and r["has_price"]]
            ax.plot([f * r["multiple"] for r in pts], [100 * r["price"] for r in pts], mk, ms=3.6, color=col, mfc="none" if native else col, alpha=0.5, mew=0.8, zorder=2, ls="none")
            ax.errorbar(f * s["median_multiple"], 100 * s["price_hl"], yerr=[[100 * (s["price_hl"] - s["price_lo"])], [100 * (s["price_hi"] - s["price_hl"])]], fmt=mk, ms=7.0,
                        color=col, mfc="white" if native else col, mec="black", mew=1.0, ecolor=col, elinewidth=1.3, capsize=3, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(0.5, 90)
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_ylim(-3, 120)
        ax.set_yticks([-1, 0, 1, 2, 5, 10, 20, 50, 100])
        ax.set_yticklabels(["-1", "0", "1", "2", "5", "10", "20", "50", "100"])
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Prediction-time multiple (log scale)")
        n = sorted({s["n_timed"] for s in summ if s["device"] == dev and s["arm"] != "A4"})[0]
        ax.text(0.0, 1.02, f"{dev}, {n} timed tables", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    axs[0].set_ylabel("Loss price of the repair (%, symlog)")
    h = [Line2D([], [], marker=STYLE[k][0], color=STYLE[k][1], ls="none", ms=6.5, mec="black", mew=0.8, label=lab) for k, _, _, _, lab in ARMS]
    h.append(Line2D([], [], marker="o", color="#777777", ls="none", ms=3.6, alpha=0.6, label="faint: one table"))
    h.append(Line2D([], [], marker="o", color="#777777", mec="black", ls="none", ms=7, label="large: arm median, 95% interval"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "repair_tradeoff.pdf")
    fig.savefig(FIG / "repair_tradeoff.png", dpi=300)


def main():
    rows, summ = build()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "values_per_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["device", "arm", "table", "multiple", "price", "has_price"])
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "values_per_arm.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    plot(rows, summ)
    script = Path(__file__).resolve()
    man = dict(figure="paper/c02_kbs/figures/repair_tradeoff.pdf", script=str(script.relative_to(ROOT)).replace("\\", "/"), script_md5=md5(script),
               inputs={str(p.relative_to(ROOT)).replace("\\", "/"): md5(p) for p in (SEC, CPU, GPU)}, stratum=STRATUM,
               outputs={e: md5(FIG / f"repair_tradeoff.{e}") for e in ("pdf", "png")}, values={f: md5(OUT / f) for f in ("values_per_table.csv", "values_per_arm.csv")})
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    for s in summ:
        print(s["device"], s["arm"], s["n_timed"], round(s["median_multiple"], 2), round(100 * s["price_hl"], 2), round(100 * s["price_lo"], 2), round(100 * s["price_hi"], 2), s["n_timed_with_price"])


if __name__ == "__main__":
    main()

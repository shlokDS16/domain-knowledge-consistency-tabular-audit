"""Figure: per-table H1 estimates (violation pair rate, VPR) of TabPFN-3.5 (A1) and LightGBM (A3) with descriptive intervals.
Reads runs/C02-am11-overlay only (results/*.curves.npz, floors/). Writes runs/C02-fig-h1-per-table/ and paper/c02_kbs/figures/h1_per_table.{pdf,png}.
Run from the project root:  python -I analysis/revamp/figures/fig_h1_per_table.py   (needs numpy, matplotlib; env prp4-lattice312 works)
Point estimate = the analysed table VPR (frozen rule: per documented feature the mean over seeds 0-2 of pooled-fold pair rates, then median over features),
recomputed from the saved grid curves with the A1 flat-row floor on both arms, exactly as analyze_main.build_data does.
Interval (DESCRIPTIVE): percentile bootstrap over probe rows (the unit that carries the pairs) within each seed x feature, pooling folds, B=2000,
fixed seed; the whole estimator (seed mean, feature median) is recomputed per replicate. The confirmatory unit is the table, so these show
within-table sampling spread of each table value only; they do not enter any test."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MAIN = ROOT / "analysis/revamp/main"
sys.path.insert(0, str(MAIN))
from endpoints import dedup_rows          # noqa: E402
import constants as K                     # noqa: E402

RUN = ROOT / "runs/C02-am11-overlay"
OUT = ROOT / "runs/C02-fig-h1-per-table"
FIG = ROOT / "paper/c02_kbs/figures"
SEED, B = 20261208, 2000
SEEDS = K.TIER_A_SEEDS
TOL, MINP = K.E1_TOLERANCE, K.MIN_ADMISSIBLE_PAIRS
ITEM = {"A1": "tfm_grid", "A3": "gbdt_lgb"}
MODEL = {"A1": "TabPFN-3.5", "A3": "LightGBM"}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def hl(x):
    x = np.asarray(x, float)
    w = [(x[i] + x[j]) / 2 for i in range(len(x)) for j in range(i, len(x))]
    return float(np.median(w))


def signs():
    cfg = json.loads((MAIN / "main_config.json").read_text(encoding="utf-8"))
    s = {}
    for r in csv.DictReader(open(ROOT / cfg["sign_file"], encoding="utf-8")):
        s[(str(r["table_id"]), r["feature"])] = 1 if str(r["sign"]).strip() in ("+", "1", "+1") else -1
    return cfg, s


def curves(table, seed, arm):
    p = RUN / "results" / f"{table}__s{seed}__{ITEM[arm]}.curves.npz"
    if not p.is_file():
        return None, p
    z = np.load(p)
    acc = {}
    for k in z.files:
        parts = k.split("__")
        if parts[0] != arm or parts[-1] != "x":
            continue
        name, fold = "__".join(parts[1:-2]), parts[-2]
        acc.setdefault(name, {})[fold] = (z[k], z["__".join(parts[:-1] + ["f"])])
    return {n: [v[f] for f in sorted(v)] for n, v in acc.items()}, p


def row_counts(parts, sign, floor):
    """Per admissible row (npairs, violating pairs), same rules as endpoints.curve_vpr, folds pooled."""
    n, v = [], []
    for x, f in parts:
        for xs, fs in dedup_rows(x, f):
            npair = len(xs) - 1
            if npair < max(MINP, 1):
                continue
            rg = float(fs.max() - fs.min())
            if rg < 100.0 * floor:
                continue
            d = np.diff(fs) * sign
            n.append(npair)
            v.append(int((d < -TOL * rg).sum()) if rg > 0 else 0)
    return np.array(n), np.array(v)


def table_rows(table, arm, S, floor, inputs):
    """{seed: {feature: (n, v)}} or None."""
    out = {}
    for sd in SEEDS:
        cv, p = curves(table, sd, arm)
        if cv is None:
            return None
        inputs[str(p.relative_to(ROOT)).replace("\\", "/")] = md5(p)
        out[sd] = {}
        for name, parts in cv.items():
            n, v = row_counts(parts, S.get((table, name), 1), floor)
            if n.sum():
                out[sd][name] = (n, v)
    return out


def estimate(tr):
    per = {}
    for sd, d in tr.items():
        for name, (n, v) in d.items():
            per.setdefault(name, []).append(v.sum() / n.sum())
    return float(np.median([np.mean(x) for x in per.values()])), len(per)


def boot(tr, rng):
    names = sorted({k for d in tr.values() for k in d})
    est = np.empty(B)
    per = {nm: [] for nm in names}
    for sd, d in tr.items():
        for nm, (n, v) in d.items():
            idx = rng.integers(0, len(n), size=(B, len(n)))
            per[nm].append(v[idx].sum(1) / n[idx].sum(1))
    feat = np.stack([np.mean(per[nm], axis=0) for nm in names], 0)
    est = np.median(feat, axis=0)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def names_from_cards():
    nm = {}
    for p in (ROOT / "data/cards").glob("c02_*.md"):
        first = p.read_text(encoding="utf-8").splitlines()[0]
        # "# Dataset card: 196 autoMpg (PRP4 ...)"
        t = first.split("Dataset card:")[-1].split("(")[0].strip().split(" ", 1)
        nm[p.stem[4:]] = t[1].strip() if len(t) > 1 else ""
    return nm


def compute():
    cfg, S = signs()
    tabs = [t for g in cfg["tier_a"].values() for t in g]
    cls = {t: g for g, ts in cfg["tier_a"].items() for t in ts}
    names = names_from_cards()
    rng = np.random.default_rng(SEED)
    inputs, rows = {}, []
    for t in tabs:
        fp = RUN / "floors" / f"{t}.json"
        fl = json.loads(fp.read_text(encoding="utf-8"))["floor_abs_p99"]
        inputs[str(fp.relative_to(ROOT)).replace("\\", "/")] = md5(fp)
        for arm in ("A1", "A3"):
            tr = table_rows(t, arm, S, fl, inputs)
            if tr is None:
                continue
            e, nf = estimate(tr)
            lo, hi = boot(tr, rng)
            npairs = int(np.mean([sum(n.sum() for n, _ in d.values()) / max(len(d), 1) for d in tr.values()]))
            nrows = int(np.mean([sum(len(n) for n, _ in d.values()) / max(len(d), 1) for d in tr.values()]))
            rows.append(dict(table=t, name=names.get(t, ""), cls=cls[t], model=MODEL[arm], arm=arm, n_features=nf, n_rows_per_feature_seed=nrows,
                             n_pairs_per_feature_seed=npairs, rate=e, lo=lo, hi=hi))
    return rows, inputs


def main():
    rows, inputs = compute()
    # reconcile with the analysed H1: 13 tables enter, HL median must equal analysis.json primary
    an = json.loads((RUN / "analysis.json").read_text(encoding="utf-8"))["hypotheses"]["H1"]["primary"]
    h1 = {r["table"]: r["rate"] for r in rows if r["arm"] == "A1"}
    inH1 = {t: v for t, v in h1.items() if t != "UCI-304"}   # UCI-304 is dropped in analysis.json "dropped" (seeds 0,1 missing)
    est = hl(list(inH1.values()))
    assert len(inH1) == an["m"] == 13, (len(inH1), an["m"])
    assert abs(est - an["est"]) < 1e-9, (est, an["est"])
    rows = [r for r in rows if r["table"] in inH1]
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["table", "name", "cls", "model", "n_features", "n_rows_per_feature_seed", "n_pairs_per_feature_seed", "rate", "lo", "hi"]
    with open(OUT / "per_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["model"], -r["rate"])):
            w.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]) for k in keys})
    script = Path(__file__).resolve()
    man = dict(figure="paper/c02_kbs/figures/h1_per_table.pdf", script=str(script.relative_to(ROOT)).replace("\\", "/"), script_md5=md5(script),
               bootstrap_seed=SEED, B=B, interval_method="percentile bootstrap (2.5, 97.5) over probe rows within each seed x feature, folds pooled; whole estimator "
               "(seed mean, feature median) recomputed per replicate; descriptive only", point_estimate="analysed table VPR recomputed from saved curves with the A1 floor",
               reconciliation=dict(h1_tables=sorted(inH1), hl_est=est, analysis_json_est=an["est"], hl_lo=an["lo"], hl_hi=an["hi"]), inputs=inputs,
               inputs_md5_analysis_json=md5(RUN / "analysis.json"))
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    plot(rows, an)
    for ext in ("pdf", "png"):
        man.setdefault("outputs", {})[ext] = md5(FIG / f"h1_per_table.{ext}")
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("ok", est, len(rows))


def plot(rows, an):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    A = {r["table"]: r for r in rows if r["arm"] == "A1"}
    L = {r["table"]: r for r in rows if r["arm"] == "A3"}
    order = sorted(A, key=lambda t: A[t]["rate"])         # ascending, top of axis = highest
    y = np.arange(len(order))
    mm = 25.4
    fig, ax = plt.subplots(figsize=(190 / mm, 100 / mm))
    ax.axvspan(an["lo"], an["hi"], color="#bdbdbd", alpha=0.45, lw=0, zorder=0)
    ax.axvline(an["est"], color="#555555", lw=1.0, zorder=1)
    ax.axvline(0.05, color="black", lw=1.0, ls=(0, (4, 3)), zorder=1)
    dy = 0.17
    for i, t in enumerate(order):
        a = A[t]
        ax.errorbar(a["rate"], i + dy, xerr=[[a["rate"] - a["lo"]], [a["hi"] - a["rate"]]], fmt="o", ms=5.2, color="#0072B2", mfc="#0072B2",
                    ecolor="#0072B2", elinewidth=1.1, capsize=2, zorder=3)
        if t in L:
            l = L[t]
            ax.errorbar(l["rate"], i - dy, xerr=[[l["rate"] - l["lo"]], [l["hi"] - l["rate"]]], fmt="s", ms=4.8, color="#D55E00", mfc="white",
                        mew=1.2, ecolor="#D55E00", elinewidth=1.1, capsize=2, zorder=3)
    labs = list(order)
    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(-0.01, 0.62)
    ax.set_xlabel("Violation pair rate (VPR) of the table")
    ax.set_ylabel("OpenML table id")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], marker="o", color="#0072B2", ls="-", ms=5, label="TabPFN-3.5 (unconstrained)"),
         Line2D([], [], marker="s", color="#D55E00", mfc="white", mew=1.2, ls="-", ms=5, label="LightGBM (unconstrained)"),
         Line2D([], [], color="black", ls=(0, (4, 3)), lw=1.0, label="Threshold 0.05"),
         Patch(facecolor="#bdbdbd", alpha=0.6, label=f"Pooled Hodges-Lehmann {an['est']:.3f} [{an['lo']:.3f}, {an['hi']:.3f}]")]
    ax.legend(handles=h, loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", borderpad=0.5)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "h1_per_table.pdf")
    fig.savefig(FIG / "h1_per_table.png", dpi=300)


if __name__ == "__main__":
    main()

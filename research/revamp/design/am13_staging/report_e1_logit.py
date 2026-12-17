"""AM-13 (item 2): read-only report of the plan's E1 sensitivity "logit scale" (plan s3 line 137 (E3)(i): "logit scale reported as sensitivity") for H1 and H1c.

    python report_e1_logit.py --runs runs/C02-am11-overlay runs/C02-main --out runs/<NEW dir>

--runs: the first run is the corrected, citable primary (AM-11 overlay); every further run is reported beside it (the frozen runs/C02-main). Reads (never writes)
<run>/results/*.json and *.curves.npz (saved base-arm grid curves of A1 = tfm_grid and A3 = gbdt_lgb), <run>/floors/<table>.json and <run>/analysis.json.
Writes e1_logit.json and E1_LOGIT.md into a NEW --out directory. It refuses to write into any directory named C02-main, into a --runs directory, or when an
output exists. Nothing is fitted; no model is imported; no Holm slot and no p-value enters the confirmatory family.

DEFINITION (mirrors analyze_main.vpr_from_curves exactly; only the output scale of a CLASSIFICATION table's saved curve changes):
  z = logit(clip(p, CLF_CLIP, 1 - CLF_CLIP)), CLF_CLIP = constants.CLF_CLIP = 1e-4 (the plan's classification clip, plan s2.1 line 118 "clipped to [1e-4, 1 - 1e-4] ... the
  same clip for every arm", stated there for log loss; applying it before the logit is an interpretation, flagged for the statistician). The 21-point grid, the pair
  rule (adjacent distinct grid points, >= 5 admissible pairs), the sign and the tolerance (frozen constants.E1_TOLERANCE = 1e-3 of the row's output range) are those of
  endpoints.curve_vpr; the RANGE is recomputed on the logit scale (curve_vpr computes it from the values it is given). The flat-row set (rows with probability-scale range
  below 100 x the table's absolute jitter floor, plan s10.12) is the one of the primary, decided on the probability scale and the same rows removed on the logit scale, so the
  sensitivity changes the scale and nothing else. Per table: pool the folds, mean over the seeds per feature, median over the features (analyze_main.vpr_from_curves).
  REGRESSION tables are unchanged by definition (no probability to transform): they enter with their primary table value. A classification table without saved curves for
  every seed of an arm cannot be recomputed and is dropped from the sensitivity and listed (missing-arm rule), with the adverse imputation printed as a companion as in AM-12.
READING (as AM-12, labelled; not a new rule): H1 and H1c classes (s4 interval-and-count class, no Holm, with attainability) at the logit-scale table values against the
REGISTERED primary class computed the same way; the primary on exactly the sensitivity's table set (matched) serves attribution; reading text uses 'scale' where AM-12 says
'grid'. The script chooses no verdict word for the paper.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path(os.environ.get("AM13_FROZEN_DIR", HERE if (HERE / "analyze_main.py").is_file() else HERE.parents[3] / "analysis" / "revamp" / "main"))
for _p in (MAIN, HERE):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import report_e1_sens as R12  # noqa: E402  (AM-12, applied: estimators, class words, reading, attribution)
from endpoints import curve_vpr, dedup_rows  # noqa: E402

FORBIDDEN_NAMES = ("C02-main",)
SCALES = ("prob", "logit")


def to_scale(F, scale):
    """prob: identity. logit: logit of the probability clipped to [CLF_CLIP, 1 - CLF_CLIP] (NaN stays NaN)."""
    F = np.asarray(F, float)
    if scale == "prob":
        return F
    p = np.clip(F, K.CLF_CLIP, 1.0 - K.CLF_CLIP)
    return np.log(p / (1.0 - p))


def keep_rows(xg, F, floor, min_pairs=K.MIN_ADMISSIBLE_PAIRS):
    """Boolean per row: False for a flat row of the PROBABILITY scale (same rule as endpoints.curve_vpr: >= min_pairs admissible pairs and range < 100 x floor)."""
    keep = np.ones(len(xg), bool)
    if floor is None:
        return keep
    for i, (xs, fs) in enumerate(dedup_rows(np.asarray(xg, float), np.asarray(F, float))):
        if len(xs) - 1 >= max(min_pairs, 1) and float(fs.max() - fs.min()) < K.FLAT_ROW_FACTOR * floor:
            keep[i] = False
    return keep


def clip_counts(xg, F, floor):
    """(finite curve points, points strictly beyond the clip [CLF_CLIP, 1 - CLF_CLIP]) over the rows KEPT on the logit scale (R1 of STAT_AM13_READING_S27: print how far the clip acts)."""
    F = np.asarray(F, float)
    k = keep_rows(xg, F, floor)
    G = F[k]
    fin = np.isfinite(G)
    return int(fin.sum()), int((fin & ((G < K.CLF_CLIP) | (G > 1.0 - K.CLF_CLIP))).sum())


def fold_counts(xg, F, sign, tol, floor, scale):
    """(pairs, violating pairs, n_flat, n_excl) of one fold at `scale`. prob = endpoints.curve_vpr unchanged; logit = same rows, logit values, no second flat test."""
    if scale == "prob":
        m = curve_vpr(xg, F, sign, tol, flat_abs_floor=floor)
        return m["pairs"], m["viol_pairs"], m["n_flat"], m["n_excl"]
    keep = keep_rows(xg, F, floor)
    if not keep.any():
        return 0, 0, int((~keep).sum()), 0
    m = curve_vpr(np.asarray(xg, float)[keep], to_scale(np.asarray(F, float)[keep], scale), sign, tol, flat_abs_floor=None)
    return m["pairs"], m["viol_pairs"], int((~keep).sum()), m["n_excl"]


def vpr_from_curves_scale(run, table, arm, tol, floor_abs, scale, seeds=K.TIER_A_SEEDS):
    """analyze_main.vpr_from_curves with an output scale. Returns (value or None, counts) ; None when a seed's curves are missing or no feature is auditable.
    scale 'prob' must equal AM.vpr_from_curves to the last digit (tested and self-checked)."""
    per = {}
    cnt = dict(pairs=0, viol=0, n_flat=0, n_excl=0, n_pts=0, n_clip=0)
    for sd in seeds:
        cv = AM.load_curves(run, table, sd, arm)
        if cv is None:
            return None, cnt
        got = 0
        for name, parts in cv.items():
            pairs = viol = 0
            for xg, F in parts:
                p, v, nf, ne = fold_counts(xg, F, AM.SIGNS.get((table, name), 1), tol, floor_abs, scale)
                pairs += p
                viol += v
                cnt["n_flat"] += nf
                if scale == "logit":
                    npt, ncl = clip_counts(xg, F, floor_abs)
                    cnt["n_pts"] += npt
                    cnt["n_clip"] += ncl
                cnt["n_excl"] += ne
            cnt["pairs"] += pairs
            cnt["viol"] += viol
            if pairs:
                per.setdefault(name, []).append(viol / pairs)
                got += 1
        if not got:
            return None, cnt
    return (float(np.median([np.mean(v) for v in per.values()])) if per else None), cnt


def tasks_of(cfg, tabs):
    """Task (clf / reg) of each table from the post-freeze table metadata (cfg['table_meta_file']); no data is loaded."""
    tm = json.loads(Path(cfg["table_meta_file"]).read_text(encoding="utf-8"))["table_meta"]
    return {t: tm[t]["task"] for t in tabs}


def logit_tables(run, tabs, tasks, h1, a3, floors, tol=K.E1_TOLERANCE):
    """Per-table values of the sensitivity. h1, a3: the primary table values (analyze_main.build_data, restricted to the tables present in the primary set).
    Returns dict(H1=(values, dropped), A3=(values, dropped), table_info=..., prob_check=...). Regression tables keep their primary value."""
    out = dict(H1={}, A3={}, dH1=[], dA3=[], info={})
    for arm, prim, key, dk in (("A1", h1, "H1", "dH1"), ("A3", a3, "A3", "dA3")):
        for t in tabs:
            if t not in prim:
                continue
            fl = floors.get(t)
            fa = fl["floor_abs_p99"] if fl else None
            if tasks[t] != "clf":
                out[key][t] = prim[t]
                out["info"][(t, arm)] = dict(task=tasks[t], scale="unchanged (regression)", prob=prim[t], logit=prim[t])
                continue
            v, c = vpr_from_curves_scale(run, t, arm, tol, fa, "logit")
            pv, pc = vpr_from_curves_scale(run, t, arm, tol, fa, "prob")
            if v is None:
                out[dk].append(dict(table=t, arm=arm + "_logit", seeds=[], causes={"all": "no saved curves for every seed or no auditable feature on the logit scale"}))
                continue
            out[key][t] = v
            out["info"][(t, arm)] = dict(task="clf", scale="logit", prob=prim[t], prob_recomputed=pv, logit=v, pairs_logit=c["pairs"], pairs_prob=pc["pairs"],
                                         n_flat_prob=pc["n_flat"], n_flat_logit_same_rows=c["n_flat"], n_excl_prob=pc["n_excl"], n_excl_logit=c["n_excl"],
                                         n_points=c["n_pts"], n_clipped=c["n_clip"], share_clipped=(c["n_clip"] / c["n_pts"] if c["n_pts"] else float("nan")), n_flat_removed=c["n_flat"])
    return out


def run_one(run, cfg, tabs, sign_rows, label):
    """Everything for one run directory: primary (build_data + analysis.json), logit values, readings. Pure reading."""
    run = str(run)
    an = json.loads((Path(run) / "analysis.json").read_text(encoding="utf-8"))
    df0 = AM.load_rows(run)
    data = AM.build_data(df0, run, cfg, sign_rows)        # the primary table values exactly as analyze_main (A1 floor on both arms, from saved curves)
    prim = R12.primary_from_analysis(an)
    h1p, a3p = data["H1"], data["A3_vpr"]
    sc = prob_self_check(h1p, a3p, prim)
    floors = {t: AM.read_floor_json(run, t) for t in tabs}
    tasks = tasks_of(cfg, tabs)
    lt = logit_tables(run, tabs, tasks, h1p, a3p, floors)
    d1 = [dict(x) for x in data["dropped"]["H1"]] + lt["dH1"]
    d3 = [dict(x) for x in data["dropped"]["H1c"] if x.get("arm") == "A3"] + lt["dA3"]
    d1_only_primary = [x for x in data["dropped"]["H1"]]
    sens = R12.reading(lt["H1"], lt["A3"], d1, d3)
    # matched primary: the probability-scale primary on exactly the sensitivity's table sets (R1 of AM-12)
    mh1 = {t: h1p[t] for t in sens["H1"]["tables"]}
    mh1c = {t for t in sens["H1c"]["tables"]}
    mp1 = R12.estimate_h1(mh1)
    mpc, _ = R12.estimate_h1c({t: h1p[t] for t in mh1c}, {t: a3p[t] for t in mh1c})
    matched = dict(H1=dict(est=mp1, tables=dict(sorted(mh1.items()))), H1c=dict(est=mpc, tables=dict(sorted((t, h1p[t] - a3p[t]) for t in mh1c))))
    hd = R12.holds(prim, sens, matched)
    hd = {h: _scale_words(v) for h, v in hd.items()}
    clf_tabs = sorted(t for t in tabs if tasks[t] == "clf")
    return dict(label=label, run=run, primary=prim, prob_self_check=sc, sensitivity=sens, matched=matched, holds=hd, classification_tables=clf_tabs,
                regression_tables=sorted(t for t in tabs if tasks[t] != "clf"), table_info={f"{t}|{a}": v for (t, a), v in lt["info"].items()},
                primary_dropped=d1_only_primary)


def _scale_words(h):
    """AM-12 holds() names the changed ingredient 'grid'; here it is the output scale."""
    h = dict(h)
    h["attribution"] = {"grid": "scale"}.get(h["attribution"], h["attribution"].replace("grid", "scale"))
    r = h["reading"].replace("does not hold (grid-dependent)", "does not hold (scale-dependent)").replace("not attributable to the grid alone", "not attributable to the scale alone")
    h["reading"] = r.replace("grid and table set", "scale and table set")
    return h


def prob_self_check(h1p, a3p, prim, tol=1e-12):
    """The primary values used here reproduce analysis.json: HL estimate and m of H1 and H1c (same check as AM-12 self_check). SystemExit otherwise."""
    e1 = R12.estimate_h1(h1p)
    ec, _ = R12.estimate_h1c(h1p, a3p)
    out = {}
    for h, e in (("H1", e1), ("H1c", ec)):
        a, b = e["est"], prim[h]["est"]["est"]
        out[h] = dict(recomputed_est=a, analysis_est=b, diff=a - b, m=e["m"], m_analysis=prim[h]["est"]["m"], ok=bool(abs(a - b) <= tol and e["m"] == prim[h]["est"]["m"]))
    out["ok"] = all(out[h]["ok"] for h in ("H1", "H1c"))
    if not out["ok"]:
        raise SystemExit("SELF-CHECK FAILED: probability-scale primary values differ from analysis.json: " + json.dumps(out, default=float))
    return out


def check_out(out, runs):
    out = Path(out).resolve()
    for d in runs:
        r = Path(d).resolve()
        if out == r or r in out.parents:
            raise SystemExit(f"refused: --out {out} is inside an input directory {r}")
    for parent in [out] + list(out.parents):
        if parent.name in FORBIDDEN_NAMES:
            raise SystemExit(f"refused: --out {out} is inside {parent.name}")
    for f in ("e1_logit.json", "E1_LOGIT.md"):
        if (out / f).exists():
            raise SystemExit(f"refused: {out / f} exists")
    return out


def to_markdown(res):
    L = ["# E1 sensitivity: logit scale (plan s3 line 137 (E3)(i)), H1 and H1c", "",
         "Provenance: AM-13 report_e1_logit.py; read-only; no Holm slot; p-values are exact signed-rank, unadjusted. Classification tables: VPR recomputed on the logit of the saved",
         f"probability curves (clip [{K.CLF_CLIP}, 1 - {K.CLF_CLIP}], tolerance {K.E1_TOLERANCE} of the row range recomputed on the logit scale, 21-point grid, flat-row set of the primary). Regression tables are unchanged by definition.",
         "Class = s4 interval-and-count rule without Holm, with attainability; compared with the REGISTERED primary class computed the same way; 'primary matched' = the primary on exactly the sensitivity's table set (attribution only).", ""]
    for i, (lab, r) in enumerate(res["runs"].items()):
        L.append(f"## {lab}  (`{r['run']}`){'  [citable primary: corrected AM-11 overlay]' if i == 0 else '  [reported beside]'}")
        L.append(f"- classification tables ({len(r['classification_tables'])}): {', '.join(r['classification_tables'])}; regression tables (unchanged): {', '.join(r['regression_tables'])}")
        L.append(f"- self-check (probability-scale primary values vs analysis.json, 1e-12): {json.dumps(r['prob_self_check'], default=float)}")
        for h in ("H1", "H1c"):
            p = r["primary"][h]
            s = r["sensitivity"][h]["est"]
            mm = r["matched"][h]["est"]
            hd = r["holds"][h]
            ex = (lambda e: f", count above 0.05 {e['n_above']} of {e['m']}") if h == "H1" else (lambda e: "")
            L.append(f"### {h}")
            L.append(f"- primary registered (analysis.json): {R12.fmt(p['est'])}, p={p['est']['p']:.4g}, m={p['est']['m']}{ex(p['est'])}; class {p['word_noholm']}; printed verdict: {p['label']}")
            L.append(f"- primary matched (sensitivity's table set): {R12.fmt(mm)}, p={mm['p']:.4g}, m={mm['m']}{ex(mm)}; class {mm['word']}")
            L.append(f"- logit scale: {R12.fmt(s)}, p={s['p']:.4g}, m={s['m']} (non-zero {s['m_nonzero']}){ex(s)}; class {s['word']}; {hd['reading']} [attribution: {hd['attribution']}]")
            dr = r["sensitivity"][h]["dropped"]
            if dr:
                L.append("  dropped: " + "; ".join(f"{d['table']} {d['arm']} seeds {d.get('seeds')}" + (f" [{'; '.join(sorted(set(d['causes'].values())))}]" if d.get("causes") else "") for d in dr))
            imp = r["sensitivity"][h]["imputation"]
            if imp:
                L.append(f"  adverse imputation ({imp['label']}): {imp['est']:.4f} [{imp['lo']:.4f}, {imp['hi']:.4f}] m={imp['m']} (non-zero {imp['m_nonzero']}); class {imp['word']}; discordant with complete case: {imp['discordant_with_complete_case']}")
        L.append("### per-table values, VPR probability scale -> logit scale (A1 | A3)")
        L.append("| table | task | A1 prob | A1 logit | A3 prob | A3 logit |")
        L.append("|---|---|---|---|---|---|")
        ti = r["table_info"]
        for t in sorted({k.split("|")[0] for k in ti}):
            a, b = ti.get(f"{t}|A1"), ti.get(f"{t}|A3")
            g = lambda d, k: ("" if d is None else f"{d[k]:.4f}")  # noqa: E731
            L.append(f"| {t} | {(a or b)['task']} | {g(a, 'prob')} | {g(a, 'logit')} | {g(b, 'prob')} | {g(b, 'logit')} |")
        L.append("")
        L.append("### clip and flat rows per classification table and arm (R1 of STAT_AM13_READING_S27; counts over all seeds, features and folds)")
        L.append("| table | arm | curve points | clipped at 1e-4 / 1-1e-4 | share clipped | flat rows removed (probability-scale set) |")
        L.append("|---|---|---|---|---|---|")
        for k in sorted(ti):
            v = ti[k]
            if v.get("scale") != "logit":
                continue
            t, arm = k.split("|")
            L.append(f"| {t} | {arm} | {v['n_points']} | {v['n_clipped']} | {v['share_clipped']:.4f} | {v['n_flat_removed']} |")
        L.append("- flat rows were identified on the probability scale and the same rows removed on the logit scale")
        L.append("")
    L.append("## Reading")
    for lab, r in res["runs"].items():
        hh = r["holds"]
        L.append(f"- {lab}: H1 {hh['H1']['reading']} (registered {hh['H1']['primary_class']}, matched {hh['H1']['matched_class']} -> logit {hh['H1']['sensitivity_class']}; attribution {hh['H1']['attribution']}); "
                 f"H1c {hh['H1c']['reading']} (registered {hh['H1c']['primary_class']}, matched {hh['H1c']['matched_class']} -> logit {hh['H1c']['sensitivity_class']}; attribution {hh['H1c']['attribution']})")
    L.append("- wording of H1 and H1c under this sensitivity: owner decision (as OQ-S25-01); the script prints classes only")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="first = citable corrected primary (AM-11 overlay); others reported beside it (frozen runs/C02-main)")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(MAIN / "main_config.json"))
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    out = check_out(a.out, a.runs)
    import roster as RO
    cfg = RO.load_config(a.config)
    cfg = dict(cfg, table_meta_file=str(Path(a.root) / cfg["table_meta_file"]))
    tabs = [t for t, _ in RO.tier_a_tables(cfg)]
    sp = Path(cfg["sign_file"])
    sign_rows = list(csv.DictReader(open(sp if sp.is_absolute() else Path(a.root) / sp, encoding="utf-8")))
    labels = a.labels or (["overlay (corrected, citable)", "frozen"] + [f"run{i}" for i in range(2, 9)])[:len(a.runs)]
    res = dict(provenance=dict(script="report_e1_logit.py (AM-13)", runs=a.runs, tables=tabs, seeds=list(K.TIER_A_SEEDS), clip=K.CLF_CLIP, tolerance=K.E1_TOLERANCE,
                               plan="C02_HELDOUT_PLAN.md line 137 (E3)(i)"),
               runs={lab: run_one(r, cfg, tabs, sign_rows, lab) for lab, r in zip(labels, a.runs)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1_logit.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "E1_LOGIT.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

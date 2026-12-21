"""AM-18 / PG4 report (STAGED, not applied, not frozen): read-only reading of the neighbour-count sensitivity (iii), k = 20 and 100 against the registered k = 50, of H1 and H1c.

    <prp4-p07 python> am18_pg4_report.py --run runs/C02-am18-pg4 --reg runs/C02-am11-overlay --out runs/<NEW dir>

Reads (never writes): <run>/results/*e1_nn*.json (arms A1_nn20, A1_nn100, A3_nn20, A3_nn100; A1_nn50 and A3_nn50 are the self-check units) and their .curves.npz, <reg>/analysis.json (registered
primary of H1 and H1c), <reg>/results (plain arms A1 and A3 for the matched primary and the registered curves), <reg>/floors. Writes into a NEW --out directory: e1_nn.json and E1_NN.md.
It refuses to write inside runs/C02-main, C02-am11, C02-am11-overlay, the --run or --reg directory, or over an existing output file. It fits nothing, adds no Holm slot and no p-value to
the family, prints no p-value, and chooses no verdict word for the paper.

No logic of the primary analysis is copied: table values come from analyze_main.table_vpr, estimates and exact intervals from analyze_main.estimate (stats_exact), the class word from
report_e1_sens.word, the missing-arm rule from table_vpr itself, the matched primary, the self-check and the attribution from report_e1_sens (AM-12), the stability-shift interval from
stats_exact.hl_interval. What is new here: the cell status and the hypothesis reading (AM18_PG4_PROPOSAL.md s7.3, text in BANDS_TEXT, rules in cell_status and hypothesis_reading), the
descriptives of s7.1, and the self-checks of s6(b) (cuda, A1 k = 50) and s6(a) (LightGBM refit).

Open interpretation, flagged for the reviewers: a sign reversal (H1c word DIFFERS with the A1 - A3 median below 0) has the same class word as the registered DIFFERS, so report_e1_sens.holds()
returns attribution 'none (holds)'; s7.3 nevertheless lists it under DEPENDENT. cell_status therefore attributes a sign reversal to the grid when the matched-set primary median is above 0 and to the
table set otherwise (the same cM logic as holds()). The choice is recorded in the cell's `why`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file()), HERE.parents[2])
MAIN = Path(os.environ.get("AM18_FROZEN_DIR", HERE if (HERE / "analyze_main.py").is_file() else ROOT / "analysis" / "revamp" / "main"))
for _p in (HERE, MAIN):                      # MAIN first: the frozen modules are never shadowed
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import report_e1_sens as RE  # noqa: E402
import stats_exact as SX  # noqa: E402
import verdicts as V  # noqa: E402

K_SENS = (20, 100)
K_PRIMARY = 50
NOT_RUN_TABLES = ("UCI-304",)
FORBIDDEN_NAMES = ("C02-main", "C02-am11", "C02-am11-overlay")
COLS = ["table", "seed", "arm", "feature", "metric", "value"]
CUDA_DF_FACTOR = 10          # s6(b)(i): p99 |dF| <= 10 x floor_abs_p99 of the table (chosen before the run; NOT the frozen D7 tol_10x)
CUDA_VPR_TOL = 0.005         # s6(b)(ii): unit VPR within 0.005 absolute (one tenth of the H1 anchor)
LGB_SELFCHECK_MIN_TABLES = 3
CUDA_SELFCHECK_MIN_TABLES = 2

ROBUST, DEPENDENT, TABLE_SET, NOT_READABLE, UNDEFINED = "ROBUST", "DEPENDENT", "TABLE-SET", "NOT READABLE", "UNDEFINED"
READ_DEPENDENT, READ_NOT_ATTRIBUTABLE, READ_ROBUST = "neighbour-dependent", "not attributable / not readable", "robust"

RULING_TEXT = ("Implementation clarification of s7.3 (C02_POST_FREEZE_RECORD.md, AM-18, before any unit): for a sign-reversed H1c cell (word DIFFERS, A1-A3 median < 0) holds() gives attribution 'none (holds)'; "
               "such a cell is DEPENDENT when the matched-set median of A1-A3 is > 0 (registered sign), TABLE-SET otherwise; all other cells follow holds(). It never turns a ROBUST cell into another status.")
BANDS_TEXT = """7.3 Bands. Cell = (hypothesis, k). The word of a cell is `report_e1_sens.word` (complete-case reading; the companion adverse imputation is printed beside it, as AM-12, and never changes a flag). With c0 = registered class, ck = class at k, cM = matched-primary class on the same table set (`holds()['attribution']` as AM-12).
- Cell status ROBUST: H1 word SUPPORT; H1c word DIFFERS with the A1-A3 median > 0.
- Cell status NOT READABLE: word ESTIMATE_FAVOURS or ESTIMATE_DIFFERS, or m < 6 (H1) or m < 7 (H1c), or no table survives (m_nonzero below the attainable minimum, from table drops or exact A1 = A3 ties). No class word is used for it.
- Cell status DEPENDENT: any other word (H1: INCONCLUSIVE, REFUTE; H1c: INCONCLUSIVE, NO_MATERIAL_DIFFERENCE, or DIFFERS with the median < 0) AND attribution = "grid" (ck != c0 and cM = c0).
- Cell status TABLE-SET: a word different from c0 with attribution "table set", "grid and table set" or "not attributable" (cM = ck, or neither). Reading: not attributable to the neighbour count.
- A table dropped by the missing-arm rule (every probe row excluded by the admissible-pair rule, as 46919 under the marginal grid) is listed; the cell is read on the remaining set with its matched primary.
Hypothesis reading, by precedence: (1) any DEPENDENT cell -> "neighbour-dependent" (name k and word; if the other k is ROBUST say so); (2) else any TABLE-SET or NOT READABLE cell -> "not attributable / not readable at k = ..." (name the cells; a hypothesis ROBUST at one k and not readable at the other is reported as "robust at k = ..., not readable at k = ...", never "robust"); (3) else both cells ROBUST -> "robust". "Robust" means at the two values tried, not for all k."""


# ------------------------------------------------------------------------------------------------------------------ the bands (s7.3)
def cell_status(hyp, est, hold, matched_est=None):
    """Cell status of (hyp, k) by AM18_PG4_PROPOSAL.md s7.3 (text in BANDS_TEXT). est: the sensitivity's estimate dict (est, m, m_nonzero, word); hold: report_e1_sens.holds()[hyp];
    matched_est: HL median of the matched-set primary (used only to attribute a sign reversal). Returns (status, why).
    Order: NOT READABLE first (ESTIMATE_* word, m or m_nonzero below the attainable minimum), then ROBUST, then DEPENDENT / TABLE-SET by the attribution."""
    minm = V.min_m_attainable(hyp)
    word, m = est["word"], est.get("m", 0)
    mnz = est.get("m_nonzero", m)
    if word in (V.FAVOURS, V.ESTIMATE_DIFFERS):
        return NOT_READABLE, f"word {word}"
    if m < minm or mnz < minm:
        return NOT_READABLE, f"m = {m}, non-zero {mnz}, attainable minimum {minm}"
    if hyp == "H1":
        robust = word == V.SUPPORT
        reversal = False
    else:
        robust = word == V.DIFFERS and est["est"] > 0
        reversal = word == V.DIFFERS and not est["est"] > 0
    if robust:
        return ROBUST, f"word {word}" + ("" if hyp == "H1" else f", median {est['est']:.4f} > 0")
    if reversal:   # same class word as the registered DIFFERS, opposite sign: s7.3 lists it as DEPENDENT; attribution by the matched-set sign (see module note)
        grid = matched_est is not None and matched_est > 0
        return (DEPENDENT if grid else TABLE_SET), f"sign reversal (median {est['est']:.4f} < 0); matched-set median {matched_est if matched_est is None else round(matched_est, 4)}"
    attr = hold["attribution"]
    if attr == "grid":
        return DEPENDENT, f"word {word}; attribution grid"
    if attr in ("table set", "grid and table set"):
        return TABLE_SET, f"word {word}; attribution {attr}"
    return UNDEFINED, f"word {word} equals the registered class {hold['primary_class']} but is not ROBUST (registered class is not SUPPORT / DIFFERS+)"


def hypothesis_reading(cells):
    """Hypothesis reading by the precedence of s7.3: (1) any DEPENDENT cell -> neighbour-dependent; (2) else any TABLE-SET, NOT READABLE or UNDEFINED cell -> not attributable / not
    readable (a hypothesis ROBUST at one k and not readable at the other is 'robust at k = ..., not readable at k = ...', never 'robust'); (3) else all cells ROBUST -> robust (at the
    values tried). cells: {k: dict(status, word)}. Returns dict(label, rule, text)."""
    ks = sorted(cells)
    robust = [k for k in ks if cells[k]["status"] == ROBUST]
    dep = [k for k in ks if cells[k]["status"] == DEPENDENT]
    other = [k for k in ks if cells[k]["status"] in (TABLE_SET, NOT_READABLE, UNDEFINED)]
    ktxt = lambda lst: "k = " + ", ".join(str(k) for k in lst)  # noqa: E731
    if dep:
        t = "neighbour-dependent at " + "; ".join(f"k = {k} (word {cells[k]['word']})" for k in dep)
        if robust:
            t += f"; robust at {ktxt(robust)}"
        for k in other:
            t += f"; {'not readable' if cells[k]['status'] == NOT_READABLE else 'not attributable to the neighbour count'} at k = {k} (word {cells[k]['word']})"
        return dict(label=READ_DEPENDENT, rule=1, text=t)
    if other:
        parts = []
        if robust:
            parts.append(f"robust at {ktxt(robust)}")
        for k in other:
            parts.append(("not readable" if cells[k]["status"] == NOT_READABLE else "not attributable to the neighbour count") + f" at k = {k} (word {cells[k]['word']})")
        return dict(label=READ_NOT_ATTRIBUTABLE, rule=2, text=", ".join(parts))
    return dict(label=READ_ROBUST, rule=3, text=f"robust at the values tried ({ktxt(ks)}); not a statement for all k")


# ------------------------------------------------------------------------------------------------------------------ loading
def load_nn_rows(run):
    """Rows of every results/*e1_nn*.json of `run`, the MEMCAP / no-auditable-pair causes {unit: message} and the unit meta {unit: dict(table, seed, arm, k, n_train, exec_s, peak_uss_gb, device)}."""
    import pandas as pd
    rows, causes, meta = [], {}, {}
    for p in sorted((Path(run) / "results").glob("*e1_nn*.json")):
        js = json.loads(p.read_text(encoding="utf-8"))
        unit = js.get("unit", p.stem)
        rows += js.get("rows", [])
        meta[unit] = {k: js.get(k) for k in ("table", "seed", "arm", "k", "n_train", "exec_s", "peak_uss_gb", "device")}
        if js.get("memcap_exceeded"):
            causes[unit] = "MEMCAP " + js["memcap_exceeded"]
        else:
            v = [r["value"] for r in js.get("rows", []) if r.get("metric") == "vpr"]
            if v and all(x is None or x != x for x in v):
                ex = [r["value"] for r in js["rows"] if r.get("metric") == "excl_share"]
                causes[unit] = "every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share " + ",".join(f"{x:.2f}" for x in ex) + ")"
    df = pd.DataFrame(rows, columns=COLS + (["fold"] if rows and "fold" in rows[0] else [])) if rows else pd.DataFrame(columns=COLS)
    return df, causes, meta


def annotate(dropped, causes):
    """Attach the cause read from the unit file to each dropped (table, arm, seeds) entry; arm A1_nn<k> -> unit <table>__s<seed>__e1_nn<k>_tfm, A3_nn<k> -> ..._lgb."""
    out = []
    for d in dropped:
        pre, _, k = d["arm"].partition("_nn")
        item = {"A1": "tfm", "A3": "lgb"}.get(pre, "")
        c = {s: causes.get(f"{d['table']}__s{s}__e1_nn{k}_{item}") for s in d.get("seeds", [])}
        out.append(dict(d, causes={str(s): v for s, v in c.items() if v}))
    return out


# ------------------------------------------------------------------------------------------------------------------ readings
def reading_at_k(df, tabs, k, causes=None):
    """One sensitivity reading at k: H1 on A1_nn<k>, H1c on A1_nn<k> against A3_nn<k> (report_e1_sens.reading: estimates, exact intervals, class word without Holm, dropped list, companion imputation)."""
    a1, d1 = AM.table_vpr(df, f"A1_nn{k}", tabs)
    a3, d3 = AM.table_vpr(df, f"A3_nn{k}", tabs)
    return RE.reading(a1, a3, annotate(d1, causes or {}), annotate(d3, causes or {}))


def stability_shift(vals_k, vals_reg):
    """s7.1(a): HL median over the common tables of (table value at k) minus (registered table value at k = 50), exact interval (stats_exact.hl_interval), m. Descriptive: no class word."""
    common = sorted(set(vals_k) & set(vals_reg))
    diffs = {t: float(vals_k[t] - vals_reg[t]) for t in common}
    ci = SX.hl_interval(np.array(list(diffs.values()), float))
    lo, hi = ci["lo"], ci["hi"]
    return dict(est=ci["est"], lo=lo, hi=hi, m=ci["m"], coverage=ci["coverage"], excludes_zero=bool(ci["m"] and (lo > 0 or hi < 0)), diffs=diffs)


def _mean(df, t, arm, metric):
    s = df[(df.table == t) & (df.arm == arm) & (df.metric == metric)].value.astype(float)
    return float(s.mean()) if len(s) and s.notna().any() else float("nan")


def descriptives(df, df0, meta, tabs, ks):
    """s7.1(b): per table, arm and k: number of constrained features, share of probe rows audited, flat-row share (against the registered k = 50 flat share), excluded share, n_train and n_train / k."""
    n_train = {}
    for u in meta.values():
        if u.get("n_train") is not None:
            n_train.setdefault(str(u["table"]), u["n_train"])
    rows = []
    for pre in ("A1", "A3"):
        for t in tabs:
            for k in ks:
                arm = f"{pre}_nn{k}"
                sub = df[(df.table == t) & (df.arm == arm) & (df.metric == "vpr")]
                excl, flat = _mean(df, t, arm, "excl_share"), _mean(df, t, arm, "flat_share")
                aud = 1.0 - excl - (0.0 if flat != flat else flat)
                nt = n_train.get(t)
                rows.append(dict(table=t, arm=arm, k=k, n_features=int(sub.feature.nunique()), n_units=int(sub.seed.nunique()), audited_share=aud if excl == excl else float("nan"),
                                 flat_share=flat, flat_share_k50=_mean(df0, t, pre, "flat_share"), excl_share=excl, n_train=nt, n_train_over_k=(nt / k if nt else None)))
    return rows


def _load_curve_file(path, arm):
    """{(feature, fold, 'x'|'f'): array} of the base arm `arm` of a .curves.npz (keys arm__feature__f<fold>__x|f)."""
    z = np.load(path)
    out = {}
    for key in z.files:
        parts = key.split("__")
        if parts[0] != arm or parts[-1] not in ("x", "f"):
            continue
        out[("__".join(parts[1:-2]), parts[-2], parts[-1])] = np.asarray(z[key], float)
    return out


def compare_curves(pg_path, reg_path, arm_pg, arm_reg):
    """Curve comparison of one unit: same key set, x grids bit-equal (NaN equals NaN), |dF| distribution (finite entries; NaN pattern must agree), max |dx|."""
    a, b = _load_curve_file(pg_path, arm_pg), _load_curve_file(reg_path, arm_reg)
    same_keys = set(a) == set(b) and len(a) > 0
    x_equal, max_dx, nan_mismatch, dfs, shape_bad = same_keys, 0.0, 0, [], False
    if same_keys:
        for key in sorted(a):
            u, v = a[key], b[key]
            if u.shape != v.shape:
                shape_bad = True
                continue
            nan_mismatch += int((np.isnan(u) != np.isnan(v)).sum())
            d = np.abs(u - v)
            d = d[np.isfinite(d)]
            if key[2] == "x":
                x_equal = x_equal and bool(np.array_equal(u, v, equal_nan=True))
                max_dx = max(max_dx, float(d.max()) if d.size else 0.0)
            else:
                dfs.append(d)
    d = np.concatenate(dfs) if dfs else np.array([])
    return dict(same_keys=bool(same_keys), x_equal=bool(x_equal and not shape_bad), nan_mismatch=nan_mismatch, max_dx=max_dx, n_points=int(d.size),
                p99_dF=float(np.percentile(d, 99)) if d.size else float("nan"), max_dF=float(d.max()) if d.size else float("nan"))


def _unit_vpr(path, arm):
    rows = json.loads(Path(path).read_text(encoding="utf-8")).get("rows", [])
    return {r["feature"]: r["value"] for r in rows if r["arm"] == arm and r["metric"] == "vpr"}


def _vpr_diff(pg, reg):
    keys = sorted(set(pg) | set(reg))
    if set(pg) != set(reg) or not keys:
        return float("nan"), False
    worst = 0.0
    for k in keys:
        x, y = pg[k], reg[k]
        if (x is None or x != x) and (y is None or y != y):
            continue
        if x is None or y is None or x != x or y != y:
            return float("nan"), False
        worst = max(worst, abs(float(x) - float(y)))
    return worst, True


def selfcheck_cuda(pg_run, reg_run, tables, seed=0):
    """s6(b): A1 at k = 50 on the run's device against the registered (cuda) A1 curves of the same table and seed 0: x grids bit-equal, p99 |dF| <= 10 x floor_abs_p99 of the table, unit VPR of each
    constrained feature within 0.005. PASS needs at least two tables and every present table ok; FAIL when a present table fails; else INCOMPLETE. The check gates only the choice of the k = 50
    reference (registered values, or a cuda rerun of A1 at k = 50 on all 13 tables), never a verdict."""
    per = {}
    for t in tables:
        pj = Path(pg_run) / "results" / f"{t}__s{seed}__e1_nn{K_PRIMARY}_tfm.json"
        pc = pj.with_suffix(".curves.npz")
        rj = Path(reg_run) / "results" / f"{t}__s{seed}__tfm_grid.json"
        rc = rj.with_suffix(".curves.npz")
        if not (pj.is_file() and pc.is_file() and rj.is_file() and rc.is_file()):
            per[t] = dict(status="missing")
            continue
        fl = AM.read_floor_json(reg_run, t)
        cmpd = compare_curves(pc, rc, f"A1_nn{K_PRIMARY}", "A1")
        vd, vok = _vpr_diff(_unit_vpr(pj, f"A1_nn{K_PRIMARY}"), _unit_vpr(rj, "A1"))
        tol = CUDA_DF_FACTOR * float(fl["floor_abs_p99"]) if fl else float("nan")
        ok_f = bool(cmpd["p99_dF"] <= tol) if cmpd["n_points"] and tol == tol else False
        ok = bool(cmpd["x_equal"] and ok_f and vok and vd <= CUDA_VPR_TOL and cmpd["nan_mismatch"] == 0)
        per[t] = dict(status="ok" if ok else "fail", ok=ok, x_equal=cmpd["x_equal"], p99_dF=cmpd["p99_dF"], tol_dF=tol, ok_dF=ok_f, vpr_max_abs_diff=vd, ok_vpr=bool(vok and vd <= CUDA_VPR_TOL),
                      nan_mismatch=cmpd["nan_mismatch"], n_points=cmpd["n_points"])
    present = [v for v in per.values() if v["status"] != "missing"]
    if any(v["status"] == "fail" for v in present):
        status = "FAIL"
    elif len(present) >= CUDA_SELFCHECK_MIN_TABLES:
        status = "PASS"
    else:
        status = "INCOMPLETE"
    return dict(status=status, tables=per, rule=f"x grids bit-equal; p99 |dF| <= {CUDA_DF_FACTOR} x floor_abs_p99; VPR within {CUDA_VPR_TOL}; at least {CUDA_SELFCHECK_MIN_TABLES} tables")


def selfcheck_lgb(pg_run, reg_run, tables, seed=0):
    """s6(a): the LightGBM refit at k = 50 equals the stored A3 curves bit for bit (max |dF| = 0, max |dx| = 0) on at least three tables."""
    per = {}
    for t in tables:
        pj = Path(pg_run) / "results" / f"{t}__s{seed}__e1_nn{K_PRIMARY}_lgb.json"
        pc = pj.with_suffix(".curves.npz")
        rc = Path(reg_run) / "results" / f"{t}__s{seed}__gbdt_lgb.curves.npz"
        if not (pj.is_file() and pc.is_file() and rc.is_file()):
            per[t] = dict(status="missing")
            continue
        c = compare_curves(pc, rc, f"A3_nn{K_PRIMARY}", "A3")
        ok = bool(c["same_keys"] and c["x_equal"] and c["max_dF"] == 0.0 and c["nan_mismatch"] == 0)
        per[t] = dict(status="ok" if ok else "fail", ok=ok, max_dF=c["max_dF"], max_dx=c["max_dx"], n_points=c["n_points"])
    present = [v for v in per.values() if v["status"] != "missing"]
    status = "FAIL" if any(v["status"] == "fail" for v in present) else ("PASS" if len(present) >= LGB_SELFCHECK_MIN_TABLES else "INCOMPLETE")
    return dict(status=status, tables=per, rule=f"max |dF| = 0 and max |dx| = 0 on at least {LGB_SELFCHECK_MIN_TABLES} tables")


# ------------------------------------------------------------------------------------------------------------------ the whole analysis
def analyse(df, df0, prim, tabs, reg_tabs, ks=K_SENS, causes=None, meta=None, tol_selfcheck=1e-12):
    """Everything the report prints, from data frames (tidy rows) and the registered primary; pure function (tests call it on synthetic rows).
    tabs: the tables of PG4 (m = 13 registered); reg_tabs: every registered tier-A table (the matched-primary self-check runs on it, as AM-12)."""
    sc = RE.self_check(df0, reg_tabs, prim, tol_selfcheck)
    reg1, _ = AM.table_vpr(df0, "A1", tabs)
    reg3, _ = AM.table_vpr(df0, "A3", tabs)
    regd = {t: reg1[t] - reg3[t] for t in reg1 if t in reg3}
    res = dict(self_check_matched_primary=sc, primary=prim, sens={}, matched={}, holds={}, status={}, cells={}, stability={}, reading={})
    for k in ks:
        r = reading_at_k(df, tabs, k, causes)
        m = RE.matched_primary(df0, r["H1"]["tables"], r["H1c"]["tables"])
        h = RE.holds(prim, r, m)
        res["sens"][k], res["matched"][k], res["holds"][k] = r, m, h
        res["stability"][k] = dict(H1=stability_shift(r["H1"]["tables"], reg1), H1c=stability_shift(r["H1c"]["tables"], regd))
        for hyp in ("H1", "H1c"):
            st, why = cell_status(hyp, r[hyp]["est"], h[hyp], m[hyp]["est"]["est"])
            res["cells"].setdefault(hyp, {})[k] = dict(status=st, why=why, word=r[hyp]["est"]["word"])
    for hyp in ("H1", "H1c"):
        res["reading"][hyp] = hypothesis_reading(res["cells"][hyp])
    res["descriptives"] = descriptives(df, df0, meta or {}, tabs, ks)
    return res


# ------------------------------------------------------------------------------------------------------------------ output
def fmt(e):
    return f"{e['est']:.4f} [{e['lo']:.4f}, {e['hi']:.4f}]"


def to_markdown(res):
    L = ["# E1 neighbour-count sensitivity (iii): k = 20 and 100 against the registered k = 50, confirmatory reading of H1 and H1c (AM-18 / PG4)", "",
         f"Provenance: am18_pg4_report.py; run `{res['provenance']['run']}`; registered reference `{res['provenance']['reg']}`. EXPLORATORY post-freeze check: no Holm slot, no p-value in the family (none printed), no verdict word chosen for the paper. "
         "Class word = s4 interval-and-count rule without Holm and with attainability (report_e1_sens.word); the E6 gate and the other drop rules of the primary word are not applied. Four class readings (two hypotheses at two k) are unadjusted and correlated. "
         "'Matched primary' is the registered primary (plain A1 and A3 rows, no Holm) on exactly the sensitivity's table set and serves attribution only. Estimates and intervals come before class words.", ""]
    sc = res["selfchecks"]
    L.append("## Self-checks (before any reading)")
    L.append(f"- (c) matched primary on the registered table set against analysis.json, tolerance 1e-12: {json.dumps(res['self_check_matched_primary'], default=float)}")
    L.append(f"- (a) LightGBM refit at k = 50 against the stored A3 curves: **{sc['lgb']['status']}** ({sc['lgb']['rule']}): " + "; ".join(f"{t}: {v['status']}" for t, v in sc["lgb"]["tables"].items()))
    L.append(f"- (b) A1 at k = 50 on the run device against the registered cuda A1 curves: **{sc['cuda']['status']}** ({sc['cuda']['rule']}): "
             + "; ".join(f"{t}: {v['status']}" + (f" (p99 |dF| {v['p99_dF']:.3g} vs {v['tol_dF']:.3g}; VPR max diff {v['vpr_max_abs_diff']:.4f}; x equal {v['x_equal']})" if v["status"] != "missing" else "") for t, v in sc["cuda"]["tables"].items()))
    L.append("  A cuda self-check FAIL means: rerun A1 at k = 50 on all 13 tables on cuda and print it as a third reading (device-noise control); the bands keep the registered class c0 as reference. The check gates only the reference choice, never a verdict.")
    L.append("")
    ks = sorted(res["sens"])
    for hyp in ("H1", "H1c"):
        p = res["primary"][hyp]
        L.append(f"## {hyp}")
        extra = f", count above 0.05 {p['est']['n_above']} of {p['est']['m']}" if hyp == "H1" else ""
        L.append(f"- registered primary (analysis.json): {fmt(p['est'])}, m={p['est']['m']}{extra}; class {p['word_noholm']} (no Holm); printed verdict: {p['label']}")
        for k in ks:
            s, mm, hd, ce = res["sens"][k][hyp], res["matched"][k][hyp], res["holds"][k][hyp], res["cells"][hyp][k]
            e, me = s["est"], mm["est"]
            ex = f", count above 0.05 {e['n_above']} of {e['m']}" if hyp == "H1" else ""
            mex = f", count above 0.05 {me['n_above']} of {me['m']}" if hyp == "H1" else ""
            nz = f" (non-zero {e['m_nonzero']})" if "m_nonzero" in e else ""
            L.append(f"- k = {k}: {fmt(e) if e['m'] else 'no table'}, m={e['m']}{nz}{ex}; class {e['word'] if e['m'] else 'none'}; matched primary on this table set: {fmt(me) if me['m'] else 'no table'}, m={me['m']}{mex}, class {me['word'] if me['m'] else 'none'}; "
                     f"attribution {hd['attribution']}; **cell status {ce['status']}** ({ce['why']})")
            if s["dropped"]:
                L.append("  dropped: " + "; ".join(f"{d['table']} {d['arm']} seeds {d.get('seeds')}: {RE.rule_of(d)}" + (f" [cause: {'; '.join(sorted(set(d['causes'].values())))}]" if d.get("causes") else "") for d in s["dropped"]))
            imp = s["imputation"]
            if imp:
                L.append(f"  adverse imputation ({imp['label']}): {imp['est']:.4f} [{imp['lo']:.4f}, {imp['hi']:.4f}] m={imp['m']} (non-zero {imp['m_nonzero']}); class {imp['word']}; discordant with complete case: {imp['discordant_with_complete_case']}")
        for k in ks:
            st = res["stability"][k][hyp]
            L.append(f"- stability shift at k = {k} (table value at k minus registered table value, common tables, HL median with exact interval): "
                     + (f"{fmt(st)} (coverage {st['coverage']:.3f}), m={st['m']}, interval excludes 0: {st['excludes_zero']}" if st["m"] else "no common table"))
        rd = res["reading"][hyp]
        L.append(f"- **hypothesis reading (precedence rule {rd['rule']}): {rd['label']}**: {rd['text']}")
        L.append("")
    L.append("## Descriptives (s7.1 b; no class word, no test)")
    L.append("| table | arm | k | features | units | audited share | flat share | flat share k=50 (registered) | excluded share | n_train | n_train / k |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    f3 = lambda x: ("%.3f" % x) if isinstance(x, (int, float)) and x == x else "n/a"  # noqa: E731
    for r in res["descriptives"]:
        L.append(f"| {r['table']} | {r['arm']} | {r['k']} | {r['n_features']} | {r['n_units']} | {f3(r['audited_share'])} | {f3(r['flat_share'])} | {f3(r['flat_share_k50'])} | {f3(r['excl_share'])} | "
                 f"{r['n_train'] if r['n_train'] is not None else 'n/a'} | {f3(r['n_train_over_k']) if r['n_train_over_k'] is not None else 'n/a'} |")
    L.append("")
    L.append("## Band text (AM18_PG4_PROPOSAL.md s7.3, as encoded)")
    L.append("")
    L.extend("> " + ln for ln in BANDS_TEXT.splitlines())
    L.append("> " + RULING_TEXT)
    L.append("> devices of the A1 (TabPFN) units: " + ", ".join(res.get("tfm_devices", [])))
    return "\n".join(L) + "\n"


def check_out(out, run, reg):
    out = Path(out).resolve()
    for d in (run, reg):
        r = Path(d).resolve()
        if out == r or r in out.parents:
            raise SystemExit(f"refused: --out {out} is inside an input directory {r}")
    for parent in [out] + list(out.parents):
        if parent.name in FORBIDDEN_NAMES:
            raise SystemExit(f"refused: --out {out} is inside {parent.name}")
    for f in ("e1_nn.json", "E1_NN.md"):
        if (out / f).exists():
            raise SystemExit(f"refused: {out / f} exists")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="PG4 run directory (results/*e1_nn*.json)")
    ap.add_argument("--reg", default="runs/C02-am11-overlay", help="registered run (analysis.json, plain A1 and A3 rows, floors); the s6(c) self-check runs against it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(MAIN / "main_config.json"))
    ap.add_argument("--k", default=",".join(str(k) for k in K_SENS))
    ap.add_argument("--tables", default="", help="comma list; default: the 13 tier-A tables of PG4 (UCI-304 is dropped by the primary)")
    a = ap.parse_args(argv)
    out = check_out(a.out, a.run, a.reg)
    import roster as RO
    cfg = RO.load_config(a.config)
    reg_tabs = [t for t, _ in RO.tier_a_tables(cfg)]
    tabs = [t for t in a.tables.split(",") if t] or [t for t in reg_tabs if t not in NOT_RUN_TABLES]
    ks = [int(x) for x in a.k.split(",") if x]
    an = json.loads((Path(a.reg) / "analysis.json").read_text(encoding="utf-8"))
    prim = RE.primary_from_analysis(an)
    df0 = AM.load_rows(a.reg)
    df, causes, meta = load_nn_rows(a.run)
    res = analyse(df, df0, prim, tabs, reg_tabs, ks, causes, meta)
    res["selfchecks"] = dict(cuda=selfcheck_cuda(a.run, a.reg, ("982", "196", "1068")), lgb=selfcheck_lgb(a.run, a.reg, ("982", "196", "1068")))
    res["provenance"] = dict(script="am18_pg4_report.py (AM-18 / PG4)", run=str(a.run), reg=str(a.reg), tables=tabs, seeds=list(K.TIER_A_SEEDS), k=ks, plan="C02_HELDOUT_PLAN.md line 135 (iii)",
                             bands="AM18_PG4_PROPOSAL.md s7.3", unit_meta=meta)
    res["bands_text"] = BANDS_TEXT
    res["ruling_text"] = RULING_TEXT
    res["tfm_devices"] = sorted({str(m.get("device")) for m in meta.values() if str(m.get("arm", "")).lower() in ("tfm", "a1")})      # gate AM18 F6
    if len(res["tfm_devices"]) > 1:
        raise SystemExit(f"refused: the A1 units were computed on a mixture of devices {res['tfm_devices']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1_nn.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "E1_NN.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

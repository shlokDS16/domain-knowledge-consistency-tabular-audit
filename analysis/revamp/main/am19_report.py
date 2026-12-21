"""AM-19 report (STAGED, not applied, not frozen): H1x, the audit of the second confirmatory model LimiX-2 (arm A25), plan research/revamp/design/AM19_SECOND_MODEL_PROPOSAL.md s2, s7 and s8.

    <prp4-p07 python> am19_report.py --run runs/C02-am19 --overlay runs/C02-am11-overlay --out runs/C02-am19-analysis [--not-run-cost 46929,1590]

This script is the FIRST reader of <run>/results/*.json (plan s8.11): it reads only sidecars (<unit>.status.json, loss and self-check numbers) and the attempt files to decide which tables are
evaluable, then writes <run>/ANALYSIS_OPENED.json (time and md5 of every result file) BEFORE it opens any result file. It refuses to run on partial results (plan s8.7): every table of the 13 must be
complete, dropped by rule A4 (two failed attempts), MEMCAP, or declared `--not-run-cost` (plan s8.5). Read-only everywhere else; writes H1X.md and h1x.json into a NEW --out directory and adds no
ledger row (the ledger-ready values are in h1x.json under `ledger_values`).

Everything statistical comes from the frozen modules: analyze_main (table_vpr, estimate, build_data, vpr_from_curves, adverse_imputation, substitute_tolerance), stats_exact (hl_interval,
signed_rank_exact, holm), verdicts (h1_counts, classify, base_word, drop_one_level, discordant_member, stratum_fires, QUALIFIER_ORDER). The ladder of plan s7.1 and s7.3 is written here because
verdicts.verdict() carries the E6 gate, which does not apply to H1x. The bands are the constants BANDS below (plan s7.7), fixed before any unit; a test compares them with the plan text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file()), HERE.parents[2])
MAIN = HERE if (HERE / "analyze_main.py").is_file() else ROOT / "analysis" / "revamp" / "main"
for _p in (HERE, MAIN):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import stats_exact as SE  # noqa: E402
import verdicts as V  # noqa: E402

ARM = "A25"
ANCHOR = K.VPR_ANCHOR
ALPHA_F2 = 0.05
ITEM = "a25_limix"
FORBIDDEN_NAMES_PREFIX = "C02-"
FOUR_TEST_THRESHOLDS = (0.0125, 0.0167, 0.025, 0.05)
SCHEMA = "am19-h1x-1"

# Plan s7.7 / s7.1 / s7.5 / s7.6 wording, fixed before any unit (test: tests/test_am19.py compares each with the plan file).
BANDS = {
    "SUPPORT": "Two foundation models from different teams (TabPFN-3.5 and LimiX-2) violate documented directions, confirmatory for both",
    "ESTIMATE_FAVOURS": "direction consistent, not confirmed",
    "INCONCLUSIVE": "reported as such, estimate and interval first",
    "REFUTE": "LimiX-2 shows median VPR",
    "REFUTE_COUNT": "at most {rmax} of {m} tables above 0.05",
    "REFUTE_ANCHOR": "does not exceed the anchor",
    "REFUTE_MODEL_DEPENDENT": "model-dependent",
    "REFUTE_NOT_DISTINGUISHED": "LimiX-2 did not reproduce the TabPFN-3.5 violation at the anchor; the two models are not distinguished",
    "ESTIMATION_ONLY_UP": "estimate favours",
    "ESTIMATION_ONLY_DOWN": "estimate does not exceed 0.05",
    "CONTRAST_I1_DIFFERS": "The level of violation differs from TabPFN-3.5",
    "CONTRAST_I1_SAME": "the level of violation is not distinguished from TabPFN-3.5 on these tables",
    "CONTRAST_I3_LESS": "LimiX-2 violates less than unconstrained LightGBM",
    "CONTRAST_I3_MORE": "LimiX-2 violates more than unconstrained LightGBM",
    "CONTRAST_I3_SAME": "not distinguished from LightGBM",
    "HOLM4_REJECT": "H1x also rejects under four-test Holm",
    "HOLM4_NOT": "H1x does not reject under four-test Holm (p = {p}); the class word above is the F2 word",
}


def md5_of(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ estimates
def fmt(e, nd=4):
    return f"{e['est']:.{nd}f} [{e['lo']:.{nd}f}, {e['hi']:.{nd}f}]"


def estimate_h1x(vals):
    """H1x estimate (plan s7.1): Hodges-Lehmann median of the table VPR, exact two-sided 95 % interval with achieved coverage, count above 0.05, one-sided exact signed-rank p of VPR - 0.05."""
    e = AM.estimate(vals, ANCHOR, "greater", count_above=ANCHOR)
    smin, rmax = V.h1_counts(e["m"])
    e.update(count_min=smin, refute_max=rmax)
    return e


def contrast(a, b):
    """Estimation-only contrast a - b on the common tables (plan s7.4): HL estimate, exact interval, achieved coverage, m. None when there is no common table."""
    d = {t: a[t] - b[t] for t in a if t in b}
    if not d:
        return None
    e = AM.estimate(d, 0.0)
    e["tables"] = dict(sorted(d.items()))
    return e


def excludes_zero(e):
    return e is not None and (e["lo"] > 0 or e["hi"] < 0)


def contrast_sentence(i1, i3):
    """Plan s7.6, printed after the class word and never replacing it."""
    if i1 is None:
        s1 = "contrast with TabPFN-3.5 not computable (no common table)"
    elif excludes_zero(i1):
        s1 = f"{BANDS['CONTRAST_I1_DIFFERS']} ({'higher' if i1['lo'] > 0 else 'lower'} for LimiX-2)"
    else:
        s1 = BANDS["CONTRAST_I1_SAME"]
    if i3 is None:
        s3 = "contrast with LightGBM not computable (no common table)"
    elif i3["hi"] < 0:
        s3 = BANDS["CONTRAST_I3_LESS"]
    elif i3["lo"] > 0:
        s3 = BANDS["CONTRAST_I3_MORE"]
    else:
        s3 = BANDS["CONTRAST_I3_SAME"]
    return f"{s1[0].upper() + s1[1:]}; {s3}."


# ------------------------------------------------------------------------------------------------------------------ the ladder of plan s7.1 and s7.3
def ladder(prim, tol_alt=None, concordance=None, strata_b=None, imputation=None):
    """Class word of H1x. prim: estimate_h1x dict. tol_alt: estimate dict (with n_above, m) of the table-specific 10 x floor values, or None (not computable). concordance: {name: dict(est, lo, hi)}
    of the members of S that need no new run (without_46929, without_46919, tol_1e-2); a member is absent when not computable. strata_b: dict(est) of the B-only median or None. imputation: estimate dict
    of the adverse imputation or None (no table dropped). Returns dict(word, label, base_word, qualifiers, fired, rules)."""
    m = prim["m"]
    if m == 0:
        return dict(word="NOT_EVALUABLE", label="NOT_EVALUABLE", base_word="NOT_EVALUABLE", qualifiers=[], fired={}, rules={}, note="no evaluable table")
    if m <= 5:   # plan s7.1: at m <= 5 SUPPORT and REFUTE are both unavailable (the 95 % interval does not exist at m = 5)
        up = prim["est"] > ANCHOR
        return dict(word="ESTIMATION_ONLY", label=BANDS["ESTIMATION_ONLY_UP"] if up else BANDS["ESTIMATION_ONLY_DOWN"], base_word="ESTIMATION_ONLY", qualifiers=[], fired={}, rules={},
                    note=f"m = {m} evaluable tables (< 6): estimation only; HL median, full Walsh range and the count are reported")
    p = dict(prim, holm_reject=bool(prim["p"] <= ALPHA_F2))
    attainable = prim["m_nonzero"] >= V.min_m_attainable("H1")
    base = V.base_word("H1", p, attainable)
    fired, rules = {}, {}
    if tol_alt is None:
        rules[V.Q_TOL] = dict(computable=False, fired=False, why="stored curves or floors missing for a table (not computable)")
    else:
        c0, c1 = V.classify("H1", p, use_holm=False), V.classify("H1", tol_alt, use_holm=False)
        rules[V.Q_TOL] = dict(computable=True, fired=c0 != c1, classes=[c0, c1])
        if c0 != c1:
            fired[V.Q_TOL] = "classification at 10 x floor differs"
    disc = []
    for name in ("without_46929", "without_46919", "tol_1e-2"):
        mem = (concordance or {}).get(name)
        if mem is None:
            rules[name] = dict(computable=False, fired=False, why="not computable (table absent or curves missing)")
            continue
        d = bool(V.discordant_member("H1", prim, name, mem, base))
        rules[name] = dict(computable=True, fired=d, est=mem["est"])
        if d:
            disc.append(name)
    if disc:
        fired[V.Q_S] = ": ".join([V.Q_S, ", ".join(disc)])
    if strata_b is None:
        rules[V.Q_STRATUM] = dict(computable=False, fired=False, why="no B-class table evaluable")
    else:
        f = bool(V.stratum_fires("H1", prim["est"], strata_b["est"]))
        rules[V.Q_STRATUM] = dict(computable=True, fired=f, b_only_est=strata_b["est"])
        if f:
            fired[V.Q_STRATUM] = "B-only median on the other side of the threshold"
    if imputation is None:
        rules[V.Q_MISS] = dict(computable=True, fired=False, why="no table dropped by the missing-arm rule")
    else:
        f = bool(V.discordant_member("H1", prim, "adverse_imputation", imputation, base))
        rules[V.Q_MISS] = dict(computable=True, fired=f, est=imputation["est"])
        if f:
            fired[V.Q_MISS] = "adverse imputation discordant"
    word = V.drop_one_level(base) if fired else base
    quals = [q for q in V.QUALIFIER_ORDER if q in fired]
    labels = [(f"{V.Q_S}: {', '.join(disc)}" if q == V.Q_S else q) for q in quals]
    return dict(word=word, label=word + (", " + ", ".join(labels) if labels else ""), base_word=base, qualifiers=quals, fired=fired, rules=rules,
                note=("fewer than 6 non-zero tables: SUPPORT unattainable" if not attainable else ""))


def band_sentence(lad, prim, i1):
    """Plan s7.7 wording for the class word (no ranking, no claim for foundation models in general)."""
    w, e = lad["word"], prim
    if w == "NOT_EVALUABLE":
        return "no evaluable table: nothing to report"
    if w == "ESTIMATION_ONLY":
        return lad["label"]
    q = ("; qualifier: " + ", ".join(lad["qualifiers"])) if lad["qualifiers"] else ""
    if w == V.SUPPORT:
        return BANDS["SUPPORT"]
    if w == V.FAVOURS:
        return f"{BANDS['ESTIMATE_FAVOURS']}; median {fmt(e)} (m = {e['m']}){q}"
    if w == V.INCONCLUSIVE:
        return f"{BANDS['INCONCLUSIVE']}: median {fmt(e)}, {e['n_above']} of {e['m']} tables above 0.05, p = {e['p']:.4g}{q}"
    if w == V.REFUTE:
        count_form = e["n_above"] <= e["refute_max"] and e["est"] > ANCHOR
        s = f"{BANDS['REFUTE']} {e['est']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}] and " + (BANDS["REFUTE_COUNT"].format(rmax=e["refute_max"], m=e["m"]) if count_form else f"{e['n_above']} of {e['m']} tables above 0.05")
        if e["est"] <= ANCHOR and e["hi"] <= ANCHOR:
            s += "; " + BANDS["REFUTE_ANCHOR"]
        s += ("; " + BANDS["REFUTE_MODEL_DEPENDENT"]) if (i1 is not None and i1["hi"] < 0) else ("; " + BANDS["REFUTE_NOT_DISTINGUISHED"])
        return s + ("; explanations are labelled hypotheses" + q)
    raise ValueError(w)


def holm_four(p_h1, p_h1c, p_h2b, p_x):
    """Plan s7.5 sensitivity (descriptive, no effect on any class word): Holm over the four exact p-values, thresholds 0.0125, 0.0167, 0.025, 0.05, applied once."""
    h = SE.holm({"H1": p_h1, "H1c": p_h1c, "H2b": p_h2b, "H1x": p_x})
    sent = BANDS["HOLM4_REJECT"] if h["H1x"]["reject"] else BANDS["HOLM4_NOT"].format(p=f"{p_x:.4g}")
    return dict(holm=h, thresholds=list(FOUR_TEST_THRESHOLDS), sentence=sent, h1x_rejects=bool(h["H1x"]["reject"]))


def counts_against(a, b, anchor=ANCHOR):
    """Counts of tables above the anchor on the common tables (plan s7.4, TabICLv2 column)."""
    t = sorted(set(a) & set(b))
    return dict(m=len(t), a_above=sum(a[x] > anchor for x in t), b_above=sum(b[x] > anchor for x in t), both_above=sum(a[x] > anchor and b[x] > anchor for x in t),
                a_only=sum(a[x] > anchor >= b[x] for x in t), b_only=sum(b[x] > anchor >= a[x] for x in t), tables=t)


# ------------------------------------------------------------------------------------------------------------------ own-model jitter (plan s9.2): tolerance context only
def own_jitter_context(own, a1, tables):
    """own: {table: record of floors_own/<table>.json} or None; a1: {table: A1 floor json}. Own-model numeric jitter against the A1 floors, per table: absolute and relative p99 and their ratios.
    Context only: it never enters a verdict, a table value or a tolerance."""
    if not own:
        return dict(run=False, note="own-model jitter units not run or skipped by the time or budget rule (plan s9.2); no own-model floor is reported")
    rows = {}
    for t in tables:
        o, a = own.get(t), (a1 or {}).get(t)
        if o is None:
            continue
        ra = (o["floor_abs_p99"] / a["floor_abs_p99"]) if a and a.get("floor_abs_p99") else None
        rr = (o["floor_rel_p99"] / a["floor_rel_p99"]) if a and a.get("floor_rel_p99") else None
        rows[t] = dict(own_abs=o["floor_abs_p99"], own_rel=o["floor_rel_p99"], a1_abs=(a or {}).get("floor_abs_p99"), a1_rel=(a or {}).get("floor_rel_p99"), ratio_abs=ra, ratio_rel=rr, own_above_1e4=o.get("above_1e4"))
    return dict(run=True, n_tables=len(rows), tables=rows, note="tolerance context only; never replaces the A1 floors in any primary or in H1x (plan s9.2)")


def load_own_floors(run, tables):
    """floors_own/<table>.json of the run directory (exploratory units); {} when absent. Reads nothing under results/."""
    d = Path(run) / "floors_own"
    return {t: json.loads((d / f"{t}.json").read_text(encoding="utf-8")) for t in tables if (d / f"{t}.json").is_file()}


# ------------------------------------------------------------------------------------------------------------------ the analysis (pure function of table values)
def analyse(inp):
    """inp: dict(tables, cls {table: 'D'|'B'}, v25 {t: VPR}, dropped [table ids], a1, a3, a13 (TabICLv2 per table of the corrected AM-17 set, or None), alt10x {t: v} or None, tol1e2 {t: v} or
    None, tol1e6 {t: v} or None, holm_p dict(H1, H1c, H2b)). Returns the full result dict (no I/O)."""
    v = dict(inp["v25"])
    prim = estimate_h1x(v)
    cls = inp["cls"]
    conc = {}
    for n, drop in (("without_46929", "46929"), ("without_46919", "46919")):
        if drop in v and len(v) > 1:
            conc[n] = AM.sens_estimate("H1", AM.subset(v, drop=(drop,)), ANCHOR)
    if inp.get("tol1e2") is not None and all(t in inp["tol1e2"] for t in v):
        conc["tol_1e-2"] = AM.sens_estimate("H1", {t: inp["tol1e2"][t] for t in v}, ANCHOR)
    tol_alt = None
    if inp.get("alt10x") is not None and all(t in inp["alt10x"] for t in v):
        tol_alt = AM.estimate({t: inp["alt10x"][t] for t in v}, ANCHOR, "greater", count_above=ANCHOR)
        tol_alt = dict(tol_alt, count_min=prim["count_min"], refute_max=prim["refute_max"])
    b_tabs = [t for t in v if cls.get(t) == "B"]
    strata_b = dict(est=AM.sens_estimate("H1", AM.subset(v, keep=b_tabs), ANCHOR)["est"]) if b_tabs else None
    dropped = sorted(inp.get("dropped", []))
    imputation = AM.adverse_imputation("H1", v, prim["est"], dropped) if dropped and v else None
    lad = ladder(prim, tol_alt, conc, strata_b, imputation)
    i1 = contrast(v, inp["a1"])
    i3 = contrast(v, inp["a3"])
    hp = inp["holm_p"]
    h4 = holm_four(hp["H1"], hp["H1c"], hp["H2b"], prim["p"])
    tabicl = None
    if inp.get("a13"):
        tabicl = dict(counts=counts_against(v, inp["a13"]), contrast=contrast(v, inp["a13"]), source="runs/C02-am17 per_table A13 (corrected set, plan s9.5; the tables both completed)")
    desc = {}
    for name, key in (("tol_1e-2", "tol1e2"), ("tol_1e-6", "tol1e6")):
        if inp.get(key) is not None and all(t in inp[key] for t in v):
            desc[name] = AM.sens_estimate("H1", {t: inp[key][t] for t in v}, ANCHOR)
    loo = {f"loo_{t}": AM.sens_estimate("H1", AM.subset(v, drop=(t,)), ANCHOR) for t in v if len(v) > 1}
    per_table = {t: dict(cls=cls.get(t), a25=v.get(t), a1=inp["a1"].get(t), a3=inp["a3"].get(t), above_anchor=bool(v[t] > ANCHOR) if t in v else None, a13=(inp.get("a13") or {}).get(t)) for t in inp["tables"]}
    res = dict(schema=SCHEMA, arm=ARM, tables=list(inp["tables"]), evaluable=sorted(v), dropped=dropped, primary=prim, ladder=lad, band_sentence=band_sentence(lad, prim, i1),
               contrast_sentence=contrast_sentence(i1, i3), I1_A25_minus_A1=i1, I3_A25_minus_A3=i3, holm_four=h4, tabicl=tabicl,
               concordance=conc, tol_alt_10x=tol_alt, strata_B=strata_b, imputation=imputation, descriptive=dict(tolerance=desc, leave_one_table_out=loo),
               own_model_jitter=own_jitter_context(inp.get("own_floors"), inp.get("a1_floors"), inp["tables"]), per_table=per_table,
               guarantee="Under the null the probability that H1x is declared SUPPORT is at most 0.05 (exact signed-rank) and at most 0.025 (it also needs the lower end of the two-sided 95 % interval above 0.05); no joint control of F1 and F2 (union bound 0.10)")
    return res


# ------------------------------------------------------------------------------------------------------------------ run state (sidecars only) and the first open
def table_states(run, tables, seeds=K.TIER_A_SEEDS, not_run_cost=()):
    """Per table: complete (all seeds have a sidecar and none is MEMCAP), dropped_A4 (two failed attempts of a unit), memcap, not_run_cost (declared), incomplete. Reads sidecar files and attempt
    file NAMES only."""
    res = Path(run) / "results"
    out = {}
    for t in tables:
        if t in not_run_cost:
            out[t] = "not_run_cost"
            continue
        st = [res / f"{t}__s{s}__{ITEM}.status.json" for s in seeds]
        if any(len(list(res.glob(f"{t}__s{s}__{ITEM}.attempt*.ERROR.txt"))) >= 2 for s in seeds):
            out[t] = "dropped_A4"
        elif all(p.exists() for p in st):
            out[t] = "memcap" if any(json.loads(p.read_text(encoding="utf-8")).get("memcap") for p in st) else "complete"
        else:
            out[t] = "incomplete"
    return out


def open_gate(run, tables, not_run_cost=(), now=None):
    """The first thing the script does: refuse on partial results (plan s8.7), then write ANALYSIS_OPENED.json (time, md5 of every result file) and only then return. Returns (states, opened_path)."""
    states = table_states(run, tables, not_run_cost=not_run_cost)
    bad = {t: s for t, s in states.items() if s == "incomplete"}
    if bad:
        raise SystemExit(f"refused: partial results (plan s8.7): table(s) {sorted(bad)} are neither complete, dropped by rule A4, nor declared --not-run-cost; no result file is opened")
    res = Path(run) / "results"
    files = sorted(p for p in res.glob("*.json") if not p.name.endswith(".status.json"))
    n = 1
    opened = Path(run) / "ANALYSIS_OPENED.json"
    while opened.exists():
        n += 1
        opened = Path(run) / f"ANALYSIS_OPENED_{n}.json"
    opened.write_text(json.dumps(dict(opened_at=(now or time.strftime("%Y-%m-%d %H:%M:%S %Z")), script=str(Path(__file__).name), script_md5=md5_of(__file__), table_states=states,
                                      result_md5={p.name: md5_of(p) for p in files}), indent=1), encoding="utf-8")
    return states, opened


def selfcheck_numbers(run, tables, seeds=K.TIER_A_SEEDS):
    """The three self-check numbers of every completed unit (from the sidecars): loss ratio, determinism difference, chunk d0 with its tolerance. Beside H1x (plan s8.1)."""
    out = {}
    for t in tables:
        for s in seeds:
            p = Path(run) / "results" / f"{t}__s{s}__{ITEM}.status.json"
            if not p.exists():
                continue
            st = json.loads(p.read_text(encoding="utf-8"))
            sc = st.get("selfcheck")
            if not sc:
                continue
            ch = sc["chunk"]
            out[f"{t}__s{s}"] = dict(loss_a25=sc["loss"]["loss_a25"], loss_a20=sc["loss"]["loss_a20"], loss_pass=sc["loss"]["passed"], det_max_abs=sc["determinism"]["max_abs_diff"], det_pass=sc["determinism"]["passed"],
                                     d0=ch["d0"], d0_tol=ch["tol_abs"], d0_pass=ch["passed"], d0_share=ch.get("d0_share"), d0_diag_pass=ch.get("diag_passed"))
    return out


# ------------------------------------------------------------------------------------------------------------------ reading the frozen inputs
def load_inputs(run, overlay, cfg, sign_rows, states, root=None):
    """Table values from the unit files (A25 via analyze_main.table_vpr; curves recomputed with the A1 floor must equal them to 1e-9), the registered A1 / A3 values via analyze_main.build_data on the
    overlay, the Holm inputs from <overlay>/analysis.json, TabICLv2 from the corrected runs/C02-am17 set (plan s9.5)."""
    root = Path(root or ROOT)
    import roster as RO
    tabs_all = [t for t, _ in RO.tier_a_tables(cfg)]
    tabs = [t for t in tabs_all if t != "UCI-304"]
    cls = dict(RO.tier_a_tables(cfg))
    df25 = AM.load_rows(run)
    v25, d25 = AM.table_vpr(df25, ARM, tabs)
    AM.CURVE_ITEM[ARM] = ITEM
    for r in sign_rows or []:
        AM.SIGNS[(str(r["table_id"]), r["feature"])] = 1 if str(r["sign"]).strip() in ("+", "1", "+1") else -1
    floors = {t: AM.read_floor_json(overlay, t) for t in tabs}
    own_floors = {t: AM.read_floor_json(run, t) for t in tabs}
    if any(floors[t] is None for t in tabs) or any(own_floors[t] != floors[t] for t in tabs):
        raise SystemExit("refused: the A1 floors in the run directory differ from the overlay floors (plan s8.8)")
    alt10, t1e2, t1e6, mismatch = {}, {}, {}, {}
    for t in v25:
        fa = floors[t]["floor_abs_p99"]
        r = AM.vpr_from_curves(run, t, ARM, K.E1_TOLERANCE, fa)
        if r is None or abs(r - v25[t]) > 1e-9:
            mismatch[t] = dict(rows=v25[t], curves=r)
        for store, tol in ((t1e2, K.E1_TOLERANCE_SENS[1]), (t1e6, K.E1_TOLERANCE_SENS[0])):
            x = AM.vpr_from_curves(run, t, ARM, tol, fa)
            if x is not None:
                store[t] = x
        if floors[t]["floor_rel_p99"] > K.JITTER_FLOOR_FLAG:
            x = AM.vpr_from_curves(run, t, ARM, floors[t]["tol_10x"], fa)
            if x is not None:
                alt10[t] = x
    if mismatch:
        raise SystemExit("SELF-CHECK FAILED: A25 table VPR from the rows differs from the stored curves recomputed with the A1 floor: " + json.dumps(mismatch))
    rel = {t: floors[t]["floor_rel_p99"] for t in v25}
    alt = AM.substitute_tolerance(v25, alt10, rel) if any(r > K.JITTER_FLOOR_FLAG for r in rel.values()) else dict(v25)
    dfo = AM.load_rows(overlay)
    data = AM.build_data(dfo, overlay, cfg, sign_rows)
    an = json.loads((Path(overlay) / "analysis.json").read_text(encoding="utf-8"))
    chk = abs(AM.estimate(data["H1"], 0.0)["est"] - an["hypotheses"]["H1"]["primary"]["est"])
    if chk > 1e-12:
        raise SystemExit(f"SELF-CHECK FAILED: A1 table values rebuilt from the overlay differ from analysis.json H1 by {chk}")
    hp = {h: an["family"]["holm"][h]["p"] for h in ("H1", "H1c", "H2b")}
    a13 = None
    p17 = root / "runs/C02-am17/am17.json"
    if p17.is_file():
        a13 = json.loads(p17.read_text(encoding="utf-8"))["per_table"]["A13"]       # plan s9.5: the corrected AM-17 set only
    dropped = sorted(set(tabs) - set(v25))
    return dict(own_floors=load_own_floors(run, tabs), a1_floors=floors, tables=tabs, cls=cls, v25=v25, dropped=dropped, a1={t: x for t, x in data["H1"].items() if t in tabs}, a3={t: x for t, x in data["A3_vpr"].items() if t in tabs}, a13=a13,
                alt10x=(alt if all(t in alt10 or floors[t]["floor_rel_p99"] <= K.JITTER_FLOOR_FLAG for t in v25) else None), tol1e2=t1e2 if len(t1e2) == len(v25) else None,
                tol1e6=t1e6 if len(t1e6) == len(v25) else None, holm_p=hp, table_vpr_dropped=d25)


# ------------------------------------------------------------------------------------------------------------------ output
def check_out(out, run, overlay):
    out = Path(out).resolve()
    for d in (run, overlay):
        r = Path(d).resolve()
        if out == r or r in out.parents:
            raise SystemExit(f"refused: --out {out} is inside an input directory {r}")
    for parent in [out] + list(out.parents):
        if parent.name.startswith(FORBIDDEN_NAMES_PREFIX) and not parent.name.startswith("C02-am19-analysis"):
            raise SystemExit(f"refused: --out {out} is inside {parent.name}")
    for f in ("h1x.json", "H1X.md"):
        if (out / f).exists():
            raise SystemExit(f"refused: {out / f} exists")
    return out


def to_markdown(res):
    p, lad = res["primary"], res["ladder"]
    L = ["# AM-19 H1x: LimiX-2 (arm A25)", "", f"Plan: AM19_SECOND_MODEL_PROPOSAL.md s2, s7, s8 (binding). Evaluable tables m = {p['m']} of {len(res['tables'])}; dropped: {res['dropped'] or 'none'}.", "",
         "## Estimate first", f"- Hodges-Lehmann median of table VPR(A25): **{fmt(p)}**, exact two-sided 95 % interval, achieved coverage {p['coverage']:.4f}",
         f"- tables above 0.05: {p['n_above']} of {p['m']} (count-rule minimum {p['count_min']}, refute maximum {p['refute_max']}); non-zero tables {p['m_nonzero']}",
         f"- one-sided exact signed-rank p of VPR - 0.05: {p['p']:.4g} (alpha of F2 = {ALPHA_F2}); minimum attainable p {p['min_p']:.4g}", "", "## Class word", f"**{lad['label']}** (base word {lad['base_word']}; qualifiers {lad['qualifiers'] or 'none'})",
         "- drop rules: the frozen `drop_one_level` as for H1 (plan s9.4)",
         "- table states (plan s8.5): " + (", ".join(f"{t} {st}" for t, st in res.get("table_states", {}).items() if st != "complete") or "all tables complete")]
    if lad.get("note"):
        L.append(f"- note: {lad['note']}")
    L += ["", f"Band sentence (plan s7.7): {res['band_sentence']}", f"Contrast sentence (plan s7.6): {res['contrast_sentence']}", "", "## Drop rules (plan s7.3)"]
    for n, r in lad["rules"].items():
        L.append(f"- {n}: " + ("not computable: " + r.get("why", "") if not r["computable"] else ("FIRED" if r["fired"] else "does not fire")) + (f" ({r['why']})" if r["computable"] and r.get("why") else ""))
    if res["imputation"]:
        L.append(f"- adverse imputation: {fmt(res['imputation'])} m = {res['imputation']['m']}")
    L += ["", "## Estimation-only contrasts (plan s7.4: no class word, no Holm slot)"]
    for name, e in (("VPR(A25) - VPR(A1) [I_1]", res["I1_A25_minus_A1"]), ("VPR(A25) - VPR(A3) [I_3]", res["I3_A25_minus_A3"])):
        L.append(f"- {name}: " + (f"{fmt(e)}, coverage {e['coverage']:.4f}, m = {e['m']}" if e else "not computable"))
    for key in ("tabicl",):
        t = res.get(key)
        if t:
            c = t["counts"]
            L.append(f"- TabICLv2 ({t['source']}): common tables m = {c['m']}; A25 above 0.05 on {c['a_above']}, TabICLv2 on {c['b_above']}, both {c['both_above']}, A25 only {c['a_only']}, TabICLv2 only {c['b_only']}; contrast A25 - TabICLv2: "
                     + (f"{fmt(t['contrast'])}, coverage {t['contrast']['coverage']:.4f}, m = {t['contrast']['m']}" if t["contrast"] else "not computable"))
    h4 = res["holm_four"]
    L += ["", "## Multiplicity (plan s7.5)", res["guarantee"], f"- four-test Holm (descriptive; thresholds {h4['thresholds']}): " + ", ".join(f"{k} p={v['p']:.4g} reject={v['reject']}" for k, v in h4["holm"].items()), f"- sentence: {h4['sentence']}", "",
          "## Self-check numbers beside H1x (plan s8.1)"]
    sc = res.get("selfchecks") or {}
    if sc:
        d0 = [v["d0"] for v in sc.values()]
        sh = [v["d0_share"] for v in sc.values() if v.get("d0_share") is not None]
        L.append(f"- units with numbers: {len(sc)}; loss below A20 on {sum(v['loss_pass'] for v in sc.values())}; determinism passed on {sum(v['det_pass'] for v in sc.values())}; chunk gross-failure test (d0 <= 0.10 of the range, plan s9.1) passed on {sum(v['d0_pass'] for v in sc.values())}; "
                 f"diagnostic 0.01 passed on {sum(bool(v.get('d0_diag_pass')) for v in sc.values())}; max d0 {max(d0):.4g}" + (f", max d0 share of the range {max(sh):.4g}" if sh else ""))
    L.append("- LimiX-2's configured preprocessing is chunk-dependent: the classification configuration has 32 preprocessing pipelines (regression 8), 8 of which fit a standardiser on the training rows "
             "together with the query chunk; regression is chunk-invariant to 1e-6. About one grid curve in 23 straddles a chunk boundary (512 is not a multiple of 22); the effect on VPR is expected to "
             "be at most 0.1 percentage point (reviewer estimate, not measured). The registered value is chunk 512, shift 0; d0 is reported beside H1x (plan s9.1, s10.3).")
    L += ["", "## Per-table values", "| table | class | VPR(A25) | VPR(A1) | VPR(A3) | above 0.05 |", "|---|---|---|---|---|---|"]
    for t, r in res["per_table"].items():
        f = lambda x: "" if x is None else f"{x:.4f}"  # noqa: E731
        L.append(f"| {t} | {r['cls']} | {f(r['a25'])} | {f(r['a1'])} | {f(r['a3'])} | {r['above_anchor']} |")
    L += ["", "## Descriptive sensitivities (plan s8.2)"]
    for n, e in res["descriptive"]["tolerance"].items():
        L.append(f"- {n}: {fmt(e)} m = {e['m']}, tables above 0.05: {e.get('n_above')}")
    L.append("- leave-one-table-out: " + "; ".join(f"{k} {e['est']:.4f}" for k, e in res["descriptive"]["leave_one_table_out"].items()))
    oj = res["own_model_jitter"]
    L += ["", "## Own-model jitter (exploratory, tolerance context only; plan s9.2)", oj["note"]]
    if oj.get("run"):
        L += ["| table | own abs p99 | A1 abs p99 | ratio | own rel p99 | A1 rel p99 | ratio |", "|---|---|---|---|---|---|---|"]
        g = lambda x: "" if x is None else f"{x:.3g}"  # noqa: E731
        for t, r in oj["tables"].items():
            L.append(f"| {t} | {g(r['own_abs'])} | {g(r['a1_abs'])} | {g(r['ratio_abs'])} | {g(r['own_rel'])} | {g(r['a1_rel'])} | {g(r['ratio_rel'])} |")
    return "\n".join(L) + "\n"


def ledger_values(res):
    p = res["primary"]
    return dict(h1x_est=p["est"], h1x_lo=p["lo"], h1x_hi=p["hi"], h1x_coverage=p["coverage"], h1x_m=p["m"], h1x_n_above=p["n_above"], h1x_p=p["p"], h1x_word=res["ladder"]["word"], h1x_label=res["ladder"]["label"],
                h1x_holm4_rejects=res["holm_four"]["h1x_rejects"], note="ledger-ready; no ledger row added by this script")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/C02-am19")
    ap.add_argument("--overlay", default="runs/C02-am11-overlay")
    ap.add_argument("--out", default="runs/C02-am19-analysis")
    ap.add_argument("--config", default=str(MAIN / "main_config.json"))
    ap.add_argument("--not-run-cost", default="", help="comma list of tables not run for cost (plan s8.5); they count as missing arms")
    a = ap.parse_args(argv)
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    overlay = Path(a.overlay) if Path(a.overlay).is_absolute() else ROOT / a.overlay
    out = check_out(a.out if Path(a.out).is_absolute() else ROOT / a.out, run, overlay)
    import csv
    import roster as RO
    cfg = RO.load_config(a.config)
    tabs = [t for t, _ in RO.tier_a_tables(cfg) if t != "UCI-304"]
    states, opened = open_gate(run, tabs, tuple(x for x in a.not_run_cost.split(",") if x))     # FIRST: refuse on partial results, record ANALYSIS_OPENED.json, then read
    sp = Path(cfg["sign_file"])
    sign_rows = list(csv.DictReader(open(sp if sp.is_absolute() else ROOT / sp, encoding="utf-8")))
    inp = load_inputs(run, overlay, cfg, sign_rows, states)
    res = analyse(inp)
    res["table_states"] = states
    res["selfchecks"] = selfcheck_numbers(run, tabs)
    res["ledger_values"] = ledger_values(res)
    res["provenance"] = dict(script="am19_report.py", script_md5=md5_of(__file__), run=str(a.run), overlay=str(a.overlay), opened=str(opened.name))
    out.mkdir(parents=True, exist_ok=True)
    (out / "h1x.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "H1X.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

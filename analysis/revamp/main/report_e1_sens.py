"""AM-12: read-only report of the plan's E1 sensitivities (i) marginal grid and (ii) density rule for the confirmatory reading (plan s3 line 135).

    python report_e1_sens.py --run runs/C02-am11-overlay --dens runs/C02-am11-dens --out runs/<NEW dir>

Reads (never writes): <run>/results/*e1_marg_*.json (arms A1_marg, A3_marg), <run>/analysis.json (primary H1, H1c), <dens>/density_table_vpr.json (arms A1_dens,
A3_dens; reading A, reading B beside it). Writes into a NEW --out directory: e1_sens.json and E1_SENS.md. It refuses to write into runs/C02-main, into --run or
--dens, or when an output file already exists. It fits nothing, adds no Holm slot and no p-value to the family.

No logic of the primary analysis is copied: table values come from analyze_main.table_vpr, estimates and exact intervals from analyze_main.estimate (stats_exact),
the missing-arm rule from table_vpr itself (a table needs every seed, else it is dropped and listed), the adverse imputation from analyze_main.adverse_imputation,
the word from verdicts.base_word / verdicts.discordant_member.

READING (labelled; the plan text supports it most directly). "The H1 verdict must hold under the primary and under (i) and (ii)" (plan line 135) is read on A1
(H1) and on A1 against A3 (H1c) (Record AM-11, reading rule). 'Verdict' here is the s4 interval-and-count class (SUPPORT / REFUTE / INCONCLUSIVE; DIFFERS /
NO_MATERIAL_DIFFERENCE / INCONCLUSIVE for H1c) at the sensitivity's table values, with NO Holm step, exactly as the tolerance re-evaluation of s10.12 (D7) and with
the attainability rule (>= 6 non-zero tables, 7 for H1c); it is compared with the primary class computed the same way from analysis.json. None of the six drop rules
of 10.17 is applied to a sensitivity. A table enters a sensitivity only with every seed of every arm in the contrast (RT-C02-S8 missing-arm rule); seeds 0, 1, 2.
Where a table is dropped, the adverse imputation of 10.13 is printed beside the complete-case reading as a companion; the plan does not say that a sensitivity must
survive it, so it never changes the 'holds' flag.

R1-R5 (STAT_AM12_READING_S25): the primary is also computed on exactly each sensitivity's own table set (plain A1 and A3 rows of --run, no Holm) and printed beside the
registered primary; the flag compares the sensitivity class with the REGISTERED primary class, the attribution (none / grid / table set) uses the matched class. A
self-check (matched primary on the full registered set equals analysis.json to 1e-12) always runs and aborts the report if it fails. Reading A and B class agreement is
printed. The script prints classes as computed and chooses no verdict word for the paper (H1c wording under a sensitivity: owner decision OQ-S25-01, pending).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# AM12_FROZEN_DIR (optional env): directory holding the frozen analyze_main.py / stats_exact.py to import; default = this file's directory once applied,
# else analysis/revamp/main when run from the staging folder (gate GATE_AM12_STAGED_S25 concern c).
MAIN = Path(os.environ.get("AM12_FROZEN_DIR", HERE if (HERE / "analyze_main.py").is_file() else HERE.parents[3] / "analysis" / "revamp" / "main"))
if str(MAIN) in sys.path:
    sys.path.remove(str(MAIN))
sys.path.insert(0, str(MAIN))

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import verdicts as V  # noqa: E402

COLS = ["table", "seed", "arm", "feature", "metric", "value"]
FORBIDDEN_NAMES = ("C02-main",)


def load_marg_rows(run):
    """Rows of every results/*e1_marg_*.json of `run` (arms A1_marg, A3_marg) and the MEMCAP files {unit: message}."""
    import pandas as pd
    rows, memcap = [], {}
    for p in sorted((Path(run) / "results").glob("*e1_marg_*.json")):
        js = json.loads(p.read_text(encoding="utf-8"))
        rows += js.get("rows", [])
        if js.get("memcap_exceeded"):
            memcap[js.get("unit", p.stem)] = "MEMCAP " + js["memcap_exceeded"]   # rule: MEMCAP (resource limit, rows empty, never retried)
        else:
            v = [r["value"] for r in js.get("rows", []) if r.get("metric") == "vpr"]
            if v and all(x is None or x != x for x in v):
                ex = [r["value"] for r in js["rows"] if r.get("metric") == "excl_share"]
                memcap[js.get("unit", p.stem)] = "every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share " + ",".join(f"{x:.2f}" for x in ex) + ")"
    return pd.DataFrame(rows, columns=COLS + (["fold"] if rows and "fold" in rows[0] else [])) if rows else pd.DataFrame(columns=COLS), memcap


def word(hyp, est):
    """s4 class without Holm, with attainability (verdicts.base_word with the Holm condition set true)."""
    p = dict(est, holm_reject=True)
    return V.base_word(hyp, p, attainable=est["m_nonzero"] >= V.min_m_attainable(hyp))


def estimate_h1(vals):
    e = AM.estimate(vals, K.VPR_ANCHOR, "greater", count_above=K.VPR_ANCHOR)
    e["word"] = word("H1", e)
    return e


def estimate_h1c(h1_vals, a3_vals):
    d = {t: h1_vals[t] - a3_vals[t] for t in h1_vals if t in a3_vals}
    e = AM.estimate(d, 0.0, "two-sided")
    e["word"] = word("H1c", e)
    return e, d


IMP_LABEL = "companion; complete case decides; does not enter the flag"


def imputed(hyp, vals, est, dropped_tables):
    """Adverse imputation (10.13, D4) of the complete-case set; its word and whether it is discordant with the complete-case reading (verdicts.discordant_member)."""
    if not dropped_tables or not len(vals):
        return None
    imp = AM.adverse_imputation(hyp, vals, est["est"], dropped_tables)
    n_above = int(np.sum(np.array(list(vals.values()), float) > K.VPR_ANCHOR)) if hyp == "H1" else None   # imputed tables are 0 for H1: never above
    m_nz = est["m_nonzero"] + len(dropped_tables)     # R4a: imputed tables are non-zero (H1: d = 0 - 0.05; H1c: d = +-max), so they add to the non-zero count
    imp_est = dict(imp, m_nonzero=m_nz, n_above=n_above)
    w = V.base_word(hyp, dict(imp_est, holm_reject=True), attainable=m_nz >= V.min_m_attainable(hyp))
    sign = None if hyp == "H1" else (f"H1c imputed d has the sign opposite to this reading's own complete-case HL median ({est['est']:.4f})"
                                      + ("; median exactly 0: both signs run (analyze_main.adverse_imputation)" if est["est"] == 0 else ""))
    return dict(imp, word=w, m_nonzero=m_nz, label=IMP_LABEL, sign_convention=sign,
                discordant_with_complete_case=bool(V.discordant_member(hyp, est, "adverse_imputation", imp, est["word"])))


def reading(h1_vals, a3_vals, d1, d3):
    """One sensitivity reading: H1 on its A1 arm, H1c on A1 against A3, with dropped tables and the companion imputation. d1, d3: lists of table_vpr dropped dicts."""
    h1 = estimate_h1(h1_vals)
    h1c, d = estimate_h1c(h1_vals, a3_vals)
    drop1 = sorted({x["table"] for x in d1})
    drop1c = sorted({x["table"] for x in d1} | {x["table"] for x in d3})
    return dict(
        H1=dict(est=h1, tables=dict(sorted(h1_vals.items())), dropped=d1, imputation=imputed("H1", h1_vals, h1, drop1)),
        H1c=dict(est=h1c, tables=dict(sorted(d.items())), dropped=d1 + d3, imputation=imputed("H1c", d, h1c, drop1c)),
        A3_vpr=dict(sorted(a3_vals.items())), n_a3_above_0_05=int(np.sum(np.array(list(a3_vals.values()), float) > K.VPR_ANCHOR)))


ITEM_OF = {"A1_marg": "tfm", "A3_marg": "lgb"}


def annotate(dropped, causes):
    """Attach the cause read from the unit file (MEMCAP, or all-NaN vpr) to each dropped (table, arm, seeds) entry."""
    out = []
    for d in dropped:
        c = {s: causes.get(f"{d['table']}__s{s}__e1_marg_{ITEM_OF.get(d['arm'], '')}") for s in d.get("seeds", [])}
        out.append(dict(d, causes={str(k): v for k, v in c.items() if v}))
    return out


def marg_reading(df, tabs, causes=None):
    h1, d1 = AM.table_vpr(df, "A1_marg", tabs)
    a3, d3 = AM.table_vpr(df, "A3_marg", tabs)
    return reading(h1, a3, annotate(d1, causes or {}), annotate(d3, causes or {}))


def dens_reading(tv, tabs, suffix=""):
    """tv: density_table_vpr.json content; suffix '' (reading A, D0027) or '_B' (reading B, D0030). Values and dropped lists are those the density pass wrote through table_vpr."""
    a1, a3 = tv["A1_dens" + suffix], tv["A3_dens" + suffix]
    return reading({t: v for t, v in a1["values"].items() if t in tabs}, {t: v for t, v in a3["values"].items() if t in tabs}, a1["dropped"], a3["dropped"])


def primary_from_analysis(an):
    """Primary est dict and no-Holm word of H1 and H1c from analysis.json (hypotheses.<h>.primary), plus the printed verdict label."""
    out = {}
    for h in ("H1", "H1c"):
        r = an["hypotheses"][h]
        p = dict(r["primary"])
        out[h] = dict(est=p, word_noholm=word(h, p), label=r["verdict"]["label"], dropped=an.get("dropped", {}).get(h, []),
                      imputation=an.get("imputation_sensitivity", {}).get(h))
    return out


def matched_primary(df0, h1_tables, h1c_tables):
    """R1: the primary (plain arms A1, A3 of the run, no Holm) on exactly the given table sets. h1_tables: tables of the sensitivity's H1; h1c_tables: its H1c
    tables (A1 and A3 both complete). Returns {H1: {est, tables, dropped}, H1c: {...}}."""
    a1, d1 = AM.table_vpr(df0, "A1", sorted(h1_tables))
    e1 = estimate_h1(a1)
    a1c, d1c = AM.table_vpr(df0, "A1", sorted(h1c_tables))
    a3c, d3c = AM.table_vpr(df0, "A3", sorted(h1c_tables))
    ec, d = estimate_h1c(a1c, a3c)
    return dict(H1=dict(est=e1, tables=dict(sorted(a1.items())), dropped=d1), H1c=dict(est=ec, tables=dict(sorted(d.items())), dropped=d1c + d3c))


def self_check(df0, tabs, prim, tol=1e-12):
    """R2: the matched computation on the full registered table set equals analysis.json's primary (H1 and H1c estimates) to `tol`; SystemExit otherwise."""
    mp = matched_primary(df0, tabs, tabs)
    out = {}
    for h in ("H1", "H1c"):
        a, b = mp[h]["est"]["est"], prim[h]["est"]["est"]
        out[h] = dict(matched_est=a, analysis_est=b, diff=a - b, m_matched=mp[h]["est"]["m"], m_analysis=prim[h]["est"]["m"], ok=bool(abs(a - b) <= tol and mp[h]["est"]["m"] == prim[h]["est"]["m"]))
    out["ok"] = all(out[h]["ok"] for h in ("H1", "H1c"))
    if not out["ok"]:
        raise SystemExit("SELF-CHECK FAILED: matched primary on the registered table set differs from analysis.json: " + json.dumps(out, default=float))
    return out


def holds(prim, sens, matched):
    """Per hypothesis: `concordant` = the s4 class (no Holm) of the sensitivity equals the REGISTERED primary class (no Holm) (plan-literal, decides 'holds').
    `attribution` (STAT ruling 3): 'none (holds)' when concordant; else 'grid' if the matched-set primary class equals the registered class, 'table set' if it equals
    the sensitivity class, 'grid and table set' if it equals neither (not covered by the ruling; printed as such)."""
    out = {}
    for h in ("H1", "H1c"):
        pc, sc, mc = prim[h]["word_noholm"], sens[h]["est"]["word"], matched[h]["est"]["word"]
        same = sc == pc
        attr = "none (holds)" if same else ("grid" if mc == pc else ("table set" if mc == sc else "grid and table set"))
        a, b = prim[h]["est"]["m"], sens[h]["est"]["m"]
        ts = f"class change coincides with the change of table set (m {a} to {b})"
        # STAT_AM12_READING_S25 Addendum S25b change 2: fourth case worded as not attributable to the grid alone
        g4 = (f"class change not attributable to the grid alone: matched-set primary class {mc} differs from both the registered class {pc} "
              f"and the sensitivity class {sc} (table set changed, m {a} to {b})")
        if h == "H1":
            r = {"none (holds)": "holds", "grid": "does not hold (grid-dependent)", "table set": "does not hold; " + ts}.get(attr, "does not hold; " + g4)
        else:
            r = {"none (holds)": "same class", "grid": "class differs", "table set": "class differs; " + ts}.get(attr, "class differs; " + g4)
        out[h] = dict(primary_class=pc, matched_class=mc, sensitivity_class=sc, concordant=bool(same), attribution=attr, reading=r)
    return out


def pairs_differ(rows):
    """R3: rows of density_rows.json -> (n unit-by-feature rows with pairs != pairs_B, n rows compared). Information only."""
    pa, pb = {}, {}
    for r in rows:
        k = (r["table"], r["seed"], r["arm"], r["feature"], r.get("fold"))
        if r["metric"] == "pairs":
            pa[k] = r["value"]
        elif r["metric"] == "pairs_B":
            pb[k] = r["value"]
    ks = sorted(set(pa) & set(pb), key=str)
    return sum(1 for k in ks if pa[k] != pb[k]), len(ks)


def ab_agreement(sens, nd=4):
    """R3: reading A and B class agreement per hypothesis (None when reading B is absent) and agreement to the printed digits."""
    if "ii_density_B" not in sens:
        return None
    out = {}
    for h in ("H1", "H1c"):
        a, b = sens["ii_density_A"][h]["est"], sens["ii_density_B"][h]["est"]
        out[h] = dict(class_A=a["word"], class_B=b["word"], agree=bool(a["word"] == b["word"]),
                      same_printed_digits=bool(all(round(a[k], nd) == round(b[k], nd) for k in ("est", "lo", "hi"))))
    return out


def check_out(out, run, dens):
    out = Path(out).resolve()
    for d in (run, dens):
        r = Path(d).resolve()
        if out == r or r in out.parents:
            raise SystemExit(f"refused: --out {out} is inside an input directory {r}")
    for i, parent in enumerate([out] + list(out.parents)):
        if parent.name in FORBIDDEN_NAMES:
            raise SystemExit(f"refused: --out {out} is inside {parent.name}")
    for f in ("e1_sens.json", "E1_SENS.md"):
        if (out / f).exists():
            raise SystemExit(f"refused: {out / f} exists")
    return out


def fmt(e):
    return f"{e['est']:.4f} [{e['lo']:.4f}, {e['hi']:.4f}]"


def rule_of(d):
    """R4c: name the rule behind a dropped (table, arm, seeds) entry."""
    causes = d.get("causes") or {}
    if any(str(c).startswith("MEMCAP") for c in causes.values()):
        return "MEMCAP"
    return f"missing-arm rule (F8): no finite VPR for seeds {d.get('seeds')}"


def to_markdown(res):
    L = ["# E1 sensitivities (i) marginal grid and (ii) density rule, confirmatory reading", "",
         f"Provenance: AM-12 report_e1_sens.py; run `{res['provenance']['run']}`; dens `{res['provenance']['dens']}`. Read-only; no Holm slot; p-values are exact signed-rank, unadjusted.",
         "Class = s4 interval-and-count rule without Holm and with attainability (as the tolerance re-evaluation D7); none of the 10.17 drop rules is applied to a sensitivity, and for H1 the sensitivity SUPPORT lacks the E6 gate and the other ladder drops that apply only to the primary word. 'holds' compares the class with the REGISTERED primary class computed the same way; 'primary matched' is the primary on exactly the sensitivity's table set (plain A1, A3 rows, no Holm) and serves attribution only.", ""]
    for h in ("H1", "H1c"):
        p = res["primary"][h]
        L.append(f"## {h}")
        extra = f", count above 0.05 {p['est']['n_above']} of {p['est']['m']}" if h == "H1" else ""
        L.append(f"- primary registered (analysis.json): {fmt(p['est'])}, p={p['est']['p']:.4g}, m={p['est']['m']}{extra}; class {p['word_noholm']}; printed verdict: {p['label']}")
        for name, s in res["sensitivities"].items():
            e = s[h]["est"]
            ex = f", count above 0.05 {e['n_above']} of {e['m']}" if h == "H1" else ""
            hd = res["holds"][name][h]
            mm = res["matched"][name][h]["est"]
            mex = f", count above 0.05 {mm['n_above']} of {mm['m']}" if h == "H1" else ""
            L.append(f"- {name}: primary matched (sensitivity's own table set): {fmt(mm)}, p={mm['p']:.4g}, m={mm['m']}{mex}; class {mm['word']}")
            L.append(f"  {name}: sensitivity: {fmt(e)}, p={e['p']:.4g}, m={e['m']} (non-zero {e['m_nonzero']}){ex}; class {e['word']}; {hd['reading']} [attribution: {hd['attribution']}]")
            if s[h]["dropped"]:
                L.append("  dropped: " + "; ".join(f"{d['table']} {d['arm']} seeds {d.get('seeds')}: {rule_of(d)}" + (f" [cause: {'; '.join(sorted(set(d['causes'].values())))}]" if d.get("causes") else "") for d in s[h]["dropped"]))
            imp = s[h]["imputation"]
            if imp:
                L.append(f"  adverse imputation ({imp['label']}): {imp['est']:.4f} [{imp['lo']:.4f}, {imp['hi']:.4f}] m={imp['m']} (non-zero {imp['m_nonzero']}); class {imp['word']}; discordant with complete case: {imp['discordant_with_complete_case']}; agreed with complete case: {not imp['discordant_with_complete_case']}"
                         + (f"; {imp['sign_convention']}" if imp.get("sign_convention") else ""))
        L.append("")
    L.append("## Reading")
    for name in res["sensitivities"]:
        hh = res["holds"][name]
        L.append(f"- {name}: H1 {hh['H1']['reading']} (registered {hh['H1']['primary_class']}, matched {hh['H1']['matched_class']} -> sensitivity {hh['H1']['sensitivity_class']}; attribution {hh['H1']['attribution']}); "
                 f"H1c {hh['H1c']['reading']} (registered {hh['H1c']['primary_class']}, matched {hh['H1c']['matched_class']} -> sensitivity {hh['H1c']['sensitivity_class']}; attribution {hh['H1c']['attribution']})")
    ab = res.get("ab_agreement")
    if ab:
        for h in ("H1", "H1c"):
            x = ab[h]
            L.append(f"- reading A and B class agreement ({h}): {'yes' if x['agree'] else 'no'} (A {x['class_A']}, B {x['class_B']}); agree to the printed digits: {'yes' if x['same_printed_digits'] else 'no'}")
    pd_ = res.get("pairs_differ")
    if pd_:
        L.append(f"- reading A and B pair counts differ in {pd_['n_differ']} of {pd_['n_rows']} unit-by-feature rows of density_rows.json (information only)")
    r = res["reading_H1_holds_under_i_and_ii"]
    at = res["holds"]
    L.append(f"- H1 verdict under the primary, (i) and (ii) (reading A): **{r}**; attribution (i): {at['i_marginal_grid']['H1']['attribution']}; (ii): {at['ii_density_A']['H1']['attribution']}")
    L.append("- H1c wording under a sensitivity: owner decision OQ-S25-01 (pending)")
    if res["memcap"]:
        L.append("")
        L.append("Marginal-grid units without a usable VPR (MEMCAP: rows empty, never retried; or every probe row excluded by the admissible-pair rule): " + "; ".join(f"{u}: {m}" for u, m in res["memcap"].items()))
    L.append("")
    L.append(f"Self-check (matched primary on the full registered set against analysis.json, tolerance 1e-12): {json.dumps(res['self_check'], default=float)}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(MAIN / "main_config.json"))
    ap.add_argument("--self-check", action="store_true", help="accepted for compatibility; the self-check and the matched primary always run")
    a = ap.parse_args(argv)
    out = check_out(a.out, a.run, a.dens)
    import roster as RO
    cfg = RO.load_config(a.config)
    tabs = [t for t, _ in RO.tier_a_tables(cfg)]
    an = json.loads((Path(a.run) / "analysis.json").read_text(encoding="utf-8"))
    tv = json.loads((Path(a.dens) / "density_table_vpr.json").read_text(encoding="utf-8"))
    df, memcap = load_marg_rows(a.run)
    prim = primary_from_analysis(an)
    df0 = AM.load_rows(a.run)
    sc = self_check(df0, tabs, prim)
    sens = {"i_marginal_grid": marg_reading(df, tabs, memcap), "ii_density_A": dens_reading(tv, tabs)}
    if "A1_dens_B" in tv:
        sens["ii_density_B"] = dens_reading(tv, tabs, "_B")
    matched = {n: matched_primary(df0, s["H1"]["tables"], s["H1c"]["tables"]) for n, s in sens.items()}
    hd = {n: holds(prim, s, matched[n]) for n, s in sens.items()}
    both = hd["i_marginal_grid"]["H1"]["concordant"] and hd["ii_density_A"]["H1"]["concordant"]
    if both:
        reading_h1 = "holds under (i) and (ii)"
    elif any(hd[n]["H1"]["attribution"] == "grid" for n in ("i_marginal_grid", "ii_density_A")):
        reading_h1 = "grid-dependent"
    elif all(hd[n]["H1"]["attribution"] in ("table set", "none (holds)") for n in ("i_marginal_grid", "ii_density_A")):
        reading_h1 = "does not hold under (i) and/or (ii); class change coincides with the change of table set (see attribution)"
    else:  # STAT_AM12_READING_S25 Addendum S25b change 1
        reading_h1 = "does not hold under (i) and/or (ii); not attributed to the grid alone (see attribution per sensitivity)"
    res = dict(provenance=dict(script="report_e1_sens.py (AM-12, R1-R5)", run=str(a.run), dens=str(a.dens), tables=tabs, seeds=list(K.TIER_A_SEEDS), plan="C02_HELDOUT_PLAN.md line 135"),
               primary=prim, sensitivities=sens, matched=matched, holds=hd, memcap=memcap, self_check=sc, ab_agreement=ab_agreement(sens),
               reading_H1_holds_under_i_and_ii=reading_h1)
    dr = Path(a.dens) / "density_rows.json"
    if dr.is_file():
        n, m = pairs_differ(json.loads(dr.read_text(encoding="utf-8")))
        res["pairs_differ"] = dict(n_differ=n, n_rows=m)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1_sens.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "E1_SENS.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

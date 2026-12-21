"""AM-12 tests for report_e1_sens.py. Synthetic rows only; hand values in the comments. Works staged (research/revamp/design/am12_staging/tests) and applied
(analysis/revamp/main/tests)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file())
sys.path.insert(0, str(ROOT / "analysis" / "revamp" / "main"))
sys.path.insert(0, str(HERE.parent))

import analyze_main as AM  # noqa: E402
import report_e1_sens as R  # noqa: E402

COLS = ["table", "seed", "arm", "feature", "metric", "value"]
V6 = {f"t{i}": 0.1 * i for i in range(1, 7)}   # 0.1 ... 0.6


def rows(arm, vals, seeds=(0, 1, 2), skip=()):
    return [dict(table=t, seed=s, arm=arm, feature="f", metric="vpr", value=v) for t, v in vals.items() for s in seeds if (t, s) not in skip]


def frame(rr):
    return pd.DataFrame(rr, columns=COLS)


def test_reproduces_primary_h1_on_primary_rows():
    # hand: 6 tables 0.1..0.6; Walsh sums i+j (i<=j, 1..6) have 21 values, the 11th is s=7 -> HL median 0.35; all 6 above 0.05; T+ = 21 -> p = 2^-6
    df_primary = frame(rows("A1", V6))
    h1_primary, d = AM.table_vpr(df_primary, "A1", list(V6))
    e_primary = AM.estimate(h1_primary, 0.05, "greater", count_above=0.05)      # the path analyze_main takes
    df_marg = frame(rows("A1_marg", V6) + rows("A3_marg", {t: 0.0 for t in V6}))
    rd = R.marg_reading(df_marg, list(V6))["H1"]["est"]
    assert d == [] and rd["m"] == 6 and rd["n_above"] == 6
    assert rd["est"] == pytest.approx(0.35, abs=1e-12) and rd["p"] == pytest.approx(2 ** -6)
    for k in ("est", "lo", "hi", "p", "m", "n_above", "coverage"):
        assert rd[k] == e_primary[k]
    assert rd["word"] == "SUPPORT"      # est > 0.05, lo > 0.05 (exact interval of 6 values), count 6 >= floor(.6*6)+1 = 4


def test_missing_seed_drops_the_table_and_lists_it():
    df = frame(rows("A1_marg", V6, skip={("t3", 1), ("t3", 2)}) + rows("A3_marg", V6))
    r = R.marg_reading(df, list(V6))
    assert r["H1"]["est"]["m"] == 5 and "t3" not in r["H1"]["tables"]
    assert r["H1"]["dropped"] == [dict(table="t3", arm="A1_marg", seeds=[1, 2], causes={})]
    assert "t3" not in r["H1c"]["tables"] and r["H1c"]["est"]["m"] == 5
    # imputation companion: a dropped H1 table takes VPR 0 (10.13); m goes back to 6, 5 values above 0.05 stay
    assert r["H1"]["imputation"]["m"] == 6 and r["H1"]["imputation"]["dropped"] == ["t3"]


def test_a3_missing_drops_h1c_only():
    df = frame(rows("A1_marg", V6) + rows("A3_marg", {t: 0.0 for t in V6}, skip={("t2", 0)}))
    r = R.marg_reading(df, list(V6))
    assert r["H1"]["est"]["m"] == 6 and r["H1"]["dropped"] == []                 # plan 10.13: dropped from H1c, still enters H1
    assert r["H1c"]["est"]["m"] == 5 and r["H1c"]["dropped"][0]["table"] == "t2"
    assert r["H1c"]["tables"]["t1"] == pytest.approx(0.1)                        # d = VPR(A1) - VPR(A3)


def test_attainability_downgrades_support():
    five = {f"t{i}": 0.1 * i for i in range(1, 6)}
    e = R.estimate_h1(five)
    assert e["m_nonzero"] == 5 and e["word"] == "ESTIMATE_FAVOURS"               # fewer than 6 non-zero tables: no SUPPORT


def test_holds_compares_class_without_holm():
    prim = {h: dict(word_noholm=w, est=dict(m=13)) for h, w in (("H1", "SUPPORT"), ("H1c", "DIFFERS"))}
    sens = {"H1": dict(est=dict(word="SUPPORT", m=13)), "H1c": dict(est=dict(word="INCONCLUSIVE", m=13))}
    mat = {"H1": dict(est=dict(word="SUPPORT")), "H1c": dict(est=dict(word="DIFFERS"))}
    h = R.holds(prim, sens, mat)
    assert h["H1"]["reading"] == "holds" and h["H1c"]["reading"] == "class differs"
    assert h["H1"]["attribution"] == "none (holds)" and h["H1c"]["attribution"] == "grid"
    sens["H1"]["est"]["word"] = "INCONCLUSIVE"
    assert R.holds(prim, sens, mat)["H1"]["reading"] == "does not hold (grid-dependent)"


def test_three_case_attribution_and_strings():
    prim = {"H1": dict(word_noholm="SUPPORT", est=dict(m=13)), "H1c": dict(word_noholm="DIFFERS", est=dict(m=13))}
    sens = {"H1": dict(est=dict(word="ESTIMATE_FAVOURS", m=12)), "H1c": dict(est=dict(word="INCONCLUSIVE", m=12))}
    # table set: matched class equals the sensitivity class
    mat = {"H1": dict(est=dict(word="ESTIMATE_FAVOURS")), "H1c": dict(est=dict(word="INCONCLUSIVE"))}
    h = R.holds(prim, sens, mat)
    for k in ("H1", "H1c"):
        assert h[k]["attribution"] == "table set" and not h[k]["concordant"]
        assert "grid-dependent" not in h[k]["reading"] and "class change coincides with the change of table set (m 13 to 12)" in h[k]["reading"]
    # grid: matched class equals the registered class
    mat = {"H1": dict(est=dict(word="SUPPORT")), "H1c": dict(est=dict(word="DIFFERS"))}
    h = R.holds(prim, sens, mat)
    assert h["H1"]["attribution"] == "grid" and "grid-dependent" in h["H1"]["reading"] and h["H1c"]["reading"] == "class differs"
    # neither: stated as such, never worded 'grid-dependent'
    mat = {"H1": dict(est=dict(word="REFUTE")), "H1c": dict(est=dict(word="REFUTE"))}
    h = R.holds(prim, sens, mat)
    assert h["H1"]["attribution"] == "grid and table set" and "grid-dependent" not in h["H1"]["reading"]
    # STAT Addendum S25b: exact fourth-case strings pinned
    assert h["H1"]["reading"] == ("does not hold; class change not attributable to the grid alone: matched-set primary class REFUTE differs from both "
                                  "the registered class SUPPORT and the sensitivity class ESTIMATE_FAVOURS (table set changed, m 13 to 12)")
    assert h["H1c"]["reading"] == ("class differs; class change not attributable to the grid alone: matched-set primary class REFUTE differs from both "
                                   "the registered class DIFFERS and the sensitivity class INCONCLUSIVE (table set changed, m 13 to 12)")


def test_matched_equals_registered_when_no_table_dropped_and_self_check():
    df0 = frame(rows("A1", V6) + rows("A3", {t: 0.0 for t in V6}))
    mp = R.matched_primary(df0, list(V6), list(V6))
    h1 = AM.estimate(AM.table_vpr(df0, "A1", list(V6))[0], 0.05, "greater", count_above=0.05)
    assert mp["H1"]["est"]["est"] == h1["est"] and mp["H1"]["est"]["m"] == 6 and mp["H1c"]["est"]["m"] == 6
    prim = {h: dict(est=dict(est=mp[h]["est"]["est"], m=6)) for h in ("H1", "H1c")}
    sc = R.self_check(df0, list(V6), prim)
    assert sc["ok"] and sc["H1"]["diff"] == 0.0
    prim["H1"]["est"]["est"] += 1e-9
    with pytest.raises(SystemExit, match="SELF-CHECK FAILED"):
        R.self_check(df0, list(V6), prim)


def test_matched_differs_and_attribution_table_set_when_dropped_table_drives_class():
    # registered: 6 tables -> SUPPORT. Sensitivity drops t3 (missing seeds): 5 non-zero tables < 6 -> ESTIMATE_FAVOURS (attainability). Matched primary on the same 5 tables
    # gives the same class, so the change belongs to the table set, not to the grid.
    df0 = frame(rows("A1", V6) + rows("A3", {t: 0.0 for t in V6}))
    dfm = frame(rows("A1_marg", V6, skip={("t3", 1), ("t3", 2)}) + rows("A3_marg", V6))
    sens = R.marg_reading(dfm, list(V6))
    mp = R.matched_primary(df0, sens["H1"]["tables"], sens["H1c"]["tables"])
    reg = AM.estimate(AM.table_vpr(df0, "A1", list(V6))[0], 0.05, "greater", count_above=0.05)
    prim = {"H1": dict(est=reg, word_noholm=R.word("H1", reg)), "H1c": dict(est=dict(m=6), word_noholm=mp["H1c"]["est"]["word"])}
    assert prim["H1"]["word_noholm"] == "SUPPORT" and mp["H1"]["est"]["m"] == 5 and mp["H1"]["est"]["word"] == "ESTIMATE_FAVOURS"
    h = R.holds(prim, sens, mp)["H1"]
    assert h["attribution"] == "table set" and h["reading"].startswith("does not hold; class change coincides with the change of table set (m 6 to 5)")


def test_ab_agreement_and_pairs_differ():
    def e(w, x):
        return dict(est=x, lo=x - 0.1, hi=x + 0.1, word=w)
    sens = {"ii_density_A": {"H1": dict(est=e("SUPPORT", 0.30001)), "H1c": dict(est=e("DIFFERS", 0.2))},
            "ii_density_B": {"H1": dict(est=e("SUPPORT", 0.30002)), "H1c": dict(est=e("INCONCLUSIVE", 0.2))}}
    ab = R.ab_agreement(sens)
    assert ab["H1"]["agree"] and ab["H1"]["same_printed_digits"] and not ab["H1c"]["agree"] and (ab["H1c"]["class_A"], ab["H1c"]["class_B"]) == ("DIFFERS", "INCONCLUSIVE")
    assert R.ab_agreement({"ii_density_A": sens["ii_density_A"]}) is None
    rr = [dict(table="a", seed=0, arm="A1_dens", feature="f", metric=m, value=v, fold=-1) for m, v in (("pairs", 10.0), ("pairs_B", 9.0), ("vpr", 0.1))]
    rr += [dict(table="a", seed=1, arm="A1_dens", feature="f", metric=m, value=v, fold=-1) for m, v in (("pairs", 7.0), ("pairs_B", 7.0))]
    assert R.pairs_differ(rr) == (1, 2)


def test_imputation_m_nonzero_label_and_rule_names():
    df = frame(rows("A1_marg", V6, skip={("t3", 1), ("t3", 2)}) + rows("A3_marg", V6))
    r = R.marg_reading(df, list(V6))
    for h in ("H1", "H1c"):
        imp = r[h]["imputation"]
        assert imp["m_nonzero"] == r[h]["est"]["m_nonzero"] + 1           # R4a: one imputed table adds one non-zero table
        assert imp["label"] == "companion; complete case decides; does not enter the flag"
    assert r["H1"]["imputation"]["sign_convention"] is None and "opposite" in r["H1c"]["imputation"]["sign_convention"]
    assert R.rule_of(dict(table="x", arm="A1_marg", seeds=[0, 1], causes={"0": "MEMCAP uss=8 GB"})) == "MEMCAP"
    s = R.rule_of(dict(table="x", arm="A1_marg", seeds=[0, 1], causes={"0": "every probe row excluded"}))
    assert s.startswith("missing-arm rule (F8): no finite VPR for seeds [0, 1]")


def test_markdown_has_reading_lines_and_no_owner_verdict_word():
    df0 = frame(rows("A1", V6) + rows("A3", {t: 0.0 for t in V6}))
    dfm = frame(rows("A1_marg", V6) + rows("A3_marg", {t: 0.0 for t in V6}))
    sens = {"i_marginal_grid": R.marg_reading(dfm, list(V6)), "ii_density_A": R.marg_reading(dfm, list(V6))}
    e = AM.estimate(AM.table_vpr(df0, "A1", list(V6))[0], 0.05, "greater", count_above=0.05)
    a3, _ = AM.table_vpr(df0, "A3", list(V6))
    ec, _ = R.estimate_h1c(AM.table_vpr(df0, "A1", list(V6))[0], a3)
    prim = {"H1": dict(est=dict(e, word=R.word("H1", e)), word_noholm=R.word("H1", e), label="SUPPORT", dropped=[], imputation=None),
            "H1c": dict(est=dict(ec, p=0.5), word_noholm=ec["word"], label="x", dropped=[], imputation=None)}
    mats = {n: R.matched_primary(df0, s["H1"]["tables"], s["H1c"]["tables"]) for n, s in sens.items()}
    hd = {n: R.holds(prim, s, mats[n]) for n, s in sens.items()}
    res = dict(provenance=dict(run="r", dens="d"), primary=prim, sensitivities=sens, matched=mats, holds=hd, memcap={}, self_check=dict(ok=True),
               ab_agreement=None, reading_H1_holds_under_i_and_ii="holds under (i) and (ii)", pairs_differ=dict(n_differ=40, n_rows=214))
    md = R.to_markdown(res)
    assert "attribution (i): none (holds); (ii): none (holds)" in md and "pair counts differ in 40 of 214" in md
    assert "H1c wording under a sensitivity: owner decision OQ-S25-01 (pending)" in md and "primary matched" in md


def test_density_reading_uses_the_pass_dropped_lists():
    tv = {"A1_dens": dict(values=dict(V6), dropped=[dict(table="u", arm="A1_dens", seeds=[0, 1])]),
          "A3_dens": dict(values={**{t: 0.0 for t in V6}, "u": 0.0}, dropped=[])}
    r = R.dens_reading(tv, list(V6) + ["u"])
    assert r["H1"]["est"]["m"] == 6 and r["H1"]["dropped"][0]["table"] == "u"
    assert r["H1c"]["est"]["m"] == 6 and r["H1c"]["est"]["est"] == pytest.approx(0.35)


def test_refuses_c02_main_inputs_and_existing_outputs(tmp_path):
    run, dens = tmp_path / "run", tmp_path / "dens"
    run.mkdir(), dens.mkdir()
    for bad in (tmp_path / "runs" / "C02-main", tmp_path / "runs" / "C02-main" / "sub", run, run / "sub", dens):
        with pytest.raises(SystemExit):
            R.check_out(bad, run, dens)
    ok = tmp_path / "runs" / "C02-main-am12"
    assert R.check_out(ok, run, dens) == ok.resolve()
    ok.mkdir(parents=True)
    (ok / "e1_sens.json").write_text("{}")
    with pytest.raises(SystemExit):
        R.check_out(ok, run, dens)


def test_memcap_rows_are_read_as_empty_and_listed(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    (res / "x__s0__e1_marg_tfm.json").write_text('{"memcap_exceeded": "uss=8 GB", "rows": [], "unit": "x__s0__e1_marg_tfm"}')
    (res / "x__s1__e1_marg_lgb.json").write_text('{"rows": [{"table": "x", "seed": 1, "arm": "A3_marg", "feature": "f", "metric": "vpr", "value": 0.2}]}')
    df, mem = R.load_marg_rows(tmp_path)
    assert len(df) == 1 and mem == {"x__s0__e1_marg_tfm": "MEMCAP uss=8 GB"}


def test_nan_unit_is_dropped_with_its_cause(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    (res / "t3__s0__e1_marg_tfm.json").write_text('{"unit": "t3__s0__e1_marg_tfm", "rows": [{"table": "t3", "seed": 0, "arm": "A1_marg", "feature": "f", "metric": "vpr", "value": NaN},'
                                                  ' {"table": "t3", "seed": 0, "arm": "A1_marg", "feature": "f", "metric": "excl_share", "value": 1.0}]}')
    df, causes = R.load_marg_rows(tmp_path)
    assert "no auditable pairs" in causes["t3__s0__e1_marg_tfm"]
    full = frame(rows("A1_marg", {t: v for t, v in V6.items() if t != "t3"}) + [dict(table="t3", seed=0, arm="A1_marg", feature="f", metric="vpr", value=float("nan"))] + rows("A3_marg", V6))
    d = R.marg_reading(full, list(V6), causes)["H1"]["dropped"][0]
    assert d["table"] == "t3" and d["seeds"] == [0, 1, 2]
    assert set(d["causes"]) == {"0"} and "no auditable pairs" in d["causes"]["0"]    # seeds 1 and 2 have no unit file here: no cause is invented

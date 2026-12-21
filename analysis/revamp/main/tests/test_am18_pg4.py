"""AM-18 / PG4 tests: run driver (am18_pg4_run.py) and report (am18_pg4_report.py). CPU only; synthetic rows, curves and stubs; no table is opened, no model is fitted, no GPU.
Works staged (research/revamp/design/am18_staging/tests) and applied (analysis/revamp/main/tests). Hand values are in the comments. One pytest at a time."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file())
sys.path.insert(0, str(ROOT / "analysis" / "revamp" / "main"))
sys.path.insert(0, str(HERE.parent))

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import report_e1_sens as RE  # noqa: E402
import verdicts as V  # noqa: E402
import am18_pg4_report as R  # noqa: E402
import am18_pg4_run as D  # noqa: E402

COLS = ["table", "seed", "arm", "feature", "metric", "value"]
TABS = [f"t{i:02d}" for i in range(1, 14)]            # 13 synthetic tables; the registered analysis also lists a 14th, "UCI-304", which no run has (dropped by the missing-arm rule)
REG_TABS = TABS + ["UCI-304"]


def rows(arm, vals, seeds=(0, 1, 2), feature="f", extra=None):
    out = []
    for t, v in vals.items():
        for s in seeds:
            out.append(dict(table=t, seed=s, arm=arm, feature=feature, metric="vpr", value=v))
            for m, x in (extra or {}).items():
                out.append(dict(table=t, seed=s, arm=arm, feature=feature, metric=m, value=x))
    return out


def frame(rr):
    return pd.DataFrame(rr, columns=COLS)


HIGH = {t: 0.30 + 0.01 * i for i, t in enumerate(TABS)}       # 0.30 ... 0.42: H1 SUPPORT (13 of 13 above 0.05)
ZERO = {t: 0.0 for t in TABS}                                  # A3 = 0: d = A1 - A3 = A1 > 0 on every table: H1c DIFFERS, median > 0
LOW = {t: 0.02 for t in TABS}                                  # all at or below 0.05: H1 REFUTE


def make_prim(df0):
    """The registered primary as analysis.json would hold it (computed with the frozen AM-12 functions on the registered rows)."""
    mp = RE.matched_primary(df0, REG_TABS, REG_TABS)
    an = dict(hypotheses={h: dict(primary=mp[h]["est"], verdict=dict(label="synthetic")) for h in ("H1", "H1c")}, dropped={}, imputation_sensitivity={})
    return an, RE.primary_from_analysis(an)


def run_analyse(reg_a1, reg_a3, pg):
    """pg: {(arm, k): {table: value}} PG4 rows. Returns (res, prim)."""
    df0 = frame(rows("A1", reg_a1) + rows("A3", reg_a3))
    _, prim = make_prim(df0)
    rr = []
    for (arm, k), vals in pg.items():
        rr += rows(f"{arm}_nn{k}", vals, extra=dict(excl_share=0.1, flat_share=0.05))
    return R.analyse(frame(rr), df0, prim, TABS, REG_TABS, (20, 100)), prim


# ------------------------------------------------------------------------------------------------------------------ the bands, cell by cell
def est(word, m=13, m_nonzero=None, e=0.3):
    return dict(word=word, m=m, m_nonzero=m if m_nonzero is None else m_nonzero, est=e)


def hold(attr, pc="SUPPORT", sc="INCONCLUSIVE", mc="SUPPORT"):
    return dict(attribution=attr, primary_class=pc, sensitivity_class=sc, matched_class=mc)


def test_cell_status_every_combination():
    # H1: ROBUST needs the word SUPPORT
    assert R.cell_status("H1", est("SUPPORT"), hold("none (holds)"))[0] == R.ROBUST
    # any other word with attribution grid (ck != c0, cM = c0) -> DEPENDENT: INCONCLUSIVE and REFUTE
    for w in ("INCONCLUSIVE", "REFUTE"):
        assert R.cell_status("H1", est(w), hold("grid"))[0] == R.DEPENDENT
    # a different word with attribution table set / grid and table set -> TABLE-SET
    for attr in ("table set", "grid and table set"):
        assert R.cell_status("H1", est("INCONCLUSIVE"), hold(attr))[0] == R.TABLE_SET
    # NOT READABLE: ESTIMATE_* word, whatever the attribution
    assert R.cell_status("H1", est(V.FAVOURS), hold("grid"))[0] == R.NOT_READABLE
    assert R.cell_status("H1", est(V.ESTIMATE_DIFFERS), hold("grid"))[0] == R.NOT_READABLE
    # NOT READABLE: m below the attainable minimum (6 for H1, 7 for H1c), or non-zero tables below it (exact ties)
    assert R.cell_status("H1", est("SUPPORT", m=5), hold("none (holds)"))[0] == R.NOT_READABLE
    assert R.cell_status("H1", est("SUPPORT", m=6), hold("none (holds)"))[0] == R.ROBUST
    assert R.cell_status("H1c", est("DIFFERS", m=6), hold("none (holds)", "DIFFERS", mc="DIFFERS"))[0] == R.NOT_READABLE
    assert R.cell_status("H1c", est("DIFFERS", m=7), hold("none (holds)", "DIFFERS", mc="DIFFERS"))[0] == R.ROBUST
    assert R.cell_status("H1c", est("DIFFERS", m=13, m_nonzero=6), hold("none (holds)", "DIFFERS", mc="DIFFERS"))[0] == R.NOT_READABLE
    assert R.cell_status("H1", est("INCONCLUSIVE", m=0, m_nonzero=0), hold("grid"))[0] == R.NOT_READABLE         # no table survives
    # H1c: DIFFERS with median > 0 is ROBUST; the other words with attribution grid are DEPENDENT
    hc = lambda attr, mc="DIFFERS": hold(attr, "DIFFERS", mc=mc)  # noqa: E731
    assert R.cell_status("H1c", est("DIFFERS", e=0.2), hc("none (holds)"))[0] == R.ROBUST
    for w in ("INCONCLUSIVE", "NO_MATERIAL_DIFFERENCE"):
        assert R.cell_status("H1c", est(w, e=0.05), hc("grid"))[0] == R.DEPENDENT
        assert R.cell_status("H1c", est(w, e=0.05), hc("table set", mc=w))[0] == R.TABLE_SET
    assert R.cell_status("H1c", est(V.ESTIMATE_DIFFERS), hc("grid"))[0] == R.NOT_READABLE


def test_sign_reversal_is_dependent_when_the_matched_set_keeps_the_registered_sign():
    # H1c word DIFFERS with the A1 - A3 median below 0: same class word as c0, so holds() says 'none (holds)'; s7.3 lists it under DEPENDENT.
    h = hold("none (holds)", "DIFFERS", "DIFFERS", "DIFFERS")
    st, why = R.cell_status("H1c", est("DIFFERS", e=-0.2), h, matched_est=0.25)
    assert st == R.DEPENDENT and "sign reversal" in why
    # the matched-set primary is negative too: not attributable to k
    assert R.cell_status("H1c", est("DIFFERS", e=-0.2), h, matched_est=-0.1)[0] == R.TABLE_SET
    assert R.cell_status("H1c", est("DIFFERS", e=-0.2), h, matched_est=None)[0] == R.TABLE_SET
    # a sign reversal on too few tables is NOT READABLE first
    assert R.cell_status("H1c", est("DIFFERS", e=-0.2, m=6), h, matched_est=0.25)[0] == R.NOT_READABLE


def test_registered_class_equal_but_not_robust_is_flagged_undefined():
    assert R.cell_status("H1", est("INCONCLUSIVE"), hold("none (holds)", pc="INCONCLUSIVE", mc="INCONCLUSIVE"))[0] == R.UNDEFINED


def cell(status, word="X"):
    return dict(status=status, word=word)


def test_hypothesis_reading_precedence():
    R_, D_, T_, N_ = R.ROBUST, R.DEPENDENT, R.TABLE_SET, R.NOT_READABLE
    # (1) any DEPENDENT cell wins over everything, names k and word, and says so when the other k is ROBUST
    r = R.hypothesis_reading({20: cell(R_, "SUPPORT"), 100: cell(D_, "REFUTE")})
    assert r["label"] == R.READ_DEPENDENT and r["rule"] == 1 and "k = 100 (word REFUTE)" in r["text"] and "robust at k = 20" in r["text"]
    r = R.hypothesis_reading({20: cell(D_, "INCONCLUSIVE"), 100: cell(N_, "ESTIMATE_FAVOURS")})
    assert r["label"] == R.READ_DEPENDENT and "not readable at k = 100" in r["text"]
    r = R.hypothesis_reading({20: cell(D_, "INCONCLUSIVE"), 100: cell(T_, "INCONCLUSIVE")})
    assert r["label"] == R.READ_DEPENDENT and "not attributable to the neighbour count at k = 100" in r["text"]
    r = R.hypothesis_reading({20: cell(D_, "A"), 100: cell(D_, "B")})
    assert r["rule"] == 1 and "k = 20 (word A)" in r["text"] and "k = 100 (word B)" in r["text"]
    # (2) else any TABLE-SET or NOT READABLE cell; ROBUST at one k and not readable at the other is NEVER reported as robust
    r = R.hypothesis_reading({20: cell(R_, "SUPPORT"), 100: cell(N_, "ESTIMATE_FAVOURS")})
    assert r["label"] == R.READ_NOT_ATTRIBUTABLE and r["rule"] == 2 and r["text"].startswith("robust at k = 20, not readable at k = 100")
    r = R.hypothesis_reading({20: cell(T_, "INCONCLUSIVE"), 100: cell(R_, "SUPPORT")})
    assert r["label"] == R.READ_NOT_ATTRIBUTABLE and "robust at k = 100" in r["text"] and "not attributable to the neighbour count at k = 20" in r["text"]
    r = R.hypothesis_reading({20: cell(T_, "A"), 100: cell(N_, "B")})
    assert r["label"] == R.READ_NOT_ATTRIBUTABLE and "not readable at k = 100" in r["text"]
    assert R.hypothesis_reading({20: cell(R.UNDEFINED, "A"), 100: cell(R_, "B")})["rule"] == 2
    # (3) both ROBUST -> robust, at the two values tried
    r = R.hypothesis_reading({20: cell(R_, "SUPPORT"), 100: cell(R_, "SUPPORT")})
    assert r["label"] == R.READ_ROBUST and r["rule"] == 3 and "not a statement for all k" in r["text"]


def test_bands_text_is_the_s73_text():
    prop = ROOT / "research" / "revamp" / "design" / "AM18_PG4_PROPOSAL.md"
    if prop.is_file():
        txt = prop.read_text(encoding="utf-8")
        for line in R.BANDS_TEXT.splitlines():
            assert line.strip() in txt, line[:60]
    assert "never \"robust\"" in R.BANDS_TEXT and "m < 6 (H1) or m < 7 (H1c)" in R.BANDS_TEXT


# ------------------------------------------------------------------------------------------------------------------ the analysis on synthetic rows
def test_all_robust_reproduces_the_primary_and_reads_robust():
    pg = {("A1", 20): HIGH, ("A3", 20): ZERO, ("A1", 100): HIGH, ("A3", 100): ZERO}
    res, prim = run_analyse(HIGH, ZERO, pg)
    assert prim["H1"]["word_noholm"] == "SUPPORT" and prim["H1c"]["word_noholm"] == "DIFFERS" and prim["H1"]["est"]["m"] == 13
    assert res["self_check_matched_primary"]["ok"]
    for h in ("H1", "H1c"):
        assert [res["cells"][h][k]["status"] for k in (20, 100)] == [R.ROBUST, R.ROBUST]
        assert res["reading"][h]["label"] == R.READ_ROBUST
    e = res["sens"][20]["H1"]["est"]
    assert e["m"] == 13 and e["n_above"] == 13 and e["est"] == pytest.approx(0.36, abs=1e-12)    # Walsh median of 0.30..0.42 equal steps: the middle value 0.36
    assert res["stability"][20]["H1"]["est"] == pytest.approx(0.0, abs=1e-12) and res["stability"][20]["H1"]["m"] == 13
    assert res["stability"][20]["H1"]["excludes_zero"] is False


def test_grid_attribution_gives_dependent_and_names_the_other_k():
    # k = 100: every A1 table value 0.02 (<= 0.05): H1 word REFUTE; matched primary on the same 13 tables is still SUPPORT -> attribution grid -> DEPENDENT
    pg = {("A1", 20): HIGH, ("A3", 20): ZERO, ("A1", 100): LOW, ("A3", 100): ZERO}
    res, _ = run_analyse(HIGH, ZERO, pg)
    c = res["cells"]["H1"]
    assert c[20]["status"] == R.ROBUST and c[100]["status"] == R.DEPENDENT and c[100]["word"] == "REFUTE"
    assert res["holds"][100]["H1"]["attribution"] == "grid" and res["holds"][100]["H1"]["matched_class"] == "SUPPORT"
    rd = res["reading"]["H1"]
    assert rd["label"] == R.READ_DEPENDENT and "k = 100 (word REFUTE)" in rd["text"] and "robust at k = 20" in rd["text"]
    # the stability shift is the HL median of 0.02 - (0.30..0.42) = -(0.28..0.40), interval below 0
    st = res["stability"][100]["H1"]
    assert st["est"] == pytest.approx(0.02 - 0.36, abs=1e-12) and st["excludes_zero"] is True and st["m"] == 13
    assert res["reading"]["H1c"]["label"] == R.READ_ROBUST      # d = 0.02 - 0 > 0 on every table: H1c DIFFERS, positive


def test_h1c_loses_its_class_and_the_sign_reversal_is_dependent():
    # k = 20: A3 above A1 on every table: d = 0.30..0.42 - 0.5 < 0, interval below 0: word DIFFERS with a negative median; matched primary (13 tables) DIFFERS positive
    a3_high = {t: 0.5 for t in TABS}
    pg = {("A1", 20): HIGH, ("A3", 20): a3_high, ("A1", 100): HIGH, ("A3", 100): ZERO}
    res, _ = run_analyse(HIGH, ZERO, pg)
    c = res["cells"]["H1c"][20]
    assert res["sens"][20]["H1c"]["est"]["word"] == "DIFFERS" and res["sens"][20]["H1c"]["est"]["est"] < 0
    assert c["status"] == R.DEPENDENT and "sign reversal" in c["why"]
    assert res["reading"]["H1c"]["label"] == R.READ_DEPENDENT and "robust at k = 100" in res["reading"]["H1c"]["text"]
    assert res["reading"]["H1"]["label"] == R.READ_ROBUST


def test_h1c_inconclusive_with_grid_attribution_is_dependent():
    # k = 100: A3 close to A1 (differences of mixed sign around 0): INCONCLUSIVE; matched primary DIFFERS -> grid
    a3 = {t: HIGH[t] + (0.01 if i % 2 else -0.01) for i, t in enumerate(TABS)}
    pg = {("A1", 20): HIGH, ("A3", 20): ZERO, ("A1", 100): HIGH, ("A3", 100): a3}
    res, _ = run_analyse(HIGH, ZERO, pg)
    assert res["sens"][100]["H1c"]["est"]["word"] in ("INCONCLUSIVE", "NO_MATERIAL_DIFFERENCE")
    assert res["cells"]["H1c"][100]["status"] == R.DEPENDENT and res["holds"][100]["H1c"]["attribution"] == "grid"


def test_table_set_attribution_and_robust_at_the_other_k():
    # registered: 8 high tables and 5 low ones (count 8 of 13 above 0.05 = the SUPPORT threshold). k = 100 holds only 2 high + 5 low tables (the other six are dropped by the missing-arm rule):
    # the matched primary on those seven tables has 2 above -> REFUTE = ck, so the class change is the table set's: TABLE-SET, not DEPENDENT
    reg_a1 = {t: (0.35 + 0.01 * i if i < 8 else 0.03) for i, t in enumerate(TABS)}
    seven = [TABS[6], TABS[7]] + TABS[8:]
    pg = {("A1", 20): reg_a1, ("A3", 20): ZERO, ("A1", 100): {t: reg_a1[t] for t in seven}, ("A3", 100): {t: 0.0 for t in seven}}
    res, prim = run_analyse(reg_a1, ZERO, pg)
    assert prim["H1"]["word_noholm"] == "SUPPORT" and prim["H1c"]["word_noholm"] == "DIFFERS"
    assert res["cells"]["H1"][20]["status"] == R.ROBUST
    s100 = res["sens"][100]["H1"]
    assert s100["est"]["m"] == 7 and sorted(d["table"] for d in s100["dropped"]) == sorted(set(TABS) - set(seven))
    assert res["holds"][100]["H1"]["matched_class"] == s100["est"]["word"] == "REFUTE" and res["holds"][100]["H1"]["attribution"] == "table set"
    assert res["cells"]["H1"][100]["status"] == R.TABLE_SET
    rd = res["reading"]["H1"]
    assert rd["label"] == R.READ_NOT_ATTRIBUTABLE and rd["text"].startswith("robust at k = 20, not attributable to the neighbour count at k = 100")
    assert res["cells"]["H1c"][100]["status"] == R.ROBUST      # m = 7 tables, all d > 0: H1c is readable and DIFFERS on them


def test_too_few_tables_is_not_readable_never_robust():
    five = TABS[:5]
    pg = {("A1", 20): HIGH, ("A3", 20): ZERO, ("A1", 100): {t: HIGH[t] for t in five}, ("A3", 100): {t: 0.0 for t in five}}
    res, _ = run_analyse(HIGH, ZERO, pg)
    assert res["cells"]["H1"][100]["status"] == R.NOT_READABLE and res["cells"]["H1c"][100]["status"] == R.NOT_READABLE
    for h in ("H1", "H1c"):
        rd = res["reading"][h]
        assert rd["label"] == R.READ_NOT_ATTRIBUTABLE and rd["label"] != R.READ_ROBUST and rd["text"].startswith("robust at k = 20, not readable at k = 100")


def test_exact_ties_below_the_attainable_minimum_are_not_readable():
    # H1c at k = 100: A3 equals A1 exactly on 7 of 13 tables (d = 0 exactly, dropped from the signed-rank test), so only 6 non-zero tables remain, below the attainable minimum 7
    a3 = {t: (HIGH[t] if i < 7 else 0.0) for i, t in enumerate(TABS)}
    pg = {("A1", 20): HIGH, ("A3", 20): ZERO, ("A1", 100): HIGH, ("A3", 100): a3}
    res, _ = run_analyse(HIGH, ZERO, pg)
    e = res["sens"][100]["H1c"]["est"]
    assert e["m"] == 13 and e["m_nonzero"] == 6
    assert res["cells"]["H1c"][100]["status"] == R.NOT_READABLE and res["cells"]["H1"][100]["status"] == R.ROBUST
    assert res["reading"]["H1c"]["label"] == R.READ_NOT_ATTRIBUTABLE and res["reading"]["H1"]["label"] == R.READ_ROBUST


def test_empty_arm_does_not_crash_and_is_not_readable():
    pg = {("A1", 20): HIGH, ("A3", 20): ZERO}
    res, _ = run_analyse(HIGH, ZERO, pg)
    assert res["sens"][100]["H1"]["est"]["m"] == 0 and res["cells"]["H1"][100]["status"] == R.NOT_READABLE
    assert res["reading"]["H1"]["text"].startswith("robust at k = 20, not readable at k = 100")
    assert json.dumps(res, default=float)           # serialisable


def test_matched_primary_selfcheck_aborts_when_the_registered_rows_do_not_reproduce_analysis():
    df0 = frame(rows("A1", HIGH) + rows("A3", ZERO))
    _, prim = make_prim(df0)
    prim["H1"]["est"] = dict(prim["H1"]["est"], est=prim["H1"]["est"]["est"] + 1e-6)
    with pytest.raises(SystemExit, match="SELF-CHECK FAILED"):
        R.analyse(frame(rows("A1_nn20", HIGH) + rows("A3_nn20", ZERO)), df0, prim, TABS, REG_TABS, (20,))


def test_descriptives_columns():
    pg = {("A1", 20): HIGH, ("A3", 20): ZERO}
    df0 = frame(rows("A1", HIGH, extra=dict(flat_share=0.1)) + rows("A3", ZERO, extra=dict(flat_share=0.2)))
    df = frame(rows("A1_nn20", HIGH, extra=dict(excl_share=0.1, flat_share=0.05)) + rows("A3_nn20", ZERO, extra=dict(excl_share=0.3, flat_share=0.0)))
    meta = {f"{t}__s0__e1_nn20_tfm": dict(table=t, n_train=400) for t in TABS}
    d = R.descriptives(df, df0, meta, TABS, (20,))
    a1 = next(r for r in d if r["table"] == "t01" and r["arm"] == "A1_nn20")
    assert a1["n_features"] == 1 and a1["n_units"] == 3 and a1["audited_share"] == pytest.approx(0.85) and a1["flat_share_k50"] == pytest.approx(0.1)
    assert a1["n_train"] == 400 and a1["n_train_over_k"] == pytest.approx(20.0)
    a3 = next(r for r in d if r["table"] == "t01" and r["arm"] == "A3_nn20")
    assert a3["audited_share"] == pytest.approx(0.7) and a3["flat_share_k50"] == pytest.approx(0.2)


# ------------------------------------------------------------------------------------------------------------------ the self-checks of s6 (synthetic curves)
def write_unit(root, key, arm, curves, vpr, exec_s=1.0):
    """curves: {(feature, fold): (x, F)}; writes <root>/results/<key>.json and .curves.npz in the executors' key format."""
    (Path(root) / "results").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(root) / "results" / f"{key}.curves.npz", **{f"{arm}__{n}__f{f}__{k}": v for (n, f), (x, F) in curves.items() for k, v in (("x", x), ("f", F))})
    rr = [dict(table=key.split("__")[0], seed=0, arm=arm, feature=n, metric="vpr", value=v, fold=-1) for n, v in vpr.items()]
    (Path(root) / "results" / f"{key}.json").write_text(json.dumps(dict(rows=rr, unit=key, exec_s=exec_s)), encoding="utf-8")


def curve_set(shift=0.0, seed=1):
    rng = np.random.RandomState(seed)
    x = np.sort(rng.rand(40, 22), axis=1)
    F = np.cumsum(rng.rand(40, 22), axis=1) / 20.0
    return {("f", 0): (x, F + shift)}


def test_selfcheck_cuda_pass_fail_incomplete(tmp_path):
    reg, pg = tmp_path / "reg", tmp_path / "pg"
    (reg / "floors").mkdir(parents=True)
    for t in ("982", "196"):
        (reg / "floors" / f"{t}.json").write_text(json.dumps(dict(table=t, floor_abs_p99=6e-5)), encoding="utf-8")
        write_unit(reg, f"{t}__s0__tfm_grid", "A1", curve_set(), dict(f=0.20))
    write_unit(pg, "982__s0__e1_nn50_tfm", "A1_nn50", curve_set(shift=3e-4), dict(f=0.201))      # p99 |dF| 3e-4 <= 10 x 6e-5 = 6e-4; VPR within 0.005
    assert R.selfcheck_cuda(pg, reg, ("982", "196"))["status"] == "INCOMPLETE"                    # one table only
    write_unit(pg, "196__s0__e1_nn50_tfm", "A1_nn50", curve_set(), dict(f=0.20))
    r = R.selfcheck_cuda(pg, reg, ("982", "196"))
    assert r["status"] == "PASS" and r["tables"]["982"]["ok"] and r["tables"]["982"]["p99_dF"] == pytest.approx(3e-4, rel=1e-6)
    write_unit(pg, "196__s0__e1_nn50_tfm", "A1_nn50", curve_set(shift=2e-3), dict(f=0.20))        # 2e-3 > 6e-4
    r = R.selfcheck_cuda(pg, reg, ("982", "196"))
    assert r["status"] == "FAIL" and r["tables"]["196"]["ok_dF"] is False and r["tables"]["982"]["ok"] is True
    write_unit(pg, "196__s0__e1_nn50_tfm", "A1_nn50", curve_set(), dict(f=0.21))                  # VPR differs by 0.01 > 0.005
    r = R.selfcheck_cuda(pg, reg, ("982", "196"))
    assert r["status"] == "FAIL" and r["tables"]["196"]["ok_vpr"] is False
    x, F = curve_set()[("f", 0)]
    write_unit(pg, "196__s0__e1_nn50_tfm", "A1_nn50", {("f", 0): (x + 1e-12, F)}, dict(f=0.20))     # x grids must be bit-equal
    assert R.selfcheck_cuda(pg, reg, ("982", "196"))["tables"]["196"]["x_equal"] is False


def test_selfcheck_lgb_bit_equal(tmp_path):
    reg, pg = tmp_path / "reg", tmp_path / "pg"
    for t in ("982", "196", "1068"):
        (reg / "results").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(reg / "results" / f"{t}__s0__gbdt_lgb.curves.npz", **{f"A3__f__f0__{k}": v for k, v in zip("xf", curve_set()[("f", 0)])})
        write_unit(pg, f"{t}__s0__e1_nn50_lgb", "A3_nn50", curve_set(), dict(f=0.1))
    assert R.selfcheck_lgb(pg, reg, ("982", "196", "1068"))["status"] == "PASS"
    write_unit(pg, "1068__s0__e1_nn50_lgb", "A3_nn50", curve_set(shift=1e-12), dict(f=0.1))
    assert R.selfcheck_lgb(pg, reg, ("982", "196", "1068"))["status"] == "FAIL"
    assert R.selfcheck_lgb(pg, reg, ("982", "196"))["status"] == "INCOMPLETE"                       # two tables present and ok, the rule needs three
    assert R.selfcheck_lgb(pg, reg, ("982",))["status"] == "INCOMPLETE"


# ------------------------------------------------------------------------------------------------------------------ the report end to end on synthetic files
def write_registered(reg, a1, a3):
    (reg / "results").mkdir(parents=True)
    rr = rows("A1", a1) + rows("A3", a3)
    (reg / "results" / "all.json").write_text(json.dumps(dict(rows=rr)), encoding="utf-8")
    df0 = frame(rr)
    an, _ = make_prim(df0)
    (reg / "analysis.json").write_text(json.dumps(an, default=float), encoding="utf-8")


def write_pg4_results(pg, spec):
    for (arm, k), vals in spec.items():
        for t, v in vals.items():
            for s in (0, 1, 2):
                key = f"{t}__s{s}__e1_nn{k}_{'tfm' if arm == 'A1' else 'lgb'}"
                rr = [dict(table=t, seed=s, arm=f"{arm}_nn{k}", feature="f", metric=m, value=x, fold=-1) for m, x in (("vpr", v), ("excl_share", 0.1), ("flat_share", 0.05))]
                (pg / "results").mkdir(parents=True, exist_ok=True)
                (pg / "results" / f"{key}.json").write_text(json.dumps(dict(rows=rr, unit=key, table=t, seed=s, arm="tfm", k=k, n_train=400, exec_s=1.0)), encoding="utf-8")


def test_report_runs_on_synthetic_inputs_and_refuses_bad_outputs(tmp_path, capsys):
    reg, pg, out = tmp_path / "reg", tmp_path / "pg", tmp_path / "out"
    write_registered(reg, HIGH, ZERO)
    write_pg4_results(pg, {("A1", 20): HIGH, ("A3", 20): ZERO, ("A1", 100): LOW, ("A3", 100): ZERO})
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(dict(tier_a={"D": REG_TABS})), encoding="utf-8")
    assert R.main(["--run", str(pg), "--reg", str(reg), "--out", str(out), "--config", str(cfg)]) == 0
    js = json.loads((out / "e1_nn.json").read_text(encoding="utf-8"))
    assert js["reading"]["H1"]["label"] == "neighbour-dependent" and js["reading"]["H1c"]["label"] == "robust"
    assert js["selfchecks"]["cuda"]["status"] == "INCOMPLETE" and js["self_check_matched_primary"]["ok"]
    md = (out / "E1_NN.md").read_text(encoding="utf-8")
    assert "cell status DEPENDENT" in md and "hypothesis reading (precedence rule 1): neighbour-dependent" in md and "Band text" in md and "p=" not in md
    assert md.index("## H1") < md.index("## Descriptives")
    # refusals: existing output, inside an input directory, inside a study run directory
    with pytest.raises(SystemExit, match="exists"):
        R.main(["--run", str(pg), "--reg", str(reg), "--out", str(out), "--config", str(cfg)])
    with pytest.raises(SystemExit, match="inside an input directory"):
        R.check_out(pg / "sub", pg, reg)
    with pytest.raises(SystemExit, match="C02-main"):
        R.check_out(tmp_path / "C02-main" / "x", pg, reg)
    with pytest.raises(SystemExit, match="C02-am11-overlay"):
        R.check_out(tmp_path / "C02-am11-overlay", pg, reg)


# ------------------------------------------------------------------------------------------------------------------ the driver: units, names, resume
def test_unit_set_is_the_proposal_set():
    tabs = D.study_tables()
    assert tabs == ["196", "982", "1050", "1068", "1480", "1510", "1590", "42192", "44972", "46919", "46929", "46932", "46950"] and "UCI-304" not in tabs
    u = D.plan_units(tabs, D.SEEDS, ["tfm", "lgb"], D.K_SENS)
    assert len(u) == 13 * 3 * 2 * 2 == 156 and len(set(x.key for x in u)) == 156
    assert {x.arm_label for x in u} == {"A1_nn20", "A1_nn100", "A3_nn20", "A3_nn100"}
    first = u[0]
    assert (first.table, first.seed, first.arm, first.k) == ("196", 0, "tfm", 20) and first.key == "196__s0__e1_nn20_tfm" and first.arm_label == "A1_nn20"
    assert D.Pg4Unit("982", 2, "lgb", 100).key == "982__s2__e1_nn100_lgb" and D.Pg4Unit("982", 2, "lgb", 100).arm_label == "A3_nn100"
    assert D.Pg4Unit("982", 2, "lgb", 100).tier == "A" and D.Pg4Unit("982", 2, "lgb", 100).item == "e1_nn100_lgb"
    assert D.read_constant("N_NEIGHBOURS") == D.K_PRIMARY == K.N_NEIGHBOURS == 50


def test_selfcheck_units():
    tabs = D.study_tables()
    s = D.plan_units(tabs, D.SEEDS, ["tfm", "lgb"], D.K_SENS, selfcheck=True)
    keys = [x.key for x in s]
    assert keys == ["196__s0__e1_nn50_tfm", "196__s0__e1_nn50_lgb", "982__s0__e1_nn50_tfm", "982__s0__e1_nn50_lgb", "1068__s0__e1_nn50_lgb"]
    assert {x.arm_label for x in s} == {"A1_nn50", "A3_nn50"}
    only = D.plan_units(["982"], D.SEEDS, ["tfm"], D.K_SENS, selfcheck=True)
    assert [x.key for x in only] == ["982__s0__e1_nn50_tfm"]


def test_refuses_study_directories(tmp_path):
    for bad in ("runs/C02-main", "runs/C02-am11", "runs/C02-am11-overlay", "runs/C02-am11-overlay/sub", str(tmp_path / "C02-main" / "x")):
        with pytest.raises(SystemExit, match="study run directory"):
            D.check_out_dir(bad)
        with pytest.raises(SystemExit, match="study run directory"):
            D.main(["--out", bad, "--dry-run"])
    assert D.check_out_dir("runs/C02-am18-pg4") == Path("runs/C02-am18-pg4")
    assert D.check_out_dir(tmp_path / "scratch") == tmp_path / "scratch"


def test_refuses_lgb_on_cuda_and_both_arms_for_a_real_run(tmp_path):
    with pytest.raises(SystemExit, match="CPU only"):
        D.main(["--out", str(tmp_path / "o"), "--arm", "lgb", "--device", "cuda", "--dry-run"])
    with pytest.raises(SystemExit, match="--arm tfm or --arm lgb"):
        D.main(["--out", str(tmp_path / "o"), "--after-freeze"])
    with pytest.raises(SystemExit, match="not among"):
        D.main(["--out", str(tmp_path / "o"), "--tables", "UCI-304", "--dry-run"])
    with pytest.raises(SystemExit, match="before the freeze"):
        D.main(["--out", str(tmp_path / "o"), "--arm", "lgb"])


def test_run_loop_resume_one_item_errors_and_guards(tmp_path):
    out = tmp_path / "o"
    units = D.plan_units(["982", "196"], (0,), ["lgb"], (20, 100))             # 196 k20, 196 k100, 982 k20, 982 k100
    calls = []

    def ex(u):
        calls.append(u.key)
        return dict(rows=[dict(table=u.table, seed=u.seed, arm=u.arm_label, feature="f", metric="vpr", value=0.1)], exec_s=1.0, peak_uss_gb=0.1)

    res = D.run_loop(units, ex, out, one_item=True, log=lambda *a: None)
    assert res["status"] == "one_item" and calls == ["196__s0__e1_nn20_lgb"] and D.EXIT[res["status"]] == 4
    rec = json.loads((out / "results" / "196__s0__e1_nn20_lgb.json").read_text(encoding="utf-8"))
    assert rec["arm_label"] == "A3_nn20" and rec["k"] == 20 and rec["unit"] == "196__s0__e1_nn20_lgb" and rec["wall_s"] >= 0
    assert not list((out / "results").glob("*.tmp"))                           # atomic: no temporary file stays
    res = D.run_loop(units, ex, out, one_item=False, log=lambda *a: None)       # resume: the done unit is skipped, three run
    assert calls[1:] == ["196__s0__e1_nn100_lgb", "982__s0__e1_nn20_lgb", "982__s0__e1_nn100_lgb"] and res["status"] == "complete" and len(res["skipped"]) == 1
    n = len(calls)
    assert D.run_loop(units, ex, out, log=lambda *a: None)["done"] == [] and len(calls) == n
    assert D.is_done(out, units[0]) and D.unit_json(out, units[0]).name == "196__s0__e1_nn20_lgb.json"

    out2 = tmp_path / "o2"                                                      # errors: an ERROR file, skipped later, status errors (exit 2)
    def boom(u):
        raise ValueError("x")
    res = D.run_loop(units[:2], boom, out2, log=lambda *a: None)
    assert res["status"] == "errors" and len(res["errors"]) == 2 and D.unit_error(out2, units[0]).exists() and not D.is_done(out2, units[0])
    res = D.run_loop(units[:2], ex, out2, log=lambda *a: None)
    assert res["status"] == "errors" and not D.is_done(out2, units[0])
    assert D.run_loop(units[:1], ex, out2, retry_errors=True, log=lambda *a: None)["done"] == [units[0].key]

    out3 = tmp_path / "o3"                                                      # MemGuard: free -> clean stop, no result; cap -> MEMCAP record, never retried
    class Guard(Exception):
        kind = "free"
    class Cap(Exception):
        kind = "cap"
    def free(u):
        raise Guard("free=1.0 GB")
    res = D.run_loop(units, free, out3, log=lambda *a: None)
    assert res["status"] == "free_ram" and D.EXIT["free_ram"] == 3
    assert not (out3 / "results").is_dir() or not list((out3 / "results").glob("*.json"))
    def cap(u):
        raise Cap("uss=9 GB")
    res = D.run_loop(units[:1], cap, out3, log=lambda *a: None)
    assert res["memcap"] == [units[0].key] and json.loads(D.unit_json(out3, units[0]).read_text(encoding="utf-8"))["rows"] == []
    assert D.run_loop(units[:1], ex, out3, log=lambda *a: None)["skipped"] == [units[0].key]


def test_floors_are_copied_and_never_overwritten(tmp_path):
    src, out = tmp_path / "src", tmp_path / "o"
    src.mkdir()
    (src / "982.json").write_text('{"floor_abs_p99": 1.0}', encoding="utf-8")
    (src / "196.json").write_text('{"floor_abs_p99": 2.0}', encoding="utf-8")
    (out / "floors").mkdir(parents=True)
    (out / "floors" / "196.json").write_text('{"floor_abs_p99": 99.0}', encoding="utf-8")
    c, k, m = D.copy_floors(src, out, ["982", "196", "1068"])
    assert (c, k, m) == (["982"], ["196"], ["1068"])
    assert json.loads((out / "floors" / "196.json").read_text(encoding="utf-8"))["floor_abs_p99"] == 99.0 and (out / "floors" / "982.json").read_bytes() == (src / "982.json").read_bytes()


def test_cuda_guards_check_locks_vram_and_foreign_use(tmp_path):
    lock_dir, md = tmp_path / "locks", tmp_path / "GPU_LOCK.md"
    lock_dir.mkdir()
    md.write_text("# lock\nholder: PRP4-S99\n", encoding="utf-8")
    (lock_dir / "PRP4-S99.lock").write_text("PRP4-S99 pg4", encoding="utf-8")
    snap = dict(free_mb=12000.0, used_mb=600.0, total_mb=16000.0, procs=[])
    ok = D.check_cuda("PRP4-S99", snapshot=snap, lock_dir=lock_dir, lock_md=md)
    assert ok["locks"]["held_by"] == "PRP4-S99" and ok["free_vram_gb"] > 4
    with pytest.raises(SystemExit, match="needs --lock-held-by"):
        D.check_cuda(None, snapshot=snap, lock_dir=lock_dir, lock_md=md)
    with pytest.raises(SystemExit, match="holder is"):
        D.check_cuda("PRP4-S9", snapshot=snap, lock_dir=lock_dir, lock_md=md)
    with pytest.raises(SystemExit, match="already held by another process"):
        D.check_cuda("PRP4-S99", snapshot=dict(snap, used_mb=10196.0, free_mb=6000.0), lock_dir=lock_dir, lock_md=md)       # today's other session: 10 GB held
    with pytest.raises(SystemExit, match="free VRAM"):
        D.check_cuda("PRP4-S99", snapshot=dict(snap, free_mb=3000.0), lock_dir=lock_dir, lock_md=md)
    (lock_dir / "other.lock").write_text("PRP4-S1", encoding="utf-8")
    with pytest.raises(SystemExit, match="another holder"):
        D.check_cuda("PRP4-S99", snapshot=snap, lock_dir=lock_dir, lock_md=md)


# ------------------------------------------------------------------------------------------------------------------ the unit body with stubs: grid_fn, base arm only, atomic curve file
def test_unit_body_uses_knn_grid_at_k_and_writes_curves(tmp_path):
    from engine import knn_grid
    rng = np.random.RandomState(0)
    Xtr, Xp = rng.randn(300, 3), rng.randn(10, 3)
    cat = np.zeros(3, bool)
    seen = {}

    def suite(ctx, fit, base, reps=None, fit_cal=None, **kw):
        seen.update(base=base, reps=reps, kw={k: v for k, v in kw.items() if k != "grid_fn" and k != "curve_sink"})
        xg = kw["grid_fn"](Xtr, Xp, 0, cat, ngrid=21, lo=0.05, hi=0.95)          # exactly the call of engine.py l.458
        seen["xg"] = xg
        kw["curve_sink"][(base, "x0", 0)] = (xg, np.cumsum(xg, 1))
        return [dict(table=ctx.table, seed=ctx.seed, arm=base, feature="x0", metric="vpr", value=0.1, fold=-1)]

    ctx = SimpleNamespace(table="982", seed=1, task="clf", feats=[("x0", 0, 1)], folds=[(np.arange(240), np.arange(240, 300))], K=16, floor=6e-5)
    EX = SimpleNamespace(build_ctx=lambda unit, table, sign_rows, device, probe, opts, out_dir: ctx, _suite=suite, tfm_fit=lambda kind, task, ne, rs, state: (state.update(n_estimators_resolved=2) or "fit_tfm"))
    M = SimpleNamespace(gbdt_fit_fns=lambda fam, task, mono, K_: ("fit_lgb", None, None), S=SimpleNamespace(peak_uss=2 * 2 ** 30))
    mods = SimpleNamespace(EX=EX, M=M, knn_grid=knn_grid)
    out = tmp_path / "o"
    rec = D.execute_pg4(D.Pg4Unit("982", 1, "tfm", 20), None, [], "cpu", out, mods=mods)
    assert seen["base"] == "A1_nn20" and seen["reps"] == {} and seen["kw"] == dict(dominance=False, stop_rule=False)
    assert np.array_equal(seen["xg"], knn_grid(Xtr, Xp, 0, cat, k=20)) and not np.array_equal(seen["xg"], knn_grid(Xtr, Xp, 0, cat, k=50))
    assert rec["curves_file"] == "982__s1__e1_nn20_tfm.curves.npz" and rec["n_train"] == 240 and rec["n_estimators_resolved"] == 2 and rec["peak_uss_gb"] == pytest.approx(2.0)
    z = np.load(out / "results" / rec["curves_file"])
    assert sorted(z.files) == ["A1_nn20__x0__f0__f", "A1_nn20__x0__f0__x"] and not list((out / "results").glob("*.tmp"))
    rec = D.execute_pg4(D.Pg4Unit("982", 1, "lgb", 100), None, [], "cpu", out, mods=mods)
    assert seen["base"] == "A3_nn100" and rec["device"] == "cpu" and "n_estimators_resolved" not in rec
    assert np.array_equal(seen["xg"], knn_grid(Xtr, Xp, 0, cat, k=100))
    g = D.make_grid_fn(20, knn_grid)
    assert g.k == 20 and np.array_equal(g(Xtr, Xp, 1, cat, ngrid=21, lo=0.05, hi=0.95), knn_grid(Xtr, Xp, 1, cat, k=20))


def test_launch_limits():
    lim = D.launch_limits("tfm", "cuda")
    assert lim["cap_gb"] == K.GPU_HOST_CAP_GB and lim["min_free_gb"] == 3.0 and lim["launch_free_gb"] == max(K.GPU_TEACHER_MIN_FREE_GB, 3.0 + D.LAUNCH_PEAK_GB["tfm"])
    lim = D.launch_limits("tfm", "cpu")
    assert lim["cap_gb"] == K.CPU_USS_CAP_GB and lim["launch_free_gb"] == pytest.approx(5.7)
    assert D.launch_limits("lgb", "cpu")["launch_free_gb"] == pytest.approx(3.4) and D.launch_limits("tfm", "cpu", uss_cap_gb=3.5)["cap_gb"] == 3.5


# ------------------------------------------------------------------------------------------------------------------ dry run
def test_dry_run_prints_the_plan_without_heavy_imports(tmp_path):
    code = ("import sys; sys.path.insert(0, %r); import am18_pg4_run as D; rc = D.main(['--dry-run', '--out', %r]); "
            "bad = [m for m in ('torch', 'numpy', 'lightgbm', 'pandas', 'tabpfn') if m in sys.modules]; print('HEAVY', bad); sys.exit(rc)" % (str(HERE.parent), str(tmp_path / "o")))
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "units: 156 (78 TFM = A1, 78 LightGBM = A3)" in p.stdout and "HEAVY []" in p.stdout
    assert "resume state" in p.stdout and "absent (nothing done)" in p.stdout and "--arm lgb --device cpu --k 20,100" in p.stdout and "--arm tfm" in p.stdout
    assert not (tmp_path / "o").exists()                                       # nothing written
    p = subprocess.run([sys.executable, "-I", "-c", code.replace("['--dry-run'", "['--dry-run', '--selfcheck', '--device', 'cuda', '--lock-held-by', 'S1'")], capture_output=True, text=True, timeout=120)
    assert "units: 5 (2 TFM = A1, 3 LightGBM = A3)" in p.stdout and "--device cuda" in p.stdout and "--lock-held-by S1" in p.stdout and "--selfcheck" in p.stdout


def test_dry_run_reports_resume_state(tmp_path, capsys):
    out = tmp_path / "o"
    u = D.plan_units(["982"], (0,), ["lgb"], (20, 100))
    D.atomic_write_json(D.unit_json(out, u[0]), dict(rows=[]))
    D.atomic_write_json(out / "device_lock.json", dict(tfm_device="cuda"))
    assert D.main(["--dry-run", "--out", str(out), "--tables", "982", "--seeds", "0", "--arm", "lgb"]) == 0
    txt = capsys.readouterr().out
    assert "units: 2 (0 TFM = A1, 2 LightGBM = A3)" in txt and "1 of 2 result files exist (skipped); 1 pending" in txt and "tfm_device = 'cuda'" in txt and "first pending: 982__s0__e1_nn100_lgb" in txt

def test_cuda_refuses_any_foreign_compute_process_and_high_utilisation(tmp_path):
    lock_dir, md = tmp_path / "locks", tmp_path / "GPU_LOCK.md"
    lock_dir.mkdir()
    md.write_text("# lock\nholder: PRP4-S99\n", encoding="utf-8")
    (lock_dir / "PRP4-S99.lock").write_text("PRP4-S99 pg4", encoding="utf-8")
    snap = dict(free_mb=12000.0, used_mb=600.0, total_mb=16000.0, procs=[], util_pct=3.0)
    assert D.check_cuda("PRP4-S99", snapshot=snap, lock_dir=lock_dir, lock_md=md)["free_vram_gb"] > 4
    with pytest.raises(SystemExit, match="another process is using the GPU"):
        D.check_cuda("PRP4-S99", snapshot=dict(snap, procs=[("123", 400.0)]), lock_dir=lock_dir, lock_md=md)
    with pytest.raises(SystemExit, match="GPU utilisation"):
        D.check_cuda("PRP4-S99", snapshot=dict(snap, util_pct=99.0), lock_dir=lock_dir, lock_md=md)


def test_free_min_gb_below_the_owner_floor_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="owner floor"):
        D.main(["--dry-run", "--out", str(tmp_path / "x"), "--free-min-gb", "2.0"])

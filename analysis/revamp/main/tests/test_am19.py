"""AM-19 tests: adapter and self-checks (am19_limix.py), run driver (am19_run.py) and report (am19_report.py). CPU only; synthetic tables, StubPredictor, no real model, no GPU, nothing under
runs/C02-am19. Works staged (research/revamp/design/am19_staging/tests) and applied (analysis/revamp/main/tests). One pytest process at a time."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file())
sys.path.insert(0, str(ROOT / "analysis" / "revamp" / "main"))
sys.path.insert(0, str(HERE.parent))

import constants as K  # noqa: E402
import verdicts as V  # noqa: E402
import am19_limix as L  # noqa: E402
import am19_report as R  # noqa: E402
import am19_run as D  # noqa: E402

PLAN = (ROOT / "research" / "revamp" / "design" / "AM19_SECOND_MODEL_PROPOSAL.md").read_text(encoding="utf-8")


def vals(m, k, hi=0.9, lo=0.0):
    return {f"t{i:02d}": (hi if i < k else lo) for i in range(m)}


def lad(v, **kw):
    return R.ladder(R.estimate_h1x(v), **kw)


# ------------------------------------------------------------------------------------------------------------------ the class words of plan s7.1
@pytest.mark.parametrize("m,smallest", [(13, 8), (12, 8), (11, 7), (10, 7), (9, 7), (8, 6), (7, 6), (6, 6)])
def test_support_at_m_13_to_6_needs_exactly_the_smallest_count_that_passes_the_interval(m, smallest):
    words = [lad(vals(m, k))["word"] for k in range(m + 1)]
    assert [k for k, w in enumerate(words) if w == V.SUPPORT][0] == smallest        # plan s7.2: 8, 8, 7, 7, 7, 6, 6, 6
    assert all(w == V.SUPPORT for w in words[smallest:])
    assert V.h1_counts(m)[0] <= smallest                                              # the registered count rule is necessary, not sufficient


def test_count_passes_but_interval_fails_is_inconclusive_not_favours():
    v = vals(13, 8, hi=0.06, lo=0.0)                                                  # 8 of 13 above 0.05 (count rule met) but the lower end of the interval is not above 0.05
    e = R.estimate_h1x(v)
    assert e["n_above"] >= e["count_min"] and e["lo"] <= 0.05
    l = R.ladder(e)
    assert l["word"] == V.INCONCLUSIVE and l["base_word"] == V.INCONCLUSIVE and V.FAVOURS not in (l["word"], l["base_word"])
    assert "consistent" not in R.band_sentence(l, e, None) and "favours" not in R.band_sentence(l, e, None)


def test_refute_by_interval_and_by_count():
    v = {t: 0.01 for t in vals(13, 0)}
    l = lad(v)
    assert l["word"] == V.REFUTE
    e = R.estimate_h1x(vals(13, 5))                                                    # 5 of 13 above 0.05 with a median that may exceed it: REFUTE by the count rule
    assert e["n_above"] == 5 == e["refute_max"] and R.ladder(e)["word"] == V.REFUTE
    s = R.band_sentence(R.ladder(e), e, None)
    assert "at most 5 of 13 tables above 0.05" in s and "not distinguished" in s       # count form unless the median is not above 0.05
    e2 = R.estimate_h1x({t: 0.01 for t in vals(13, 0)})
    s2 = R.band_sentence(R.ladder(e2), e2, dict(est=-0.3, lo=-0.4, hi=-0.2))
    assert "does not exceed the anchor" in s2 and "model-dependent" in s2
    s3 = R.band_sentence(R.ladder(e2), e2, dict(est=0.0, lo=-0.1, hi=0.1))
    assert "model-dependent" not in s3 and BANDS_NOT in s3


BANDS_NOT = "LimiX-2 did not reproduce the TabPFN-3.5 violation at the anchor; the two models are not distinguished"


def test_estimation_only_at_m_5_and_below_never_support_or_refute():
    for m in (5, 4, 3):
        up = lad(vals(m, m))
        assert up["word"] == "ESTIMATION_ONLY" and up["label"] == "estimate favours"
        down = lad({t: 0.0 for t in vals(m, 0)})
        assert down["word"] == "ESTIMATION_ONLY" and down["label"] == "estimate does not exceed 0.05"
    assert lad({})["word"] == "NOT_EVALUABLE"
    assert R.estimate_h1x(vals(5, 5))["lo"] == pytest.approx(0.9)                       # the full Walsh range at m = 5


def test_estimate_favours_by_few_nonzero_tables():
    prim = dict(est=0.3, lo=0.2, hi=0.4, m=7, m_nonzero=5, n_above=5, p=0.03, count_min=5, refute_max=2, coverage=0.98)
    l = R.ladder(prim)
    assert V.classify("H1", dict(prim, holm_reject=True)) == V.SUPPORT and l["word"] == V.FAVOURS and l["base_word"] == V.FAVOURS
    assert "SUPPORT unattainable" in l["note"]
    assert R.ladder(dict(prim, m_nonzero=6))["word"] == V.SUPPORT


def base_prim(m=13):
    v = vals(m, m)
    return R.estimate_h1x(v), v


def test_each_drop_rule_lowers_support_one_level_and_they_never_stack():
    prim, v = base_prim()
    assert R.ladder(prim)["word"] == V.SUPPORT
    # tolerance D7: the class at 10 x floor (no Holm) differs
    tol_bad = R.estimate_h1x({t: 0.01 for t in v})
    l = R.ladder(prim, tol_alt=dict(tol_bad))
    assert l["word"] == V.FAVOURS and l["qualifiers"] == [V.Q_TOL] and l["label"] == "ESTIMATE_FAVOURS, tolerance-dependent"
    assert R.ladder(prim, tol_alt=dict(prim))["word"] == V.SUPPORT
    # concordance set S: a member on the other side of 0.05 (side-only for tol_1e-2) or outside the interval
    wrong = dict(est=0.01, lo=0.0, hi=0.02)
    for name in ("without_46929", "without_46919", "tol_1e-2"):
        l = R.ladder(prim, concordance={name: wrong})
        assert l["word"] == V.FAVOURS and l["qualifiers"] == [V.Q_S] and name in l["label"]
    # source stratum D6: B-only median on the other side of the threshold
    l = R.ladder(prim, strata_b=dict(est=0.02))
    assert l["word"] == V.FAVOURS and l["qualifiers"] == [V.Q_STRATUM]
    assert R.ladder(prim, strata_b=dict(est=0.5))["word"] == V.SUPPORT
    # adverse imputation D4
    l = R.ladder(prim, imputation=dict(est=0.01, lo=0.0, hi=0.02))
    assert l["word"] == V.FAVOURS and l["qualifiers"] == [V.Q_MISS]
    # several rules fire: one level at most, fixed qualifier order
    l = R.ladder(prim, tol_alt=dict(tol_bad), concordance={"tol_1e-2": wrong}, strata_b=dict(est=0.02), imputation=dict(est=0.01, lo=0.0, hi=0.02))
    assert l["word"] == V.FAVOURS and l["qualifiers"] == [V.Q_TOL, V.Q_S, V.Q_STRATUM, V.Q_MISS]
    # a drop on a would-be REFUTE: frozen drop_one_level gives INCONCLUSIVE; the alternative reading is not printed (plan s9.4)
    p2 = R.estimate_h1x({t: 0.01 for t in v})
    l = R.ladder(p2, strata_b=dict(est=0.9))
    assert l["base_word"] == V.REFUTE and l["word"] == V.INCONCLUSIVE
    assert "word_if_drops_apply_to_support_only" not in l     # plan s9.4: the alternative word is not printed
    # E6 gate, K = 64 and minA4A6 do not exist in this ladder
    assert not hasattr(R.ladder, "e6") and V.Q_E6 not in R.ladder(prim)["fired"]


def test_not_computable_rules_do_not_fire_and_are_reported():
    prim, _ = base_prim()
    l = R.ladder(prim, tol_alt=None, concordance={}, strata_b=None, imputation=None)
    assert l["word"] == V.SUPPORT and l["fired"] == {}
    assert l["rules"][V.Q_TOL]["computable"] is False and l["rules"]["tol_1e-2"]["computable"] is False and l["rules"][V.Q_STRATUM]["computable"] is False
    assert l["rules"][V.Q_MISS]["computable"] is True and l["rules"][V.Q_MISS]["fired"] is False


def table_inputs(m=13, a25=0.4, dropped=(), a1=None, a3=0.05, tol=None):
    tabs = [f"t{i:02d}" for i in range(13)]
    v = {t: a25 + 0.01 * i for i, t in enumerate(tabs[:m])}
    return dict(tables=tabs, cls={t: ("D" if i < 5 else "B") for i, t in enumerate(tabs)}, v25=v, dropped=list(dropped), a1={t: (a1 if a1 is not None else 0.34) for t in tabs}, a3={t: a3 for t in tabs},
                a13=None, alt10x=None, tol1e2=tol, tol1e6=None, holm_p=dict(H1=1.2e-4, H1c=2.4e-4, H2b=0.139))


def test_analyse_dropped_table_runs_adverse_imputation_and_is_estimate_when_m_small():
    res = R.analyse(table_inputs(m=12, dropped=["t12"]))
    assert res["ladder"]["rules"][V.Q_MISS]["computable"] and res["imputation"]["dropped"] == ["t12"] and res["primary"]["m"] == 12
    res5 = R.analyse(table_inputs(m=5, dropped=[f"t{i:02d}" for i in range(5, 13)]))
    assert res5["ladder"]["word"] == "ESTIMATION_ONLY" and res5["primary"]["m"] == 5


# ------------------------------------------------------------------------------------------------------------------ contrast sentences (7.6), Holm four (7.5), 7.4
def iv(lo, hi):
    return dict(est=(lo + hi) / 2, lo=lo, hi=hi, coverage=0.95, m=13)


def test_contrast_sentence_all_combinations():
    for i1, t1 in ((iv(0.1, 0.2), "differs from TabPFN-3.5 (higher"), (iv(-0.2, -0.1), "differs from TabPFN-3.5 (lower"), (iv(-0.1, 0.1), "not distinguished from TabPFN-3.5 on these tables"), (None, "not computable")):
        for i3, t3 in ((iv(-0.3, -0.1), "violates less than unconstrained LightGBM"), (iv(0.1, 0.3), "violates more than unconstrained LightGBM"), (iv(-0.1, 0.1), "not distinguished from LightGBM"), (None, "not computable")):
            s = R.contrast_sentence(i1, i3)
            assert t1 in s and t3 in s and s[0].isupper()
    assert "less than" not in R.contrast_sentence(None, iv(-0.1, 0.0001)) and "ranking" not in R.contrast_sentence(iv(0.1, 0.2), iv(0.1, 0.2))


def test_holm_four_sentence_and_thresholds():
    h = R.holm_four(1.2e-4, 2.4e-4, 0.139, 1.2e-4)
    assert h["sentence"] == "H1x also rejects under four-test Holm" and h["thresholds"] == [0.0125, 0.0167, 0.025, 0.05]
    h = R.holm_four(1.2e-4, 2.4e-4, 0.139, 0.2)
    assert h["sentence"].startswith("H1x does not reject under four-test Holm (p = 0.2)") and not h["h1x_rejects"]
    assert h["holm"]["H1"]["threshold"] == pytest.approx(0.0125)


def test_estimation_only_contrasts_have_no_class_word():
    inp = table_inputs()
    inp["a13"] = {t: 0.3 for t in inp["tables"][:10]}
    res = R.analyse(inp)
    t = res["tabicl"]
    assert t["counts"]["m"] == 10 and t["contrast"]["m"] == 10 and "word" not in t["contrast"] and "word" not in res["I1_A25_minus_A1"] and "word" not in res["I3_A25_minus_A3"]
    assert res["I3_A25_minus_A3"]["lo"] > 0 and "more than unconstrained LightGBM" in res["contrast_sentence"]


def test_bands_are_the_plan_text():
    for key, text in R.BANDS.items():
        if key == "CONTRAST_I3_MORE":                                                      # the plan gives only the word 'more' (7.6); the sentence is the mirror of the 'less' one
            continue
        frag = re.split(r"\{", text)[0].rstrip(" (=p")
        assert frag in PLAN, (key, frag)
    assert R.BANDS["REFUTE_COUNT"].format(rmax=5, m=13) == "at most 5 of 13 tables above 0.05" and "at most 5 of 13 tables above 0.05" in PLAN
    assert R.FOUR_TEST_THRESHOLDS == (0.0125, 0.0167, 0.025, 0.05) and "0.0125, 0.0167, 0.025, 0.05" in PLAN and R.ALPHA_F2 == 0.05


# ------------------------------------------------------------------------------------------------------------------ report: first open, partial refusal, outputs
def make_run(tmp, tables, seeds=(0, 1, 2), memcap=(), bad=()):
    res = tmp / "results"
    res.mkdir(parents=True)
    for t in tables:
        for s in seeds:
            if t in bad:
                for n in (1, 2):
                    (res / f"{t}__s{s}__a25_limix.attempt{n}.ERROR.txt").write_text("x", encoding="utf-8")
                continue
            (res / f"{t}__s{s}__a25_limix.json").write_text(json.dumps(dict(rows=[])), encoding="utf-8")
            (res / f"{t}__s{s}__a25_limix.status.json").write_text(json.dumps(dict(memcap=t in memcap, selfcheck=dict(loss=dict(loss_a25=1.0, loss_a20=2.0, passed=True), determinism=dict(max_abs_diff=0.0, passed=True),
                                                                                             chunk=dict(d0=0.0, tol_abs=1.0, passed=True, d0_share=0.0, diag_passed=True)))), encoding="utf-8")


def test_open_gate_refuses_partial_results_before_writing_anything(tmp_path):
    run = tmp_path / "run"
    make_run(run, ["a", "b"])
    (run / "results" / "c__s0__a25_limix.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="partial results"):
        R.open_gate(run, ["a", "b", "c"])
    assert not (run / "ANALYSIS_OPENED.json").exists()
    states, opened = R.open_gate(run, ["a", "b", "c"], not_run_cost=("c",))
    assert states == dict(a="complete", b="complete", c="not_run_cost") and opened.name == "ANALYSIS_OPENED.json"
    j = json.loads(opened.read_text(encoding="utf-8"))
    assert set(j["result_md5"]) == {f"{t}__s{s}__a25_limix.json" for t in "ab" for s in (0, 1, 2)} | {"c__s0__a25_limix.json"} and "opened_at" in j
    _, again = R.open_gate(run, ["a", "b", "c"], not_run_cost=("c",))
    assert again.name == "ANALYSIS_OPENED_2.json"                                       # never overwritten


def test_table_states_cover_complete_dropped_memcap_declared_incomplete(tmp_path):
    run = tmp_path / "run"
    make_run(run, ["a", "m", "d"], memcap=("m",), bad=("d",))
    assert R.table_states(run, ["a", "m", "d", "x", "y"], not_run_cost=("y",)) == dict(a="complete", m="memcap", d="dropped_A4", x="incomplete", y="not_run_cost")


def test_report_output_refusals(tmp_path):
    run, ov = tmp_path / "C02-am19", tmp_path / "ov"
    with pytest.raises(SystemExit, match="inside an input"):
        R.check_out(run / "x", run, ov)
    with pytest.raises(SystemExit, match="inside C02-main"):
        R.check_out(tmp_path / "C02-main" / "x", run, ov)
    ok = tmp_path / "new"
    ok.mkdir()
    (ok / "H1X.md").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="exists"):
        R.check_out(ok, run, ov)
    assert R.check_out(tmp_path / "C02-am19-analysis", run, ov).name == "C02-am19-analysis"


def test_selfcheck_numbers_are_read_from_sidecars(tmp_path):
    run = tmp_path / "run"
    make_run(run, ["a"])
    n = R.selfcheck_numbers(run, ["a"])
    assert len(n) == 3 and n["a__s0"]["d0_pass"] is True


# ------------------------------------------------------------------------------------------------------------------ the planner, the cost rules, the hard stop
def test_unit_planner_39_units_fixed_table_order_timing_unit_first_uci_absent():
    tabs = D.study_tables()
    assert tabs == ["982", "196", "1510", "1480", "1068", "44972", "1050", "42192", "46950", "46932", "46919", "1590", "46929"] and "UCI-304" not in tabs
    u = D.plan_units(tabs)
    assert len(u) == 39 and len({x.key for x in u}) == 39
    assert u[0].key == "982__s1__a25_limix" and u[0] == D.TIMING_UNIT
    assert [x.key for x in u[1:3]] == ["982__s0__a25_limix", "982__s2__a25_limix"] and [x.table for x in u[3:6]] == ["196"] * 3
    assert list(dict.fromkeys(x.table for x in u)) == list(D.TABLE_ORDER)                # whole tables, in order
    assert u[0].arm_label == "A25" and u[0].k == 50 == K.N_NEIGHBOURS and u[0].tier == "A" and u[0].item == "a25_limix"
    assert D.plan_units(["196"]) == [D.Am19Unit("196", s) for s in (0, 1, 2)]
    with pytest.raises(SystemExit, match="UCI-304"):
        D.main(["--dry-run", "--tables", "UCI-304", "--out", "x_scratch"])


def ref_costs(units, base=60.0):
    return {u.key: base * (1 + 0.1 * i) for i, u in enumerate(units)}


def test_projection_formula_plan_s85():
    units = D.plan_units(D.study_tables())
    ref = ref_costs(units)
    pr = D.unit_projection(120.0, ref)
    assert pr["ratio"] == pytest.approx(120.0 / ref[D.TIMING_UNIT.key])
    assert pr["total_s"] == pytest.approx(pr["ratio"] * sum(ref.values()) * 1.25) and pr["total_h"] == pytest.approx(pr["total_s"] / 3600)


def test_hard_stop_parse_and_launch_refusal(tmp_path):
    hs = D.parse_hard_stop("19:30")
    assert (hs.year, hs.month, hs.day, hs.hour, hs.minute) == (2026, 12, 19, 19, 30) and hs.utcoffset() == timedelta(hours=5, minutes=30)
    assert D.parse_hard_stop("2026-12-20 01:00").day == 20
    with pytest.raises(SystemExit, match="hard stop"):
        D.main(["--out", str(tmp_path / "o"), "--stub-predictor", "--device", "cpu", "--hard-stop", "2026-01-01 00:00", "--after-freeze"])


def write_timing(out, wall, passed=True, memcap=False):
    sc = None if memcap else dict(passed=passed, abort_rule_a1=not passed)
    D.atomic_write_json(D.unit_status(out, D.TIMING_UNIT), dict(unit=D.TIMING_UNIT.key, wall_s=wall, exec_s=wall, memcap=memcap, selfcheck=sc))


def test_gate_hard_stop_projection_selfcheck_and_fit(tmp_path):
    out = tmp_path / "o"
    units = D.plan_units(D.study_tables())
    ref = {u.key: 100.0 for u in units}                                              # 39 x 100 s of A1
    hs = D.parse_hard_stop("19:30")
    t0 = hs - timedelta(hours=10)
    gate = D.make_gate(out, units, ref, hs, None, 8.0, now_fn=lambda: t0)
    assert gate(D.TIMING_UNIT) is None
    nxt = units[1]
    assert gate(nxt)[0] == "projection" and "no usable result" in gate(nxt)[1]          # the timing unit has no result
    write_timing(out, 100.0)                                                        # ratio 1 -> 39 x 100 x 1.25 s = 1.35 GPU h
    assert gate(nxt) is None
    write_timing(out, 100.0, passed=False)
    g = gate(nxt)
    assert g[0] == "selfcheck" and "ABORT RULE A1" in g[1] and D.EXIT["selfcheck"] == 6
    write_timing(out, 100.0 * 7)                                                    # ratio 7: 9.5 GPU h > 8 -> exit 5, stop and ask
    g = gate(nxt)
    assert g[0] == "projection" and "above the 8.0 h cap" in g[1] and D.EXIT["projection"] == 5
    assert D.make_gate(out, units, ref, hs, 4.0, 8.0, now_fn=lambda: t0)(nxt) is None   # the owner's smaller budget H = 4 h: the first tables fit
    write_timing(out, 100.0 * 7)
    late = D.make_gate(out, units, ref, hs, 4.0, 8.0, now_fn=lambda: hs - timedelta(hours=1))   # one hour before the hard stop: no table fits 3.4 h of projection per ... (see plan_fit)
    assert late(units[3])[0] == "no_fit"
    after = D.make_gate(out, units, ref, hs, None, 8.0, now_fn=lambda: hs + timedelta(minutes=1))
    assert after(D.TIMING_UNIT)[0] == "hard_stop" and D.EXIT["hard_stop"] == 7


def test_plan_fit_whole_tables_in_order_first_misfit_stops_the_run():
    units = D.plan_units(D.study_tables())
    per = {u.key: 600.0 for u in units}                                              # 10 min per unit, 30 min per table
    hs = D.parse_hard_stop("19:30")
    now = hs - timedelta(hours=2)                                                    # 2 h: 4 whole tables
    f = D.plan_fit(units, per, set(), now, hs)
    assert f["run_tables"] == ["982", "196", "1510", "1480"] and f["not_run_tables"][0] == "1068" and f["not_run_tables"] == list(D.TABLE_ORDER[4:])
    f = D.plan_fit(units, per, set(), now - timedelta(days=1), hs, budget_h=1.6)     # budget H = 1.6 h = 3 tables
    assert f["run_tables"] == ["982", "196", "1510"]
    done = {u.key for u in units if u.table in ("982", "196")}
    f = D.plan_fit(units, per, done, now, hs)
    assert f["run_tables"][:2] == ["982", "196"] and len(f["run_tables"]) == 6      # two done tables cost nothing more: 2 h left = 4 more tables


def test_reference_costs_read_exec_s_only(tmp_path):
    units = D.plan_units(["982"])
    for u in units:
        for k, v in ((20, 10.0), (100, 20.0)):
            p = tmp_path / "results" / f"{u.table}__s{u.seed}__e1_nn{k}_tfm.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dict(exec_s=v, rows=[dict(poison="vpr")])), encoding="utf-8")
    assert D.reference_costs(units, tmp_path) == {u.key: 15.0 for u in units}
    with pytest.raises(SystemExit, match="cost reference"):
        D.reference_costs(D.plan_units(["196"]), tmp_path)


# ------------------------------------------------------------------------------------------------------------------ adapter, chunks, checkpoint pins
def test_wrapper_chunks_shift_and_equal_to_unchunked():
    pred = L.StubPredictor()
    X = np.random.RandomState(0).randn(1260, 3)
    Xtr, ytr = np.random.RandomState(1).randn(200, 3), np.random.RandomState(2).randn(200)
    sizes = []
    orig = pred.predict
    pred.predict = lambda a, b, c, task_type="Regression": (sizes.append(len(c)), orig(a, b, c, task_type))[1]
    m = L.LimiXTFM(pred, "reg", 512).fit(Xtr, ytr)
    p512 = m.predict(X)
    assert sizes == [512, 512, 236] and len(p512) == 1260
    sizes.clear()
    ps = L.LimiXTFM(pred, "reg", 512, shift=37).fit(Xtr, ytr).predict(X)
    assert sizes == [37, 512, 512, 199] and np.array_equal(ps, p512)
    sizes.clear()
    p128 = L.LimiXTFM(pred, "reg", 128).fit(Xtr, ytr).predict(X)
    assert len(sizes) == 10 and np.array_equal(p128, p512) and L.CHUNK == 512 and L.CHUNK_ALT == 128 and L.SHIFT == K.STOP_RULE_SHIFTS[0] == 37 and L.D0_DIAG_REL == K.STOP_RULE_D0_MAX_REL and L.D0_ABORT_REL == 0.10
    yb = (ytr > 0).astype(float)
    mc = L.LimiXTFM(pred, "clf").fit(Xtr, yb)
    pr = mc.predict_proba(X[:10])
    assert pr.shape == (10, 2) and np.allclose(pr.sum(1), 1) and np.array_equal(L.limix_predict(mc, X[:10], "clf"), pr[:, 1])
    with pytest.raises(RuntimeError):
        mc.predict(X[:3])
    with pytest.raises(ValueError, match="binary"):
        L.LimiXTFM(pred, "clf").fit(Xtr, np.arange(200) % 3)


def test_non_finite_predictions_are_a_failed_attempt_not_a_zero():
    class Bad(L.StubPredictor):
        def predict(self, *a, **k):
            return np.array([np.nan] * len(a[2]))
    m = L.LimiXTFM(Bad(), "reg").fit(np.random.randn(20, 2), np.random.randn(20))
    with pytest.raises(L.NonFinitePrediction):
        L.limix_predict(m, np.random.randn(5, 2), "reg")


def test_checkpoint_size_and_sha256_on_a_tiny_file(tmp_path):
    f = tmp_path / "tiny.ckpt"
    f.write_bytes(b"abc" * 100)
    import hashlib
    sha = hashlib.sha256(b"abc" * 100).hexdigest()
    stamp = tmp_path / "stamp.json"
    a = L.check_checkpoint(f, 300, sha, stamp)
    assert a["hashed"] is True and a["sha256"] == sha
    b = L.check_checkpoint(f, 300, sha.upper(), stamp)
    assert b["hashed"] is False and b["stamp_used"] is True                             # the 1.6 GB hash is not repeated
    with pytest.raises(RuntimeError, match="SIZE MISMATCH"):
        L.check_checkpoint(f, 301, sha)
    with pytest.raises(RuntimeError, match="SHA256 MISMATCH"):
        L.check_checkpoint(f, 300, "0" * 64)
    f.write_bytes(b"abd" * 100)                                                          # same size, other content, a stamp of the old file
    with pytest.raises(RuntimeError, match="SHA256 MISMATCH"):
        L.check_checkpoint(f, 300, sha, stamp)
    with pytest.raises(RuntimeError, match="MISSING"):
        L.check_checkpoint(tmp_path / "none", 1, "0")
    assert L.CKPT_BYTES == 1625774719 and L.CKPT_SHA256 == "ed01f7a0a18d25451bc9d1058b479ba6b68048aa1ebde06156c8fcfaf8b8fe81"


def test_pins_source_md5_and_configs(tmp_path):
    root = tmp_path / "LimiX"
    for rel, txt in (("inference/a.py", "1"), ("model/b.py", "2"), ("utils/c.py", "3"), ("LICENSE.txt", "L"), ("config/reg_default_noretrieval_v2.json", "{}"), ("config/cls_default_noretrieval_v2.json", "[]")):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(txt, encoding="utf-8")
    md5f = tmp_path / "limix_source.md5"
    lines = L.write_source_md5(md5f, root)
    assert len(lines) == 6 and L.check_source_md5(md5f, root) == []
    (root / "model/b.py").write_text("changed", encoding="utf-8")
    assert L.check_source_md5(md5f, root) != []
    (root / "model/b.py").write_text("2", encoding="utf-8")
    ck = tmp_path / "c.ckpt"
    ck.write_bytes(b"x" * 10)
    import hashlib
    pin = dict(file_bytes=10, sha256=hashlib.sha256(b"x" * 10).hexdigest(), config_md5={t: L.config_md5(t, root) for t in L.CONFIG_FILES})
    assert L.check_pins(pin, root, ck, None, md5f)["source_md5_ok"]
    with pytest.raises(RuntimeError, match="CONFIG MD5"):
        L.check_pins(dict(pin, config_md5=dict(pin["config_md5"], reg="0" * 32)), root, ck, None, md5f)
    (root / "model/b.py").write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SOURCE MD5"):
        L.check_pins(pin, root, ck, None, md5f)
    real = json.loads(L.PIN_FILE.read_text(encoding="utf-8"))                            # the staged pin file: checkpoint pin, licence, configs of the real tree
    assert real["sha256"] == L.CKPT_SHA256 and real["file_bytes"] == L.CKPT_BYTES and real["repo_id"] == "stable-ai/LimiX-2" and real["licence_md5"] == "0cb70dc4cafd3cd3262f465801503b57"
    assert real["config_md5"] == {t: L.config_md5(t) for t in L.CONFIG_FILES} and L.check_source_md5() == [] and len(real["pip_freeze"]) > 100


# ------------------------------------------------------------------------------------------------------------------ self-checks (8.1): numbers, thresholds, no violation rate
def test_selfcheck_thresholds():
    assert L.check_loss_against_a20(0.5, 0.69)["passed"] and not L.check_loss_against_a20(0.69, 0.69)["passed"] and not L.check_loss_against_a20(0.7, 0.69)["passed"]
    assert not L.check_loss_against_a20(float("nan"), 0.69)["passed"] and not L.check_loss_against_a20(0.5, None)["passed"]
    p = np.linspace(0, 1, 50)
    assert L.check_determinism(p, p.copy(), 1e-6)["passed"] and L.check_determinism(p, p.copy(), 1e-6)["bit_equal"]
    assert L.check_determinism(p, p + 9e-6, 1e-6)["passed"] and not L.check_determinism(p, p + 1.1e-5, 1e-6)["passed"]            # at most 10 x floor_abs_p99
    assert not L.check_determinism(p, p, None)["passed"]
    c = L.check_chunk_invariance(p + 0.005, p, p - 0.005)
    assert c["passed"] and c["diag_passed"] and c["d0"] == pytest.approx(0.005) and c["tol_abs"] == pytest.approx(0.10) and c["diag_tol_abs"] == pytest.approx(0.01)   # range 1; abort share 0.10 (plan s9.1), diagnostic 0.01
    c2 = L.check_chunk_invariance(p + 0.02, p, p)                                                                                       # 0.02: above the 0.01 diagnostic, far below the 0.10 abort
    assert c2["passed"] and not c2["diag_passed"] and c2["d0_share"] == pytest.approx(0.02)
    assert L.check_chunk_invariance(p, p, p + 0.09)["passed"] and not L.check_chunk_invariance(p + 0.11, p, p)["passed"] and not L.check_chunk_invariance(p, p, p + 0.11)["passed"]
    assert not L.check_chunk_invariance(p + float("nan"), p, p)["passed"]
    s = L.selfcheck_summary(L.check_loss_against_a20(0.5, 0.69), L.check_determinism(p, p, 1e-6), c)
    assert s["passed"] and not s["abort_rule_a1"]
    s = L.selfcheck_summary(L.check_loss_against_a20(0.8, 0.69), L.check_determinism(p, p, 1e-6), c)
    assert not s["passed"] and s["abort_rule_a1"]


def test_selfcheck_module_imports_no_vpr_function_and_has_no_vpr_key():
    for mod in (L,):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names |= {a.name for a in n.names}
            if isinstance(n, ast.ImportFrom):
                names |= {a.name for a in n.names} | {n.module or ""}
        assert not [x for x in names if re.search(r"vpr|viol|curve_", x, re.I)], [x for x in names if re.search(r"vpr|viol|curve_", x, re.I)]
    s = L.selfcheck_summary(L.check_loss_against_a20(0.5, 0.69), L.check_determinism(np.ones(3), np.ones(3), 1.0), L.check_chunk_invariance(np.ones(3), np.ones(3), np.ones(3)))
    assert not re.search(r"vpr|viol|mass", json.dumps(s), re.I)
    run_src = Path(D.__file__).read_text(encoding="utf-8")
    sc_fn = ast.get_source_segment(run_src, next(n for n in ast.parse(run_src).body if isinstance(n, ast.FunctionDef) and n.name == "run_selfchecks"))
    assert not re.search(r"curve_vpr|table_vpr|vpr_from_curves|pool_vpr", sc_fn)


# ------------------------------------------------------------------------------------------------------------------ the unit body end to end with the stub predictor
def synth_table(task="reg", n=240, d=4, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    z = 2 * X[:, 0] + X[:, 1] + 0.3 * rng.randn(n)
    y = z if task == "reg" else (z > 0).astype(float)
    return dict(names=[f"f{i}" for i in range(d)], X=X, y=y, cat=np.zeros(d, bool), task=task, meta={})


def setup_unit(tmp, task="reg"):
    out = tmp / "o"
    (out / "floors").mkdir(parents=True)
    (out / "floors" / "tt.json").write_text(json.dumps(dict(floor_abs_p99=1e-6, floor_rel_p99=1e-6, tol_10x=1e-5)), encoding="utf-8")
    a20 = tmp / "main"
    a20.mkdir()
    (a20 / "tt__s1__baselines.json").write_text(json.dumps(dict(rows=[dict(arm="A20", metric="loss", value=99.0)])), encoding="utf-8")
    sign = [dict(table_id="tt", feature="f0", sign="+", verdict="VERIFIED")]
    return out, a20, sign


def run_stub_unit(tmp, task="reg", with_pairing=False):
    import executors as EX
    import models as M
    import engine as ENG
    out, a20, sign = setup_unit(tmp, task)
    u = D.Am19Unit("tt", 1)
    mods = SimpleNamespace(EX=EX, M=M, ENG=ENG)
    ref = tmp / "ref"
    ref.mkdir()
    rec = None
    orig = D.check_x_pairing
    D.check_x_pairing = lambda sink, p, base_arm="A1": len(sink)
    try:
        rec = D.execute_a25(u, synth_table(task), sign, "cpu", out, probe=30, mods=mods, predictor_factory=lambda t, s, dev: (L.StubPredictor(s), dict(seed=s, stub=True)), pairing_dir=ref, a20_dir=a20)
    finally:
        D.check_x_pairing = orig
    return out, u, rec


@pytest.mark.parametrize("task", ["reg", "clf"])
def test_unit_body_stub_writes_base_arm_curves_and_selfcheck(tmp_path, task):
    out, u, rec = run_stub_unit(tmp_path, task)
    arms = {r["arm"] for r in rec["rows"]}
    assert arms == {"A25"} and rec["k"] == 50 and rec["arm_label"] == "A25" and rec["curves_file"] == "tt__s1__a25_limix.curves.npz" and rec["flat_floor_used"] == 1e-6
    z = np.load(out / "results" / rec["curves_file"])
    assert all(k.startswith("A25__f0__f") for k in z.files) and len(z.files) == 10 and not list((out / "results").glob("*.tmp"))
    sc = rec["selfcheck"]
    assert sc["loss"]["loss_a20"] == 99.0 and sc["loss"]["passed"] and sc["determinism"]["bit_equal"] and sc["chunk"]["d0"] == 0.0 and sc["passed"] and sc["input_rows"] == 30 * 22
    assert rec["n_estimators_resolved"] == 8 and rec["x_pairing_grids"] == 5


def test_x_grid_pairing_check(tmp_path):
    out, u, rec = run_stub_unit(tmp_path)
    z = np.load(out / "results" / rec["curves_file"])
    ref = tmp_path / "tt__s1__tfm_grid.curves.npz"
    sink = {("A25", "f0", f): (z[f"A25__f0__f{f}__x"], z[f"A25__f0__f{f}__f"]) for f in range(5)}
    np.savez(ref, **{k.replace("A25__", "A1__"): v for k, v in z.items() if k.endswith("__x")})
    assert D.check_x_pairing(sink, ref) == 5
    bad = dict(sink)
    x = sink[("A25", "f0", 2)][0].copy()
    x[0, 0] += 1e-12
    bad[("A25", "f0", 2)] = (x, None)
    with pytest.raises(RuntimeError, match="differs"):
        D.check_x_pairing(bad, ref)
    with pytest.raises(RuntimeError, match="missing"):
        D.check_x_pairing(sink, tmp_path / "nope.npz")
    xn = sink[("A25", "f0", 1)][0].copy()
    xn[0, :2] = np.nan                                                                   # NaN grid entries (table 196 has them) at the same positions are equal
    ref2 = tmp_path / "nan.curves.npz"
    np.savez(ref2, **{"A1__f0__f1__x": xn})
    assert D.check_x_pairing({("A25", "f0", 1): (xn.copy(), None)}, ref2) == 1
    xm = xn.copy()
    xm[0, 2] = np.nan
    with pytest.raises(RuntimeError, match="differs"):
        D.check_x_pairing({("A25", "f0", 1): (xm, None)}, ref2)


def test_missing_floor_refuses_the_unit(tmp_path):
    import executors as EX
    import models as M
    import engine as ENG
    out, a20, sign = setup_unit(tmp_path)
    (out / "floors" / "tt.json").unlink()
    with pytest.raises(RuntimeError, match="no A1 flat-row floor"):
        D.execute_a25(D.Am19Unit("tt", 1), synth_table(), sign, "cpu", out, probe=30, mods=SimpleNamespace(EX=EX, M=M, ENG=ENG), predictor_factory=lambda *a: (L.StubPredictor(), {}))


def test_floors_copied_byte_for_byte_and_missing_refuses(tmp_path):
    src, out = tmp_path / "src", tmp_path / "o"
    src.mkdir()
    (src / "a.json").write_bytes(b'{"x": 1}\r\n')
    (src / "b.json").write_bytes(b'{"x": 2}')
    c, k = D.copy_floors_checked(src, out, ["a", "b"])
    assert c == ["a", "b"] and (out / "floors" / "a.json").read_bytes() == b'{"x": 1}\r\n'
    with pytest.raises(SystemExit, match="floors missing"):
        D.copy_floors_checked(src, out, ["a", "zz"])
    (out / "floors" / "b.json").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="differ"):
        D.copy_floors_checked(src, out, ["a", "b"])


# ------------------------------------------------------------------------------------------------------------------ the loop: sidecar last, resume, attempts, no peeking
def fake_rec(u):
    return dict(rows=[dict(table=u.table, seed=u.seed, arm="A25", feature="f", metric="vpr", value=0.123), dict(table=u.table, seed=u.seed, arm="A25", feature="", metric="loss", value=0.4)], exec_s=1.0, peak_uss_gb=0.1,
                device="cpu", selfcheck=dict(loss=dict(loss_a25=0.4, loss_a20=0.7, passed=True), determinism=dict(max_abs_diff=0.0, passed=True), chunk=dict(d0=0.0, tol_abs=1.0, passed=True), passed=True, abort_rule_a1=False))


def test_run_loop_atomic_resume_one_item_sidecar_last(tmp_path, capsys):
    out = tmp_path / "o"
    units = D.plan_units(["982", "196"], (0, 1))
    calls = []

    def ex(u):
        calls.append(u.key)
        return fake_rec(u)
    res = D.run_loop(units, ex, out, one_item=True)
    assert res["status"] == "one_item" and calls == ["982__s1__a25_limix"] and D.EXIT["one_item"] == 4
    assert D.unit_json(out, units[0]).exists() and D.is_done(out, units[0]) and not list((out / "results").glob("*.tmp"))
    st = json.loads(D.unit_status(out, units[0]).read_text(encoding="utf-8"))
    assert set(st) >= {"loss_rows", "exec_s", "peak_uss_gb", "selfcheck"} and st["loss_rows"] == [dict(arm="A25", metric="loss", value=0.4)]
    res = D.run_loop(units, ex, out)
    assert calls[1:] == [u.key for u in units[1:]] and res["status"] == "complete" and len(res["skipped"]) == 1
    n = len(calls)
    assert D.run_loop(units, ex, out)["done"] == [] and len(calls) == n
    D.unit_status(out, units[1]).unlink()                                               # a crash between the result and the sidecar: the unit is rerun
    assert D.run_loop(units, ex, out)["done"] == [units[1].key]
    txt = capsys.readouterr().out
    assert not re.search(r"vpr|viol|mass|0\.123", txt)                                     # the log carries no violation metric


def test_two_failed_attempts_drop_the_table_and_non_finite_is_a_failed_attempt(tmp_path):
    out = tmp_path / "o"
    units = D.plan_units(["982", "196"], (0, 1))
    seen = []

    def ex(u):
        seen.append(u.key)
        if u.table == "196":
            raise L.NonFinitePrediction("nan")
        return fake_rec(u)
    r1 = D.run_loop(units, ex, out, one_item=False)
    assert r1["status"] == "errors" or r1["errors"]
    for _ in range(3):
        D.run_loop(units, ex, out)
    files = sorted(p.name for p in (out / "results").glob("196__s0*ERROR.txt"))
    assert files == ["196__s0__a25_limix.attempt1.ERROR.txt", "196__s0__a25_limix.attempt2.ERROR.txt"]       # two failed attempts of a unit, then the table is dropped: no third attempt anywhere
    assert len(list((out / "results").glob("196__*ERROR.txt"))) == 3 and seen.count("196__s0__a25_limix") == 2 and seen.count("196__s1__a25_limix") == 1 and D.run_loop(units, ex, out)["dropped_tables"] == ["196"] and D.run_loop(units, ex, out)["status"] == "errors"
    assert all(D.is_done(out, u) for u in units if u.table == "982")


def test_memguard_free_stops_cleanly_and_cap_is_memcap(tmp_path):
    class Free(Exception):
        kind = "free"

    class Cap(Exception):
        kind = "cap"
    out = tmp_path / "o"
    units = D.plan_units(["982"], (1,))
    res = D.run_loop(units, lambda u: (_ for _ in ()).throw(Free("free=1")), out)
    assert res["status"] == "free_ram" and D.EXIT["free_ram"] == 3 and not (out / "results").is_dir()
    # plan s9.3 / s8.6: the first MEMCAP is a marker and a retry, no failed attempt; a repeated MEMCAP is a failed attempt; two failed attempts drop the table
    cap = lambda u: (_ for _ in ()).throw(Cap("uss=15"))  # noqa: E731
    res = D.run_loop(units, cap, out)
    assert res["memcap"] == [units[0].key] and not D.attempt_files(out, units[0]) and D.memcap_marker(out, units[0]).exists() and not D.is_done(out, units[0])
    res = D.run_loop(units, cap, out)
    assert len(D.attempt_files(out, units[0])) == 1 and res["errors"] == [units[0].key] and "MEMCAP repeated" in D.attempt_files(out, units[0])[0].read_text(encoding="utf-8")
    res = D.run_loop(units, cap, out)
    assert len(D.attempt_files(out, units[0])) == 2 and res["dropped_tables"] == ["982"]
    assert not D.unit_status(out, units[0]).exists()


def test_no_output_but_the_result_json_and_curves_holds_a_violation_metric(tmp_path, capsys):
    """Plan s8.11: run the real unit body (stub predictor) through the loop and grep every other output."""
    import executors as EX
    import models as M
    import engine as ENG
    out, a20, sign = setup_unit(tmp_path)
    mods = SimpleNamespace(EX=EX, M=M, ENG=ENG)
    ref = tmp_path / "ref"
    ref.mkdir()
    D.check_x_pairing, orig = (lambda sink, p, base_arm="A1": len(sink)), D.check_x_pairing
    try:
        ex = lambda u: D.execute_a25(u, synth_table(), sign, "cpu", out, probe=30, mods=mods, predictor_factory=lambda t, s, dev: (L.StubPredictor(s), dict(seed=s, stub=True)), pairing_dir=ref, a20_dir=a20)  # noqa: E731
        res = D.run_loop([D.Am19Unit("tt", 1)], ex, out)
    finally:
        D.check_x_pairing = orig
    D.atomic_write_json(out / "STATUS_limix.json", {k: (v if not isinstance(v, list) else len(v)) for k, v in res.items()})
    D.atomic_write_json(out / "run_meta_x.json", dict(command="x", pins=None))
    allowed = {"tt__s1__a25_limix.json", "tt__s1__a25_limix.curves.npz"}
    for p in out.rglob("*"):
        if p.is_file() and p.name not in allowed and "floors" not in p.parts:
            assert not re.search(r"vpr|viol|mass", p.read_text(encoding="utf-8"), re.I), p.name
    assert not re.search(r"vpr|viol|mass", capsys.readouterr().out, re.I)
    assert re.search(r"vpr", (out / "results" / "tt__s1__a25_limix.json").read_text(encoding="utf-8"))   # the metric IS in the result file


# ------------------------------------------------------------------------------------------------------------------ refusals and run conditions
def test_refuses_study_directories_and_stub_for_am19(tmp_path):
    for bad in ("runs/C02-main", "runs/C02-am11", "runs/C02-am11-overlay", "runs/C02-am16", "runs/C02-am18-pg4", str(tmp_path / "C02-main" / "x")):
        with pytest.raises(SystemExit, match="study run directory"):
            D.check_out_dir(bad)
        with pytest.raises(SystemExit, match="study run directory"):
            D.main(["--out", bad, "--dry-run"])
    assert D.check_out_dir("runs/C02-am19") == Path("runs/C02-am19") and D.check_out_dir(tmp_path / "scratch") == tmp_path / "scratch"
    with pytest.raises(SystemExit, match="never go to runs/C02-am19"):
        D.check_out_dir("runs/C02-am19", stub=True)


def test_refuses_cpu_for_the_real_model_stub_on_cuda_and_low_ram_floor(tmp_path):
    with pytest.raises(SystemExit, match="cuda only"):
        D.main(["--out", str(tmp_path / "o"), "--device", "cpu", "--hard-stop", "19:00"])
    with pytest.raises(SystemExit, match="runs on cpu"):
        D.main(["--out", str(tmp_path / "o"), "--stub-predictor", "--device", "cuda"])
    with pytest.raises(SystemExit, match="owner floor"):
        D.main(["--dry-run", "--out", str(tmp_path / "x"), "--free-min-gb", "2.0"])
    with pytest.raises(SystemExit, match="before the freeze"):
        D.main(["--out", str(tmp_path / "o"), "--stub-predictor", "--device", "cpu", "--hard-stop", "19:00"])


def test_cuda_guards_locks_holder_vram_foreign_process(tmp_path):
    lock_dir, md = tmp_path / "locks", tmp_path / "GPU_LOCK.md"
    lock_dir.mkdir()
    snap = dict(free_mb=12000.0, used_mb=600.0, total_mb=16000.0, procs=[], util_pct=3.0)
    md.write_text("holder: none\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="holder is"):
        D.D18.check_cuda("PRP4-S41", snapshot=snap, lock_dir=lock_dir, lock_md=md)             # missing lock
    md.write_text("# x\nholder: PRP4-S41\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no lock file"):
        D.D18.check_cuda("PRP4-S41", snapshot=snap, lock_dir=lock_dir, lock_md=md)
    (lock_dir / "PRP4-S41.lock").write_text("PRP4-S41 am19", encoding="utf-8")
    assert D.D18.check_cuda("PRP4-S41", min_free_vram_gb=D.MIN_FREE_VRAM_GB, snapshot=snap, lock_dir=lock_dir, lock_md=md)["free_vram_gb"] > 8
    with pytest.raises(SystemExit, match="free VRAM"):
        D.D18.check_cuda("PRP4-S41", min_free_vram_gb=D.MIN_FREE_VRAM_GB, snapshot=dict(snap, free_mb=7000.0), lock_dir=lock_dir, lock_md=md)
    with pytest.raises(SystemExit, match="another process"):
        D.D18.check_cuda("PRP4-S41", snapshot=dict(snap, procs=[("1", 10.0)]), lock_dir=lock_dir, lock_md=md)
    with pytest.raises(SystemExit, match="needs --lock-held-by"):
        D.D18.check_cuda(None, snapshot=snap, lock_dir=lock_dir, lock_md=md)


def test_release_conditions_name_the_failing_one():
    ok_jobs = [dict(name="drr-night1", status="ok", alive=False), dict(name="other", status="running", alive=True)]
    ok = D.release_conditions(jobs=ok_jobs, lock_md_text="holder: none\n", smi_procs=[])
    assert ok["ok"] and [c["ok"] for c in ok["conditions"]] == [True, True, True]
    for kw, n in ((dict(jobs=[dict(name="drr-night1", status="running", alive=True)]), 1), (dict(jobs=[dict(name="drr-night1", status="failed", alive=False)]), 1), (dict(jobs=[dict(name="drr-night1", status="stopped", alive=False)]), 1),
                 (dict(jobs=[]), 1), (dict(lock_md_text="holder: DRR-S24\n"), 2), (dict(smi_procs=[("12", 100.0)]), 3)):
        a = dict(jobs=ok_jobs, lock_md_text="holder: none\n", smi_procs=[])
        a.update(kw)
        r = D.release_conditions(**a)
        assert not r["ok"] and [c["n"] for c in r["conditions"] if not c["ok"]] == [n]
        with pytest.raises(SystemExit, match=rf"\({n}\) .* FAILS"):
            D.require_release(**a)
    assert D.release_conditions(jobs=ok_jobs, lock_md_text="holder: PRP4-S41\n", smi_procs=[], holder="PRP4-S41")["ok"]          # the controller has written the own lock
    assert not D.release_conditions(jobs=[], lock_md_text="holder: none\n", smi_procs=[])["ok"]                                   # drr-night1 absent is not a release (gate B2)


def test_launch_limits_and_a20_reader(tmp_path):
    lim = D.launch_limits("cuda")
    assert lim["min_free_gb"] == 3.0 and lim["launch_free_gb"] == pytest.approx(8.0) and lim["cap_gb"] == 14.0 == D.A25_USS_CAP_GB and D.launch_limits("cuda", uss_cap_gb=5, peak_gb=1)["launch_free_gb"] == 4.0
    p = tmp_path / "t__s0__baselines.json"
    p.write_text(json.dumps(dict(rows=[dict(arm="A10", metric="loss", value=float("nan")), dict(arm="A20", metric="loss", value=0.69)])), encoding="utf-8")
    assert D.frozen_a20_loss("t", 0, tmp_path) == 0.69 and D.frozen_a20_loss("t", 1, tmp_path) is None
    real = D.frozen_a20_loss("982", 1)
    assert real is not None and 0.6 < real < 0.7                                           # the frozen runs/C02-main row of the timing unit


# ------------------------------------------------------------------------------------------------------------------ dry run
def test_dry_run_prints_the_plan_without_heavy_imports_and_writes_nothing(tmp_path):
    code = ("import sys; sys.path.insert(0, %r); import am19_run as D; rc = D.main(['--dry-run', '--out', %r]); "
            "bad = [m for m in ('torch', 'numpy', 'lightgbm', 'pandas', 'scipy', 'sklearn') if m in sys.modules]; print('HEAVY', bad); sys.exit(rc)" % (str(HERE.parent), str(tmp_path / "o")))
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    o = p.stdout
    assert "units: 39 (arm A25 only)" in o and "HEAVY []" in o and "first (timing unit): 982__s1__a25_limix" in o and "floors: 13 of 13 present" in o and "39 of 39 units" in o
    assert "--selfcheck --drive" in o and "--hard-stop 19:30" in o and "resume state: not probed" in o and not (tmp_path / "o").exists()


# ------------------------------------------------------------------------------------------------------------------ the report end to end on real-shaped inputs: copies of the registered A1 unit files labelled A25
def test_report_end_to_end_on_a1_copies_relabelled_a25(tmp_path):
    """Uses the frozen overlay (read only). Every A25 file is the AM-11 A1 file with the arm label A25, so the contrast with A1 must be exactly 0 and H1x must reproduce H1 (SUPPORT, 13 of 13)."""
    ov = ROOT / "runs" / "C02-am11-overlay"
    run, out = tmp_path / "fake_run", tmp_path / "out"
    (run / "results").mkdir(parents=True)
    (run / "floors").mkdir()
    tabs = list(D.TABLE_ORDER)
    for t in tabs:
        (run / "floors" / f"{t}.json").write_bytes((ov / "floors" / f"{t}.json").read_bytes())
        for s in (0, 1, 2):
            j = json.loads((ov / "results" / f"{t}__s{s}__tfm_grid.json").read_text(encoding="utf-8"))
            (run / "results" / f"{t}__s{s}__a25_limix.json").write_text(json.dumps(dict(rows=[dict(r, arm="A25") for r in j["rows"] if r["arm"] == "A1"])), encoding="utf-8")
            z = np.load(ov / "results" / f"{t}__s{s}__tfm_grid.curves.npz")
            np.savez(run / "results" / f"{t}__s{s}__a25_limix.curves.npz", **{k.replace("A1__", "A25__", 1): z[k] for k in z.files if k.startswith("A1__")})
            (run / "results" / f"{t}__s{s}__a25_limix.status.json").write_text(json.dumps(dict(memcap=False, selfcheck=dict(loss=dict(loss_a25=0.5, loss_a20=0.7, passed=True), determinism=dict(max_abs_diff=0.0, passed=True),
                                                                                                                        chunk=dict(d0=0.0, tol_abs=0.1, passed=True, diag_passed=True, d0_share=0.0, diag_tol_abs=0.01)))), encoding="utf-8")
    import report_e1_sens  # noqa: F401  (the frozen module the report builds on is importable)
    (run / "floors_own").mkdir()
    a1f = json.loads((run / "floors" / f"{tabs[0]}.json").read_text(encoding="utf-8"))
    (run / "floors_own" / f"{tabs[0]}.json").write_text(json.dumps(dict(floor_abs_p99=3 * a1f["floor_abs_p99"], floor_rel_p99=3 * a1f["floor_rel_p99"], above_1e4=False)), encoding="utf-8")
    assert R.main(["--run", str(run), "--overlay", str(ov), "--out", str(out)]) == 0
    res = json.loads((out / "h1x.json").read_text(encoding="utf-8"))
    assert res["ladder"]["word"] == "SUPPORT" and res["primary"]["m"] == 13 and res["primary"]["n_above"] == 13 and res["I1_A25_minus_A1"]["est"] == 0 == res["I1_A25_minus_A1"]["lo"] == res["I1_A25_minus_A1"]["hi"]
    assert res["primary"]["est"] == pytest.approx(0.3419711493994414, abs=1e-12) and res["holm_four"]["h1x_rejects"] and (out / "H1X.md").exists()
    assert (run / "ANALYSIS_OPENED.json").exists() and res["ledger_values"]["h1x_word"] == "SUPPORT"
    oj = res["own_model_jitter"]
    assert oj["run"] and oj["n_tables"] == 1 and oj["tables"][tabs[0]]["ratio_abs"] == pytest.approx(3.0) and "context only" in oj["note"]
    md = (out / "H1X.md").read_text(encoding="utf-8")
    assert "Own-model jitter (exploratory, tolerance context only" in md and "chunk-dependent" in md and "lowering SUPPORT only" not in md
    with pytest.raises(SystemExit, match="exists"):
        R.main(["--run", str(run), "--overlay", str(ov), "--out", str(out)])


# ------------------------------------------------------------------------------------------------------------------ plan s9.1 to s9.5
def test_section9_tabicl_contrast_uses_only_the_am17_set_and_no_alternative_word(tmp_path):
    src = Path(R.__file__).read_text(encoding="utf-8")
    assert "C02-am16" not in src and "a13_alt" not in src and "tabicl_am17" not in src and "word_if_drops_apply_to_support_only" not in src
    inp = table_inputs()
    inp["a13"] = {t: 0.3 for t in inp["tables"][:13]}
    res = R.analyse(inp)
    assert res["tabicl"]["counts"]["m"] == 13 and "C02-am17" in res["tabicl"]["source"] and "tabicl_am17" not in res
    assert "word_if_drops_apply_to_support_only" not in res["ladder"] and "lowering SUPPORT only" not in R.to_markdown(res)


def test_selfcheck_numbers_carry_d0_share_and_diagnostic_beside_h1x(tmp_path):
    run = tmp_path / "r"
    make_run(run, ["a"])
    nums = R.selfcheck_numbers(run, ["a"], (0, 1, 2))
    assert all("d0_share" in v and "d0_diag_pass" in v for v in nums.values())


# ------------------------------------------------------------------------------------------------------------------ own-model jitter units (plan s9.2)
def test_jitter_units_order_names_and_no_collision_with_main_units():
    tabs = list(D.TABLE_ORDER) + ["46930"]
    ju = D.plan_jitter_units(tabs[:13])
    assert [u.table for u in ju] == list(D.TABLE_ORDER) and all(u.seed == 0 and u.key == f"{u.table}__s0__a25_jitter" and D.is_jitter(u) for u in ju) and len(ju) == 13
    assert not {u.key for u in ju} & {u.key for u in D.plan_units(list(D.TABLE_ORDER), (0, 1, 2))}


def run_stub_jitter(tmp):
    import executors as EX
    import models as M
    import engine as ENG
    out, a20, sign = setup_unit(tmp)
    mods = SimpleNamespace(EX=EX, M=M, ENG=ENG)
    return out, D.execute_jitter(D.Am19JitterUnit("tt"), synth_table("reg"), sign, "cpu", out, probe=30, mods=mods, predictor_factory=lambda t, s, dev: (L.StubPredictor(s), dict(seed=s, stub=True)))


def test_jitter_unit_record_and_never_calls_ex_jitter(tmp_path, monkeypatch):
    import executors as EX

    def boom(*a, **k):
        raise AssertionError("executors.ex_jitter must never be called by AM-19")
    monkeypatch.setattr(EX, "ex_jitter", boom)
    out, rec = run_stub_jitter(tmp_path)
    assert rec["item"] == "a25_jitter" and rec["exploratory"] and rec["seed"] == 0 and rec["floor_abs_p99"] >= 0 and rec["floor_rel_p99"] >= 0 and rec["a1_floor_abs_p99"] == 1e-6
    assert rec["tol_10x"] >= 1e-3 and "never replaces the A1 floors" in rec["context_only"]
    src = Path(D.__file__).read_text(encoding="utf-8")
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and "ex_jitter" in ast.dump(n.func)]
    assert not calls                                     # not even a reference in code (docstrings only)


def test_jitter_run_writes_only_floors_own_never_floors_or_results(tmp_path):
    out = tmp_path / "o"
    (out / "floors").mkdir(parents=True)
    (out / "floors" / "tt.json").write_bytes(b'{"floor_abs_p99": 1e-6}')
    before = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    ju = D.plan_jitter_units(["982"])
    seen = []

    def ex(u):
        seen.append(u.key)
        return dict(floor_abs_p99=1e-6, floor_rel_p99=1e-7, rows=[])
    res = D.run_loop(ju, ex, out)
    assert res["done"] == [ju[0].key] and D.is_done(out, ju[0]) and (out / "floors_own" / "982.json").is_file()
    after = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert after - set(before) == {"floors_own/982.json"} and all((out / k).read_bytes() == v for k, v in before.items())     # floors/ untouched
    assert not (out / "results").exists()                # no result json, no sidecar, no curves
    assert D.run_loop(ju, ex, out)["skipped"] == [ju[0].key] and seen == [ju[0].key]


def test_jitter_failures_never_drop_a_main_table_or_change_the_exit_status(tmp_path):
    out = tmp_path / "o"
    units = D.plan_units(["982"], (0,)) + D.plan_jitter_units(["982"])

    def ex(u):
        if D.is_jitter(u):
            raise RuntimeError("jitter boom")
        return fake_rec(u)
    for _ in range(3):
        res = D.run_loop(units, ex, out)
    assert res["status"] == "complete" and res["dropped_tables"] == [] and res["jitter_failed"] == [units[1].key]
    assert D.is_done(out, units[0]) and len(list((out / "floors_own").glob("*.ERROR.txt"))) == 2 and not (out / "results" / "982__s0__a25_jitter.json").exists()


def test_jitter_units_run_after_all_main_units_and_gate_skips_at_hard_stop(tmp_path):
    cfg_tabs = list(D.TABLE_ORDER)
    units = D.plan_units(cfg_tabs, (0, 1, 2)) + D.plan_jitter_units(cfg_tabs)
    assert [D.is_jitter(u) for u in units] == [False] * 39 + [True] * 13
    out = tmp_path / "o"
    ref = {u.key: 100.0 for u in units if not D.is_jitter(u)}
    write_timing(out, 100.0)
    hs = datetime(2026, 12, 19, 19, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    main = [u for u in units if not D.is_jitter(u)]
    now = hs - timedelta(hours=2)
    gate = D.make_gate(out, main, ref, hs, None, 8.0, now_fn=lambda: now)
    assert gate(units[-1]) is None
    late = D.make_gate(out, main, ref, hs, None, 8.0, now_fn=lambda: hs - timedelta(seconds=1))
    assert late(units[-1])[0] == "no_fit"


# ------------------------------------------------------------------------------------------------------------------ gate fixes (GATE_AM19_STAGED_S40 B1, B2, N1-N6) and plan s10
def test_gate_b1_hard_stop_applies_to_every_unit_of_a_started_table(tmp_path):
    out = tmp_path / "o"
    units = D.plan_units(D.study_tables())
    ref = {u.key: 100.0 for u in units}
    write_timing(out, 100.0)                                                         # per-unit projection 100 x 1.25 = 125 s
    hs = D.parse_hard_stop("19:30")
    second = next(u for u in units if u.table == "982" and u.key != D.TIMING_UNIT.key)  # a unit of the already started table 982
    assert D.make_gate(out, units, ref, hs, None, 8.0, now_fn=lambda: hs - timedelta(seconds=60))(second)[0] == "no_fit"
    assert D.make_gate(out, units, ref, hs, None, 8.0, now_fn=lambda: hs - timedelta(seconds=600))(second) is None


def test_s10_2_running_ratio_is_recomputed_before_every_table(tmp_path):
    out = tmp_path / "o"
    units = D.plan_units(D.study_tables())
    ref = {u.key: 100.0 for u in units}
    hs = D.parse_hard_stop("19:30")
    now = hs - timedelta(hours=20)
    write_timing(out, 100.0)                                                         # timing ratio 1: 1.35 GPU h projected, the next table starts
    gate = D.make_gate(out, units, ref, hs, None, 8.0, now_fn=lambda: now)
    nxt = next(u for u in units if u.table == "196")
    assert gate(nxt) is None and D.running_ratio(out, units, ref) == pytest.approx(1.0)
    # the 982 units of seeds 0 and 2 completed at ratio 9 (exec_s 900 against A1 100): the running ratio is (100 + 900 + 900) / 300
    for u in units:
        if u.table == "982" and u.key != D.TIMING_UNIT.key:
            D.atomic_write_json(D.unit_status(out, u), dict(unit=u.key, wall_s=950.0, exec_s=900.0, memcap=False, selfcheck=dict(passed=True)))
    assert D.running_ratio(out, units, ref) == pytest.approx(1900 / 300)
    g = gate(nxt)
    assert g[0] == "projection" and "above the 8.0 h cap" in g[1]                    # 39 x 100 x (1900/300) x 1.25 s = 8.6 GPU h: the cap applies throughout
    # a unit without exec_s, a MEMCAP sidecar and the jitter units do not count
    D.atomic_write_json(D.unit_status(out, units[-1]), dict(unit=units[-1].key, wall_s=None, exec_s=None, memcap=True))
    assert D.running_ratio(out, units, ref) == pytest.approx(1900 / 300)
    assert D.running_ratio(tmp_path / "empty", units, ref) is None


def test_n2_n3_refusals_hard_stop_later_than_1930_and_vram_below_8(tmp_path):
    with pytest.raises(SystemExit, match="later than the registered 2026-12-21 12:00"):
        D.main(["--dry-run", "--out", str(tmp_path / "o"), "--hard-stop", "2026-12-21 12:01"])
    assert D.main(["--dry-run", "--out", str(tmp_path / "o"), "--hard-stop", "2026-12-21 11:59"]) == 0     # AM-19d: later stops up to the cap are accepted
    with pytest.raises(SystemExit, match="below the registered 8.0 GB"):
        D.main(["--dry-run", "--out", str(tmp_path / "o"), "--min-free-vram-gb", "7.9"])
    assert D.main(["--dry-run", "--out", str(tmp_path / "o"), "--hard-stop", "19:30", "--min-free-vram-gb", "8"]) == 0


def test_n1_no_environment_redirect_of_the_frozen_folder():
    for f in (D.__file__, R.__file__):
        assert "AM19_FROZEN_DIR" not in Path(f).read_text(encoding="utf-8")
    assert D.MAIN.name == "main" and R.MAIN.name == "main"


def test_n4_environment_is_checked_on_every_exit_status(tmp_path, monkeypatch, capsys):
    import run_main as RM
    calls = []
    monkeypatch.setattr(RM, "check_environment", lambda: calls.append(1) or [])
    for status in ("complete", "errors", "no_fit", "hard_stop"):
        calls.clear()
        monkeypatch.setattr(D, "run_loop", lambda units, execute, out, one_item=False, gate=None, st=status: dict(status=st, done=[], skipped=[], errors=[], memcap=[], dropped_tables=[], jitter_failed=[]))
        rc = D.main(["--out", str(tmp_path / f"o_{status}"), "--stub-predictor", "--device", "cpu", "--after-freeze", "--hard-stop", "19:30", "--tables", "982"])
        assert rc == D.EXIT[status] and len(calls) == 2, status                     # once before the first unit, once at the end of this launch
        assert "environment after this launch: unchanged" in capsys.readouterr().out
    calls.clear()
    monkeypatch.setattr(D, "run_loop", lambda units, execute, out, one_item=False, gate=None: dict(status="one_item", done=[], skipped=[], errors=[], memcap=[], dropped_tables=[], jitter_failed=[]))
    D.main(["--out", str(tmp_path / "o_one"), "--stub-predictor", "--device", "cpu", "--after-freeze", "--hard-stop", "19:30", "--tables", "982"])
    assert len(calls) == 1                                                           # a one-item launch ends with the loop, the check runs at the next launch / the last launch


def test_n5_timing_report_stdout_and_error_files_carry_no_violation_metric(tmp_path, capsys):
    out = tmp_path / "o"
    units = D.plan_units(D.study_tables())
    ref = {u.key: 100.0 for u in units}
    sc = dict(passed=True, abort_rule_a1=False, loss=dict(loss_a25=0.4, loss_a20=0.7, passed=True), determinism=dict(max_abs_diff=0.0, tol_abs=1e-3, passed=True),
              chunk=dict(d0=0.001, d0_share=0.002, tol_abs=0.1, diag_tol_abs=0.01, passed=True, diag_passed=True))
    D.atomic_write_json(D.unit_status(out, D.TIMING_UNIT), dict(unit=D.TIMING_UNIT.key, wall_s=100.0, exec_s=100.0, memcap=False, selfcheck=sc))
    D.timing_report(out, ref, D.parse_hard_stop("19:30"), units, say=print)
    txt = capsys.readouterr().out
    assert "self-check" in txt and not re.search(r"vpr|viol|mass", txt, re.I)
    out2 = tmp_path / "o2"
    u2 = D.plan_units(["196"], (0,))

    class NanStub(L.StubPredictor):
        def predict(self, *a, **k):
            return np.full(len(a[2]), np.nan)
    import executors as EX
    import models as M
    import engine as ENG
    mods = SimpleNamespace(EX=EX, M=M, ENG=ENG)
    o3, a20, sign = setup_unit(tmp_path / "w")
    pdir = tmp_path / "ref"
    pdir.mkdir()

    def ex(u):        # the real NonFinitePrediction message, raised by limix_predict inside the frozen suite (real traceback frames)
        return D.execute_a25(D.Am19Unit("tt", 1), synth_table("reg"), sign, "cpu", o3, probe=30, mods=mods, predictor_factory=lambda t, s, dev: (NanStub(s), {}), pairing_dir=pdir, a20_dir=a20)
    D.run_loop(u2, ex, out2)
    D.run_loop(u2, ex, out2)
    files = list((out2 / "results").glob("*.ERROR.txt"))
    assert len(files) == 2 and all("NonFinitePrediction" in f.read_text(encoding="utf-8") for f in files)
    assert all(not re.search(r"vpr|viol|mass", f.read_text(encoding="utf-8"), re.I) for f in files)


def test_n6_h1x_markdown_lists_table_states_and_chunk_disclosure():
    inp = table_inputs()
    res = R.analyse(inp)
    res["table_states"] = dict(t00="complete", t01="not_run_cost", t02="dropped_A4")
    md = R.to_markdown(res)
    assert "table states (plan s8.5): t01 not_run_cost, t02 dropped_A4" in md
    res["table_states"] = dict(t00="complete")
    assert "all tables complete" in R.to_markdown(res)
    res["selfchecks"] = dict(a=dict(loss_a25=0.4, loss_a20=0.7, loss_pass=True, det_max_abs=0.0, det_pass=True, d0=0.001, d0_tol=0.1, d0_pass=True, d0_share=0.002, d0_diag_pass=True))
    md = R.to_markdown(res)
    assert "chunk-dependent" in md and "32 preprocessing pipelines" in md and "1e-6" in md and "one grid curve in 23" in md


# ------------------------------------------------------------------------------------------------------------------ adapter gate B1: triton shim and rmsnorm_impl (GATE_AM19_ADAPTER_S40, plan s10.1)
def test_force_torch_rmsnorm_top_level_nested_and_count_on_a_fake_config():
    cfg = dict(arch_version="2.0", rmsnorm_impl="triton", model=dict(rmsnorm_impl="triton", blocks=[dict(rmsnorm_impl="torch"), dict(inner=dict(rmsnorm_impl="triton"))]), keep=dict(x=1))
    n = L.force_torch_rmsnorm(cfg)
    assert n == 3 and cfg["rmsnorm_impl"] == "torch" and cfg["model"]["rmsnorm_impl"] == "torch" and cfg["model"]["blocks"][1]["inner"]["rmsnorm_impl"] == "torch" and cfg["keep"] == dict(x=1)
    assert L.force_torch_rmsnorm(cfg) == 0                                           # already torch: nothing changed
    bare = dict(arch_version="2.0")                                                  # key absent at the top level: set, counted as one change
    assert L.force_torch_rmsnorm(bare) == 1 and bare["rmsnorm_impl"] == "torch"


def test_triton_shim_installs_only_when_triton_is_missing_and_is_import_only():
    had = {k: sys.modules.get(k) for k in ("triton", "triton.language")}
    for k in had:
        sys.modules.pop(k, None)
    try:
        import importlib.util
        real = importlib.util.find_spec("triton") is not None
        installed = L.install_triton_shim()
        assert installed == (not real) or real
        if installed:
            import triton
            import triton.language as tl
            assert triton.next_power_of_2(5) == 8 and triton.next_power_of_2(8) == 8 and tl.constexpr is object

            @triton.jit
            def f(x):
                return x
            assert f(3) == 3

            @triton.jit(do_not_specialize=["n"])
            def g(x):
                return x + 1
            assert g(3) == 4
            assert L.install_triton_shim() is False                                  # already in sys.modules
    finally:
        for k, v in had.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_build_predictor_patches_the_in_memory_config_and_records_it(tmp_path, monkeypatch):
    """No real load: fake torch, model.version and inference.predictor modules; checks the order (shim, torch.load, resolve, patch, predictor) and the run-record fields."""
    import types
    seen = {}
    ck = dict(config=dict(rmsnorm_impl="triton", nested=dict(rmsnorm_impl="triton")), state_dict={})
    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda path, map_location=None, weights_only=None: (seen.update(load=(path, map_location, weights_only)) or ck)
    fake_torch.device = lambda d: ("device", d)
    fake_torch.cuda = types.SimpleNamespace(init=lambda: seen.setdefault("order", []).append("cuda_init"))              # AM-19c: CUDA is initialised before the stub
    fake_ver = types.ModuleType("model.version")
    fake_ver.resolve_arch_version = lambda c: "2.0"
    fake_pred = types.ModuleType("inference.predictor")

    class FakeP:
        n_estimators = 32
        softmax_temperature = 0.9
        mix_precision = True
        test_batch_mode = "auto"
        test_batch_size = None
        seed = 5

    def factory(**kw):
        seen["kw"] = kw
        seen["config_at_construction"] = dict(kw["ckpt"]["config"])
        return FakeP()
    fake_pred.LimiXPredictor = factory
    for name, mod in (("torch", fake_torch), ("model", types.ModuleType("model")), ("model.version", fake_ver), ("inference", types.ModuleType("inference")), ("inference.predictor", fake_pred)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(L, "prepare_import", lambda *a, **k: None)
    monkeypatch.setattr(L, "install_triton_shim", lambda: seen.setdefault("order", []).append("shim") or True)
    pred, meta = L.build_predictor("clf", 5, "cuda", ckpt_path=str(tmp_path / "x.ckpt"), mix_precision=False)
    assert seen["order"] == ["cuda_init", "shim"]
    assert seen["load"][1:] == ("cpu", False) and seen["config_at_construction"]["rmsnorm_impl"] == "torch" and seen["kw"]["ckpt"]["config"]["nested"]["rmsnorm_impl"] == "torch"
    assert seen["kw"]["mix_precision"] is False and seen["kw"]["deterministic"] is False and seen["kw"]["seed"] == 5
    assert meta["triton_shim"] is True and meta["rmsnorm_impl"] == "torch" and meta["rmsnorm_keys_changed"] == 2 and meta["arch_version"] == "2.0"
    assert meta["n_pipelines"] == 32 and meta["softmax_temperature"] == 0.9 and meta["mix_precision"] is True and meta["seed_predictor"] == 5
    st = D.status_record(D.Am19Unit("982", 1), dict(rows=[], limix=meta, wall_s=1.0), 1)
    assert st["limix"]["triton_shim"] is True and st["limix"]["rmsnorm_impl"] == "torch" and st["limix"]["rmsnorm_keys_changed"] == 2


def test_cublas_workspace_set_for_the_deterministic_fallback(tmp_path, monkeypatch):
    import types
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(L, "prepare_import", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop after the env step")))
    with pytest.raises(RuntimeError, match="stop after"):
        L.build_predictor("reg", 0, "cuda", ckpt_path=str(tmp_path / "x"), deterministic=True)
    import os
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="stop after"):
        L.build_predictor("reg", 0, "cuda", ckpt_path=str(tmp_path / "x"), deterministic=False)
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_model_package_imports_with_the_shim_in_a_subprocess():
    """The check of the adapter gate: with the exact PYTHONPATH of the dry run, install_triton_shim() then `import model.v2_0.loading` works (it fails without triton and without the shim)."""
    import os
    code = ("import sys; sys.path.insert(0, %r); import am19_limix as L; L.prepare_import(); shim = L.install_triton_shim(); import model.v2_0.loading as ld; "
            "print('OK', shim, hasattr(ld, 'load_from_checkpoint') or True)" % str(Path(D.__file__).resolve().parent))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{L.EXTRA_SITE};{L.LIMIX_ROOT.as_posix()}")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-800:]


def test_pin_notes_record_the_patch_and_the_stray_directory():
    pin = json.loads(L.PIN_FILE.read_text(encoding="utf-8"))
    assert "install_triton_shim" in pin["notes"] and "rmsnorm_impl='torch'" in pin["notes"] and "lijiansheng0830cache" in pin["notes"]
    assert pin["notes"] == L.PIN_NOTES and not hasattr(L, "CHUNK_TOL")


def test_nb4_report_handles_zero_and_one_evaluable_tables_without_a_class_word():
    allt = [f"t{i:02d}" for i in range(13)]
    for keep, label in ((0, "NOT_EVALUABLE"), (1, "ESTIMATION_ONLY")):
        inp = table_inputs(m=keep)
        inp["dropped"] = allt[keep:]
        res = R.analyse(inp)
        md = R.to_markdown(res)
        assert res["primary"]["m"] == keep and res["ladder"]["word"] not in ("SUPPORT", "REFUTE", "INCONCLUSIVE", "ESTIMATE_FAVOURS"), res["ladder"]["word"]
        assert md.startswith("# AM-19 H1x") and "Class word" in md and "word" not in (res["I1_A25_minus_A1"] or {}) and "word" not in (res["I3_A25_minus_A3"] or {})
        if keep == 0:
            assert res["ladder"]["word"] == "NOT_EVALUABLE"
        else:
            assert res["primary"]["m"] == 1 and "estimat" in md.lower()


def test_release_condition_1_am19b_relaxed_only_with_drr_confirmation():
    failed = [dict(name="drr-night1", status="failed", alive=False, started="2026-12-18T14:12:06"), dict(name="drr-night1-a4", status="failed", alive=False, started="2026-12-18T20:21:33")]
    base = dict(lock_md_text="holder: none\n", smi_procs=[])
    assert not D.release_conditions(jobs=failed, **base)["ok"]                                              # no confirmation: refused, as before
    assert not D.release_conditions(jobs=failed, drr_free="  ", **base)["ok"]                               # empty confirmation is none
    assert D.release_conditions(jobs=failed, drr_free="DRR-S23 2026-12-18 23:35", **base)["ok"]
    running = failed[:1] + [dict(name="drr-night1-a5", status="running", alive=True, started="2026-12-19T01:00:00")]
    assert not D.release_conditions(jobs=running, drr_free="x", **base)["ok"]                               # a live newest job is never released
    r = D.release_conditions(jobs=failed, drr_free="x", lock_md_text="holder: DRR-S24\n", smi_procs=[])
    assert not r["ok"] and [c["n"] for c in r["conditions"] if not c["ok"]] == [2]                          # conditions 2 and 3 are unchanged
    assert not D.release_conditions(jobs=failed, drr_free="x", lock_md_text="holder: none\n", smi_procs=[("1", 5.0)])["ok"]
    assert not D.release_conditions(jobs=[], drr_free="x", **base)["ok"]                                    # absent stays absent


def test_am19c_cuda_is_initialised_before_the_triton_stub_is_installed():
    import inspect
    src = inspect.getsource(L.build_predictor)
    assert "torch.cuda.init()" in src and src.index("torch.cuda.init()") < src.index("install_triton_shim()")      # AM-19c: a stub without __spec__ breaks torch's lazy CUDA init

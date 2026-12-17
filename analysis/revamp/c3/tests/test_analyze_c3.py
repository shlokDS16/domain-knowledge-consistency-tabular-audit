"""Tests TA1 to TA20 of CONF_PLAN_v4.md Section 10.4 for analyze_c3.py, with the corrections S1 to S6 of STAT_SIGNOFF_C3_v4.md
(TA2: eight asserted v4 cases, no v3 graph; TA4: deterministic weighted-Bonferroni check plus the simulation as a smoke test)."""
from __future__ import annotations

import itertools
import json
import shutil
from math import comb
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import analyze_c3 as A
import c3_constants as C
import stats_exact as SE
from conftest import FIX, ROOT

DRY = FIX / "dryrun"
T = 1 / 3


# ------------------------------------------------------------------------------------------------ graph
def test_ta1_graph_matches_652():
    """TA1: GRAPH_W and GRAPH_G equal 6.5.2; weights sum to 1; outgoing sums at most 1."""
    assert C.GRAPH_W == {"H1": .25, "H2": .25, "H3": .25, "H4b": .25, "H4a": 0.0, "H4c": 0.0}
    want = {"H1": {"H2": T, "H3": T, "H4b": T}, "H2": {"H1": T, "H3": T, "H4b": T}, "H3": {"H1": T, "H2": T, "H4b": T},
            "H4b": {"H4a": 1.0}, "H4a": {"H4c": .5, "H1": 1 / 6, "H2": 1 / 6, "H3": 1 / 6}, "H4c": {"H1": T, "H2": T, "H3": T}}
    for i in C.NODES:
        for k in C.NODES:
            assert abs(C.GRAPH_G[i][k] - want[i].get(k, 0.0)) < 1e-15, (i, k)
        assert sum(C.GRAPH_G[i].values()) <= 1 + 1e-12
    assert abs(sum(C.GRAPH_W.values()) - 1) < 1e-15


def _p(**kw):
    p = dict(H1=0.9, H2=0.9, H3=0.9, H4b=0.9, H4a=0.9, H4c=0.9)
    p.update(kw)
    return p


def test_ta2_eight_v4_cases():
    """TA2 (S6a): the eight asserted v4 self-test cases with exact levels 0.0125, 0.00625, 0.0125 (H4a), 0.05, 0.035, 0.025 and the two
    'cannot reject out of order' cases; the two v3-graph cases are dropped."""
    g = A.graphical_holm(_p(H1=1e-6, H2=1e-6, H3=1e-6, H4b=0.5, H4a=1e-9, H4c=1e-9))
    assert not ({"H4a", "H4c", "H4b"} & set(g["rejected"]))
    g = A.graphical_holm(_p(H4b=1e-6, H4a=0.5, H4c=1e-9))
    assert "H4c" not in g["rejected"] and "H4b" in g["rejected"]
    g = A.graphical_holm(_p(H4b=1e-6, H4a=0.0124))
    assert {"H4b", "H4a"} <= set(g["rejected"]) and abs(g["level_at_rejection"]["H4a"] - 0.0125) < 1e-12
    g = A.graphical_holm(_p(H4b=1e-6, H4a=1e-6, H4c=0.0062))
    assert "H4c" in g["rejected"] and abs(g["level_at_rejection"]["H4c"] - 0.00625) < 1e-12
    g = A.graphical_holm(_p(H1=0.0124))
    assert g["rejected"] == ["H1"] and abs(g["level_at_rejection"]["H1"] - 0.0125) < 1e-12
    g = A.graphical_holm(_p(H1=1e-4, H2=1e-4, H3=1e-4, H4b=0.049))
    assert "H4b" in g["rejected"] and abs(g["level_at_rejection"]["H4b"] - 0.05) < 1e-12
    g = A.graphical_holm(_p(H1=1e-4, H2=1e-4, H4b=1e-4, H4a=1e-4, H3=0.04))
    assert "H3" not in g["rejected"] and abs(A.final_level("H3", g) - 0.035) < 1e-12
    g = A.graphical_holm(_p(H1=1e-4, H2=1e-4, H4b=1e-4, H3=0.04))
    assert "H3" not in g["rejected"] and abs(A.final_level("H3", g) - 0.025) < 1e-12


def test_ta3_720_orders_min_levels():
    """TA3: the 720-order enumeration gives the F4 minimum levels (runs/C3-plan/fwer_v4.json): H1 to H4a 0.0125, H4c 0.00625."""
    best = {n: 1.0 for n in C.NODES}
    for order in itertools.permutations(C.NODES):
        w, g = dict(C.GRAPH_W), {i: dict(r) for i, r in C.GRAPH_G.items()}
        active, at, ok = list(C.NODES), {}, True
        for j in order:
            if w[j] <= 0:
                ok = False
                break
            at[j] = w[j]
            active.remove(j)
            w, g = A.update_graph(w, g, active, j)
        if ok:
            for n in C.NODES:
                best[n] = min(best[n], at[n])
    ref = json.loads((ROOT / "runs" / "C3-plan" / "fwer_v4.json").read_text(encoding="utf-8"))["min_level_over_720_orders"]
    for n in C.NODES:
        assert abs(best[n] * C.ALPHA_C3 - ref[n]["min_level"]) < 1e-12, n
    assert abs(best["H4c"] * C.ALPHA_C3 - 0.00625) < 1e-12 and abs(best["H1"] * C.ALPHA_C3 - 0.0125) < 1e-12


def test_ta4_weighted_bonferroni_and_fwer_smoke():
    """TA4 (S6b): for each of the 2^6 subsets of true nulls, the update sequence with the other nodes rejected in every order keeps the sum of
    true-null weights at most 1 at every step; plus the global-null FWER smoke test (<= 0.055 at 20,000 draws) and one comonotone cell."""
    for k in range(1, 7):
        for tn in itertools.combinations(C.NODES, k):
            others = [n for n in C.NODES if n not in tn]
            for order in itertools.permutations(others):
                w, g = dict(C.GRAPH_W), {i: dict(r) for i, r in C.GRAPH_G.items()}
                active = list(C.NODES)
                assert sum(w[n] for n in tn) <= 1 + 1e-12
                for j in order:
                    active.remove(j)
                    w, g = A.update_graph(w, g, active, j)
                    assert sum(w[n] for n in tn) <= 1 + 1e-12
    rng = np.random.default_rng(20261210)
    n = 20000
    rej = sum(bool(A.graphical_holm(dict(zip(C.NODES, rng.random(6))))["rejected"]) for _ in range(n))
    assert rej / n <= 0.055
    rej = sum(bool(A.graphical_holm(dict.fromkeys(C.NODES, u))["rejected"]) for u in rng.random(n))
    assert rej / n <= 0.055


def test_ta5_p_primary_equals_brute_force():
    """TA5: p_primary equals stats_exact.brute_force_p on random cases with ties and zeros (m <= 10). The reference gets the decimal-exact
    differences (rounded to DIFF_DECIMALS against null 0), since ties and zeros are decided on those (statistician code check D2, TA31)."""
    rng = np.random.default_rng(5)
    for _ in range(60):
        m = int(rng.integers(1, 11))
        x = np.round(rng.normal(0.05, 0.05, m), 2)
        x[rng.random(m) < 0.2] = 0.05
        for alt in ("greater", "less"):
            ref = SE.brute_force_p(np.round(x - 0.05, C.DIFF_DECIMALS), alt, 0.0)
            assert abs(A.p_primary(x, 0.05, alt)["p"] - ref) < 1e-12


def test_ta6_sign_test_closed_form():
    """TA6: sign test closed form, zeros not favourable, 7 of 7 negative gives 2^-7."""
    assert A.p_sign_less([-1] * 7)["p"] == 2.0 ** -7
    r = A.p_sign_less([-1] * 6 + [0.0])
    assert r["n"] == 7 and r["n_zero"] == 1 and abs(r["p"] - (comb(7, 6) + comb(7, 7)) / 128) < 1e-15
    assert A.p_sign_less([0.0] * 5)["p"] == 1.0
    assert A.p_sign_less([np.nan, -1, 1])["n"] == 2


def _w3_dir(tmp_path, choices, losses=None):
    run = tmp_path / "runs" / "C3-main"
    (run / "features").mkdir(parents=True)
    (run / "features" / "1.json").write_text(json.dumps(dict(id=1, task="reg", features=[dict(name="x0", column=0, sign=1)])),
                                             encoding="utf-8")
    folds = []
    for k, (r, g) in enumerate(choices):
        lo = losses[k] if losses else dict(A2=1.0, A4=1.0, A6=1.1, A17=1.2)
        folds.append(dict(fold=k, task="reg", outer_n=10, outer_losses=lo, rule=dict(R=r, G=g)))
    (run / "sealed" / "1").mkdir(parents=True)
    (run / "sealed" / "1" / "w3.json").write_text(json.dumps(dict(folds=folds)), encoding="utf-8")
    return run


def test_ta7_intersection_union_and_structural_zeros(tmp_path):
    """TA7: the intersection-union p is the max; structural zeros come from the stored choices, not from float equality."""
    r = A.p_h4c([-1] * 8, [-1] * 6 + [1, 1])
    assert r["p"] == max(A.p_sign_less([-1] * 8)["p"], A.p_sign_less([-1] * 6 + [1, 1])["p"]) and r["n_4c"] == 8
    assert A.p_h4c([-1, np.nan, -1], [-1, -1, np.nan])["n_4c"] == 1
    tv = A.table_values(1, _w3_dir(tmp_path / "a", [("A2", "A4")] * 5))
    assert tv["zero_A2"] and tv["d_A2"] == 0.0 and not tv["zero_G"]
    tv = A.table_values(1, _w3_dir(tmp_path / "b", [("A4", "A4")] + [("A2", "A4")] * 4))
    assert not tv["zero_A2"] and not tv["zero_G"] and tv["d_A2"] == 0.0     # equal losses: 0 by arithmetic, not a structural zero
    tv = A.table_values(1, _w3_dir(tmp_path / "c", [("A6", "A6")] * 5))
    assert tv["zero_G"] and tv["d_G"] == 0.0 and tv["usable"]["H4"] and not tv["usable"]["H1"]


def test_ta8_attainability():
    """TA8: m = 6 NOT EVALUABLE; m = 7 attainable at 0.0125; n_4c = 7 at 0.00625 NOT ATTAINABLE; testable when H4a was rejected at 1/3."""
    assert A.class_primary([0.1] * 6, 0.05, False, 6, 6) == A.NE
    assert A.attainable(7, 0.0125) and not A.attainable(6, 0.0125)
    assert not A.attainable(7, 0.00625) and A.attainable(8, 0.00625)
    cls, _ = A.class_h4c(7, A.B1, True, False, 0.125, False, [-1] * 7, [-1] * 7)
    assert cls == A.NA
    assert A.attainable(7, T * 0.5 * C.ALPHA_C3)
    cls, _ = A.class_h4c(7, A.B1, True, False, T * 0.5, False, [1] * 7, [1] * 7)
    assert cls == A.NSB


def test_ta9_classes_reachable():
    """TA9: every class of 6.6 is reachable, first-match order, rejected but INCONCLUSIVE, share denominators with zeros, and K = 7 with
    one zero gives NOT EVALUABLE."""
    hi = [0.2] * 10
    assert A.class_primary(hi, 0.05, True, 10, 10) == A.SUP
    assert A.class_primary([0.0] * 10, 0.05, False, 10, 10) == A.REF
    mixed = [0.2] * 6 + [0.0] * 4                    # 60 % above: not more than 60 %
    assert A.class_primary(mixed, 0.05, True, 10, 10) == A.INC
    assert A.class_primary([0.2] * 7 + [0.05] * 5, 0.05, True, 7, 12) == A.INC   # values at the bar stay in the denominator: 7/12
    x = [0.2] * 6 + [0.05]
    r = A.p_primary(x, 0.05, "greater")
    assert r["m"] == 6 and A.class_primary(x, 0.05, True, r["m"], len(x)) == A.NE
    assert A.above60(7, 11) and not A.above60(6, 10) and A.atmost40(4, 10) and not A.atmost40(5, 11)
    lo = [0.0] * 10
    assert A.class_h4(lo, {"H4b", "H4a"}, 10, 10, 0.0125, 10) == (A.B1, "")
    assert A.class_h4(lo, {"H4b"}, 10, 10, 0.0125, 10) == (A.B2, "1 % not shown")
    assert A.class_h4(lo, {"H4b"}, 10, 6, None, 10) == (A.B2, "1 % NOT EVALUABLE")
    assert A.class_h4(lo, {"H4b"}, 10, 7, 0.00625, 10) == (A.B2, "1 % NOT ATTAINABLE")
    assert A.class_h4(lo, set(), 10, 10, None, 10) == (A.NS2, "")
    assert A.class_h4(lo, set(), 6, 6, None, 10)[0] == A.NE
    assert A.class_h4c(6, A.B1, True, False, 0.5, False, [], [])[0] == A.NE
    assert A.class_h4c(8, A.B1, True, False, 0.5, True, [], [])[0] == A.BEATS


def test_ta10_below1_implies_below2_share_and_wording():
    """TA10: BELOW 1 % implies the BELOW 2 % share condition; NOT SHOWN wording when more than 40 % exceed 2 %."""
    rng = np.random.default_rng(10)
    for _ in range(300):
        r = rng.normal(0.01, 0.01, 12)
        c, _ = A.class_h4(r, {"H4b", "H4a"}, 12, 12, 0.0125, 12)
        if c == A.B1:
            assert A.atmost40(A._n_above(r, C.BAR_4B), 12)
    r = [0.05] * 5 + [0.0] * 7
    assert A.class_h4(r, {"H4b"}, 12, 12, 0.0125, 12) == (A.NS2, "pseudo-median below 2 %, more than 40 % of tables above 2 %")


def test_ta11_h4c_not_tested_and_not_evaluable():
    """TA11: H-C3.4c NOT TESTED when H4a is not rejected and NOT EVALUABLE when H4b is."""
    assert A.class_h4c(10, A.B2, False, False, 0.0, False, [-1] * 10, [-1] * 10)[0] == A.NT
    assert A.class_h4c(10, A.NE, False, False, 0.0, False, [-1] * 10, [-1] * 10)[0] == A.NE
    assert A.class_h4c(10, A.B2, False, True, 0.0, False, [-1] * 10, [-1] * 10)[0] == A.NE


def test_ta12_bounds_at_final_level():
    """TA12: one-sided bounds at the final level (level at rejection, or final weight x alpha); two-sided only for weight 0."""
    x = np.linspace(0.0, 0.3, 12)
    g = A.graphical_holm(_p(H1=1e-6))
    t = A.final_level("H1", g)
    assert t == 0.0125
    b = A.bounds(x, t, "greater")
    assert b["one_sided"]["bound"] == SE.hl_interval(x, 1 - 2 * t)["lo"] and b["two_sided_95"]["lo"] == SE.hl_interval(x, 0.95)["lo"]
    assert abs(A.final_level("H2", g) - (0.25 + 0.25 / 3) * 0.05) < 1e-15
    assert A.final_level("H4a", g) is None
    b = A.bounds(x, A.final_level("H4a", g), "less")
    assert b["one_sided"] is None and b["two_sided_95"]["m"] == 12


def test_ta13_joint_rows_additive():
    """TA13: joint rows are additive; the catch-all only when nothing matches."""
    cl = dict(H1=A.SUP, H2=A.SUP, H3=A.SUP, H4=A.B1, H4c=A.NT)
    rows = A.joint_rows(cl, dict(K=15, rejected=["H1", "H2", "H3", "H4b", "H4a"], s6_lower=0.01))
    assert rows == [A.JOINT[0], A.JOINT[3]]
    rows = A.joint_rows(dict(H1=A.REF, H2=A.REF, H3=A.REF, H4=A.NS2, H4c=A.NE), dict(K=9, rejected=[], s6_lower=-0.1))
    assert rows == [A.JOINT[5], A.JOINT[7], A.JOINT[9], A.JOINT[10]]
    assert A.joint_rows(dict(H1=A.INC, H2=A.SUP, H3=A.INC, H4=A.B2, H4c=A.NE), dict(K=15, rejected=[], s6_lower=0.2)) == [A.OTHER]
    assert A.joint_rows(dict(H1=A.INC, H2=A.INC, H3=A.INC, H4=A.B2, H4c=A.NE), dict(K=15, rejected=["H2"], s6_lower=0.2)) == [A.JOINT[8]]


def _copy_dry(tmp_path):
    root = tmp_path / "dry"
    shutil.copytree(DRY, root)
    return root


def _args(root, **kw):
    return SimpleNamespace(root=str(root), c3_dir=C.C3_DIR, run_dir="runs/C3-main", unattested=kw.get("unattested", False))


def _ots(root, a=None, b=None, margin=10_000):
    """Rewrite C3_OTS_RECORD.md of a fixture copy; the stage-B block time is `margin` seconds before the round used."""
    draw = json.loads((root / C.C3_DIR / "C3_DRAW_LOG.json").read_text(encoding="utf-8"))
    rec = dict(A=a if a is not None else dict(verified=True, block_height=1, block_time=draw["round_used_time"] - 3 * 86400),
               B=b if b is not None else dict(verified=True, block_height=2, block_time=draw["round_used_time"] - margin))
    rec = {k: v for k, v in rec.items() if v}
    (root / C.C3_DIR / "C3_OTS_RECORD.md").write_text("```json\n" + json.dumps(rec) + "\n```\n", encoding="utf-8")


def test_ta14_preflight_refusals(tmp_path):
    """TA14: preflight refuses on a missing table, an unrecorded hash mismatch, an unattested stage without the flag, and a sealed file that does
    not re-hash; failed verifications and a stage-B margin below OTS_MARGIN_S set the not-externally-attested flags instead."""
    root = _copy_dry(tmp_path)
    m = A.preflight(_args(root))
    assert not (m["stageA_not_externally_attested"] or m["stageB_not_externally_attested"] or m["commitment_void"] or m["unattested"])
    assert m["stage_a_sha256"] and m["stage_b_sha256"] and m["K_pass"] == len(m["run_set"]) and not m["analysis_exploratory"]
    cp = root / "runs/C3-main/COMPLETE.json"
    js = json.loads(cp.read_text(encoding="utf-8"))
    del js["tables"]["9001"]
    cp.write_text(json.dumps(js), encoding="utf-8")
    with pytest.raises(A.Refusal) as e:
        A.preflight(_args(root))
    assert e.value.code == 2
    root = _copy_dry(tmp_path / "b")
    with open(root / C.C3_DIR / "C3_SIGNS.csv", "a", encoding="utf-8") as f:
        f.write("tamper\n")
    with pytest.raises(A.Refusal) as e:
        A.preflight(_args(root))
    assert e.value.code == 2
    root = _copy_dry(tmp_path / "s")
    with open(root / "runs/C3-main/sealed/9001/w3.json", "a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(A.Refusal) as e:
        A.preflight(_args(root))
    assert e.value.code == 2
    root = _copy_dry(tmp_path / "c")
    (root / C.C3_DIR / "C3_OTS_RECORD.md").unlink()
    with pytest.raises(A.Refusal):
        A.preflight(_args(root))
    m = A.preflight(_args(root, unattested=True))
    assert m["stageA_not_externally_attested"] and m["stageB_not_externally_attested"] and m["unattested"]
    root = _copy_dry(tmp_path / "e")
    _ots(root, b={})                                             # an entry for stage A only: stage B missing
    with pytest.raises(A.Refusal):
        A.preflight(_args(root))
    root = _copy_dry(tmp_path / "d")
    _ots(root, margin=C.OTS_MARGIN_S - 1)
    m = A.preflight(_args(root))
    assert m["stageB_not_externally_attested"] and not m["stageA_not_externally_attested"] and not m["unattested"]
    root = _copy_dry(tmp_path / "f")
    _ots(root, margin=C.OTS_MARGIN_S)
    assert not A.preflight(_args(root))["stageB_not_externally_attested"]
    root = _copy_dry(tmp_path / "g")
    _ots(root, a=dict(verified=False, block_time=0))
    m = A.preflight(_args(root))
    assert m["stageA_not_externally_attested"] and not m["stageB_not_externally_attested"]


def test_ta15_main_constants_unchanged(tmp_path):
    """TA15: analysis/revamp/main/constants.py is unchanged by a fixture run and still equals its latest freeze entry."""
    before = A.md5_file(ROOT / C.MAIN_CONSTANTS)
    A.analyze(_args(_copy_dry(tmp_path)))
    assert A.md5_file(ROOT / C.MAIN_CONSTANTS) == before
    assert A.freeze_md5_ok(C.MAIN_CONSTANTS)[0]


def _curves(rng, rows=30, ng=11, sign=1):
    x = np.sort(rng.normal(size=(rows, ng)), axis=1)
    F = 1 / (1 + np.exp(-sign * x)) + 0.08 * rng.normal(size=(rows, ng))
    return x, np.clip(F, 0.01, 0.99)


def test_ta16_label_flip_neutrality():
    """TA16: flipping the labels (y -> 1 - y, F -> 1 - F, sign -> -sign) leaves VPR identical and DFR identical when no output equals c."""
    rng = np.random.default_rng(16)
    folds, flipped = [], []
    for _ in range(5):
        x, F = _curves(rng)
        ytr = (rng.random(80) < 0.37).astype(float)
        y = (rng.random(30) < 0.4).astype(float)
        folds.append(dict(x=x, F=F, own=np.full(30, -1), y=y, ytrain=ytr))
        flipped.append(dict(x=x, F=1 - F, own=np.full(30, -1), y=1 - y, ytrain=1 - ytr))
    a = A.feature_values(folds, 1, "clf", None)
    b = A.feature_values(flipped, -1, "clf", None)
    assert a["vpr"] == b["vpr"] and a["pairs"] == b["pairs"]
    assert a["dfr"] == b["dfr"] and a["rows"] == b["rows"]


def test_ta17_even_count_median():
    """TA17: the table value over an even number of features is the mean of the middle two."""
    assert A._median([0.4, 0.1, 0.3, 0.2]) == 0.25
    assert A._median([0.1, np.nan, 0.3]) == 0.2


def test_ta18_routes():
    """TA18: the routes of Section 3 on three hand-made fixtures."""
    s5 = dict(est=0.01, one_sided_lo95=0.002)
    r = A.routes(dict(H1=A.INC, H2=A.SUP, H3=A.SUP, H4=A.B2), 12, s5)
    assert r["E1"] and not r["E2"] and not r["Codex"]
    r = A.routes(dict(H1=A.SUP, H2=A.SUP, H3=A.SUP, H4=A.B1), 12, s5)
    assert r["E1"] and r["E2"] and r["Codex"]
    r = A.routes(dict(H1=A.SUP, H2=A.REF, H3=A.SUP, H4=A.B2), 11, dict(est=0.004, one_sided_lo95=0.001))
    assert not r["E1"] and not r["E2"] and r["Codex"]


def test_ta19_scan_text(tmp_path):
    """TA19: scan_text finds each pattern (R3 recommendation near 'rule', R20 a bare 2 % in a C-3 context, R2 a summary file without the
    cross-family sentence) and passes a clean file."""
    (tmp_path / "results.tex").write_text(
        "The selection rule is cheap. We recommend it for practitioners.\n"
        "In C-3 the regret of the rule stayed below 2\\% on most tables. The next sentence says nothing.\n", encoding="utf-8")
    (tmp_path / "abstract.tex").write_text("C-3 is a registered extension.\n", encoding="utf-8")
    (tmp_path / "clean.tex").write_text(
        "In C-3 the regret stayed below 2\\%, " + C.CONVENTION_WORDING + ". Nothing else.\n", encoding="utf-8")
    hits = A.scan_text(tmp_path)
    got = {(h["rule"], h["file"]) for h in hits}
    assert ("R3", "results.tex") in got and ("R20", "results.tex") in got and ("R2", "abstract.tex") in got
    assert not any(h["file"] == "clean.tex" for h in hits)
    (tmp_path / "abstract.tex").write_text("C-3. " + C.CROSS_FAMILY_SENTENCE + "\n", encoding="utf-8")
    assert not any(h["rule"] == "R2" for h in A.scan_text(tmp_path))


def test_ta20_dry_run_byte_identical(tmp_path):
    """TA20: end to end on a copy of the dry-run fixtures reproduces runs/C3-dryrun/dryrun_output.json byte for byte (open_sealed appends to
    SEALED_ACCESS.jsonl, so the committed fixtures are never the analysed copy)."""
    out = A.analyze(_args(_copy_dry(tmp_path)))
    assert A.canon(out) == (ROOT / "runs" / "C3-dryrun" / "dryrun_output.json").read_bytes()


def test_ta27_meta_fields(tmp_path):
    """TA27: meta carries both stage digests, T_B, R*, the round used and fallback flag, K_pass, K, the run set, the flags, the amendment
    fields, code_state per table, analysis_exploratory, sealed_access_warnings and chain_late_inserts."""
    root = _copy_dry(tmp_path)
    m = A.analyze(_args(root))["meta"]
    for k in ("stage_a_sha256", "stage_b_sha256", "T_B", "R_star", "round_used", "round_used_is_fallback", "K_pass", "K", "run_set", "commitment_void",
              "stageA_not_externally_attested", "stageB_not_externally_attested", "amended_run_code", "run_code_amendments", "code_state",
              "analysis_exploratory", "sealed_access_warnings", "chain_late_inserts"):
        assert k in m, k
    assert m["K"] == m["K_pass"] == len(m["run_set"]) and m["round_used_is_fallback"] is False
    assert m["code_state"]["9003"] == ["A", "AM1"] and m["code_state"]["9001"] == ["A"]
    assert m["amended_run_code"] == 0 and m["run_code_amendments"] == [] and m["sealed_access_warnings"] == [] and m["chain_late_inserts"] == []
    acc = (root / "runs/C3-main/SEALED_ACCESS.jsonl").read_text(encoding="utf-8").splitlines()
    assert acc and all(json.loads(x)["purpose"] == "analysis" and json.loads(x)["who"] == "analyze_c3" for x in acc)


def _void(root, **e):
    p = root / C.VOID_LOG
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(e, sort_keys=True) + "\n")


def _amended_root(tmp_path, **kw):
    """A fixture copy whose stage-A manifest lists the run code, with amendment 1 of run_c3.py applied (see test_c3_draw helpers)."""
    import c3_draw as D
    import test_c3_draw as T
    root = _copy_dry(tmp_path)
    ledger = root / C.LEDGER
    ledger.parent.mkdir(parents=True, exist_ok=True)
    T._append(ledger, {"c3_label": "C3-STAGE-A"})
    run_c3 = C.RUN_CODE[0]
    for f in C.RUN_CODE:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(f"# {f} stage A\n".encode())
    for mf in (C.MANIFEST_A, C.MANIFEST_B):
        (root / mf).unlink()
    D.write_manifest(["research/revamp/c3/C3_SIGNS.csv", "research/revamp/c3/C3_FRAMES.csv", *C.RUN_CODE], root, C.MANIFEST_A)
    D.write_manifest([C.MANIFEST_A, "research/revamp/c3/C3_SIGN_SUMMARY.json"], root, C.MANIFEST_B)
    T._amend(root, ledger, 1, run_c3, f"# {run_c3} stage A\n", "# run v2\n", **kw)
    return root


def test_ta28_amendment_acceptance(tmp_path):
    """TA28: an accepted run-code amendment sets amended_run_code and run_code_amendments, not commitment_void; a broken chain, a missing
    countersignature, a countersignature by the fixer, a missing ledger row or receipts all fail as an unrecorded mismatch (exit 2); the same
    mismatch recorded in C3_VOID_LOG.jsonl sets commitment_void; an unrecorded change of a file outside RUN_CODE exits 2."""
    m = A.preflight(_args(_amended_root(tmp_path / "ok")))
    assert m["amended_run_code"] == 1 and m["run_code_amendments"] == [1] and not m["commitment_void"]
    for name, kw in (("chain", dict(old_sha="0" * 64)), ("nocs", dict(countersign="")), ("self", dict(countersign="S1")),
                     ("norow", dict(row=False)), ("noreceipts", dict(receipts=False)), ("oneCal", dict(ok_calendars=1))):
        root = _amended_root(tmp_path / name, **kw)
        with pytest.raises(A.Refusal) as e:
            A.preflight(_args(root))
        assert e.value.code == 2, name
        _void(root, utc="2026-12-10T00:00:00.000000Z", kind="stage_a_item", path=C.RUN_CODE[0])
        assert A.preflight(_args(root))["commitment_void"], name
    root = _amended_root(tmp_path / "other")
    (root / "research/revamp/c3/C3_SIGNS.csv").write_bytes(b"changed\n")
    with pytest.raises(A.Refusal) as e:
        A.preflight(_args(root))
    assert e.value.code == 2
    root = _amended_root(tmp_path / "late")
    (root / C.RUN_CODE[1]).write_bytes(b"# changed without amendment\n")
    with pytest.raises(A.Refusal):
        A.preflight(_args(root))


def test_ta29_exploratory_flags(tmp_path):
    """TA29: kind analysis_after_outcomes sets analysis_exploratory and commitment_void; a recorded change of analyze_c3.py or a test file
    later than the first identity or analysis read does too (a read with purpose identity counts as opened); one before it, or with no read, not."""
    root = _copy_dry(tmp_path / "a")
    _void(root, utc="2026-12-10T00:00:00.000000Z", kind="analysis_after_outcomes")
    m = A.preflight(_args(root))
    assert m["analysis_exploratory"] and m["commitment_void"]
    acc = lambda r, purpose, utc: (r / "runs/C3-main/SEALED_ACCESS.jsonl").write_text(
        json.dumps(dict(utc=utc, who="x", purpose=purpose, path="runs/C3-main/sealed/9001/w3.json", pid=1)) + "\n", encoding="utf-8")
    for tag, purpose, void_utc, expect in (("late_identity", "identity", "2026-12-10T00:00:00.000000Z", True),
                                           ("late_analysis", "analysis", "2026-12-10T00:00:00.000000Z", True),
                                           ("early", "identity", "2026-01-01T00:00:00.000000Z", False),
                                           ("resume_only", "resume", "2026-12-10T00:00:00.000000Z", False)):
        root = _copy_dry(tmp_path / tag)
        acc(root, purpose, "2026-06-01T00:00:00.000000Z")
        _void(root, utc=void_utc, kind="code_change", path="analysis/revamp/c3/tests/test_x.py")
        m = A.preflight(_args(root))
        assert m["analysis_exploratory"] is expect and m["commitment_void"], tag
    # F4 (statistician code check D1): with no sealed read, a change of the analysis code later than COMPLETE.json sets the flag; one
    # earlier than COMPLETE.json does not (COMPLETE.json's utc set explicitly, so the test does not depend on the file's mtime)
    for tag, void_utc, expect in (("noread_late", "2026-12-10T00:00:00.000000Z", True), ("noread_early", "2026-06-01T00:00:00.000000Z", False)):
        root = _copy_dry(tmp_path / tag)
        cpath = root / "runs/C3-main/COMPLETE.json"
        cpath.write_text(json.dumps(dict(json.loads(cpath.read_text(encoding="utf-8")), utc="2026-07-01T00:00:00.000000Z")), encoding="utf-8")
        _void(root, utc=void_utc, kind="code_change", path="analysis/revamp/c3/analyze_c3.py")
        m = A.preflight(_args(root))
        assert m["analysis_exploratory"] is expect and m["commitment_void"], tag


def test_ta30_sealed_access_warnings_and_spy(tmp_path, monkeypatch):
    """TA30: an access entry before COMPLETE.json with a purpose other than resume, identity or retire goes to sealed_access_warnings; entries
    with those purposes do not; every sealed file is opened through c3_seal.open_sealed (spy), never directly."""
    import c3_seal as S
    root = _copy_dry(tmp_path)
    cp = json.loads((root / "runs/C3-main/COMPLETE.json").read_text(encoding="utf-8"))
    (root / "runs/C3-main/COMPLETE.json").write_text(json.dumps(dict(cp, utc="2026-07-01T00:00:00.000000Z")), encoding="utf-8")
    ent = lambda purpose, utc: json.dumps(dict(utc=utc, who="x", purpose=purpose, path="runs/C3-main/sealed/9001/w3.json", pid=1))
    (root / "runs/C3-main/SEALED_ACCESS.jsonl").write_text("\n".join([ent("resume", "2026-06-01T00:00:00.000000Z"), ent("identity", "2026-06-02T00:00:00.000000Z"),
                                                                       ent("retire", "2026-06-03T00:00:00.000000Z"), ent("analysis", "2026-06-04T00:00:00.000000Z"),
                                                                       ent("analysis", "2026-08-01T00:00:00.000000Z")]) + "\n", encoding="utf-8")
    w = A.preflight(_args(root))["sealed_access_warnings"]
    assert [e["purpose"] for e in w] == ["analysis"] and w[0]["utc"].startswith("2026-06-04")
    root = _copy_dry(tmp_path / "spy")
    seen, real = [], S.open_sealed
    monkeypatch.setattr(S, "open_sealed", lambda rel, who, purpose: (seen.append((rel, who, purpose)), real(rel, who, purpose))[1])
    A.analyze(_args(root))
    assert seen and all(p == "analysis" and who == "analyze_c3" and rel.startswith("runs/C3-main/") for rel, who, p in seen)
    assert {Path(r).name for r, _, _ in seen} >= {"w3.json", "w1_curves.npz", "9001.json"}
    log = [json.loads(x) for x in (root / "runs/C3-main/SEALED_ACCESS.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(log) == len(seen)


def test_ta31_decimal_ties_and_zeros_rounded():
    """Statistician code check D2: decimal ties and zeros of x - bar are detected after rounding to DIFF_DECIMALS (12) places, not on float
    differences. Against the bar 0.1, the pairs (0.08, 0.12), (0.04, 0.16) and (0.05, 0.15) are decimal ties whose float distances differ
    by an ulp (for example 0.020000000000000004 and 0.01999999999999999), so they must share midranks; 0.1 + 0.2 against 0.3 is a zero."""
    import stats_exact as SE
    assert C.DIFF_DECIMALS == 12
    x = [0.08, 0.12, 0.04, 0.16, 0.05, 0.15, 0.13, 0.17, 0.1]
    d_float = np.asarray(x) - 0.1
    assert len({abs(v) for v in d_float}) > len({round(abs(v), 12) for v in d_float})      # the float differences split decimal ties
    exact = np.asarray([round(v - 0.1, 12) for v in x])                                     # decimal-exact differences, ties intact
    want = SE.signed_rank_exact(exact, "greater", null=0.0)
    unrounded = SE.signed_rank_exact(np.asarray(x), "greater", null=0.1)
    got = A.p_primary(x, 0.1, "greater")
    assert got["p"] == want["p"] and got["m"] == want["m"] == 8 and got["n_dropped"] == 1
    assert unrounded["p"] != want["p"]                                                       # the defect the rounding removes
    # a value equal to the bar only up to float error is a zero (dropped); NaN is still dropped (not counted in n_dropped)
    got2 = A.p_primary([0.1 + 0.2, 0.37, 0.23, float("nan"), 0.38, 0.39, 0.36, 0.22, 0.41], 0.3, "less")
    assert got2["n_dropped"] == 1 and got2["m"] == 7

"""AM-13 tests for report_e1_logit.py (logit-scale E1 sensitivity). Synthetic curves with hand values; one test reads the real overlay and frozen runs when present.
Works staged (research/revamp/design/am13_staging/tests) and applied (analysis/revamp/main/tests)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file())
sys.path.insert(0, str(ROOT / "analysis" / "revamp" / "main"))
sys.path.insert(0, str(HERE.parent))

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import report_e1_logit as R  # noqa: E402
from endpoints import curve_vpr  # noqa: E402

X7 = np.arange(7, dtype=float)[None, :]


def test_to_scale_identity_and_clip():
    F = np.array([0.0, 1e-4, 0.5, 1 - 1e-4, 1.0, np.nan])
    assert np.array_equal(R.to_scale(F, "prob"), F, equal_nan=True)
    z = R.to_scale(F, "logit")
    assert z[2] == 0.0
    assert z[0] == z[1] == pytest.approx(np.log(1e-4 / (1 - 1e-4)))        # clip at CLF_CLIP: 0 and 1e-4 coincide, finite
    assert z[3] == z[4] == pytest.approx(-z[0])
    assert np.isnan(z[5])
    assert K.CLF_CLIP == 1e-4


def test_prob_scale_is_curve_vpr_unchanged():
    F = np.array([[0.1, 0.2, 0.3, 0.25, 0.4, 0.5, 0.6]])
    m = curve_vpr(X7, F, 1, K.E1_TOLERANCE, flat_abs_floor=1e-6)
    assert R.fold_counts(X7, F, 1, K.E1_TOLERANCE, 1e-6, "prob") == (m["pairs"], m["viol_pairs"], m["n_flat"], m["n_excl"]) == (6, 1, 0, 0)


def test_monotone_transform_keeps_a_clear_violation():
    # hand: range 0.5, tol 5e-4, dip 0.05 -> 1 of 6 pairs on both scales (logit is increasing, so the sign of every difference is kept; only the tolerance can differ)
    F = np.array([[0.1, 0.2, 0.3, 0.25, 0.4, 0.5, 0.6]])
    assert R.fold_counts(X7, F, 1, K.E1_TOLERANCE, None, "logit")[:2] == (6, 1)


def test_tolerance_is_relative_to_the_range_on_the_logit_scale():
    # hand: probability range 0.899 -> tol 8.99e-4; dip 1e-4 (0.003 -> 0.0029) is below it: VPR 0.
    # logit range logit(0.9) - logit(0.001) = 9.104 -> tol 9.1e-3; the dip is 0.0339 on the logit scale: 1 of 6 pairs. Scale-dependent by construction.
    F = np.array([[1e-3, 2e-3, 3e-3, 2.9e-3, 4e-3, 0.5, 0.9]])
    assert R.fold_counts(X7, F, 1, K.E1_TOLERANCE, None, "prob")[:2] == (6, 0)
    p, v, _, _ = R.fold_counts(X7, F, 1, K.E1_TOLERANCE, None, "logit")
    assert (p, v) == (6, 1)
    z = R.to_scale(F, "logit")
    assert (z.max() - z.min()) == pytest.approx(9.1040, abs=1e-3)
    assert z[0, 2] - z[0, 3] == pytest.approx(0.0339, abs=1e-3)


def test_flat_rows_are_the_probability_scale_set():
    # a row whose probability range is 6e-9 (< 100 x floor 1e-6) is flat on the probability scale and is REMOVED on the logit scale too, even though its logit range is not small
    F = np.array([[1e-4 + 1e-9 * np.arange(7)[::-1][i] for i in range(7)], [0.1, 0.2, 0.3, 0.25, 0.4, 0.5, 0.6]])
    x = np.vstack([X7, X7])
    assert R.keep_rows(x, F, 1e-6).tolist() == [False, True]
    pr = R.fold_counts(x, F, 1, K.E1_TOLERANCE, 1e-6, "prob")
    lg = R.fold_counts(x, F, 1, K.E1_TOLERANCE, 1e-6, "logit")
    assert pr[:2] == (6, 1) and lg[:2] == (6, 1)            # only the second row counts, on both scales
    assert pr[2] == 1 and lg[2] == 1                          # the flat row is counted as flat on both
    assert R.keep_rows(x, F, None).all()


def write_curves(run, table, arm, item, seed, feat, folds):
    z = {}
    for f, (xg, F) in enumerate(folds):
        z[f"{arm}__{feat}__f{f}__x"] = xg
        z[f"{arm}__{feat}__f{f}__f"] = F
    p = Path(run) / "results"
    p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / f"{table}__s{seed}__{item}.curves.npz", **z)


def test_vpr_from_curves_scale_prob_equals_analyze_main_and_logit_pools_like_it(tmp_path):
    AM.SIGNS[("T", "f")] = 1
    F1 = np.array([[0.1, 0.2, 0.3, 0.25, 0.4, 0.5, 0.6]])       # 1 violation of 6 on both scales
    F2 = np.array([[1e-3, 2e-3, 3e-3, 2.9e-3, 4e-3, 0.5, 0.9]])  # 0 of 6 on prob, 1 of 6 on logit
    for sd in (0, 1, 2):
        write_curves(tmp_path, "T", "A1", "tfm_grid", sd, "f", [(X7, F1), (X7, F2)])
    p, _ = R.vpr_from_curves_scale(tmp_path, "T", "A1", K.E1_TOLERANCE, None, "prob")
    assert p == AM.vpr_from_curves(tmp_path, "T", "A1", K.E1_TOLERANCE, None) == pytest.approx(1 / 12)
    l, c = R.vpr_from_curves_scale(tmp_path, "T", "A1", K.E1_TOLERANCE, None, "logit")
    assert l == pytest.approx(2 / 12) and c["pairs"] == 36 and c["viol"] == 6
    assert R.vpr_from_curves_scale(tmp_path, "T", "A3", K.E1_TOLERANCE, None, "logit")[0] is None      # no A3 curves file


def test_logit_tables_regression_unchanged_and_missing_curves_dropped(tmp_path):
    AM.SIGNS[("C", "f")] = 1
    for sd in (0, 1, 2):
        write_curves(tmp_path, "C", "A1", "tfm_grid", sd, "f", [(X7, np.array([[1e-3, 2e-3, 3e-3, 2.9e-3, 4e-3, 0.5, 0.9]]))])
    tasks = {"C": "clf", "R": "reg", "M": "clf"}
    h1, a3 = {"C": 0.0, "R": 0.3, "M": 0.4}, {"C": 0.1, "R": 0.2, "M": 0.1}
    lt = R.logit_tables(tmp_path, ["C", "R", "M"], tasks, h1, a3, {})
    assert lt["H1"] == {"C": pytest.approx(1 / 6), "R": 0.3}                        # R (regression) = primary value; C recomputed; M has no curves
    assert lt["A3"] == {"R": 0.2}                                                   # no A3 curves for C and M
    assert [d["table"] for d in lt["dH1"]] == ["M"] and {d["table"] for d in lt["dA3"]} == {"C", "M"}
    assert lt["info"][("R", "A1")]["scale"].startswith("unchanged")


def test_prob_self_check_passes_and_fails():
    from report_e1_sens import estimate_h1, estimate_h1c
    h1 = {f"t{i}": 0.1 * i for i in range(1, 7)}
    a3 = {t: 0.0 for t in h1}
    e1, ec = estimate_h1(h1), estimate_h1c(h1, a3)[0]
    prim = {"H1": dict(est=e1), "H1c": dict(est=ec)}
    assert R.prob_self_check(h1, a3, prim)["ok"]
    bad = {"H1": dict(est=dict(e1, est=e1["est"] + 1e-6)), "H1c": dict(est=ec)}
    with pytest.raises(SystemExit):
        R.prob_self_check(h1, a3, bad)


def test_scale_words_replace_grid_wording():
    h = dict(attribution="grid", reading="does not hold (grid-dependent)")
    assert R._scale_words(h) == dict(attribution="scale", reading="does not hold (scale-dependent)")
    h = dict(attribution="grid and table set", reading="class differs; class change not attributable to the grid alone: x")
    assert R._scale_words(h)["attribution"] == "scale and table set" and "the scale alone" in R._scale_words(h)["reading"]


def test_check_out_refuses_c02_main_inputs_and_existing(tmp_path):
    run = tmp_path / "runA"
    run.mkdir()
    with pytest.raises(SystemExit):
        R.check_out(run / "x", [run])
    with pytest.raises(SystemExit):
        R.check_out(tmp_path / "C02-main" / "x", [run])
    out = tmp_path / "o"
    out.mkdir()
    (out / "e1_logit.json").write_text("{}")
    with pytest.raises(SystemExit):
        R.check_out(out, [run])
    assert R.check_out(tmp_path / "new", [run]) == (tmp_path / "new").resolve()


REAL = [ROOT / "runs" / "C02-am11-overlay", ROOT / "runs" / "C02-main"]


@pytest.mark.skipif(not all((r / "analysis.json").is_file() for r in REAL), reason="real runs absent")
def test_real_runs_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "logit"
    assert R.main(["--runs", *map(str, REAL), "--out", str(out), "--root", str(ROOT)]) == 0
    js = json.loads((out / "e1_logit.json").read_text(encoding="utf-8"))
    ov = js["runs"]["overlay (corrected, citable)"]
    assert ov["prob_self_check"]["ok"] and ov["sensitivity"]["H1"]["est"]["m"] == ov["primary"]["H1"]["est"]["m"] == 13
    assert set(ov["regression_tables"]) == {"196", "44972", "UCI-304"}
    for r in js["runs"].values():                      # regression tables are unchanged by definition
        for k, v in r["table_info"].items():
            if v["task"] == "reg":
                assert v["prob"] == v["logit"]
    assert "H1" in (out / "E1_LOGIT.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("pc,sc,mc,attr", [("A", "A", "A", "none (holds)"), ("A", "B", "A", "scale"), ("A", "B", "B", "table set"), ("A", "B", "C", "scale and table set")])
def test_scale_words_on_real_holds_never_print_grid_for_h1_and_h1c(pc, sc, mc, attr):
    # R3 of STAT_AM13_READING_S27: every case of AM-12 holds() (none, grid, table set, fourth case), for H1 AND H1c, read through _scale_words: "scale", never "grid"
    from report_e1_sens import holds
    prim = {h: dict(word_noholm=pc, est=dict(m=13)) for h in ("H1", "H1c")}
    sens = {h: dict(est=dict(word=sc, m=13)) for h in ("H1", "H1c")}
    matched = {h: dict(est=dict(word=mc)) for h in ("H1", "H1c")}
    out = {h: R._scale_words(v) for h, v in holds(prim, sens, matched).items()}
    for h in ("H1", "H1c"):
        assert "grid" not in out[h]["attribution"] and "grid" not in out[h]["reading"], out[h]
        assert out[h]["attribution"] == attr or attr == "none (holds)"
    if attr == "scale":
        assert out["H1"]["reading"] == "does not hold (scale-dependent)" and out["H1c"]["reading"] == "class differs"
    if attr == "scale and table set":
        assert "not attributable to the scale alone" in out["H1"]["reading"] and "not attributable to the scale alone" in out["H1c"]["reading"]


def test_clip_counts_and_logit_info_fields(tmp_path):
    # R1: points beyond [1e-4, 1-1e-4] are counted (strictly beyond), over the kept rows, finite points only
    F = np.array([[1e-5, 1e-4, 0.2, 0.3, 0.4, 0.5, 1 - 1e-5], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, np.nan]])
    assert R.clip_counts(np.vstack([X7, X7]), F, None) == (13, 2)
    AM.SIGNS[("T", "f")] = 1
    for sd in (0, 1, 2):
        write_curves(tmp_path, "T", "A1", "tfm_grid", sd, "f", [(X7, F[:1]), (X7, np.linspace(0.1, 0.6, 7)[None, :])])
    v, c = R.vpr_from_curves_scale(tmp_path, "T", "A1", K.E1_TOLERANCE, None, "logit")
    assert (c["n_pts"], c["n_clip"]) == (42, 6)
    lt = R.logit_tables(tmp_path, ["T"], {"T": "clf"}, {"T": 0.0}, {"T": 0.0}, {})
    i = lt["info"][("T", "A1")]
    assert (i["n_points"], i["n_clipped"]) == (42, 6) and i["share_clipped"] == pytest.approx(6 / 42) and i["n_flat_removed"] == 0

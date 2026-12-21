"""Tests of analyze_secondary.py on synthetic result rows (no model, no data). Hand computations: HDI interaction and its Hodges-Lehmann estimate,
the F8 missing-arm drop, one-sided exact p of H2a at m = 3, price, mean rank, DV-TB2 tier-B exclusion, E7 summary, no verdict words."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("pandas")
import pandas as pd  # noqa: E402

import analyze_main as AM  # noqa: E402
import analyze_secondary as AS  # noqa: E402

COLS = ["table", "seed", "arm", "feature", "metric", "value"]
CFG = dict(tier_a={"D": ["t1"], "B": ["t2", "t3"]}, tier_b_ids=["44", "44992", "b1", "b2"], tier_b_order_seed=0, a17_unsupported_tables=[])
TABS = ["t1", "t2", "t3"]


def L(table, arm, seed, value):
    return dict(table=table, seed=seed, arm=arm, feature="", metric="loss", value=value)


def frame(rows):
    return pd.DataFrame(rows, columns=COLS)


def hl3(x):
    w = [(x[i] + x[j]) / 2 for i in range(len(x)) for j in range(i, len(x))]
    return float(np.median(w))


# log losses of (T1 = A22, T0 = A21, R1, R0) per table: I = (T1 - T0) - (R1 - R0) = 0.1, -0.4, 0.4
HDI_LOGS = {"t1": (0.3, 0.1, 0.2, 0.1), "t2": (0.2, 0.2, 0.5, 0.1), "t3": (0.5, 0.1, 0.1, 0.1)}


def hdi_rows(skip=None):
    rows = []
    for t, (t1, t0, r1, r0) in HDI_LOGS.items():
        for s in (0, 1, 2):
            for arm, x in (("A22", t1), ("A21", t0), ("R1", r1), ("R0", r0)):
                if skip == (t, arm, s):
                    continue
                rows.append(L(t, arm, s, math.exp(x)))
    return rows


def hdi_item(sec):
    return next(v for k, v in sec["items"].items() if k.startswith("HDI"))


def test_hdi_hand_computation():
    idx = AS.metric_index(frame(hdi_rows()), "loss")
    hdi = hdi_item(AS.block_factorial(idx, TABS))
    assert hdi["m"] == 3 and not hdi.get("dropped")
    assert hdi["values"] == pytest.approx({"t1": 0.1, "t2": -0.4, "t3": 0.4})
    assert hdi["est"] == pytest.approx(hl3([0.1, -0.4, 0.4]))   # by hand: sorted Walsh averages -0.4 -0.15 0 0.1 0.25 0.4, median 0.05
    assert hdi["est"] == pytest.approx(0.05)
    assert "p" not in hdi                                       # estimation only (s10.1)


def test_f8_missing_seed_drops_table_and_lists_it():
    idx = AS.metric_index(frame(hdi_rows(skip=("t3", "A21", 2))), "loss")
    hdi = hdi_item(AS.block_factorial(idx, TABS))
    assert hdi["m"] == 2 and set(hdi["values"]) == {"t1", "t2"}
    assert hdi["dropped"] == [dict(table="t3", arm="A21", seed=2)]
    assert hdi["est"] == pytest.approx((0.1 - 0.4) / 2)         # HL of two values is their mean


def test_nan_loss_is_missing():
    rows = [dict(r, value=float("nan")) if (r["table"], r["arm"], r["seed"]) == ("t2", "R1", 1) else r for r in hdi_rows()]
    idx = AS.metric_index(frame(rows), "loss")
    assert ("t2", "R1", 1) not in idx
    v, dropped, _ = AS.combo(idx, ["R1", "R0"], AS.log_ratio("R1", "R0"), TABS)
    assert set(v) == {"t1", "t3"} and dropped == [dict(table="t2", arm="R1", seed=1)]


def test_combo_agrees_with_analyze_main_loss_ratio():
    rng = np.random.RandomState(3)
    rows = []
    for t in TABS:
        for s in (0, 1, 2):
            rows += [L(t, "A5", s, 1 + rng.rand()), L(t, "A4", s, 1 + rng.rand())]
    df = frame(rows)
    ref, dropped = AM.table_loss_ratio(df, "A5", ["A4"], TABS)
    mine, d2, _ = AS.combo(AS.metric_index(df, "loss"), ["A5", "A4"], AS.log_ratio("A5", "A4"), TABS)
    assert dropped == [] and d2 == []
    assert mine == pytest.approx(ref)


def test_h2a_one_sided_exact_p_at_m3():
    rows = []
    for i, t in enumerate(TABS):
        for s in (0, 1, 2):
            rows += [L(t, "A5", s, 1.0), L(t, "A4", s, math.exp(0.01 * (i + 1)))]   # A5 lower on every table
    df = frame(rows)
    e = next(iter(AS.block_h2a(df, AS.metric_index(df, "loss"), TABS)["items"].values()))
    assert e["m"] == 3 and all(v < 0 for v in e["values"].values())
    assert e["p"] == pytest.approx(0.125)                       # 2^-3: all three signs negative
    assert e["cond_hl_lt_0_and_p_lt_0.05"] is False            # the smallest attainable p at m = 3 is above 0.05


def test_price_level_and_rank():
    rows = []
    for t, ratio in zip(TABS, (1.01, 1.03, 0.98)):
        for s in (0, 1, 2):
            rows += [L(t, "A1", s, 1.0), L(t, "A2", s, ratio)]
    sec = AS.block_price_level(AS.metric_index(frame(rows), "loss"), TABS)
    e = next(iter(sec["items"].values()))
    assert e["values"] == pytest.approx({"t1": 0.01, "t2": 0.03, "t3": -0.02})
    assert e["est"] == pytest.approx(hl3([0.01, 0.03, -0.02]))
    assert e["upper_le_0.01"] is False and e["lower_gt_0.02"] is False
    rk = AS.rank_family({"X": {"a": 0.1, "b": 0.3}, "Y": {"a": 0.2, "b": 0.0}, "Z": {"a": 0.3, "b": 0.5}})
    assert rk["m"] == 2
    assert rk["arms"]["X"] == dict(mean_rank=1.5, n_cheapest=1) and rk["arms"]["Y"] == dict(mean_rank=1.5, n_cheapest=1)
    assert rk["arms"]["Z"] == dict(mean_rank=3.0, n_cheapest=0)


def test_e7_summary_by_hand():
    rows = [dict(table="SIM", seed=0, arm="A1_n100", feature="x1", metric="vpr", value=v, repeat=r) for r, v in enumerate((0.1, 0.2, 0.3, 0.4))]
    e = AS.block_e7(rows)["items"]["E7"]["A1_n100"]
    assert e["repeats"] == 4 and e["mean"] == pytest.approx(0.25) and e["median"] == pytest.approx(0.25) and e["max"] == pytest.approx(0.4)
    assert AS.block_e7(None) is None


def test_clean_makes_valid_json():
    out = AS.clean({"a": float("nan"), "b": np.float64(1.5), "c": [np.int64(2), np.bool_(True)], 3: float("inf")})
    json.dumps(out, allow_nan=False)
    assert out["a"] is None and out["b"] == 1.5 and out["c"] == [2, True]


def test_full_compute_excludes_dv_tb2_tables_and_has_no_verdict_words():
    rows = list(hdi_rows())
    for t in TABS:
        for s in (0, 1, 2):
            rows += [L(t, "A1", s, 1.0), L(t, "A2", s, 1.02), L(t, "A4", s, 1.0), L(t, "A6", s, 1.0), L(t, "A17", s, 1.1)]
        rows.append(dict(table=t, seed=0, arm="A1", feature="f", metric="vpr", value=0.3))
        rows.append(dict(table=t, seed=0, arm="A3", feature="f", metric="vpr", value=0.1))
    for t in ("44", "44992", "b1", "b2"):    # tier B, seed 0; 44 and 44992 carry rows here to prove they are never read
        rows += [L(t, a, 0, v) for a, v in (("A1", 1.0), ("A2", 1.1), ("A4", 1.0), ("A6", 1.0), ("A17", 1.0))]
        rows += [dict(table=t, seed=0, arm="A1", feature="f", metric="vpr", value=0.4), dict(table=t, seed=0, arm="A3", feature="f", metric="vpr", value=0.2)]
    df = frame(rows)
    data = dict(H1={"t1": 0.3, "t2": 0.3, "t3": 0.3}, H1c={"t1": 0.2, "t2": 0.2, "t3": 0.2}, H2b={"t1": 0.01, "t2": -0.02, "t3": 0.0},
                k_of={"t1": 1, "t2": 2, "t3": 2})
    res = AS.clean(AS.compute(df, CFG, data, None, None, {"t1": "clf", "t2": "reg", "t3": "clf"}))
    assert set(res["tier_b_tables"]) == {"b1", "b2"} and res["tier_b_excluded"] == ["44", "44992"]
    tb = res["sections"][0]["items"]
    assert set(tb["H1-analogue VPR(A1), count above 0.05"]["values"]) == {"b1", "b2"}
    assert set(tb["H2b-analogue log(L_A2 / min(L_A4, L_A6, L_A17))"]["values"]) == {"b1", "b2"}
    text = json.dumps(res)
    for word in ("SUPPORT", "REFUTE", "INCONCLUSIVE", "favours"):
        assert word not in text
    md = AS.to_markdown(res)
    assert "Not implemented" in md and "E7 simulation summary" in md      # no SIM rows in this test: listed as not implemented


# ---------------------------------------------------------------------------------------------------------------------------------
# AM-10 additions: E7 parsing and the table_vpr seed subset (AM-11, D0029) on small synthetic fixtures, no model calls
# ---------------------------------------------------------------------------------------------------------------------------------
def e7_rows(arm, vprs, mass=None, loss=None, feature="x1"):
    rows = []
    for r, v in enumerate(vprs):
        rows.append(dict(table="SIM", seed=0, arm=arm, feature=feature, metric="vpr", value=v, fold=-1, repeat=r))
        if mass is not None:
            rows.append(dict(table="SIM", seed=0, arm=arm, feature=feature, metric="vpr_mass", value=mass[r], fold=-1, repeat=r))
        if loss is not None:
            rows.append(dict(table="SIM", seed=0, arm=arm, feature="", metric="loss", value=loss[r], fold=-1, repeat=r))
    return rows


def test_e7_arm_name_parsing():
    assert AS.e7_arm("A1_n100") == ("A1", 100) and AS.e7_arm("A3_n1000") == ("A3", 1000)
    assert AS.e7_arm("A1") is None and AS.e7_arm("A1_41") is None


def test_e7_by_model_and_n_with_mass_loss_and_ordering():
    rows = (e7_rows("A3_n1000", [0.0, 0.0], [0.0, 0.0], [1.0, 3.0]) + e7_rows("A1_n300", [0.2, 0.4], [0.01, 0.03], [2.0, 4.0])
            + e7_rows("A1_n100", [0.1, 0.3, 0.5], [0.1, 0.1, 0.1], [1.0, 1.0, 1.0]))
    items = AS.block_e7(rows, "f.json")["items"]["E7"]
    assert list(items) == ["A1_n100", "A1_n300", "A3_n1000"]                     # ordered by model, then n_train
    a = items["A1_n300"]
    assert a["model"] == "A1" and a["n_train"] == 300 and a["repeats"] == 2
    assert a["mean"] == pytest.approx(0.3) and a["mass_mean"] == pytest.approx(0.02) and a["loss_mean"] == pytest.approx(3.0)
    assert a["n_repeats_with_violation"] == 2 and items["A3_n1000"]["n_repeats_with_violation"] == 0
    assert a["repeats_expected"] == 20                                           # constants.E7_REPEATS; 2 repeats are flagged in the note
    assert "A1_n300" in AS.block_e7(rows)["note"] and AS.block_e7(rows, "f.json")["note"].endswith("Source file: f.json.")
    assert AS.block_e7(rows)["label"] == "exploratory"


def test_e7_nonfinite_rows_counted_not_imputed_and_same_repeat_rows_averaged():
    rows = e7_rows("A1_n100", [0.2, float("nan"), 0.4])
    rows.append(dict(table="SIM", seed=0, arm="A1_n100", feature="x2", metric="vpr", value=0.0, fold=-1, repeat=0))   # second row of repeat 0
    a = AS.block_e7(rows)["items"]["E7"]["A1_n100"]
    assert a["repeats"] == 2 and a["n_nonfinite_rows_dropped"] == 1
    assert a["mean"] == pytest.approx((0.1 + 0.4) / 2)                          # repeat 0 = mean(0.2, 0.0) = 0.1
    assert AS.block_e7([dict(table="SIM", seed=0, arm="A1_n100", feature="", metric="loss", value=1.0, repeat=0)])["items"]["E7"] == {}


def compute_fixture():
    """Same synthetic frame as test_full_compute_excludes_dv_tb2_tables_and_has_no_verdict_words (known to run through every block)."""
    rows = list(hdi_rows())
    for t in TABS:
        for s in (0, 1, 2):
            rows += [L(t, "A1", s, 1.0), L(t, "A2", s, 1.02), L(t, "A4", s, 1.0), L(t, "A6", s, 1.0), L(t, "A17", s, 1.1)]
        rows.append(dict(table=t, seed=0, arm="A1", feature="f", metric="vpr", value=0.3))
        rows.append(dict(table=t, seed=0, arm="A3", feature="f", metric="vpr", value=0.1))
    data = dict(H1={"t1": 0.3, "t2": 0.3, "t3": 0.3}, H1c={"t1": 0.2, "t2": 0.2, "t3": 0.2}, H2b={"t1": 0.01, "t2": -0.02, "t3": 0.0},
                k_of={"t1": 1, "t2": 2, "t3": 2})
    return frame(rows), data


def test_e7_in_compute_is_last_section_and_replaces_not_implemented_entry():
    df, data = compute_fixture()
    sim = e7_rows("A1_n100", [0.1, 0.2])
    res = AS.clean(AS.compute(df, CFG, data, None, sim, {}, "x/SIM.json"))
    res0 = AS.clean(AS.compute(df, CFG, data, None, None, {}))
    assert res["sections"][-1]["title"].startswith("E7") and "x/SIM.json" in res["sections"][-1]["note"]
    assert not any(n["quantity"] == "E7 simulation summary" for n in res["not_implemented"])
    assert not any(s["title"].startswith("E7") for s in res0["sections"]) and any(n["quantity"] == "E7 simulation summary" for n in res0["not_implemented"])
    assert len(res["sections"]) == len(res0["sections"]) + 1                      # E7 appended last: sections[0..13] keep their index (am11_analyze_changed_keys.json)
    assert [s["title"] for s in res["sections"][:-1]] == [s["title"] for s in res0["sections"]]
    md = AS.to_markdown(dict(res, provenance=dict(run="runs/X", e7_file="x/SIM.json", table_vpr_seed_subset="AM-11 (D0029)")))
    assert "Provenance (AM-10): run runs/X" in md and "E7 simulated monotone truth" in md


def vpr_rows(table, arm, per_seed):
    """per_seed: {seed: {feature: value}}"""
    return [dict(table=table, seed=s, arm=arm, feature=f, metric="vpr", value=v) for s, fv in per_seed.items() for f, v in fv.items()]


def test_seed0_table_vpr_uses_only_seed_zero_in_the_secondary_calls():
    """D0029 / AM-11: seeds=(0,) averages seed 0 only. Seed 0 has features (0.1, 0.5), seeds 1-2 are far larger: a 3-seed mean would move the median."""
    rows = vpr_rows("t1", "A1", {0: {"f1": 0.1, "f2": 0.5}, 1: {"f1": 0.9, "f2": 0.9}, 2: {"f1": 0.9, "f2": 0.9}})
    df = frame(rows)
    v, dr = AM.table_vpr(df, "A1", ["t1"], seeds=(0,))
    assert v == {"t1": pytest.approx(0.3)} and not dr                             # median(0.1, 0.5) = 0.3, not the all-seed 0.7
    v3, _ = AM.table_vpr(df, "A1", ["t1"])                                       # all three seeds: per-feature means 0.6333 and 0.7667, median 0.7
    assert v3["t1"] == pytest.approx((0.1 + 0.9 + 0.9) / 3 / 2 + (0.5 + 0.9 + 0.9) / 3 / 2)
    fm, _ = AS.feature_median(df.assign(metric="vpr"), "A1", "vpr", ["t1"], (0,))   # helper used by the mass, E5 and E10 blocks
    assert fm["t1"] == pytest.approx(0.3)


def test_seed0_blocks_ignore_other_seeds_e5_and_zero_violation():
    rows = []
    for arm, s0 in (("A1", 0.0), ("A1_n100", 0.2), ("A1_n300", 0.1), ("A1_n1000", 0.05)):
        rows += vpr_rows("t1", arm, {0: {"f": s0}, 1: {"f": 0.9}, 2: {"f": 0.9}})
    rows += vpr_rows("t1", "A22", {0: {"f": 0.0}, 1: {"f": 0.7}, 2: {"f": 0.7}})     # seeds 1 and 2 are not zero
    df = frame(rows)
    zv = AS.zero_violation(df, "A22", ["t1"])
    assert zv["n_vpr_zero"] == 1 and zv["n_zero_violation"] == 1                   # frozen code (all seeds averaged) would give 0
    e5 = AS.block_e5(df, ["t1"])["items"]["E5"]["TabPFN"]["by_n"]
    assert e5["full"]["median_vpr_all"] == pytest.approx(0.0) and e5["100"]["median_vpr_all"] == pytest.approx(0.2)


def test_main_refuses_to_overwrite_and_writes_to_out(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "results").mkdir(parents=True)
    out = tmp_path / "out"
    out.mkdir()
    (out / "secondary.json").write_text("{}")
    with pytest.raises(SystemExit) as e:
        AS.main(["--run", str(run), "--out", str(out)])
    assert "refusing to overwrite" in str(e.value) and (out / "secondary.json").read_text() == "{}"      # nothing touched


def test_am10_f1_frozen_run_never_overwritten(tmp_path):
    """AM-10 F1: even with --overwrite, existing outputs in runs/C02-main are refused before any data is read."""
    frozen = tmp_path / "runs" / "C02-main"
    frozen.mkdir(parents=True)
    (frozen / "secondary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen run"):
        AS.main(["--run", str(frozen), "--overwrite"])
    assert (frozen / "secondary.json").read_text(encoding="utf-8") == "{}"

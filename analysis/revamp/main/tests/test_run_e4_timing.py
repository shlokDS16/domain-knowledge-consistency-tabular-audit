"""AM-13 tests for run_e4_timing.py (E4 predict-time multiple). Stub predictors only: no TabPFN, no data table, no GPU. Hand values in the comments.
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

import run_e4_timing as E  # noqa: E402


def stub_predict(X):
    X = np.asarray(X, float)
    return 0.3 * X[:, 0] + 0.1 * np.sin(X[:, 1]) + 0.01 * X[:, 2]


def data(n=300, d=4, seed=0):
    rng = np.random.RandomState(seed)
    return rng.randn(n, d)


def test_counting_wrapper_counts_rows_and_calls():
    c = E.Counting(stub_predict)
    c(data(10))
    c(data(5))
    assert (c.calls, c.rows) == (2, 15)
    c.reset()
    assert (c.calls, c.rows) == (0, 0)


def test_median_time_warm_up_and_reps_and_counter():
    c = E.Counting(stub_predict)
    X = data(40)
    ts, rows, calls = E.median_time(c, X, reps=4)
    assert len(ts) == 4 and all(t >= 0 for t in ts)
    assert (rows, calls) == (40, 1)                   # the counter is reset before every timed call; the warm-up (8 rows) is not in the figure


def test_median_time_reads_the_base_counter_of_a_repair():
    base = E.Counting(stub_predict)
    g = lambda X: base(X) * 2.0  # noqa: E731
    ts, rows, calls = E.median_time(g, data(10), reps=2, counter=base)
    assert (rows, calls) == (10, 1) and len(ts) == 2


def test_multiple_hand_values():
    assert E.multiple([2.0, 4.0, 6.0], [1.0, 1.0, 1.0]) == 4.0           # median 4 over median 1
    assert E.multiple([3.0], [0.5, 1.5]) == 3.0                            # plain median of [0.5, 1.5] is 1.0
    assert np.isnan(E.multiple([], [1.0])) and np.isnan(E.multiple([1.0], []))


@pytest.mark.parametrize("arm,per_row", [("A2", 21), ("A8a", 21), ("A5", 21), ("A8b", 21), ("A15a", 51), ("A15b", 51)])
def test_probe_rows_per_input_row_are_21_and_51_at_k1(arm, per_row):
    # plan s10.19: the k = 1 node repair reads 21 base rows per row; plan s2: A15 uses 50 random references plus the own value = 51 base rows per row
    Xtr, B = data(300), 12
    base = E.Counting(stub_predict)
    g = E.repaired(arm, base, Xtr, np.zeros(4, bool), [0], [1], "reg", 0, 0)
    ts, rows, calls = E.median_time(g, Xtr[:B], reps=1, counter=base)
    assert rows == per_row * B and calls == 1


def test_repaired_node_arm_equals_engine_constructor_and_is_monotone_in_the_feature():
    import engine as EN
    Xtr = data(300)
    X = Xtr[:20]
    mine = E.repaired("A2", stub_predict, Xtr, np.zeros(4, bool), [0], [1], "reg", 0, 0)
    ref = EN.compose_additive_repair(stub_predict, Xtr, np.zeros(4, bool), [0], [1], "pava", clip=False)
    assert np.array_equal(mine(X), ref(X))
    assert E.repaired("A5", stub_predict, Xtr, np.zeros(4, bool), [0], [1], "clf", 0, 0)(X).min() >= 0.0    # classification clip to [0, 1] as in run_repair_suite


def test_a16_build_reads_the_base_model_once_per_call():
    Xtr = data(400)
    ytr = stub_predict(Xtr)
    g, pp = E.a16_build(lambda X, y: stub_predict, Xtr, ytr, [0], [1], 0, 0, 0.05)
    pp.reset()
    ts, rows, calls = E.median_time(g, Xtr[:16], reps=1, counter=pp)
    assert (rows, calls) == (16, 1)                    # offset repair: one base evaluation per row, no probe grid


def test_check_out_refuses_study_runs(tmp_path):
    for name in ("C02-main", "C02-am11", "C02-am11-overlay"):
        with pytest.raises(SystemExit):
            E.check_out(tmp_path / name / "x")
    assert E.check_out(tmp_path / "C02-am13-e4").name == "C02-am13-e4"


def test_preflight_refusals(tmp_path, monkeypatch):
    import psutil

    class VM:
        available = 4.0 * 2 ** 30
    monkeypatch.setattr(psutil, "virtual_memory", lambda: VM)
    with pytest.raises(SystemExit, match="free RAM"):
        E.preflight(tmp_path / "o", 4.5, 0.0, dict(torch_cuda_available=False))
    VM.available = 8.0 * 2 ** 30
    with pytest.raises(SystemExit, match="CUDA"):
        E.preflight(tmp_path / "o", 4.5, 0.0, dict(torch_cuda_available=True))
    with pytest.raises(SystemExit, match="disk"):
        E.preflight(tmp_path / "o", 4.5, 1e9, dict(torch_cuda_available=False))
    assert E.preflight(tmp_path / "o", 4.5, 0.0, dict(torch_cuda_available=False))["free_ram_gb"] == 8.0


def unit_file(out, table, mult_a2, mult_a5):
    rec = dict(table=table, seed=0, fold=0, task="clf", n_train=100, batch=128, errors={}, hardware=dict(cpu="x", logical_cpus=1, env={}, versions={}),
               plain={"A1": dict(t_median_s=1.0), "A3": dict(t_median_s=0.001)},
               cells=[dict(arm="A2", feature="f", t_median_s=mult_a2, base_rows_per_call=2688, denominator="A1", multiple=mult_a2),
                      dict(arm="A5", feature="f", t_median_s=0.001 * mult_a5, base_rows_per_call=2688, denominator="A3", multiple=mult_a5)])
    (Path(out) / "results").mkdir(parents=True, exist_ok=True)
    (Path(out) / "results" / f"{table}__s0__f0.json").write_text(json.dumps(rec))


def test_summarise_medians_and_files(tmp_path):
    for t, a, b in (("t1", 10.0, 5.0), ("t2", 20.0, 6.0), ("t3", 30.0, 7.0)):
        unit_file(tmp_path, t, a, b)
    res = E.summarise(tmp_path)
    assert res["summary_by_arm"]["A2"]["median"] == 20.0 and res["summary_by_arm"]["A2"]["min"] == 10.0 and res["summary_by_arm"]["A2"]["max"] == 30.0
    assert res["summary_by_arm"]["A5"]["median"] == 6.0 and res["summary_by_arm"]["A5"]["n"] == 3
    md = (tmp_path / "E4_TIMING.md").read_text(encoding="utf-8")
    assert "| A2 | A1 | B>=128 | 128-128 | 100-100 | 3 | 3 | 20.00x |" in md and "| A5 | A3 | B>=128 | 128-128 | 100-100 | 3 | 3 | 6.00x |" in md
    assert len((tmp_path / "e4_multiples.csv").read_text(encoding="utf-8").strip().splitlines()) == 7      # header + 6 cells


def test_default_scope_is_the_declared_one():
    assert E.DEFAULT_ARMS == ("A2", "A8a", "A15a", "A16a", "A5", "A8b", "A15b", "A16b", "A4", "A22")
    assert E.PLAIN_OF["A22"] == "A3" and E.EXTRA_DENOM["A22"] == "A1" and all(E.PLAIN_OF[a] == "A1" for a in E.TFM_ARMS)


def test_preflight_refuses_when_cuda_state_unknown(tmp_path):
    # F6: None (torch import failed) is not "no CUDA"
    with pytest.raises(SystemExit, match="CUDA"):
        E.preflight(tmp_path / "o", 0.0, 0.0, dict(torch_cuda_available=None))


def test_cell_diagnostics_drift_sub_ms_added_ms_and_row_ratio():
    cl = dict(times_s=[0.010, 0.012, 0.011], t_median_s=0.011, base_rows_per_call=2688)
    plain = dict(times_s=[0.0005, 0.0006], times_post_s=[0.0010, 0.0011], t_median_s=0.00085, base_rows_per_call=128)
    d = E.cell_diagnostics(cl, plain, 128)
    assert d["drift"] is True and d["drift_ratio"] == pytest.approx(0.00105 / 0.00055)          # 1.909 > 1.5
    assert d["plain_sub_ms"] is True and d["row_ratio"] == 21.0 and d["batch_below_headline"] is False
    assert d["added_ms"] == pytest.approx((0.011 - 0.00085) * 1e3) and (d["repaired_min_s"], d["repaired_max_s"]) == (0.010, 0.012)
    ok = E.cell_diagnostics(cl, dict(plain, times_post_s=[0.0005, 0.0006]), 114)
    assert ok["drift"] is False and ok["batch_below_headline"] is True and ok["drift_ratio"] == pytest.approx(1.0)
    assert E.cell_diagnostics(cl, plain, 128)["plain_pre_median_s"] == pytest.approx(0.00055)


def rich_unit(out, table, batch, rep_ms, plain_pre, plain_post, tfm_skipped=None, den="A3", arm="A5"):
    plain = dict(times_s=[plain_pre] * 3, times_post_s=[plain_post] * 3, t_median_s=(plain_pre + plain_post) / 2, base_rows_per_call=batch)
    cl = dict(arm=arm, feature="f", times_s=[rep_ms / 1e3] * 3, t_median_s=rep_ms / 1e3, base_rows_per_call=21 * batch, denominator=den)
    cl["multiple"] = cl["t_median_s"] / plain["t_median_s"]
    cl.update(E.cell_diagnostics(cl, plain, batch))
    rec = dict(table=table, seed=0, fold=0, task="clf", n_train=500, batch=batch, batch_requested=128, errors={}, timed_features=["f"], k_constrained=2,
               hardware=dict(cpu="x", logical_cpus=1, env={}, versions={}), plain={den: plain}, cells=[cl])
    if tfm_skipped:
        rec["tfm_skipped"] = tfm_skipped
    (Path(out) / "results").mkdir(parents=True, exist_ok=True)
    (Path(out) / "results" / f"{table}__s0__f0.json").write_text(json.dumps(rec))


def test_summarise_stratifies_by_batch_flags_drift_and_states_coverage(tmp_path):
    # R2 and F1: B = 128 and B < 128 cells in separate rows (never one median); LightGBM-family drift cell listed, not in the median; sub-ms note; TFM coverage and B range in md and json
    rich_unit(tmp_path, "tA", 128, 2.0, 0.0005, 0.0005)                    # multiple 4.0
    rich_unit(tmp_path, "tB", 128, 3.0, 0.0005, 0.0005)                    # 6.0
    rich_unit(tmp_path, "tC", 128, 90.0, 0.0005, 0.0020, tfm_skipped="n_train 2400 > --tfm-max-train 1200")      # drift ratio 4 -> excluded from the median
    rich_unit(tmp_path, "tD", 61, 1.0, 0.0005, 0.0005)                     # B < 128: 2.0, separate stratum
    res = E.summarise(tmp_path)
    s128, s61 = res["summary_strata"]["A5|B>=128"], res["summary_strata"]["A5|B<128"]
    assert (s128["n_cells"], s128["n_used"], s128["n_drift"], s128["drift_tables"]) == (3, 2, 1, ["tC"])
    assert s128["multiple"]["median"] == 5.0 and (s128["multiple"]["min"], s128["multiple"]["max"]) == (4.0, 6.0)      # median of [4, 6]; the drift cell is not used
    assert (s61["n_cells"], s61["multiple"]["median"], s61["batch_min"], s61["batch_max"]) == (1, 2.0, 61, 61)
    assert res["summary_by_arm"]["A5"]["mixes_B"] is True and res["tfm_skipped"] == {"tC": "n_train 2400 > --tfm-max-train 1200"}
    md = (tmp_path / "E4_TIMING.md").read_text(encoding="utf-8")
    assert "| A5 | A3 | B<128 | 61-61 |" in md and "| A5 | A3 | B>=128 | 128-128 |" in md
    assert "sub-millisecond denominator, ratio indicative only" in md
    assert "TFM-family not timed" in md and "tC: n_train 2400 > --tfm-max-train 1200" in md and "TFM-family coverage: timed on 0 table(s)" in md
    assert "the study ran TFM arms on cuda" in md and "first documented constrained feature per table (k = 1)" in md
    assert "| tD | clf | 500 | 61 (128) | f | no |" in md

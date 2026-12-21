"""End-to-end test of analyze_main.main() on synthetic result rows and curves (no model, no data): every input path of analyze() that S15 wired
(E6, random_state SD, seed-0 median, K = 64, tolerance 1e-2 and 10 x floor from saved curves, flat-set recomputation) and the s10.17 ladder."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import endpoints as EP  # noqa: E402
import roster as RO  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
CFG = RO.load_config(HERE / "main_config.json")
TABS = [t for t, _ in RO.tier_a_tables(CFG)]
X = np.linspace(0.0, 1.0, 22)
NR = 40


def curves(kind, flat_rows=0):
    """40 rows on the 22-point grid. kind 'viol': half the rows oscillate (many violating pairs), the rest increase; 'mono': all increase.
    flat_rows: the last rows are nearly flat with tiny noise (their relative noise would count as violations without the flat rule)."""
    F = np.tile(X, (NR, 1))
    if kind == "viol":
        F[: NR // 2] = np.sin(2 * np.pi * 3 * X)[None, :] + 0.01 * X
    for i in range(flat_rows):
        F[NR - 1 - i] = 1e-9 * np.sin(5 * np.arange(22))
    return np.tile(X, (NR, 1)), F


def vpr(xg, F, tol=K.E1_TOLERANCE, floor=None):
    m = EP.curve_vpr(xg, F, 1, tol, flat_abs_floor=floor)
    return m["viol_pairs"] / m["pairs"] if m["pairs"] else float("nan")


def write(run, t, seed, item, rows, curve=None):
    r = Path(run) / "results"
    r.mkdir(parents=True, exist_ok=True)
    (r / f"{t}__s{seed}__{item}.json").write_text(json.dumps(dict(rows=rows)), encoding="utf-8")
    if curve is not None:
        arm, (xg, F) = curve
        np.savez_compressed(r / f"{t}__s{seed}__{item}.curves.npz", **{f"{arm}__f__f0__x": xg, f"{arm}__f__f0__f": F})


def row(t, s, arm, metric, v, feature="f"):
    return dict(table=t, seed=s, arm=arm, feature=feature if metric == "vpr" else "", metric=metric, value=float(v))


def build_run(run, e6_level, k16=1.2, k64=0.9, high_floor_tables=(), flat_table=None):
    """A1 oscillating on 11 tables and monotone on 3; A3 monotone. Optional: floors on `high_floor_tables` (relative floor 2e-4, 10 x floor
    tolerance 0.9) and one table `flat_table` whose rows include nearly flat ones that the primary rows counted (no floor at run time)."""
    for k, t in enumerate(TABS):
        kind = "viol" if k < 11 else "mono"
        for s in (0, 1, 2):
            xg, F = curves(kind, flat_rows=6 if t == flat_table else 0)
            rows = [row(t, s, "A1", "vpr", vpr(xg, F)), row(t, s, "A3", "vpr", vpr(*curves("mono"))),
                    row(t, s, "A2", "loss", 1.0 + 0.01 * k)]
            for a in ("A4", "A6", "A17"):
                rows.append(row(t, s, a, "loss", k16 + 0.01 * k))
            if s == 0:
                rows += [row(t, 0, a + "_K64", "loss", k64 + 0.01 * k) for a in ("A4", "A6", "A17")]
                rows += [row(t, 0, "A1_ne_default", "vpr", e6_level + 0.001 * k), row(t, 0, "A1_rs1", "vpr", vpr(xg, F) + 0.01),
                         row(t, 0, "A1_rs2", "vpr", vpr(xg, F) - 0.01)]
            write(run, t, s, "tfm_grid", rows, ("A1", (xg, F)))
            write(run, t, s, "gbdt_lgb", [], ("A3", curves("mono")))
        if t in high_floor_tables or t == flat_table:
            fl = dict(table=t, floor_abs_p99=(1e-5 if t == flat_table else 1e-9), floor_rel_p99=2e-4, tol_10x=0.9)
            (Path(run) / "floors").mkdir(exist_ok=True)
            (Path(run) / "floors" / f"{t}.json").write_text(json.dumps(fl), encoding="utf-8")


def cfg_file(tmp_path):
    c = dict(CFG, sign_file="absent.csv", table_meta_file="absent_meta.json")
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(c), encoding="utf-8")
    return str(p)


def run_main(tmp_path, **kw):
    run = tmp_path / "run"
    build_run(run, **kw)
    AM.main(["--run", str(run), "--config", cfg_file(tmp_path)])
    return json.loads((run / "analysis.json").read_text(encoding="utf-8")), run


def test_inputs_are_read_from_rows_and_curves(tmp_path):
    run = tmp_path / "run"
    build_run(run, e6_level=0.2, high_floor_tables=TABS[:6])
    df = AM.load_rows(run)
    data = AM.build_data(df, run, CFG)
    # E6, seed-0 median, random_state SD inputs
    assert set(data["H1_e6"]) == set(TABS) and set(data["H1_seed0"]) == set(TABS)
    assert set(data["H1_rs"]) == set(TABS) and all(len(v) == 3 for v in data["H1_rs"].values())
    # K = 64: d at K=16 is log(1.0/1.2), at K=64 log(1.0/0.9): the K=64 median is larger (the natives improved)
    assert data["k64"]["m"] == 14 and data["k64"]["med64"] > data["k64"]["med16"]
    assert data["k64"]["med16"] == pytest.approx(np.log(1.0 / 1.2), abs=0.02)
    # tolerance 1e-2 recomputed from the curves equals an independent computation; monotone and oscillating tables differ
    xg, F = curves("viol")
    assert data["H1_tol"][TABS[0]] == pytest.approx(vpr(xg, F, tol=1e-2))
    assert data["H1_tol"][TABS[0]] <= data["H1"][TABS[0]]
    assert data["H1c_tol"][TABS[0]] == pytest.approx(vpr(xg, F, tol=1e-2) - 0.0)
    # 10 x floor (tolerance 0.9) only on the six high-floor tables; the others keep their primary value
    assert data["H1_alt"][TABS[0]] < 1e-9 and data["H1_alt"][TABS[8]] == pytest.approx(data["H1"][TABS[8]])
    assert data["H1c_alt"][TABS[8]] == pytest.approx(data["H1c"][TABS[8]])


def test_flat_set_recomputation_removes_the_same_rows_from_a1_and_a3(tmp_path):
    run = tmp_path / "run"
    t = TABS[0]
    build_run(run, e6_level=0.2, flat_table=t)
    df = AM.load_rows(run)
    row_based, _ = AM.table_vpr(df, "A1", [t])            # rows written by a launch that had no floor: the flat rows count as violations
    data = AM.build_data(df, run, CFG)
    xg, F = curves("viol", flat_rows=6)
    assert row_based[t] == pytest.approx(vpr(xg, F))
    assert data["H1"][t] == pytest.approx(vpr(xg, F, floor=1e-5))   # flat rows (range < 100 x floor) removed
    assert data["H1"][t] != pytest.approx(row_based[t])
    assert data["H1c"][t] == pytest.approx(data["H1"][t] - data["A3_vpr"][t])


def test_main_end_to_end_ladder(tmp_path):
    # all inputs favourable: E6 above 0.05 on every table, no high-floor table, K=64 does not move
    res, _ = run_main(tmp_path / "a", e6_level=0.2, k16=1.2, k64=1.2)
    h1 = res["hypotheses"]["H1"]
    assert h1["e6"]["m"] == 14 and h1["e6"]["n_above"] == 14 and "random_state_sd" in h1 and h1["e6"]["primary_seed0_median"] >= 0
    base = h1["verdict"]["label"]
    assert "ensemble-size dependent" not in base and "tolerance-dependent" not in base
    # E6 low: the E6 gate fires
    res, _ = run_main(tmp_path / "b", e6_level=0.0, k16=1.2, k64=1.2)
    v = res["hypotheses"]["H1"]["verdict"]
    assert v["base_word"] == "SUPPORT" and v["label"] == "ESTIMATE_FAVOURS, ensemble-size dependent"
    # 10 x floor on six tables changes the classification: the tolerance rule fires (H1 and H1c carry the alternative vectors)
    res, _ = run_main(tmp_path / "c", e6_level=0.2, k16=1.2, k64=1.2, high_floor_tables=TABS[:11])
    assert "tolerance-dependent" in res["hypotheses"]["H1"]["verdict"]["label"]
    # K = 64 natives better by far: the budget rule fires on H2b
    res, _ = run_main(tmp_path / "d", e6_level=0.2, k16=1.2, k64=0.6)
    v = res["hypotheses"]["H2b"]["verdict"]
    assert v["base_word"] == "SUPPORT" and v["label"] == "ESTIMATE_FAVOURS, budget-dependent"
    assert res["hypotheses"]["H2b"]["primary"]["m"] == 14

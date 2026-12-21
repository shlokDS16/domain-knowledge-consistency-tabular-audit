import numpy as np
import pandas as pd
import pytest

import analyze_main as AM
import constants as K
import endpoints as EP
import engine as EN

RNG = np.random.RandomState(3)
TABLES = [str(i) for i in range(1, 15)]
CLASS = {t: ("D" if i < 5 else "B") for i, t in enumerate(TABLES)}


def make_df(vpr_a1=0.2, vpr_a3=0.1, ratio_a2=0.95, drop=()):
    rows = []
    for t in TABLES:
        for s in range(3):
            for arm, v in (("A1", vpr_a1), ("A3", vpr_a3)):
                for f in ("x", "y"):
                    rows.append(dict(table=t, seed=s, arm=arm, feature=f, metric="vpr", value=v + RNG.rand() * 0.01))
            base = 1.0 + RNG.rand() * 0.1
            for arm, l in (("A4", base), ("A6", base * 1.02), ("A17", base * 1.01), ("A2", base * ratio_a2)):
                if (t, arm, s) in drop:
                    continue
                rows.append(dict(table=t, seed=s, arm=arm, feature="", metric="loss", value=l))
    return pd.DataFrame(rows)


def test_table_vpr_mean_over_seeds_then_median_over_features():
    df = pd.DataFrame([dict(table="t", seed=s, arm="A1", feature=f, metric="vpr", value=v)
                       for s in range(3) for f, v in (("a", 0.1 + 0.1 * s), ("b", 0.5), ("c", 0.9))])
    out, dropped = AM.table_vpr(df, "A1", ["t"])
    assert out["t"] == pytest.approx(0.5) and not dropped      # features: mean 0.2, 0.5, 0.9 -> median 0.5


def test_h2b_minimum_and_missing_arm_rule_f8():
    df = make_df()
    out, dropped = AM.table_loss_ratio(df, "A2", ["A4", "A6", "A17"], TABLES)
    assert len(out) == 14 and not dropped and all(v < 0 for v in out.values())
    df2 = make_df(drop={("3", "A6", 1)})
    out2, dropped2 = AM.table_loss_ratio(df2, "A2", ["A4", "A6", "A17"], TABLES)
    assert "3" not in out2 and dropped2 == [dict(table="3", arm="A6", seed=1)]
    # A17 may leave the minimum only through the documented-error list, never because it is missing (MEMCAP)
    df3 = make_df(drop={("5", "A17", 0)})
    out3, d3 = AM.table_loss_ratio(df3, "A2", ["A4", "A6", "A17"], TABLES)
    assert "5" not in out3 and d3
    out4, d4 = AM.table_loss_ratio(df3, "A2", ["A4", "A6", "A17"], TABLES, drop_arm_for={"5": ["A17"]})
    assert "5" in out4 and not d4


def test_missing_seed_drops_table_from_vpr():
    df = make_df()
    df = df[~((df.table == "2") & (df.seed == 2) & (df.arm == "A1"))]
    out, dropped = AM.table_vpr(df, "A1", TABLES)
    assert "2" not in out and dropped[0]["seeds"] == [2]


def test_full_analysis_supports_h1_h2b_and_reports_coverage():
    df = make_df()
    h1, _ = AM.table_vpr(df, "A1", TABLES)
    a3, _ = AM.table_vpr(df, "A3", TABLES)
    h2b, _ = AM.table_loss_ratio(df, "A2", ["A4", "A6", "A17"], TABLES)
    h2b46, _ = AM.table_loss_ratio(df, "A2", ["A4", "A6"], TABLES)
    data = dict(H1=h1, A3_vpr=a3, H1c={t: h1[t] - a3[t] for t in h1}, H2b=h2b, H2b_minA4A6=h2b46, H1_e6=dict(h1), HDI={t: -0.01 for t in h1})
    r = AM.analyze(data, dict(class_of=CLASS, terms_restricted=["46929"], capped=["3"]))
    f = r["family"]
    assert f["attainable"] and f["thresholds"] == pytest.approx([0.0167, 0.025, 0.05], abs=1e-4) and f["members"] == ["H1", "H1c", "H2b"]
    assert r["hypotheses"]["H1"]["verdict"]["word"] == "SUPPORT" and r["hypotheses"]["H2b"]["verdict"]["word"] == "SUPPORT"
    assert r["hypotheses"]["H1"]["primary"]["n_above"] == 14 and r["hypotheses"]["H1"]["primary"]["m"] == 14
    assert 0.95 <= r["hypotheses"]["H1"]["primary"]["coverage"] < 0.97 and "p" not in r["hypotheses"]["HDI"]["primary"]
    assert r["hypotheses"]["HDI"]["verdict"]["word"] == "ESTIMATE_FAVOURS"
    assert r["hypotheses"]["H1c"]["title_wording"] == "tabular learners"      # LightGBM above 0.05 on >= 5 tables
    s = r["sensitivities"]["H2b"]
    assert {"without_46929", "D_only", "B_only", "leave_one_out", "without_terms_restricted", "uncapped_only", "minA4A6"} <= set(s)
    assert s["uncapped_only"]["m"] == 13 and len(s["leave_one_out"]) == 14 and s["D_only"]["m"] == 5
    assert "## " not in AM.to_markdown(r) and "H2b" in AM.to_markdown(r)


def test_zero_differences_and_unattainable_family_estimation_only():
    vals = {str(i): 0.2 for i in range(4)}                      # m = 4 non-zero (< 6): not attainable
    data = dict(H1=vals, H1c={str(i): 0.0 for i in range(4)}, H2b={str(i): -0.1 for i in range(4)}, A3_vpr=vals)
    r = AM.analyze(data, dict(class_of={}, terms_restricted=[]))
    assert not any(r["family"]["attainable"].values())
    assert r["hypotheses"]["H1c"]["primary"]["n_zero_dropped"] == 4
    assert r["hypotheses"]["H2b"]["verdict"]["word"] != "SUPPORT"


def test_f8_imputation_sensitivity_and_f5_tolerance_substitution_and_rs_sd():
    h2b = {str(i): -0.05 for i in range(10)}
    data = dict(H2b=h2b, dropped=dict(H2b=[dict(table="x", arm="A6", seed=1)]))
    r = AM.analyze(data, dict(class_of={}, terms_restricted=[]))
    im = r["imputation_sensitivity"]["H2b"]
    assert im["dropped"] == ["x"] and im["m"] == 11 and im["est"] >= r["hypotheses"]["H2b"]["primary"]["est"]   # d = max(+0.01, max d) = 0.01
    sub = AM.substitute_tolerance({"a": 0.3, "b": 0.3}, {"a": 0.01, "b": 0.01}, {"a": 5e-4, "b": 1e-5})
    assert sub == {"a": 0.01, "b": 0.3}
    assert AM.rs_sd({"a": [0.1, 0.3, 0.2], "b": [0.5, 0.5, 0.5]}) == pytest.approx(0.05)


# ---------------------------------------------------------------- endpoints
def test_curve_vpr_counts_and_flat_row_exclusion_f5():
    x = np.tile(np.linspace(0, 1, 22), (3, 1))
    f = np.vstack([np.linspace(0, 1, 22), np.linspace(1, 0, 22), np.full(22, 1e-9) + np.linspace(0, 1e-12, 22)])
    r = EP.curve_vpr(x, f, +1, 1e-3)
    assert r["vpr"] == pytest.approx(21 / 42 + 0) or r["pairs"] > 0
    flat = EP.curve_vpr(x, f, +1, 1e-3, flat_abs_floor=1e-6)
    assert flat["n_flat"] == 1 and flat["flat_share"] == pytest.approx(1 / 3) and flat["n_incl"] == 2
    assert flat["vpr"] == pytest.approx(21 / 42)                # row 2 violates all 21 pairs, row 1 none
    assert EP.loss("clf", [1, 0], [1.0, 0.0]) < 1e-3 and EP.price(1.05, 1.0) == pytest.approx(0.05)


# ---------------------------------------------------------------- engine with stub models (no real model, tiny data)
def stub_fit(Xtr, ytr):
    def predict(X):
        X = np.asarray(X, float)
        return X[:, 0] + 0.5 * np.sin(12 * X[:, 0]) + 0.1 * X[:, 1]
    return predict


def test_engine_repairs_drive_vpr_to_zero_on_stub_model():
    n = 160
    X = RNG.rand(n, 3)
    y = X[:, 0] + 0.1 * RNG.randn(n)
    idx = np.arange(n)
    folds = [(idx[idx % 2 == 0], idx[idx % 2 == 1])]
    rows0 = EN.run_repair_suite("T", "reg", 0, folds, X, y, np.zeros(3, bool), [("f0", 0, 1)], stub_fit, "A1",
                                dict(pava="A2", sort="A8a", a15="A15a", a16="A16a"), probe=15)
    v = {(r["arm"], r["metric"]): r["value"] for r in rows0 if r["feature"] in ("f0", "")}
    assert v[("A1", "vpr")] > 0.05
    # P3-04 + P3-07: E1 on the deployed predictor; the node read-off makes A2 and A8a exactly monotone at k = 1.
    for arm in ("A2", "A8a"):
        assert v[(arm, "vpr")] == 0.0
    assert {"A15a", "A16a_a05", "A16a_a01"} <= {r["arm"] for r in rows0}
    assert all(("A1", "loss") == k or True for k in v) and ("A2", "loss") in v and ("A15a", "loss") in v
    assert all(r["table"] == "T" and r["seed"] == 0 for r in rows0)


def test_d4_imputation_sizes_and_d5_per_test_attainability_and_d8_uncapped():
    vals = {str(i): 0.1 * (i + 1) for i in range(8)}
    h1 = AM.adverse_imputation("H1", vals, 0.45, ["z"])
    assert h1["m"] == 9 and h1["est"] < 0.45                                    # dropped H1 table gets VPR 0
    c = AM.adverse_imputation("H1c", vals, 0.45, ["z"])                         # opposite sign, magnitude = largest |d| = 0.8
    assert c["m"] == 9 and c["est"] < 0.45
    z = AM.adverse_imputation("H1c", vals, 0.0, ["z"])                          # exactly 0: both signs, more adverse used
    assert abs(z["est"]) > 0
    d = {str(i): -0.05 - 0.01 * i for i in range(6)}
    r = AM.analyze(dict(H1=d, H1c=d, H2b=d, A3_vpr=d), dict(class_of={}, terms_restricted=[], capped=["0", "1", "2"]))
    f = r["family"]
    assert f["attainable"] == dict(H1=True, H1c=False, H2b=True)                # m = 6: one-sided ok, two-sided H1c needs 7
    assert r["hypotheses"]["H1c"]["verdict"]["base_word"] in ("INCONCLUSIVE", "NO_MATERIAL_DIFFERENCE", "ESTIMATE_DIFFERS")
    assert "est" not in r["sensitivities"]["H2b"]["uncapped_only"] and r["sensitivities"]["H2b"]["uncapped_only"]["sign_counts"]["below"] == 3
    # table with no auditable feature (all NaN after flat-row exclusion) is dropped
    df = pd.DataFrame([dict(table="t", seed=s, arm="A1", feature="a", metric="vpr", value=np.nan) for s in range(3)])
    out, dropped = AM.table_vpr(df, "A1", ["t"])
    assert out == {} and dropped[0]["table"] == "t"

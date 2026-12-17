import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import analyze_am16 as A


def rows(tables=("1050", "1068"), features=("f1", "f2")):
    out = []
    for t in tables:
        for arm in ("A1", "A13", "A13r_pava", "A13r_sort", "A13r_a15"):
            for f in features:
                for s in A.SEEDS:
                    out.append(dict(table=t, seed=s, arm=arm, feature=f, metric="vpr", value=.1))
                for s in A.SEEDS:
                    out.append(dict(table=t, seed=s, arm=arm, feature="", metric="loss", value=1.0))
    return pd.DataFrame(out)


def test_fixed_table_set_and_exclusion_list():
    assert A.TABLES == ("1050", "1068", "1480", "1510", "44972", "1590", "42192", "46919", "46932", "UCI-304")
    assert set(A.TABLES).isdisjoint({"196", "982", "46929", "46950"})
    vals, dropped = A.AM.table_vpr(rows(), "A13", A.TABLES)
    assert set(vals) == {"1050", "1068"}
    assert {d["table"] for d in dropped} == set(A.TABLES) - set(vals)


def test_not_evaluable_missing_seed_or_feature_leaves_n():
    df = rows()
    df = df[~((df.table == "1050") & (df.arm == "A13") & (df.seed == 2))]
    vals, _ = A.table_values(df, "A13")
    assert set(vals) == {"1068"}


def test_nan_feature_seed_cell_stays_evaluable_when_table_vpr_aggregates():
    df = rows(tables=("1050",))
    df.loc[(df.table == "1050") & (df.arm == "A13") & (df.feature == "f1") & (df.seed == 0), "value"] = float("nan")

    expected, _ = A.AM.table_vpr(df, "A13", A.TABLES)
    vals, dropped = A.table_values(df, "A13")

    assert vals == expected
    assert "1050" in vals
    assert "1050" not in {row["table"] for row in dropped}


def test_count_above_is_strict():
    assert sum(v > .05 for v in [.05, .0500001]) == 1


def test_g2_sign_count_tolerance_and_no_interval():
    d = [1e-12, -1e-12, 1.0001e-12, -2e-12]
    assert sum(x > 1e-12 for x in d) == 1
    assert sum(x < -1e-12 for x in d) == 1
    assert sum(abs(x) <= 1e-12 for x in d) == 2
    assert A.sign_counts(d) == {"above": 1, "below": 1, "ties": 2, "n": 4}


@pytest.mark.parametrize("r, expected", [(.8, "not specific"), (.5, "varies by model")])
def test_reading_selection_boundaries(r, expected):
    assert expected in A.readings(int(r * 10), 10)


def test_self_check_failure_is_nonzero(monkeypatch):
    monkeypatch.setattr(A, "input_files", lambda _: [])
    monkeypatch.setattr(A, "md5", lambda _: "0")
    monkeypatch.setattr(A, "ROOT", Path.cwd())
    monkeypatch.setattr(A, "self_checks", lambda *_: {"a": {"passed": False}, "b": {"passed": True}})
    def fake_load(_):
        return pd.DataFrame(columns=["table", "seed", "arm", "feature", "metric", "value"])
    monkeypatch.setattr(A.AM, "load_rows", fake_load)
    assert A.main(["--dry-run"]) != 0


def test_real_self_check_rejects_missing_reference():
    df = rows(tables=A.TABLES[:-1])
    got, _ = A.AM.table_vpr(df, "A1", A.TABLES)
    reference = dict(got)
    reference.pop("1068", None)
    assert A.self_checks(df, reference)["a"]["passed"] is False


def test_real_self_check_rejects_value_difference():
    df = rows(tables=A.TABLES[:-1])
    got, _ = A.AM.table_vpr(df, "A1", A.TABLES)
    reference = dict(got)
    reference["1050"] += 1e-6
    assert A.self_checks(df, reference)["a"]["passed"] is False


def test_real_self_check_allows_documented_missing_table():
    df = rows(tables=A.TABLES[:-1])
    got, _ = A.AM.table_vpr(df, "A1", A.TABLES)
    assert A.self_checks(df, got)["a"]["passed"] is True


def test_nan_loss_excludes_g4_only():
    df = rows(tables=A.TABLES[:-1])
    df.loc[(df.table == "1050") & (df.arm == "A13r_pava") & (df.metric == "loss"), "value"] = float("nan")
    reference, _ = A.AM.table_vpr(df, "A1", A.TABLES)
    result = A.analyze(df, {}, reference)
    assert "1050" in result["per_table"]["A13"]
    assert "1050" in result["estimands"]["G3"]["A13r_pava"]["per_table"]
    assert "1050" in result["estimands"]["G4"]["A13r_pava"]["excluded_nan_loss"]


def test_g1_g2_counts_through_analyze():
    df = rows(tables=A.TABLES[:-1])
    reference, _ = A.AM.table_vpr(df, "A1", A.TABLES)
    reference["1050"] -= 1e-7
    reference["1068"] += 1e-7
    result = A.analyze(df, {}, reference)["estimands"]
    assert (result["G1"]["k"], result["G1"]["n"]) == (9, 9)
    assert (result["G2"]["above"], result["G2"]["below"], result["G2"]["n2"]) == (1, 1, 9)


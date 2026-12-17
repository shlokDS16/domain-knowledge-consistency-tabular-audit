"""AM-01 (C02_POST_FREEZE_RECORD): feature resolution, string/identifier/date column rules, UCI-304 loader. Synthetic data only."""
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import data_loader as DL
import executors as EX


def rows(table, items):
    return [dict(table_id=table, feature=f, sign=s, verdict=v) for f, s, v in items]


# ---------------------------------------------------------------- item 1: feature resolution
def test_resolution_rules_a_b_c():
    names = ["V3", "bathroom", "x"]
    assert EX.resolve_feature("x", names) == (2, "a")
    assert EX.resolve_feature("V3 (total bilirubin; UCI column order)", names) == (0, "b")
    assert EX.resolve_feature("bathrooms", names) is None
    assert EX.resolve_feature("bathrooms", names, {"bathrooms": "bathroom"}) == (1, "c")
    assert EX.resolve_feature("bathrooms", names, {"bathrooms": "nope"}) is None
    assert EX.resolve_feature("x (a)", names, {"x (a)": "bathroom"}) == (2, "b")   # (b) before (c)


def test_signed_features_resolves_all_rules_and_reports():
    names = ["a", "V1", "bathroom"]
    sr = rows("T", [("a", "+", "VERIFIED"), ("V1 (mean radius)", "-", "VERIFIED"), ("bathrooms", "+", "VERIFIED")])
    rep = {}
    out = EX.signed_features(sr, "T", names, True, feature_map={"bathrooms": "bathroom"}, report=rep)
    assert out == [("a", 0, 1), ("V1", 1, -1), ("bathroom", 2, 1)]
    assert [r[2] for r in rep["resolved"]] == ["a", "b", "c"] and rep["unresolved"] == []


def test_group_item_skipped_and_counted_tier_b_only():
    sr = rows("T", [("capital run length", "+", "UNVERIFIED-MISSING-SOURCE"), ("a", "+", "UNVERIFIED-MISSING-SOURCE")])
    rep = {}
    out = EX.signed_features(sr, "T", ["a", "b"], verified_only=False, report=rep)
    assert out == [("a", 0, 1)] and rep["unresolved"] == ["capital run length"]
    rep2 = {}
    assert EX.signed_features(rows("T", [("clocks", "+", "UNVERIFIED-X")]), "T", ["a"], verified_only=False, report=rep2) == []
    assert rep2["unresolved"] == ["clocks"]


def test_unresolved_verified_tier_a_raises():
    with pytest.raises(KeyError):
        EX.signed_features(rows("T", [("ghost", "+", "VERIFIED")]), "T", ["a"], verified_only=True)
    # unverified rows are not used in tier A, so an unresolvable unverified row does not raise
    assert EX.signed_features(rows("T", [("ghost", "+", "UNVERIFIED-MISSING-SOURCE")]), "T", ["a"], verified_only=True) == []


def test_resolution_happens_before_cap_in_sign_file_order():
    names = [f"c{i}" for i in range(8)]
    items = [("group item", "+", "U")] + [(f"c{i}", "+", "U") for i in range(6)]
    out = EX.signed_features(rows("T", items), "T", names, verified_only=False)
    assert [o[0] for o in out] == ["c0", "c1", "c2", "c3"]    # the unresolved first item does not use one of the 4 slots
    assert [o[1] for o in out] == [0, 1, 2, 3]


# ---------------------------------------------------------------- item 2: string, identifier and date columns
def _setup(tmp_path, df, meta_extra):
    (tmp_path / "data").mkdir()
    df.to_parquet(tmp_path / "data" / "dataset_1.pq")
    (tmp_path / "freeze.md").write_text("x")
    meta = dict(oid=1, task="reg", target="y", cap=3000, on_openml=True)
    meta.update(meta_extra)
    (tmp_path / "tm.json").write_text(json.dumps({"table_meta": {"T": meta}}))
    return dict(freeze_file="freeze.md", data_dir="data", table_meta_file="tm.json")


def test_string_id_date_rules(tmp_path):
    rs = np.random.RandomState(0)
    n = 40
    df = pd.DataFrame(dict(
        uid=[f"u{i}" for i in range(n)],
        when=pd.to_datetime("2020-01-01") + pd.to_timedelta(rs.randint(0, 100, n), unit="D"),
        s=rs.choice(["m", "n", "o"], n),
        num=rs.randn(n),
        y=rs.randn(n)))
    df["when"] = df["when"].dt.strftime("%Y-%m-%d")
    cfg = _setup(tmp_path, df, dict(drop_cols=["uid"], date_cols=["when"]))
    t = DL.load_table(cfg, "T", 0, after_freeze=True, root=tmp_path)
    assert t["names"] == ["when", "s", "num"]
    assert t["cat"].tolist() == [False, True, False]
    days = t["X"][:, 0]
    assert days.min() == 0.0 and days.max() == (pd.to_datetime(df["when"]).max() - pd.to_datetime(df["when"]).min()).days
    assert set(t["X"][:, 1]) <= {0.0, 1.0, 2.0}


def test_string_column_without_rules_becomes_categorical(tmp_path):
    rs = np.random.RandomState(1)
    df = pd.DataFrame(dict(s=rs.choice(["a", "b"], 30), num=rs.randn(30), y=rs.randn(30)))
    t = DL.load_table(_setup(tmp_path, df, {}), "T", 0, after_freeze=True, root=tmp_path)
    assert t["names"] == ["s", "num"] and t["cat"].tolist() == [True, False]


# ---------------------------------------------------------------- item 3: UCI-304 loader
def _uci_zip(path, n=12):
    rs = np.random.RandomState(0)
    train = pd.DataFrame(rs.randint(0, 5, (n, 281)).astype(float))
    train.iloc[:, 0] = np.arange(n)                          # keep rows distinct
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("blogData_train.csv", train.to_csv(header=False, index=False))
        z.writestr("blogData_test-2012.02.01.00_00.csv", "garbage,not,a,table\n")   # must not be read
    return train


def _uci_cfg(tmp_path, sha=None, cap=5):
    (tmp_path / "raw").mkdir()
    z = tmp_path / "raw" / "b.zip"
    train = _uci_zip(z)
    real = hashlib.sha256(z.read_bytes()).hexdigest()
    (tmp_path / "freeze.md").write_text("x")
    meta = dict(oid=None, task="reg", target="A281", cap=cap, on_openml=False, source_file="raw/b.zip", source_sha256=sha or real)
    (tmp_path / "tm.json").write_text(json.dumps({"table_meta": {"U": meta}}))
    return dict(freeze_file="freeze.md", data_dir="data", table_meta_file="tm.json"), train


def test_uci_loader_columns_target_and_cap(tmp_path):
    cfg, train = _uci_cfg(tmp_path)
    t = DL.load_table(cfg, "U", 0, after_freeze=True, root=tmp_path)
    assert t["X"].shape[0] == 5                               # seeded cap applied after dedup
    assert all(n.startswith("A") for n in t["names"]) and "A281" not in t["names"]
    assert t["names"][0] == "A1" and not t["cat"].any() and t["task"] == "reg"
    t2 = DL.load_table(cfg, "U", 0, after_freeze=True, root=tmp_path)
    assert np.array_equal(t["X"], t2["X"]) and np.array_equal(t["y"], t2["y"])   # deterministic
    assert set(t["y"]) <= set(train.iloc[:, 280])             # target is column A281


def test_uci_loader_refuses_wrong_sha256(tmp_path):
    cfg, _ = _uci_cfg(tmp_path, sha="0" * 64)
    with pytest.raises(DL.SourceHashError):
        DL.load_table(cfg, "U", 0, after_freeze=True, root=tmp_path)

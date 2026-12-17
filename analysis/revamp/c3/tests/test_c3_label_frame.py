"""Tests TL1 to TL11 (and TL13, controller ruling PRP4-S36) of CONF_PLAN_FINAL.md Section 10.3 for c3_label_frame.py (TL9 to TL11 are new in v5, delta D3)."""
from __future__ import annotations

import hashlib
import io

import pytest

import c3_constants as C
import c3_label_frame as LF


def feat(i, name, dt="numeric", target=False, ignore=False, rowid=False, **extra):
    return dict(index=str(i), name=name, data_type=dt, is_target=str(target).lower(), is_ignore=str(ignore).lower(),
                is_row_identifier=str(rowid).lower(), **extra)


FEATS = [feat(3, "age"), feat(0, "id", rowid=True), feat(1, "colour", dt="nominal"), feat(2, "noise", ignore=True),
         feat(4, "class", dt="nominal", target=True, nominal_value=["no", "yes"]), feat(5, "bmi"), feat(6, "dflt")]


def test_tl1_eligibility():
    """TL1: numeric, not target, not ignore, not row identifier, not the default target; OpenML index order."""
    out = LF.eligible_columns(FEATS, "class")
    assert out == [(3, "age", "numeric"), (5, "bmi", "numeric"), (6, "dflt", "numeric")]
    assert LF.eligible_columns(FEATS, "dflt") == [(3, "age", "numeric"), (5, "bmi", "numeric")]


def test_tl2_missing_field_exits_2():
    """TL2: a feature record without one of the six fields exits 2."""
    bad = [dict(f) for f in FEATS]
    del bad[0]["is_ignore"]
    with pytest.raises(LF.Refusal) as e:
        LF.fetch_feature_record(7, {"features": {"7": bad}})
    assert e.value.code == 2
    with pytest.raises(LF.Refusal):
        LF.eligible_columns(bad, "class")


def test_tl3_minority_and_tie():
    """TL3: the positive label is the minority class; on a tie the first value in OpenML nominal order."""
    assert LF.positive_label({"no": 70, "yes": 30}, ["no", "yes"]) == "yes"
    assert LF.positive_label({"no": 20, "yes": 30}, ["no", "yes"]) == "no"
    assert LF.positive_label({"no": 50, "yes": 50}, ["yes", "no"]) == "yes"
    assert LF.positive_label({"no": 50, "yes": 50}, ["no", "yes"]) == "no"


def test_tl4_parquet_reads_target_column_only(monkeypatch):
    """TL4: without counts in the record, the parquet reader is called with the target column only (spy); with counts, no download."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    buf = io.BytesIO()
    pq.write_table(pa.table({"age": [1, 2, 3, 4, 5], "class": ["yes", "no", "no", "no", "yes"]}), buf)
    data = buf.getvalue()
    calls = []
    real = pq.read_table

    def spy(src, columns=None, **k):
        calls.append(columns)
        return real(src, columns=columns, **k)

    monkeypatch.setattr(pq, "read_table", spy)
    monkeypatch.setattr(LF, "_download", lambda url: data)
    counts, path, sha = LF.label_counts(1, FEATS, "https://example.invalid/x.pq")
    assert calls == [["class"]]
    assert counts == {"yes": 2, "no": 3} and path == "target_column" and sha == hashlib.sha256(data).hexdigest()
    rec = [dict(f) for f in FEATS]
    rec[4] = dict(rec[4], number_of_values={"no": 9, "yes": 4})
    monkeypatch.setattr(LF, "_download", lambda url: (_ for _ in ()).throw(AssertionError("download called")))
    counts, path, sha = LF.label_counts(1, rec, "unused")
    assert counts == {"no": 9, "yes": 4} and path == "metadata" and sha is None


def test_tl5_control_positions_known_answer():
    """TL5: control positions, known answer (h = SHA-256 of '<id>|ctrl'; ctrl_a = h mod (n+1); ctrl_b = (h >> 64) mod (n+2))."""
    assert LF.control_positions(42, 5) == KNOWN_TL5
    for did in (1, 31, 44960):
        for n in (0, 1, 4, 9):
            a, b = LF.control_positions(did, n)
            assert 0 <= a <= n and 0 <= b <= n + 1


KNOWN_TL5 = (3, 5)   # computed once by hand from the formula at build time


def test_tl6_feasibility_boundary():
    """TL6: minority x min(n, 3000) >= 25 rows, integer-exact at the boundary."""
    assert LF.feasible({"a": 1, "b": 119}, 3000) is True          # 3000 / 120 = 25.0
    assert LF.feasible({"a": 1, "b": 120}, 3000) is False         # 24.79
    assert LF.feasible({"a": 1, "b": 119}, 50000) is True         # the 3,000-row cap
    assert LF.feasible({"a": 25, "b": 75}, 100) is True           # 25.0
    assert LF.feasible({"a": 24, "b": 76}, 100) is False


def test_tl7_frame_sentences_exact():
    """TL7: frame sentences exact."""
    assert LF.frame_sentence("clf", "yes", "class") == (
        "positive class = yes; give the direction of the effect of each feature on the probability of this class")
    assert LF.frame_sentence("reg", "", "price") == "target = price; give the direction of the effect on the target"


def test_tl8_no_network(monkeypatch):
    """TL8: with a filled cache the frame row is built without any network call (sockets blocked by conftest)."""
    monkeypatch.setattr(LF, "_get_json", lambda url: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.setattr(LF, "_download", lambda url: (_ for _ in ()).throw(AssertionError("network")))
    rec = [dict(f) for f in FEATS]
    rec[4] = dict(rec[4], number_of_values={"no": 900, "yes": 100})
    cache = {"features": {"77": rec}, "description": {"77": {"default_target_attribute": "class", "description": "d"}},
             "qualities": {"77": {"NumberOfInstances": "1000", "MinorityClassSize": "100"}}}
    row, counts = LF.frame_row(dict(id="77", name="t77", task="clf"), cache)
    assert row["pos_label"] == "yes" and row["feasible"] == "true" and row["n_eligible"] == 3
    assert row["frame_sentence"] == C.FRAME_SENTENCE["clf"].format(pos="yes", target="class")
    assert counts["path"] == "metadata"
    assert row["ctrl_a_text"] == "a score constructed so that higher values mean that class yes is more likely"
    assert row["ctrl_b_text"] == "a score constructed so that higher values mean that class yes is less likely"
    assert list(row) == list(LF.FRAME_COLUMNS)


def test_tl12_regression_control_texts():
    """13.1: the regression controls follow the binary pattern; C3_FRAMES.csv carries both texts (columns ctrl_a_text, ctrl_b_text)."""
    assert LF.control_texts("reg", "", "quality") == ("a score constructed so that higher values mean higher quality",
                                                       "a score constructed so that higher values mean lower quality")
    assert LF.control_texts("clf", "2", "Class") == ("a score constructed so that higher values mean that class 2 is more likely",
                                                      "a score constructed so that higher values mean that class 2 is less likely")
    assert {"ctrl_a_text", "ctrl_b_text"} <= set(LF.FRAME_COLUMNS)


DESC = ("Pima data.\nplas: Plasma glucose concentration (2 hours in an oral test)\npres = Diastolic blood pressure, mm Hg\n"
        "age - Age (years); x_1.2 : a b c d e f g h i j k l\nbmi - bm\nuser-id: id of the record")


def _al(cols, desc=DESC):
    return {k: [tuple(x) for x in v] for k, v in LF.aliases(cols, desc).items()}


def test_tl9_aliases_a1_to_a4():
    """TL9: aliases A1 to A4 on fixture names and descriptions: 'plas: Plasma glucose ...' gives 'plasma glucose concentration'; 'BloodPressure'
    gives 'blood pressure'; 'x_1.2' gives 'x 1 2'."""
    out = _al([(1, "plas", "numeric"), (2, "BloodPressure", "numeric"), (3, "x_1.2", "numeric"), (4, "age", "numeric")])
    assert out["plas"] == [("plas", "A1"), ("plasma glucose concentration", "A4")]
    assert ("blood pressure", "A3") in out["BloodPressure"] and out["BloodPressure"][0] == ("bloodpressure", "A1")
    assert out["x_1.2"][:2] == [("x_1.2", "A1"), ("x 1 2", "A2")]
    assert len(out["x_1.2"]) == 3 and out["x_1.2"][2][1] == "A4"          # A3 equals A2 and is dropped as a duplicate
    assert out["age"] == [("age", "A1")]                                # A4 text stops at "(" and equals A1
    # A2 on separators, A3 on letter-digit boundaries, rule order A1, A2, A3
    o2 = _al([(1, "blood_pressure-2/x", "numeric"), (2, "Var12Abc", "numeric")], "")
    assert o2["blood_pressure-2/x"] == [("blood_pressure-2/x", "A1"), ("blood pressure 2 x", "A2")]
    assert o2["Var12Abc"] == [("var12abc", "A1"), ("var 12 abc", "A3")]
    # a feature record or a bare name is accepted for `features`
    assert LF.aliases([dict(name="plas")], DESC)["plas"] == LF.aliases(["plas"], DESC)["plas"]
    # the description is searched for whole words only: 'pres' does not match inside 'depression'
    assert _al([(1, "pres", "numeric")], "depression: a mood")["pres"] == [("pres", "A1")]


def test_tl10_length_rules_and_eight_word_cut():
    """TL10: an alias shorter than 2 characters is dropped, an A4 alias shorter than 3; an A4 alias is cut to its first 8 words."""
    out = _al([(1, "x", "numeric"), (2, "bp", "numeric"), (3, "x_1.2", "numeric"), (4, "bmi", "numeric")])
    assert out["x"] == []                                             # one-character A1 and A2 dropped; its description line does not name 'x' alone
    assert out["bp"] == [("bp", "A1")]
    assert out["x_1.2"][-1] == ("a b c d e f g h", "A4")             # 12 words cut to 8
    assert out["bmi"] == [("bmi", "A1")]                              # A4 'bm' has two characters: dropped
    assert C.ALIAS_MAX_WORDS == 8 and C.ALIAS_MIN_CHARS == 2 and C.ALIAS_A4_MIN_CHARS == 3
    out = _al([(1, "ab", "numeric")], "ab: xy. ab: xyz")
    assert out["ab"] == [("ab", "A1"), ("xyz", "A4")]                 # 'xy' (2 chars) dropped as an A4 alias, 'xyz' kept


def test_tl11_refuses_once_stage_a_exists(tmp_path, monkeypatch):
    """TL11: the script exits 2 and writes nothing when C3_STAGE_A.sha256 exists (default path under --out, or --stage-a)."""
    monkeypatch.setattr(LF, "_get_json", lambda url: (_ for _ in ()).throw(AssertionError("network")))
    out = tmp_path / "c3"
    out.mkdir()
    (out / "C3_STAGE_A.sha256").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        LF.main(["--out", str(out), "--list", str(tmp_path / "nope.csv")])
    assert e.value.code == 2 and sorted(p.name for p in out.iterdir()) == ["C3_STAGE_A.sha256"]
    other = tmp_path / "elsewhere.sha256"
    other.write_text("x", encoding="utf-8")
    out2 = tmp_path / "c3b"
    with pytest.raises(SystemExit) as e:
        LF.main(["--out", str(out2), "--stage-a", str(other), "--list", str(tmp_path / "nope.csv")])
    assert e.value.code == 2 and not out2.exists()


ARFF = """% a test ARFF
@relation 'x'
@attribute 'class' {'0','1'}
@attribute 'V1' numeric
@attribute "V 2" REAL
@attribute 'V3' {'a','b,c'}
@attribute 'rid' integer
@attribute 'skip' numeric
@data
'1',2,0.5,'a',1,3
'0',?,1.5,'b,c',2,4
?,1,2,'a',3,5
"1",4,2.5,'a',4,6
"""


def _arff_root(tmp_path, monkeypatch, text=ARFF, listed=True):
    import json
    from pathlib import Path
    monkeypatch.setattr(LF, "ROOT", tmp_path)
    p = tmp_path / LF.ARFF_DIR / "dataset_9100.arff"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))
    man = tmp_path / LF.DATA_MANIFEST
    if listed:
        man.write_text(json.dumps(dict(path=f"{LF.ARFF_DIR}/dataset_9100.arff", sha256=hashlib.sha256(p.read_bytes()).hexdigest())) + "\n",
                       encoding="utf-8")
    return Path(p)


def test_tl13_arff_header_fallback_for_a_failed_feature_record(tmp_path, monkeypatch):
    """TL13 (controller ruling PRP4-S36, table 41147): when the OpenML feature record fails, names and types come from the header of the
    manifest-listed local ARFF (no value read), ignore and row-id flags from the description, feature_source = arff_header in the frame row;
    an unreadable parquet falls back to the ARFF target column alone (label_count_path target_column_arff). Without a manifest-listed ARFF
    the fetch error stands; a changed ARFF exits 2."""
    import urllib.error
    p = _arff_root(tmp_path, monkeypatch)
    desc = {"default_target_attribute": "class", "ignore_attribute": ["skip"], "row_id_attribute": "rid", "description": "d",
            "parquet_url": "https://example.invalid/x.pq"}

    def get_json(url):
        if "/data/features/" in url:
            raise urllib.error.HTTPError(url, 500, "Internal Server Error", None, None)
        raise AssertionError("description and qualities come from the cache")
    monkeypatch.setattr(LF, "_get_json", get_json)
    monkeypatch.setattr(LF, "_download", lambda url: b"PAR1 truncated")
    feats = LF.arff_header_features(p, desc)
    assert [(f["index"], f["name"], f["data_type"]) for f in feats] == [("0", "class", "nominal"), ("1", "V1", "numeric"),
                                                                       ("2", "V 2", "numeric"), ("3", "V3", "nominal"),
                                                                       ("4", "rid", "numeric"), ("5", "skip", "numeric")]
    assert feats[0]["nominal_value"] == ["0", "1"] and feats[3]["nominal_value"] == ["a", "b,c"]
    assert [f["is_target"] for f in feats][0] == "true" and feats[4]["is_row_identifier"] == "true" and feats[5]["is_ignore"] == "true"
    cache = {"description": {"9100": desc}, "qualities": {"9100": {"NumberOfInstances": "4", "MinorityClassSize": "1"}}}
    row, counts = LF.frame_row(dict(id="9100", name="t", task="clf"), cache)
    assert row["feature_source"] == "arff_header" and cache["feature_source"]["9100"] == "arff_header"
    assert [e[1] for e in LF.eligible_columns(cache["features"]["9100"], "class")] == ["V1", "V 2"]
    assert counts["counts"] == {"1": 2, "0": 1} and counts["path"] == "target_column_arff" and row["label_count_path"] == "target_column_arff"
    assert counts["parquet_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and row["pos_label"] == "0"
    assert list(row) == list(LF.FRAME_COLUMNS)
    # a JSON record keeps openml_json
    monkeypatch.setattr(LF, "_get_json", lambda url: {"data_features": {"feature": [dict(f) for f in FEATS]}})
    c2 = {}
    LF.fetch_feature_record(77, c2)
    assert c2["feature_source"]["77"] == "openml_json"
    # no manifest row: the fetch error stands; a changed file exits 2
    monkeypatch.setattr(LF, "_get_json", get_json)
    _arff_root(tmp_path, monkeypatch, listed=False)
    (tmp_path / LF.DATA_MANIFEST).unlink()
    with pytest.raises(urllib.error.HTTPError):
        LF.fetch_feature_record(9100, {"description": {"9100": desc}})
    _arff_root(tmp_path, monkeypatch)
    p.write_bytes(ARFF.replace("2,0.5", "9,0.5").encode("utf-8"))
    with pytest.raises(SystemExit) as e:
        LF.fetch_feature_record(9100, {"description": {"9100": desc}})
    assert e.value.code == 2

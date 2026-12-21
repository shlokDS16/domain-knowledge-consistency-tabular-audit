"""Tests TS1 to TS13 of CONF_PLAN_FINAL.md Section 10.3 for c3_signs.py (TS2 changed, TS11 to TS13 new; D7)."""
from __future__ import annotations

import copy
import csv
import io
import json

import pytest

import c3_constants as C
import c3_signs as S

DESC = "Patients of higher age have increased risk. BMI is associated with lower survival."
URL = "https://example.org/paper"
SRC = "In this cohort the systolic pressure rises with risk; higher pressure predicts worse outcome."


ALIASES = {"age": ["age"], "bmi": ["bmi", "body mass index"], "bp": ["bp", "pressure"]}


def frame(did=9001, elig=((1, "age"), (3, "bmi"), (4, "bp")), feasible="true"):
    return dict(id=str(did), name=f"t{did}", task="clf", target="class", pos_label="yes",
                eligible_json=json.dumps([[i, n, "numeric"] for i, n in elig]), ctrl_a_pos="0", ctrl_b_pos="1", feasible=feasible,
                frame_sentence="f")


def ent(col, sign, passage=None, term=None, citation="OpenML description", cls="D"):
    if sign == "none":
        return {"column": col, "sign": "none"}
    return {"column": col, "sign": sign, "class": cls, "citation": citation, "passage": passage, "term": term or col, "cue": "x"}


CTRL = [{"column": "ctrl_a", "sign": "+"}, {"column": "ctrl_b", "sign": "-"}]


def out(entries, status="ok"):
    return dict(status=status, parsed=CTRL + entries, canary=True)


def srcs(texts=None):
    return dict(description_norm=S.normalise(DESC), texts=texts if texts is not None else {URL: S.normalise(SRC)})


V_AGE = ent("age", "+", "Patients of higher age have increased risk.")
V_BMI = ent("bmi", "-", "BMI is associated with lower survival.", term="bmi")
V_BP = ent("bp", "+", "higher pressure predicts worse outcome", term="pressure", citation=URL)


def test_ts1_normalisation():
    """TS1: NFKC, typographic quotes and dashes, line-end hyphenation, case and whitespace."""
    assert S.normalise("ﬁrst  “Quoted” — x") == 'first "quoted" - x'
    assert S.normalise("risk in- \n creases with\tAGE") == "risk increases with age"
    assert S.normalise("it’s  − 2") == "it's - 2"
    assert S.normalise("") == ""


def test_ts2_each_part_fails_alone():
    """TS2 (changed): (i) not in source, (ii) no alias, no direction word, alias and direction word in different sentences, each alone."""
    dn = S.normalise("Patients of higher age have increased risk. Age was recorded. The test was done; high values were common.")
    al = ["age"]
    assert S.passage_passes("Patients of higher age have increased risk.", al, dn, []) == (True, "ok")
    assert S.passage_passes("Patients of higher age have greatly increased risk.", al, dn, []) == (False, "not_in_source")
    assert S.passage_passes("Patients of higher age have increased risk.", ["weight"], dn, []) == (False, "no_alias")
    assert S.passage_passes("Age was recorded.", al, dn, []) == (False, "no_direction_word")
    assert S.passage_passes("Age was recorded. The test was done; high values were common.", al, dn, []) == (False, "not_same_sentence")
    assert S.passage_passes("higher pressure predicts", ["pressure"], "", [S.normalise(SRC)]) == (True, "ok")
    assert S.passage_passes("Patients of higher age have increased risk.", [("age", "A1")], dn, []) == (True, "ok")


def test_ts3_invented_passage_unsigned():
    """TS3: one invented passage (by either validator) leaves that feature unsigned."""
    inv = ent("age", "+", "Age is strongly increasing the risk of death.")
    d = S.table_decision(frame(), out([V_AGE, V_BMI]), out([inv, V_BMI]), srcs(), ALIASES)
    assert [s["feature"] for s in d["signed"]] == ["bmi"] and d["accepted"]
    d = S.table_decision(frame(elig=((1, "age"),)), out([V_AGE]), out([inv]), srcs(), ALIASES)
    assert not d["accepted"] and d["reason"] == "passage check failed" and "not_in_source" in d["detail"]


def test_ts4_disagreement_truth_table():
    """TS4: +/+ signs, +/- and +/none and none/none and a missing answer do not."""
    a, b, n = {"sign": "+"}, {"sign": "-"}, {"sign": "none"}
    assert S.sign_feature(a, dict(a), True, True) == "+"
    assert S.sign_feature(b, dict(b), True, True) == "-"
    assert S.sign_feature(a, b, True, True) is None
    assert S.sign_feature(a, n, True, True) is None
    assert S.sign_feature(n, dict(n), True, True) is None
    assert S.sign_feature(a, None, True, True) is None
    assert S.sign_feature(a, dict(a), True, False) is None


def test_ts5_failed_control():
    """TS5: a failed control voids that validator and rejects the table with the reason 'frame control failed'."""
    bad = [{"column": "ctrl_a", "sign": "-"}, {"column": "ctrl_b", "sign": "-"}, V_AGE, ent("bmi", "none"), ent("bp", "none")]
    good = CTRL + [V_AGE, ent("bmi", "none"), ent("bp", "none")]
    fr = frame()
    assert S.validator_table_status(bad, fr, []) == "frame_control_failed"
    assert S.validator_table_status(good, fr, []) == "ok"
    assert S.validator_table_status(good, fr, ["V1 event 1: tool_use"]) == "void"
    assert S.validator_table_status(good[:-1], fr, []) == "void"
    assert S.validator_table_status(None, fr, []) == "void"
    d = S.table_decision(fr, dict(status="frame_control_failed", parsed=bad, canary=True), dict(status="ok", parsed=good, canary=True), srcs())
    assert d["reason"] == "frame control failed" and d["detail"] == "V1" and not d["accepted"]


def test_ts6_fetch_failure_source_unavailable():
    """TS6: a passage that cites a source whose fetch failed (text None) gives 'source unavailable'."""
    d = S.table_decision(frame(elig=((4, "bp"),)), out([V_BP]), out([V_BP]), srcs({URL: None}), ALIASES)
    assert not d["accepted"] and d["reason"] == "source unavailable"
    d = S.table_decision(frame(elig=((4, "bp"),)), out([V_BP]), out([V_BP]), srcs(), ALIASES)
    assert d["accepted"] and d["signed"][0]["sign"] == "+"


def test_ts7_reason_precedence():
    """TS7: no eligible column > infeasible minority > frame control failed > validator output void > no agreeing sign > source
    unavailable > passage check failed."""
    fc = dict(status="frame_control_failed", parsed=CTRL, canary=True)
    void = dict(status="void", parsed=None, canary=True)
    assert S.table_decision(frame(elig=()), fc, void, srcs())["reason"] == "no eligible column"
    assert S.table_decision(frame(feasible="false"), fc, void, srcs())["reason"] == "infeasible minority"
    assert S.table_decision(frame(), fc, void, srcs())["reason"] == "frame control failed"
    assert S.table_decision(frame(), out([V_AGE]), void, srcs())["reason"] == "validator output void (tool use or malformed)"
    nag = S.table_decision(frame(), out([V_AGE]), out([ent("age", "-", "x")]), srcs(), ALIASES)
    assert nag["reason"] == "no agreeing sign"
    inv = ent("age", "+", "invented text increases")
    mix = S.table_decision(frame(elig=((1, "age"), (4, "bp"))), out([inv, V_BP]), out([inv, V_BP]), srcs({URL: None}), ALIASES)
    assert mix["reason"] == "source unavailable"
    assert tuple(C.REJECTION_REASONS) == ("no eligible column", "infeasible minority", "frame control failed",
                                         "validator output void (tool use or malformed)", "no agreeing sign", "source unavailable",
                                         "passage check failed")


def _derive_inputs():
    frames = [frame(9002, elig=((4, "bp"), (1, "age"), (3, "bmi"))), frame(9001)]
    good = CTRL + [V_BP, V_AGE, V_BMI]
    outputs = {9001: {"V1": dict(parsed=copy.deepcopy(good), flags=[]), "V2": dict(parsed=copy.deepcopy(good), flags=[])},
               9002: {"V1": dict(parsed=copy.deepcopy(good), flags=[]), "V2": dict(parsed=None, flags=[])}}
    return frames, outputs, {9001: srcs(), 9002: srcs()}, {"V1": True, "V2": True}, {9001: ALIASES, 9002: ALIASES}


def test_ts8_index_order():
    """TS8: signed features are written in OpenML feature index order, tables in id order."""
    signs, rej, summ = S.derive(*_derive_inputs())
    rows = list(csv.DictReader(io.StringIO(signs.decode())))
    assert [(r["id"], r["feature_index"]) for r in rows] == [("9001", "1"), ("9001", "3"), ("9001", "4")]
    assert all(r["k_pass"] == "1" for r in rows)
    rj = list(csv.DictReader(io.StringIO(rej.decode())))
    assert [(r["id"], r["reason"]) for r in rj] == [("9002", "validator output void (tool use or malformed)")]
    sm = json.loads(summ)
    assert sm["K_pass"] == 1 and sm["accepted_ids"] == [9001] and sm["rejections"]["validator output void (tool use or malformed)"] == 1


def test_ts9_identical_bytes():
    """TS9: identical inputs give identical output bytes."""
    a = S.derive(*_derive_inputs())
    b = S.derive(*_derive_inputs())
    assert a == b


def test_ts10_no_network():
    """TS10: the sign derivation makes no network call (sockets blocked by conftest) and imports no HTTP client of its own."""
    import inspect
    src = inspect.getsource(S)
    assert "urllib" not in src and "requests" not in src and "http" not in src.replace("https://", "")
    S.derive(*_derive_inputs())


def test_ts11_whole_word_matching():
    """TS11: whole-word matching: 'age' does not match inside 'percentage'; phrase entries such as 'risk factor' match only as phrases."""
    assert S.has_word("the percentage rose", "age") is False
    assert S.has_word("the age rose", "age") is True
    assert S.has_word("age", "age") and S.has_word("(age)", "age") and S.has_word("x_age_y", "age")
    assert S.has_word("a known risk factor for x", "risk factor") is True
    assert S.has_word("a known risk factors for x", "risk factor") is False
    assert S.has_word("the risk of this factor", "risk factor") is False
    assert S.has_word("age2", "age") is False
    assert S.sentences("a b. c d? e; f g! h") == ["a b.", "c d?", "e;", "f g!", "h"]
    assert S.sentences("no break.here ok") == ["no break.here ok"]
    # a lexicon entry inside a longer word does not count: 'higher' present, 'high' absent as a whole word
    assert S.passage_passes("agency", ["age"], "agency", []) == (False, "no_alias")
    assert S.passage_passes("age is highlighted", ["age"], "age is highlighted", []) == (False, "no_direction_word")
    assert S.passage_passes("age is a risk factor", ["age"], "age is a risk factor", []) == (True, "ok")
    assert S.passage_passes("age is a risk factors", ["age"], "age is a risk factors", []) == (False, "no_direction_word")


def _raw_tree(tmp_path, with_poison=True):
    """A tmp C-3 directory: frames, cache, aliases, index, post-lock canaries and validator_raw/ with .done units (9001), plus _staging/ and
    _interrupted/ holding answers that would change the decision if they were read."""
    c3 = tmp_path / "c3"
    raw = c3 / "validator_raw"
    raw.mkdir(parents=True)
    fr = frame(9001)
    cols = ["task", "target", "pos_label", "eligible_json", "ctrl_a_pos", "ctrl_b_pos", "feasible", "frame_sentence", "id", "name"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerow({k: fr[k] for k in cols})
    (c3 / "C3_FRAMES.csv").write_text(buf.getvalue(), encoding="utf-8")
    (c3 / "c3_openml_frames_cache.json").write_text(json.dumps({"description": {"9001": {"description": DESC}}}), encoding="utf-8")
    (c3 / "C3_ALIASES.csv").write_text("id,column,alias,rule\n9001,age,age,A1\n9001,bmi,bmi,A1\n9001,bp,pressure,A4\n", encoding="utf-8")
    (c3 / "sources").mkdir()
    (c3 / "sources" / "INDEX.csv").write_text("ref,outcome,text_path\n", encoding="utf-8")
    for v in C.VALIDATORS:
        (c3 / "canary" / "post_lock").mkdir(parents=True, exist_ok=True)
        (c3 / "canary" / "post_lock" / f"{v}.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    good = CTRL + [V_AGE, V_BMI, ent("bp", "none")]
    for v in C.VALIDATORS:
        (raw / f"9001_{v}.json").write_text(json.dumps(good), encoding="utf-8")
        (raw / f"9001_{v}.transcript.jsonl").write_text("", encoding="utf-8")
    (raw / "9001.done").write_text("{}", encoding="utf-8")
    if with_poison:
        poison = CTRL + [ent("age", "-", "Patients of higher age have increased risk."), ent("bmi", "none"), ent("bp", "none")]
        st = raw / "_staging" / "9001"
        st.mkdir(parents=True)
        for v in C.VALIDATORS:
            (st / f"9001_{v}.json").write_text(json.dumps(poison), encoding="utf-8")
        it = raw / "_interrupted" / "9001_1"
        it.mkdir(parents=True)
        (it / "9001_V1.json").write_text(json.dumps(poison), encoding="utf-8")
        (it / "9001_V2.json").write_text(json.dumps(good), encoding="utf-8")
        it2 = raw / "_interrupted" / "9001_2"
        it2.mkdir(parents=True)
        (it2 / "9001_V1.json").write_text(json.dumps(good), encoding="utf-8")
    return c3


def test_ts12_staging_and_interrupted_never_enter_a_decision(tmp_path):
    """TS12: files under _staging/ and _interrupted/ never enter a decision; _interrupted/ is only counted and compared by SHA-256."""
    c3 = _raw_tree(tmp_path)
    signs, rej, summ = S.derive(*S.load_inputs(c3))
    clean = _raw_tree(tmp_path / "x", with_poison=False)
    signs0, rej0, summ0 = S.derive(*S.load_inputs(clean))
    assert signs == signs0 and rej == rej0
    rows = list(csv.DictReader(io.StringIO(signs.decode())))
    assert [(r["feature"], r["sign"]) for r in rows] == [("age", "+"), ("bmi", "-")]
    sm, sm0 = json.loads(summ), json.loads(summ0)
    assert (sm["interruptions"], sm["tables_rerun"], sm["reruns_differ"]) == (2, 1, 1)     # 9001_1 differs (V1), 9001_2 equals the rerun
    assert (sm0["interruptions"], sm0["tables_rerun"], sm0["reruns_differ"]) == (0, 0, 0)
    for k in ("validators", "K_pass", "rejections"):
        assert sm[k] == sm0[k]
    assert set(sm["validators"]["V1"]["failed_by_part"]) == {"not_in_source", "no_alias", "no_direction_word", "not_same_sentence"}
    # a table without .done is refused, not read from staging
    (c3 / "validator_raw" / "9001.done").unlink()
    with pytest.raises(S.V.Refusal):
        S.load_inputs(c3)


def test_ts13_term_and_cue_change_no_decision():
    """TS13: changing the validator's term or cue changes no decision (and no byte of the outputs)."""
    base = _derive_inputs()
    base_bytes = S.derive(*base)
    alt = copy.deepcopy(base)
    for v in ("V1", "V2"):
        for e in alt[1][9001][v]["parsed"]:
            if "term" in e:
                e["term"] = "zzz not in passage"
                e["cue"] = ""
    assert S.derive(*alt) == base_bytes
    fr = frame()
    a = S.table_decision(fr, out([V_AGE, V_BMI]), out([V_AGE, V_BMI]), srcs(), ALIASES)
    b = S.table_decision(fr, out([dict(V_AGE, term="q", cue="w"), V_BMI]), out([dict(V_AGE, term="", cue=""), V_BMI]), srcs(), ALIASES)
    assert a == b
    assert [s["feature"] for s in a["signed"]] == [s["feature"] for s in b["signed"]] == ["age", "bmi"]


def test_ts_summary_parts_and_shares():
    """TS2/TS11 support: the summary carries the failure share per check part and the interruption counts."""
    frames, outputs, s, can, al = _derive_inputs()
    inv = ent("age", "+", "Age is strongly increasing the risk of death.")
    outputs[9001]["V1"]["parsed"] = CTRL + [inv, V_BMI, V_BP]
    sm = json.loads(S.derive(frames, outputs, s, can, al, dict(interruptions=3, tables_rerun=2, reruns_differ=1))[2])
    v1 = sm["validators"]["V1"]
    assert v1["failed_by_part"]["not_in_source"] == 1 and v1["share_failed_by_part"]["not_in_source"] == pytest.approx(1 / v1["passages"])
    assert (sm["interruptions"], sm["tables_rerun"], sm["reruns_differ"]) == (3, 2, 1)

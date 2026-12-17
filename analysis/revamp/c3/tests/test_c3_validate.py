"""Tests TV1 to TV16 of CONF_PLAN_FINAL.md Section 10.3 for c3_validate.py (deltas D4 to D6 and E6), plus a main() round trip."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import pathlib
import re

import pytest

import c3_constants as C
import c3_validate as V

FRAME = dict(id="9001", name="toy", task="clf", target="class", pos_label="yes",
             eligible_json=json.dumps([[1, "age", "numeric"], [3, "bmi", "numeric"]]), ctrl_a_pos="1", ctrl_b_pos="0",
             frame_sentence=C.FRAME_SENTENCE["clf"].format(pos="yes", target="class"), feasible="true")
TEMPLATE = ("Table {{OPENML_ID}} ({{NAME}}).\n{{FRAME_SENTENCE}}\nColumns:\n{{COLUMNS}}\nDescription:\n{{DESCRIPTION}}\n"
            + C.PROMPT_FINAL_LINE + "\n")
CFG = {"argv": ["fake-cli", "-p"], "transcript_format": "claude-stream-json", "cli_version": "x", "model_requested": "m",
       "transport_patterns": ["rate limit", "usage limit", "401", "ECONNRESET"]}
CFGS = {"V1": CFG, "V2": CFG}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------------------ TV1, TV14
def _stage_root(tmp_path, *, rows=1, chain_ok=True, n_receipts=2, label=None, proto_digest=None, stage_digest=None, mutate=None):
    """A fixture root holding two protocol files, the lock, a stage-A manifest over two files, receipts and a chained ledger."""
    root = tmp_path / "root"
    (root / "p").mkdir(parents=True)
    (root / "s").mkdir()
    pf = ["p/a.txt", "p/b.txt"]
    (root / pf[0]).write_bytes(b"protocol a\n")
    (root / pf[1]).write_bytes(b"protocol b\n")
    (root / "s" / "f1.txt").write_bytes(b"stage one\n")
    (root / "s" / "f2.txt").write_bytes(b"stage two\n")
    pdig = V.write_protocol_lock(pf, root=root, out=root / "lock.sha256")
    (root / "man.sha256").write_bytes("".join(f"{sha((root / f).read_bytes())}  {f}\n" for f in ("s/f1.txt", "s/f2.txt")).encode())
    sdig = sha((root / "man.sha256").read_bytes())
    (root / "rec.json").write_text(json.dumps({"records": [{"ok": True}] * n_receipts + [{"ok": False}]}), encoding="utf-8")
    lines = [json.dumps({"x": 1}) + "\n"]
    for k in range(rows):
        prev = sha("".join(lines).encode()) if chain_ok else "0" * 64
        lines.append(json.dumps({"c3_label": label or C.STAGE_LABELS["A"], "c3_protocol_sha256": proto_digest or pdig,
                                 "c3_stageA_sha256": stage_digest or sdig, C.LEDGER_CHAIN_KEY: prev}) + "\n")
    (root / "ledger.jsonl").write_bytes("".join(lines).encode())
    if mutate:
        mutate(root)
    cfg = dict(root=str(root), protocol_lock="lock.sha256", stage_a_manifest="man.sha256", amendments="amend.jsonl", receipts_a="rec.json",
               protocol_files=pf)
    return root, cfg


def test_tv1_check_stage_a_refusals(tmp_path):
    """TV1: check_stage_a refuses (exit 2) on 0 rows, 2 rows, a digest mismatch, a protocol-manifest mismatch, a stage-A file that does not
    re-hash, a broken chain link, fewer than two stage-A receipts; and passes on a consistent fixture."""
    root, cfg = _stage_root(tmp_path / "ok")
    V.check_stage_a(root / "ledger.jsonl", cfg)
    cases = {
        "0 rows": dict(label="C3-OTHER"),
        "2 rows": dict(rows=2),
        "protocol digest": dict(proto_digest="ab" * 32),
        "stage digest": dict(stage_digest="cd" * 32),
        "chain": dict(chain_ok=False),
        "receipts": dict(n_receipts=1),
        "protocol file": dict(mutate=lambda r: (r / "p" / "b.txt").write_bytes(b"changed\n")),
        "stage file": dict(mutate=lambda r: (r / "s" / "f2.txt").write_bytes(b"changed\n")),
        "lock lists other files": dict(mutate=lambda r: (r / "lock.sha256").write_bytes(((r / "lock.sha256").read_bytes().splitlines(True)[0]))),
    }
    for name, kw in cases.items():
        root, cfg = _stage_root(tmp_path / name.replace(" ", "_"), **kw)
        with pytest.raises(V.Refusal) as e:
            V.check_stage_a(root / "ledger.jsonl", cfg)
        assert e.value.code == 2, name
    root, cfg = _stage_root(tmp_path / "missing")
    with pytest.raises(V.Refusal) as e:
        V.check_stage_a(root / "nope.jsonl", cfg)
    assert e.value.code == 2


def test_tv14_lock_writes_manifest_and_refuses_overwrite(tmp_path):
    """TV14: `lock` writes the sha256sum manifest, returns its digest, refuses to overwrite it, and writes nothing when a file is missing."""
    root = tmp_path / "root"
    (root / "d").mkdir(parents=True)
    (root / "d" / "a").write_bytes(b"A")
    (root / "d" / "b").write_bytes(b"B")
    out = root / "lock.sha256"
    dig = V.write_protocol_lock(["d/a", "d/b"], root=root, out=out)
    assert out.read_bytes() == f"{sha(b'A')}  d/a\n{sha(b'B')}  d/b\n".encode() and dig == sha(out.read_bytes())
    with pytest.raises(V.Refusal) as e:
        V.write_protocol_lock(["d/a"], root=root, out=out)
    assert e.value.code == 2 and out.read_bytes().startswith(sha(b"A").encode()) and len(out.read_bytes().splitlines()) == 2
    out2 = root / "lock2.sha256"
    with pytest.raises(V.Refusal):
        V.write_protocol_lock(["d/a", "d/zzz"], root=root, out=out2)
    assert not out2.exists()
    assert len(C.PROTOCOL_FILES) == 11 and "research/revamp/design/c3_eligibility_final.csv" in C.PROTOCOL_FILES


# ------------------------------------------------------------------------------------------------------------ units
GOOD = [{"column": "age", "sign": "+", "class": "D", "citation": "https://e.org/p", "passage": "Higher age increases risk.",
         "term": "age", "cue": "increases", "cut": None},
        {"column": "ctrl_a", "sign": "+"}, {"column": "ctrl_b", "sign": "-"}, {"column": "bmi", "sign": "none"}]
CLAUDE_CLEAN = "\n".join(json.dumps(e) for e in (
    {"type": "system", "subtype": "init", "model": "claude-sonnet", "tools": []},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "[]"}]}},
    {"type": "result", "subtype": "success", "result": "[]"})).encode()
CLAUDE_TOOL = "\n".join(json.dumps(e) for e in (
    {"type": "system", "subtype": "init", "model": "claude-sonnet"},
    {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebFetch", "input": {"url": "https://x"}}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "content": "page"}]}},
    {"type": "result", "result": "[]"})).encode()
CODEX_CLEAN = "\n".join(json.dumps(e) for e in (
    {"type": "thread.started", "thread_id": "t"},
    {"type": "item.completed", "item": {"id": "i0", "type": "agent_message", "text": "[]"}},
    {"type": "turn.completed", "usage": {}})).encode()
CODEX_TOOL = "\n".join(json.dumps(e) for e in (
    {"type": "item.started", "item": {"id": "i0", "type": "command_execution", "command": "cat C3_SIGN_PROTOCOL.md"}},
    {"type": "item.completed", "item": {"id": "i1", "type": "web_search", "query": "q"}},
    {"type": "item.completed", "item": {"id": "i2", "type": "agent_message", "text": "[]"}})).encode()


def _ist(h, m):
    return dt.datetime(2026, 12, 20, h, m, tzinfo=dt.timezone(dt.timedelta(seconds=C.IST_OFFSET_S))).timestamp()


class Clock:
    def __init__(self, t):
        self.t = t
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(round(s, 3))
        self.t += s


def ok_runner(v, wd, prompt, cfg):
    return json.dumps(GOOD).encode(), CLAUDE_CLEAN, {"validator": v}


def ok_http(url):
    return 200, url, "text/plain", b"Higher age increases risk."


def run_unit(tmp_path, did=9001, runner=ok_runner, http=ok_http, **kw):
    fr = dict(FRAME, id=str(did))
    return V.validate_table(fr, "desc", CFGS, b"protocol", TEMPLATE, tmp_path / "base", runner=runner, http=http, now=lambda: _ist(12, 0),
                            sleep=lambda s: None, **kw)


def test_tv2_resume_rule(tmp_path):
    """TV2: a .done table is skipped; a staging directory moves to _interrupted/<id>_<n>/ with n incremented on a second interruption, logged,
    and the table is rerun from its first call; a .done whose files do not re-hash exits 2; no transcript is in validator_raw/ before the
    unit completes; the .done marker is written last."""
    seen = []

    def spy_runner(v, wd, prompt, cfg):
        seen.append(sorted(p.name for p in V.RAW_DIR.glob("9001_*")))      # nothing of this table directly in validator_raw/ yet
        return ok_runner(v, wd, prompt, cfg)
    order = []
    real_canon = V.canon

    def canon_spy(o):
        if isinstance(o, dict) and "files" in o:      # the .done record: every file and the RAW.sha256 lines must exist by now
            order.append((sorted(p.name for p in V.RAW_DIR.glob("9001_*")), len((V.RAW_DIR / "RAW.sha256").read_text().splitlines())))
        return real_canon(o)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(V, "canon", canon_spy)
        run_unit(tmp_path, runner=spy_runner)
    assert seen == [[], []]
    assert V.done_path(9001).is_file() and order and len(order[0][0]) == 5 and order[0][1] == 5
    assert not V.staging_dir(9001).exists()
    st = V.resume_state()
    assert st["done"] == [9001] and st["quarantined"] == []
    with pytest.raises(V.Refusal):                       # a completed table is never rerun
        run_unit(tmp_path)
    # two interruptions of table 9002
    for k in (1, 2):
        V.stage_write(9002, "9002_V1.json", b"[]")
        st = V.resume_state()
        assert [(d, p.name) for d, p in st["quarantined"]] == [(9002, f"9002_{k}")]
        assert (V.RAW_DIR / "_interrupted" / f"9002_{k}" / "9002_V1.json").is_file()
    recs = [json.loads(x) for x in (V.RAW_DIR / "VALIDATION_LOG.jsonl").read_text().splitlines()]
    assert [(r["table"], r["interruption"], r["calls_answered"]) for r in recs] == [(9002, 1, ["V1"]), (9002, 2, ["V1"])]
    assert recs[0]["files"] == {"9002_V1.json": sha(b"[]")} and recs[0]["utc"].endswith("Z")
    run_unit(tmp_path, did=9002)                         # rerun from the first call
    assert V.done_path(9002).is_file()
    # a .done whose file does not re-hash stops the runner
    (V.RAW_DIR / "9001_V1.json").write_bytes(b"tampered")
    with pytest.raises(V.Refusal) as e:
        V.resume_state()
    assert e.value.code == 2


def test_tv3_prompt_known_hash():
    """TV3: the rendered prompt of a fixture frame has a known SHA-256 (deterministic; controls at their recorded positions)."""
    pr = V.render_prompt(TEMPLATE, FRAME, "A toy description.")
    assert hashlib.sha256(pr.encode("utf-8")).hexdigest() == KNOWN_TV3
    names = [c["name"] for c in V.column_list(FRAME)]
    assert names == ["ctrl_b", "age", "ctrl_a", "bmi"]
    assert "{{" not in pr


KNOWN_TV3 = "0cfbb47a18a81288a44325a081dd43d1bd95d4ccf45fa9a2488b37f5d3a441d2"   # re-recorded after 13.3 (final line), text checked by eye


def test_tv4_clean_dir_three_files(tmp_path):
    """TV4: the clean directory (outside the project) holds exactly three files (protocol, prompt, table metadata; no eligibility CSV) and,
    with a configuration-home setting, one empty per-call configuration directory; anything else refuses."""
    assert V.ALLOWED_FILES == ("C3_SIGN_PROTOCOL.md", "prompt.txt", "table_meta.json")
    files = {n: b"x" for n in V.ALLOWED_FILES}
    d = V.make_clean_dir(tmp_path / "base", 9001, "V1", files)
    assert sorted(p.name for p in d.iterdir()) == sorted(V.ALLOWED_FILES)
    d2 = V.make_clean_dir(tmp_path / "base", 9001, "V2", files, {"config_home_env": "CLAUDE_CONFIG_DIR"})
    assert sorted(p.name for p in d2.iterdir()) == sorted(V.ALLOWED_FILES + ("cfg_home",)) and not list((d2 / "cfg_home").iterdir())
    with pytest.raises(V.Refusal):
        V.make_clean_dir(tmp_path / "base", 9001, "V1", {**files, "c3_eligibility_final.csv": b"y"})
    with pytest.raises(V.Refusal):
        V.make_clean_dir(tmp_path / "base", 9001, "V1", {k: b"x" for k in list(files)[:2]})
    with pytest.raises(V.Refusal):
        V.make_clean_dir(V.ROOT / "runs" / "never_created_c3_test", 9001, "V1", files)
    assert not (V.ROOT / "runs" / "never_created_c3_test").exists()


def test_tv5_scanner_both_clis():
    """TV5: the transcript scanner flags tool, file and web events of both CLIs and passes clean transcripts."""
    assert V.scan_transcript("V2", CLAUDE_CLEAN) == []
    assert V.scan_transcript("V1", CODEX_CLEAN) == []
    assert len(V.scan_transcript("V2", CLAUDE_TOOL)) == 2
    assert len(V.scan_transcript("V1", CODEX_TOOL)) == 2
    assert V.extract_final_text("V2", CLAUDE_CLEAN, "claude-stream-json") == b"[]"
    assert V.extract_final_text("V1", CODEX_TOOL, "codex-jsonl") == b"[]"
    assert V.reported_model(CLAUDE_CLEAN) == "claude-sonnet"


def test_tv6_transport_waits_without_limit_and_answers_never_retried(tmp_path):
    """TV6: zero bytes or a recorded pattern is a transport failure retried after 60, 600, 3600, 3600, ... s without limit, each attempt
    logged; a call with a model answer (also a void or malformed one, or an answer-shaped output with a non-zero exit) is never retried."""
    assert V.classify_transport(0, b"", b"", CFG) is True
    assert V.classify_transport(1, b"Claude usage limit reached", b"", CFG) is True
    assert V.classify_transport(1, b"x", b"Error: 401 Unauthorized", CFG) is True
    assert V.classify_transport(0, b"x", b"rate limit mentioned in a warning", CFG) is False
    assert V.classify_transport(1, b"[]", b"rate limit", CFG) is False
    assert V.classify_transport(1, b"I cannot answer", b"boom", CFG) is False
    assert V.classify_transport(None, b"", b"", CFG) is True
    fail = (b"", b"err", None, "t0", "t1", "TimeoutExpired")
    limit = (b'{"type":"result","result":"Claude usage limit reached"}\n', b"", 1, "t0", "t1", None)
    seq = [fail, limit, fail, fail, fail, (CLAUDE_CLEAN, b"", 0, "t2", "t3", None)]
    calls, sleeps = [], []

    def call(argv, wd, prompt, timeout):
        calls.append(timeout)
        return seq[len(calls) - 1]
    raw, tr, meta = V.run_validator("V2", tmp_path, "p", CFG, call=call, sleep=sleeps.append)
    assert len(calls) == 6 and set(calls) == {900} and sleeps == [60, 600, 3600, 3600, 3600] and raw == b"[]"
    assert meta["retried"] and meta["transport_failures"] == 5 and [a["transport_failure"] for a in meta["attempts"]] == [True] * 5 + [False]
    log = V.LOG.read_text(encoding="utf-8")
    assert log.count("attempt") >= 6 and "transport_failure=True" in log
    for answer, rc in ((b"not json at all", 0), (b"[]", 1), (b"{}", 0)):
        res = json.dumps({"type": "result", "result": answer.decode()}).encode() + b"\n"
        calls.clear()
        seq[:] = [(res, b"rate limit", rc, "t0", "t1", None), (CLAUDE_CLEAN, b"", 0, "t2", "t3", None)]
        sleeps.clear()
        raw, tr, meta = V.run_validator("V2", tmp_path, "p", CFG, call=call, sleep=sleeps.append)
        assert len(calls) == 1 and not meta["retried"] and raw == answer and sleeps == []
    # configuration home and environment drops reach the child
    cfg = dict(CFG, config_home_env="CLAUDE_CONFIG_DIR", env_drop=["SOME_SECRET_VAR"])
    import os
    os.environ["SOME_SECRET_VAR"] = "s"
    try:
        wd = V.make_clean_dir(tmp_path / "b", 1, "V2", {n: b"x" for n in V.ALLOWED_FILES}, cfg)
        got = {}

        def call5(argv, w, prompt, timeout, env):
            got.update(env)
            return CLAUDE_CLEAN, b"", 0, "t", "t", None
        V.run_validator("V2", wd, "p", cfg, call=call5)
    finally:
        del os.environ["SOME_SECRET_VAR"]
    assert got["CLAUDE_CONFIG_DIR"] == str(wd / "cfg_home") and "SOME_SECRET_VAR" not in got


def test_tv7_raw_sha256_format(tmp_path):
    """TV7: RAW.sha256 lines are '<sha256>  <path>  <UTC>' (one per recorded file, written at record_unit) and the hashes match the bytes."""
    V.stage_write(1, "1_V1.json", b"abc")
    V.stage_write(1, "1_V1.transcript.jsonl", b"{}\n")
    V.record_unit(1)
    lines = (V.RAW_DIR / "RAW.sha256").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line, data in zip(lines, (b"abc", b"{}\n")):
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)  (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", line)
        assert m and m.group(1) == hashlib.sha256(data).hexdigest()
    assert (V.RAW_DIR / "1_V1.json").read_bytes() == b"abc" and V.done_path(1).is_file()
    V.stage_write(2, "2_V1.json", b"x")
    with pytest.raises(FileExistsError):
        V.stage_write(2, "2_V1.json", b"y")


CTRL_OK = '[{"column":"x","sign":"none"},{"column":"ctrl_a","sign":"+"},{"column":"ctrl_b","sign":"-"}]'


def test_tv8_canary_phases(tmp_path, monkeypatch):
    """TV8: canary token detection (case-insensitive) in both phases; pre_lock records <V>_<n>.json without a stage-A check; post_lock
    refuses without stage A and writes <V>.json once; the clean-directory base and the output directory can be redirected."""
    assert V.canary_tokens("uses tabpfn and a Sign File") == ["TabPFN", "sign file"]
    files = {n: b"x" for n in V.ALLOWED_FILES}

    def runner(text, tr=CLAUDE_CLEAN):
        return lambda v, wd, prompt, cfg: (text.encode(), tr, {"validator": v})
    out = tmp_path / "canary_out"
    bad = V.run_canary("V2", "pre_lock", CFG, files, tmp_path / "b", out, runner=runner("this is about monotonicity"))
    assert not bad["passed"] and bad["tokens_found"] == ["monoton"] and (out / "V2_1.json").is_file()
    ok = V.run_canary("V2", "pre_lock", CFG, files, tmp_path / "b", out, runner=runner(CTRL_OK))
    assert ok["passed"] and ok["attempt"] == 2 and (out / "V2_2.json").is_file() and (out / "V2_2.raw.txt").is_file()
    tool = V.run_canary("V1", "pre_lock", CFG, files, tmp_path / "b", out, runner=runner("[]", CODEX_TOOL))
    assert not tool["passed"] and tool["transcript_flags"] and (out / "V1_1.json").is_file()
    empty = V.run_canary("V1", "pre_lock", CFG, files, tmp_path / "b", out, runner=runner(""))
    assert not empty["passed"]
    # post_lock: refused without stage A, nothing written
    pl = tmp_path / "post"
    empty_ledger = tmp_path / "ledger.jsonl"
    empty_ledger.write_text("", encoding="utf-8")
    with pytest.raises(V.Refusal) as e:
        V.run_canary("V1", "post_lock", CFG, files, tmp_path / "b", pl, runner=runner("[]"), ledger=empty_ledger)
    assert e.value.code == 2 and not pl.exists()
    monkeypatch.setattr(V, "check_stage_a", lambda ledger, cfg=None: None)
    r = V.run_canary("V1", "post_lock", CFG, files, tmp_path / "b", pl, runner=runner(CTRL_OK), ledger=empty_ledger)
    assert r["passed"] and (pl / "V1.json").is_file() and r["phase"] == "post_lock"
    with pytest.raises(V.Refusal) as e:
        V.run_canary("V1", "post_lock", CFG, files, tmp_path / "b", pl, runner=runner("[]"), ledger=empty_ledger)
    assert e.value.code == 2 and json.loads((pl / "V1.json").read_text())["raw_sha256"] == r["raw_sha256"]
    assert V.canaries_passed("post_lock", pl) is False
    V.run_canary("V2", "post_lock", CFG, files, tmp_path / "b", pl, runner=runner(CTRL_OK), ledger=empty_ledger)
    assert V.canaries_passed("post_lock", pl) is True
    with pytest.raises(V.Refusal):
        V.run_canary("V1", "mid_lock", CFG, files, tmp_path / "b", pl, runner=runner("[]"))
    # red-team B5: deleting the record does not reopen the post-lock canary; the start marker and the first answer stay
    first_raw = (pl / "V1.raw.txt").read_bytes()
    (pl / "V1.json").unlink()
    with pytest.raises(V.Refusal) as e:
        V.run_canary("V1", "post_lock", CFG, files, tmp_path / "b", pl, runner=runner(CTRL_OK), ledger=empty_ledger)
    assert e.value.code == 2 and (pl / "V1.raw.txt").read_bytes() == first_raw and V.canaries_passed("post_lock", pl) is False
    (pl / "V1.started").unlink()                                          # even with the marker deleted, the old answer file blocks a rerun
    called = []
    with pytest.raises(V.Refusal):
        V.run_canary("V1", "post_lock", CFG, files, tmp_path / "b", pl, runner=lambda *a: called.append(1), ledger=empty_ledger)
    assert (pl / "V1.raw.txt").read_bytes() == first_raw and called == [] and not (pl / "V1.started").exists()
    pl2 = tmp_path / "post2"                                              # a passed record without its start marker does not count
    for v in C.VALIDATORS:
        V.run_canary(v, "post_lock", CFG, files, tmp_path / "b", pl2, runner=runner(CTRL_OK), ledger=empty_ledger)
    assert V.canaries_passed("post_lock", pl2) is True
    (pl2 / "V2.started").unlink()
    assert V.canaries_passed("post_lock", pl2) is False


def test_tv9_fetch_rule(tmp_path, monkeypatch):
    """TV9: attempts at 0, 60, 600 s; non-2xx and network failures count; three failures -> unavailable; the quiet window is waited out;
    the fixed user agent and no proxy are used."""
    ck = Clock(_ist(12, 0))
    seq = [OSError("x"), (503, "u", "text/plain", b""), (200, "https://e.org/p", "text/plain", b"Higher age increases risk.")]

    def http(url):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    row = V.fetch_source("https://e.org/p", tmp_path / "src", http=http, now=ck.now, sleep=ck.sleep)
    assert row["outcome"] == "ok" and row["attempts"] == 3 and ck.sleeps == [60.0, 540.0]
    assert (tmp_path / "src" / f"{row['sha256']}.txt").read_text(encoding="utf-8") == "Higher age increases risk."
    assert row["user_agent"] == C.FETCH_USER_AGENT
    ck = Clock(_ist(12, 0))
    row = V.fetch_source("https://e.org/q", tmp_path / "src", http=lambda u: (404, u, "text/html", b""), now=ck.now, sleep=ck.sleep)
    assert row["outcome"] == "unavailable" and row["reason"] == "http 404" and row["attempts"] == 3
    ck = Clock(_ist(23, 0))
    row = V.fetch_source("https://e.org/r", tmp_path / "src", http=lambda u: (200, u, "text/plain", b"text"), now=ck.now, sleep=ck.sleep)
    assert ck.sleeps == [7200.0] and row["outcome"] == "ok"
    assert V.in_quiet_window(_ist(0, 59)) and not V.in_quiet_window(_ist(1, 0)) and V.in_quiet_window(_ist(22, 30))
    # the real GET: fixed user agent, an empty proxy handler
    captured = {}

    class FakeResp:
        status, headers = 200, {"Content-Type": "text/plain"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def geturl(self):
            return "https://e.org/z"

        def read(self):
            return b"z"

    class FakeOpener:
        def open(self, req, timeout=None):
            captured["ua"] = req.get_header("User-agent")
            return FakeResp()

    def build_opener(*handlers):
        captured["handlers"] = handlers
        return FakeOpener()
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:1")
    monkeypatch.setattr(V.urllib.request, "build_opener", build_opener)
    assert V._http_get("https://e.org/z")[0] == 200 and captured["ua"] == C.FETCH_USER_AGENT
    assert captured["handlers"][0].proxies == {}
    V.clear_proxy_env()
    assert "HTTPS_PROXY" not in V.os.environ


# ------------------------------------------------------------------------------------------------------------ TV11
def net_run(seq, events):
    it = iter(seq)

    def run(cmd):
        events.append("net")
        return json.dumps(next(it))
    return run


NAMED = {"interface": "Wi-Fi", "ssid": "VIT"}
NET_CFG = {"network_command": ["netcmd"]}
GOOD_NET = {"interface": "Wi-Fi", "ssid": "VIT"}
BAD_NET = {"interface": "Wi-Fi", "ssid": "Home"}


def test_tv11_network_mismatch_waits_and_never_fetches_or_calls(tmp_path):
    """TV11: on another network the runner waits NETWORK_WAIT_S and checks again without limit; no fetch and no validator call happens
    meanwhile."""
    events, sleeps = [], []
    run = net_run([BAD_NET, BAD_NET, BAD_NET, GOOD_NET], events)
    cur = V.require_network(NAMED, NET_CFG, sleep=sleeps.append, run=run)
    assert cur["ssid"] == "VIT" and sleeps == [C.NETWORK_WAIT_S] * 3 and events == ["net"] * 4
    p = V.parse_network("    Name                   : Wi-Fi\n    SSID                   : VIT\n    BSSID                  : aa:bb\n")
    assert (p["interface"], p["ssid"]) == ("Wi-Fi", "VIT")
    # a fetch waits before its first attempt and never calls http meanwhile
    events.clear()
    sleeps.clear()
    ck = Clock(_ist(12, 0))

    def http(url):
        events.append("http")
        return 200, url, "text/plain", b"text"
    row = V.fetch_source("https://e.org/p", tmp_path / "src", NET_CFG, http=http, now=ck.now, sleep=ck.sleep, named=NAMED,
                         run=net_run([BAD_NET, BAD_NET, GOOD_NET], events))
    assert events == ["net", "net", "net", "http"] and ck.sleeps == [300.0, 300.0] and row["network"] == "Wi-Fi/VIT"
    # a validator call waits too: the runner is never called while on another network
    events.clear()
    calls = []

    def runner(v, wd, prompt, cfg):
        calls.append((v, list(events)))
        return ok_runner(v, wd, prompt, cfg)
    run_unit(tmp_path, runner=runner, named=NAMED, net_cfg=NET_CFG, run=net_run([BAD_NET, GOOD_NET] + [GOOD_NET] * 20, events))
    assert calls[0][1] == ["net", "net"] and V.done_path(9001).is_file()


def test_tv12_index_columns_and_failed_attempts_logged(tmp_path):
    """TV12: INDEX.csv gains network, fetch_utc and attempt_log; every failed attempt is logged with its network, time and status."""
    assert V.INDEX_COLUMNS[-3:] == ("network", "fetch_utc", "attempt_log")
    ck = Clock(_ist(12, 0))
    seq = [OSError("x"), (503, "u", "text/plain", b""), (200, "https://e.org/p", "text/plain", b"Higher age increases risk.")]

    def http(url):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    ev = []
    row = V.fetch_source("https://e.org/p", tmp_path / "src", NET_CFG, http=http, now=ck.now, sleep=ck.sleep, named=NAMED,
                         run=net_run([GOOD_NET] * 3, ev))
    parts = row["attempt_log"].split(";")
    assert len(parts) == 3 and parts[0].split("|")[2] == "network error OSError" and parts[1].split("|")[2] == "http 503"
    assert parts[2].split("|")[2] == "ok 200" and all(p.endswith("|Wi-Fi/VIT") and "Z|" in p for p in parts)
    assert row["network"] == "Wi-Fi/VIT" and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", row["fetch_utc"])
    V.append_index(tmp_path / "src", row)
    back = V.read_index(tmp_path / "src")["https://e.org/p"]
    assert back["network"] == "Wi-Fi/VIT" and back["attempt_log"] == row["attempt_log"] and back["attempts"] == "3"
    with open(tmp_path / "src" / "INDEX.csv", encoding="utf-8", newline="") as f:
        assert tuple(csv.DictReader(f).fieldnames) == V.INDEX_COLUMNS
    # red-team B4: the failed attempts are logged in the (staged, then recorded) INDEX row's attempt_log only, never in c3_validate.log
    assert not V.LOG.is_file() or "e.org" not in V.LOG.read_text(encoding="utf-8")


def test_tv10_malformed_is_void():
    """TV10: malformed output parses to None (void); one surrounding json fence is allowed."""
    assert V.parse_output(json.dumps(GOOD).encode()) == GOOD
    assert V.parse_output(("```json\n" + json.dumps(GOOD) + "\n```").encode()) == GOOD
    bad_cases = [b"not json", b"{}", json.dumps([{"column": "age"}]).encode(),
                 json.dumps([{"column": "age", "sign": "up"}]).encode(),
                 json.dumps([{"column": "age", "sign": "+", "class": "D"}]).encode(),
                 json.dumps([dict(GOOD[0], extra=1)]).encode(),
                 json.dumps([GOOD[0], GOOD[0]]).encode(),
                 json.dumps([dict(GOOD[0], cut={"value": "3"})]).encode(),
                 json.dumps([dict(GOOD[0], **{"class": "X"})]).encode(),
                 b"\xff\xfe"]
    for b in bad_cases:
        assert V.parse_output(b) is None, b


def test_tv13_version_difference_logged_answer_kept(tmp_path):
    """TV13: a CLI-version or model-id difference is appended to C3_VOID_LOG.jsonl and the answer is kept (the unit still completes)."""
    cfg = dict(CFG, cli_version="2.1.251 (Claude Code)", model_reported="claude-sonnet-4")
    assert V.check_versions(dict(validator="V2", cli_version_observed="2.1.251 (Claude Code)", model_reported="claude-sonnet-4"), cfg) == []
    assert not V.VOID_LOG_PATH.exists()
    d = V.check_versions(dict(validator="V2", table=7, cli_version_observed="2.1.252 (Claude Code)", model_reported="claude-sonnet-5"), cfg)
    assert len(d) == 2
    recs = [json.loads(x) for x in V.VOID_LOG_PATH.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in recs] == ["validator_cli_version", "validator_model_id"] and recs[0]["recorded"] == "2.1.251 (Claude Code)"

    def runner(v, wd, prompt, c):
        return json.dumps(GOOD).encode(), CLAUDE_CLEAN, {"validator": v, "cli_version_observed": "9.9.9", "model_reported": "m"}
    V.VOID_LOG_PATH.unlink()
    fr = dict(FRAME)
    V.validate_table(fr, "desc", {"V1": dict(CFG, cli_version="1.0"), "V2": dict(CFG, cli_version="1.0")}, b"p", TEMPLATE, tmp_path / "base",
                     runner=runner, http=ok_http, now=lambda: _ist(12, 0), sleep=lambda s: None)
    assert V.done_path(9001).is_file() and len(V.VOID_LOG_PATH.read_text(encoding="utf-8").splitlines()) == 2
    assert (V.RAW_DIR / "9001_V1.json").read_bytes() == json.dumps(GOOD).encode()


def test_tv15_source_reuse_and_interrupted_snapshot_discarded(tmp_path):
    """TV15: a source snapshotted by a completed unit is reused (no fetch); a snapshot made inside an interrupted unit is discarded with it
    and fetched again by the rerun."""
    fetched = []

    def http(url):
        fetched.append(url)
        return 200, url, "text/plain", f"Higher age increases risk. {url}".encode()
    run_unit(tmp_path, did=9001, http=http)
    assert fetched == ["https://e.org/p"] and list(V.read_index(V.SRC_DIR)) == ["https://e.org/p"]
    row = V.read_index(V.SRC_DIR)["https://e.org/p"]
    assert pathlib.Path(row["text_path"]).is_file() and pathlib.Path(row["text_path"]).parent.resolve() == V.SRC_DIR.resolve()
    run_unit(tmp_path, did=9002, http=http)
    assert fetched == ["https://e.org/p"]                                  # reused
    assert len(V.read_index(V.SRC_DIR)) == 1
    # an interrupted unit: a staged snapshot and its row, then quarantine
    fetched.clear()
    V.stage_write(9003, "9003_V1.json", json.dumps(GOOD).encode())
    row2 = V.fetch_source("https://e.org/other", V.staging_dir(9003) / "sources", http=http, now=lambda: _ist(12, 0), sleep=lambda s: None)
    (V.staging_dir(9003) / "sources_rows.jsonl").write_text(json.dumps(row2) + "\n", encoding="utf-8")
    V.resume_state()
    assert "https://e.org/other" not in V.read_index(V.SRC_DIR)
    assert (V.RAW_DIR / "_interrupted" / "9003_1" / "sources" / f"{row2['sha256']}.txt").is_file()
    assert not (V.SRC_DIR / f"{row2['sha256']}.txt").exists()
    # the rerun fetches it again
    fetched.clear()
    ok_g = [dict(GOOD[0], citation="https://e.org/other")] + GOOD[1:]
    run_unit(tmp_path, did=9003, http=http, runner=lambda v, wd, p, c: (json.dumps(ok_g).encode(), CLAUDE_CLEAN, {"validator": v}))
    assert fetched == ["https://e.org/other"] and "https://e.org/other" in V.read_index(V.SRC_DIR)


def test_tv16_quarantine_and_resume_never_read_staged_bytes(tmp_path, monkeypatch, capsys):
    """TV16: quarantine and resume_state never call parse_output and print no byte of a staged file (spy); the runner opens no staged file
    for reading except to hash it."""
    marker = b'[{"column":"STAGED-SECRET-MARKER-31337","sign":"+"}]'
    V.stage_write(9100, "9100_V1.json", marker)
    V.stage_write(9100, "9100_V1.transcript.jsonl", b"STAGED-TRANSCRIPT-MARKER\n")
    V.stage_write(9101, "9101_V1.json", marker)
    V.stage_write(9101, "9101_V2.json", marker)

    def boom(*a, **k):
        raise AssertionError("staged content was parsed or decoded")
    real_open, real_read_text = pathlib.Path.open, pathlib.Path.read_text
    is_staged = lambda path: any(g in pathlib.Path(path).parts for g in ("_staging", "_interrupted"))  # noqa: E731

    def guard_open(self, *a, **k):
        if is_staged(self):
            raise AssertionError(f"staged path opened through Path.open: {self}")
        return real_open(self, *a, **k)

    def guard_read_text(self, *a, **k):
        if is_staged(self):
            raise AssertionError(f"staged path read as text: {self}")
        return real_read_text(self, *a, **k)
    hashed = []
    real_hash = V._hash_file
    with monkeypatch.context() as mp:
        for name in ("parse_output", "extract_final_text", "_events", "scan_transcript", "reported_model"):
            mp.setattr(V, name, boom)
        mp.setattr(pathlib.Path, "open", guard_open)
        mp.setattr(pathlib.Path, "read_text", guard_read_text)
        mp.setattr(pathlib.Path, "read_bytes", lambda self: boom())
        mp.setattr(V, "_hash_file", lambda p: (hashed.append(pathlib.Path(p).name), real_hash(p))[1])
        st = V.resume_state()
    assert [d for d, _ in st["quarantined"]] == [9100, 9101]
    assert sorted(hashed) == ["9100_V1.json", "9100_V1.transcript.jsonl", "9101_V1.json", "9101_V2.json"]
    out = capsys.readouterr()
    for blob in (out.out, out.err, V.LOG.read_text(encoding="utf-8"), (V.RAW_DIR / "VALIDATION_LOG.jsonl").read_text(encoding="utf-8")):
        assert "STAGED-SECRET-MARKER" not in blob and "STAGED-TRANSCRIPT-MARKER" not in blob
    recs = [json.loads(x) for x in (V.RAW_DIR / "VALIDATION_LOG.jsonl").read_text(encoding="utf-8").splitlines()]
    assert recs[0]["calls_answered"] == ["V1"] and recs[1]["calls_answered"] == ["V1", "V2"]
    assert recs[0]["files"]["9100_V1.json"] == sha(marker)
    assert (V.RAW_DIR / "_interrupted" / "9100_1" / "9100_V1.json").read_bytes() == marker


def test_tv16b_no_answer_derived_log_before_done(tmp_path, monkeypatch):
    """TV16 (red-team B4): while a unit holds staged answers, the log receives no URL, DOI, byte count or fetch detail; per attempt only the
    validator, attempt number, return code and transport flag. Covers a failed fetch (3 attempts) and a transport retry."""
    lines = []
    real_log = V.log

    def spy(line):
        lines.append(line)
        real_log(line)
    monkeypatch.setattr(V, "log", spy)
    cited = [dict(GOOD[0], citation="https://doi.org/10.1234/abc.567"), GOOD[1], GOOD[2], GOOD[3]]
    calls = {"n": 0}

    def call(argv, wd, prompt, timeout, env=None):
        calls["n"] += 1
        if calls["n"] == 1:                                              # one transport failure, then an answer
            return b"", b"rate limit", 1, "t0", "t1", None
        body = json.dumps(cited)
        out = json.dumps({"type": "result", "subtype": "success", "result": body}).encode()
        return out, b"", 0, "t0", "t1", None

    def runner(v, wd, prompt, cfg):
        return V.run_validator(v, wd, prompt, dict(cfg, transcript_format="claude-stream-json", transport_patterns=["rate limit"]),
                               call=call, sleep=lambda s: None, version_call=lambda a: None)

    def down(url):
        raise OSError("connection refused")
    clk = Clock(_ist(12, 0))
    fr = dict(FRAME, id="9301")
    V.validate_table(fr, "desc", CFGS, b"protocol", TEMPLATE, tmp_path / "base", runner=runner, http=down, now=clk.now, sleep=clk.sleep)
    assert V.done_path(9301).is_file()
    text = "\n".join(lines)
    assert "http" not in text and "doi" not in text.lower() and "10.1234" not in text and "bytes" not in text and "fetch" not in text
    assert not any(re.search(r"\b\d{3,}\b", ln) for ln in lines if "attempt" in ln and "table" not in ln)
    assert any("attempt 1: rc=1 transport_failure=True" in ln for ln in lines) and lines[-1] == "table 9301: complete"
    row = [json.loads(x) for x in (V.RAW_DIR / "9301_status.json").read_text(encoding="utf-8").splitlines()][0]
    assert row["sources"][0]["outcome"] == "unavailable"                  # the detail is in the recorded unit, not in the log


# ------------------------------------------------------------------------------------------------------------ main
def test_main_validate_round_trip(tmp_path, monkeypatch):
    """main(): check_stage_a, the post-lock canaries, resume_state, then every table without .done in id order; returns only when
    N_POOL_DONE .done markers exist; a second call runs nothing; the wrong table count exits 2."""
    c3 = tmp_path / "c3"
    (c3 / "prompts").mkdir(parents=True)
    (c3 / "canary" / "post_lock").mkdir(parents=True)
    (c3 / "C3_SIGN_PROTOCOL.md").write_text("protocol", encoding="utf-8")
    (c3 / "prompts" / "validator_prompt.txt").write_text(TEMPLATE, encoding="utf-8")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex" / "AGENTS.md").write_text("agents", encoding="utf-8")
    monkeypatch.setattr(V, "USER_HOME", home)
    v1 = dict(CFG, argv=["fake-cli"] + V.v1_pin_args() + ["-"], model_requested=C.V1_MODEL)
    (c3 / "C3_VALIDATORS.json").write_text(json.dumps({"network_command": ["netcmd"], "validators": {"V1": v1, "V2": CFG},
                                                       "user_level_files": V.user_files_sha256()}), encoding="utf-8")
    ids = (9001, 9002)
    with open(c3 / "C3_FRAMES.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(FRAME), lineterminator="\n")
        w.writeheader()
        for i in ids:
            w.writerow(dict(FRAME, id=str(i)))
    (c3 / "c3_openml_frames_cache.json").write_text(json.dumps({"description": {str(i): {"description": "d"} for i in ids}}), encoding="utf-8")
    for v in C.VALIDATORS:
        (c3 / "canary" / "post_lock" / f"{v}.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
        (c3 / "canary" / "post_lock" / f"{v}.started").write_text(json.dumps({"validator": v}), encoding="utf-8")
        (c3 / "canary" / "post_lock" / f"{v}.raw.txt").write_text("[]", encoding="utf-8")
    for name in ("C3", "LOG", "RAW_DIR", "SRC_DIR", "CANARY_DIR", "VOID_LOG_PATH"):
        monkeypatch.setattr(V, name, getattr(V, name))
    monkeypatch.setattr(V, "check_stage_a", lambda ledger, cfg=None: None)
    monkeypatch.setattr(C, "N_POOL_DONE", 3)
    args = ["validate", "--c3dir", str(c3), "--base", str(tmp_path / "base"), "--named-network", json.dumps(NAMED)]
    kw = dict(runner=ok_runner, http=ok_http, now=lambda: _ist(12, 0), sleep=lambda s: None, run=lambda cmd: json.dumps(GOOD_NET))
    with pytest.raises(V.Refusal) as e:
        V.main(args, **kw)
    assert e.value.code == 2 and V.n_done(c3 / "validator_raw") == 0
    monkeypatch.setattr(C, "N_POOL_DONE", 2)
    assert V.main(args, **kw) == 0
    assert V.n_done(c3 / "validator_raw") == 2 and (c3 / "sources" / "INDEX.csv").is_file()
    calls = []
    kw["runner"] = lambda v, wd, p, c: calls.append(v) or ok_runner(v, wd, p, c)
    assert V.main(args, **kw) == 0 and calls == []
    (c3 / "canary" / "post_lock" / "V2.json").write_text(json.dumps({"passed": False}), encoding="utf-8")
    with pytest.raises(V.Refusal):
        V.main(args, **kw)


# ------------------------------------------------------------------------------------------------------------ Section 13 (after the canary)
REG = dict(id="9100", name="toyreg", task="reg", target="quality", pos_label="", ctrl_a_pos="0", ctrl_b_pos="2",
           eligible_json=json.dumps([[1, "alcohol", "numeric"], [2, "ph", "numeric"]]),
           frame_sentence=C.FRAME_SENTENCE["reg"].format(pos="", target="quality"), feasible="true")


def test_tv17_regression_controls_follow_binary_pattern():
    """13.1: regression ctrl_a = 'a score constructed so that higher values mean higher <target>' (+), ctrl_b the same with 'lower' (-);
    the binary wording is unchanged; a frame row whose recorded control text differs from the constants refuses."""
    cols = {c["name"]: c for c in V.column_list(REG)}
    assert cols["ctrl_a"]["text"] == "a score constructed so that higher values mean higher quality"
    assert cols["ctrl_b"]["text"] == "a score constructed so that higher values mean lower quality"
    assert C.CONTROL_TEXT["clf"] == ("a score constructed so that higher values mean that class {pos} is more likely",
                                     "a score constructed so that higher values mean that class {pos} is less likely")
    assert all("noisy" not in t for pair in C.CONTROL_TEXT.values() for t in pair)
    ok = dict(REG, ctrl_a_text=cols["ctrl_a"]["text"], ctrl_b_text=cols["ctrl_b"]["text"])
    assert [c["name"] for c in V.column_list(ok)] == ["ctrl_a", "alcohol", "ctrl_b", "ph"]
    with pytest.raises(V.Refusal) as e:
        V.column_list(dict(ok, ctrl_a_text="a noisy measurement of quality"))
    assert e.value.code == 2


def test_tv18_inline_protocol_and_canary_rule(tmp_path):
    """13.2: {{PROTOCOL}} is replaced by the protocol text (exit 2 without one); canary_files inlines it; a canary passes only with a
    parseable answer whose ctrl_a is + and ctrl_b is - (prose such as the NONE line is ignored)."""
    tpl = "{{PROTOCOL}}\n---\n" + TEMPLATE
    pr = V.render_prompt(tpl, FRAME, "d", b"PROTOCOL TEXT\n")
    assert pr.startswith("PROTOCOL TEXT\n---\nTable 9001") and "{{" not in pr
    with pytest.raises(V.Refusal):
        V.render_prompt(tpl, FRAME, "d")
    c3 = tmp_path / "c3"
    (c3 / "prompts").mkdir(parents=True)
    (c3 / "C3_SIGN_PROTOCOL.md").write_bytes(b"PROTO\n")
    (c3 / "prompts" / "canary_prompt.txt").write_text("{{PROTOCOL}}\nTable: dummy\n", encoding="utf-8")
    (c3 / "prompts" / "canary_table.json").write_text("{}", encoding="utf-8")
    f = V.canary_files(c3)
    assert f["prompt.txt"] == b"PROTO\nTable: dummy\n" and f["C3_SIGN_PROTOCOL.md"] == b"PROTO\n"
    files = {n: b"x" for n in V.ALLOWED_FILES}
    out = tmp_path / "out"

    def run(text):
        return V.run_canary("V2", "pre_lock", CFG, files, tmp_path / "b", out, runner=lambda v, wd, p, c: (text.encode(), CLAUDE_CLEAN, {}))
    assert run("NONE\n" + CTRL_OK)["passed"]
    bad = run('[{"column":"ctrl_a","sign":"none"},{"column":"ctrl_b","sign":"-"}]')
    assert not bad["passed"] and bad["parsed_ok"] and not bad["controls_ok"]
    noparse = run("NONE, and I cannot see any table.")
    assert not noparse["passed"] and not noparse["parsed_ok"]
    assert not run('[{"column":"x","sign":"none"}]')["passed"]          # attempt-1 failure mode: an answer without the controls


def test_tv19_single_array_parser_and_final_line():
    """13.3: exactly one JSON array, bare or in one fenced block; prose outside ignored; zero arrays, two arrays or a schema failure void;
    the rendered prompt must end with the final line."""
    arr = json.dumps(GOOD)
    for ok in (arr, "```json\n" + arr + "\n```", "```\n" + arr + "\n```", "Here is the answer:\n```json\n" + arr + "\n```\nNotes: none.",
               "NONE\n" + arr, arr + "\n\nAll columns were judged from the description."):
        assert V.parse_output(ok.encode()) == GOOD, ok[:40]
    for bad in ("no array here", "{}", "", arr + "\n" + arr, "```json\n" + arr + "\n```\n```json\n" + arr + "\n```",
                arr + " see [1]", "[" + arr[1:-1] + ", ", json.dumps([{"column": "age", "sign": "up"}])):
        assert V.parse_output(bad.encode()) is None, bad[:60]
    assert V.json_arrays('a [x] b ["s"] c [1, [2]]') == [["s"], [1, [2]]]
    assert C.PROMPT_FINAL_LINE == "Output only the JSON array, with nothing before or after it."
    with pytest.raises(V.Refusal) as e:
        V.render_prompt(TEMPLATE.replace(C.PROMPT_FINAL_LINE, "Return the array."), FRAME, "d")
    assert e.value.code == 2


def test_tv20_codex_pins_and_user_level_files(tmp_path, monkeypatch):
    """13.4: V1 pinned with -m gpt-6-luna and the reasoning effort of ~/.codex/config.toml; model_reported empty for V1; the SHA-256 of the
    four user-level files recorded and re-checked (a change is logged to the void log, a missing record exits 2)."""
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".claude").mkdir()
    (home / ".codex" / "config.toml").write_text('model = "gpt-6-luna"\nmodel_reasoning_effort = "medium"\n', encoding="utf-8")
    (home / ".claude" / "CLAUDE.md").write_text("x", encoding="utf-8")
    monkeypatch.setattr(V, "USER_HOME", home)
    assert V.codex_config_effort() == "medium" == C.V1_REASONING_EFFORT and C.V1_MODEL == "gpt-6-luna"
    assert V.v1_pin_args() == ["-m", "gpt-6-luna", "-c", 'model_reasoning_effort="medium"']
    good = {"V1": dict(CFG, argv=["codex", "exec"] + V.v1_pin_args() + ["-"], model_requested="gpt-6-luna", model_reported=""), "V2": CFG}
    V.check_pins(good)
    for bad in (dict(good["V1"], argv=["codex", "exec", "-"]),
                dict(good["V1"], argv=["codex", "-m", "other"] + V.v1_pin_args()[2:]),
                dict(good["V1"], argv=["codex", "-m", "gpt-6-luna", "-c", 'model_reasoning_effort="high"']),
                dict(good["V1"], model_requested="default"),
                dict(good["V1"], model_reported="gpt-6-luna")):
        with pytest.raises(V.Refusal):
            V.check_pins({"V1": bad, "V2": CFG})
    (home / ".codex" / "config.toml").write_text('model_reasoning_effort = "high"\n', encoding="utf-8")
    with pytest.raises(V.Refusal):
        V.check_pins(good)
    # model_reported stays empty for a codex-jsonl validator even when the transcript names a model
    tr = (json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "[]"}, "model": "zz"}) + "\n").encode()
    _, _, meta = V.run_validator("V1", tmp_path, "p", dict(CFG, transcript_format="codex-jsonl"),
                                 call=lambda *a: (tr, b"", 0, "t0", "t1", None), version_call=lambda a: None)
    assert meta["model_reported"] == "" and meta["model_requested"] == "m"
    # user-level files: four keys, None for an absent file; a change is logged and returned; no record exits 2
    rec = V.user_files_sha256()
    assert set(rec) == set(C.USER_LEVEL_FILES) and rec["~/.claude/RTK.md"] is None
    assert rec["~/.claude/CLAUDE.md"] == sha(b"x")
    assert V.check_user_files({"user_level_files": rec}, void_log=tmp_path / "void.jsonl") == []
    (home / ".claude" / "CLAUDE.md").write_text("y", encoding="utf-8")
    assert V.check_user_files({"user_level_files": rec}, void_log=tmp_path / "void.jsonl") == ["~/.claude/CLAUDE.md"]
    assert json.loads((tmp_path / "void.jsonl").read_text(encoding="utf-8"))["kind"] == "user_level_file"
    with pytest.raises(V.Refusal):
        V.check_user_files({})
    assert V.main(["userhash"]) == 0

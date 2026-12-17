"""Tests TQ1 to TQ8 (with TQ5b) of CONF_PLAN_FINAL.md 10.5 and Section 12 (X1, X2) for c3_seal.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import c3_constants as C
import c3_seal as SL


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(SL, "ROOT", tmp_path)
    return tmp_path


def test_tq1_write_sealed_lists_and_refuses_overwrite(root):
    """TQ1: write_sealed appends `<sha256>  <path>  <utc>` to the run's SEALED.sha256 and refuses (exit 2) to overwrite a listed file."""
    h = SL.write_sealed("runs/C3-main/sealed/5/w3.json", b"{}\n")
    line = (root / "runs/C3-main/SEALED.sha256").read_text(encoding="utf-8").splitlines()[0]
    assert line.startswith(f"{h}  runs/C3-main/sealed/5/w3.json  ") and h == sha(b"{}\n")
    with pytest.raises(SL.Refusal) as e:
        SL.write_sealed("runs/C3-main/sealed/5/w3.json", b"other")
    assert e.value.code == 2 and (root / "runs/C3-main/sealed/5/w3.json").read_bytes() == b"{}\n"
    SL.write_sealed("runs/C3-amend/AM1/sealed/5/w3.json", b"x")
    assert (root / "runs/C3-amend/AM1/SEALED.sha256").is_file()


def test_tq2_open_sealed_logs_first_and_checks_purpose(root):
    """TQ2: open_sealed appends the access entry before it reads (an entry exists even when the read then fails) and refuses an unknown
    purpose without logging or reading."""
    SL.write_sealed("runs/C3-main/sealed/5/a.json", b"1")
    assert SL.open_sealed("runs/C3-main/sealed/5/a.json", "tester", "resume") == b"1"
    with pytest.raises(FileNotFoundError):
        SL.open_sealed("runs/C3-main/sealed/5/missing.json", "tester", "analysis")
    acc = [json.loads(x) for x in (root / "runs/C3-main/SEALED_ACCESS.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [a["purpose"] for a in acc] == ["resume", "analysis"] and acc[1]["path"].endswith("missing.json")
    assert set(acc[0]) == {"utc", "who", "purpose", "path", "pid"}
    with pytest.raises(SL.Refusal):
        SL.open_sealed("runs/C3-main/sealed/5/a.json", "tester", "peek")
    assert len((root / "runs/C3-main/SEALED_ACCESS.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert "retire" in C.ALLOWED_SEALED_PURPOSES


def test_tq3_sealed_state(root):
    """TQ3: sealed_state names a changed, a missing and an unlisted file and reports the access log."""
    for n in ("a", "b", "c"):
        SL.write_sealed(f"runs/C3-main/sealed/5/{n}.npz", n.encode())
    st = SL.sealed_state("runs/C3-main")
    assert st["ok"] and st["n_listed"] == 3
    (root / "runs/C3-main/sealed/5/a.npz").write_bytes(b"changed")
    (root / "runs/C3-main/sealed/5/b.npz").unlink()
    (root / "runs/C3-main/sealed/5/z.npz").write_bytes(b"stray")
    SL.open_sealed("runs/C3-main/sealed/5/c.npz", "t", "identity")
    st = SL.sealed_state("runs/C3-main")
    assert not st["ok"] and st["changed"] == ["runs/C3-main/sealed/5/a.npz"] and st["missing"] == ["runs/C3-main/sealed/5/b.npz"]
    assert st["unlisted"] == ["runs/C3-main/sealed/5/z.npz"] and st["access"][0]["purpose"] == "identity"
    assert st["sealed_sha256"] == sha((root / "runs/C3-main/SEALED.sha256").read_bytes())
    assert SL.outcome_opened(st)                           # 12.5 M2: an identity read counts as an opened outcome
    assert SL.access_warnings(dict(access=[dict(utc="1", purpose="analysis"), dict(utc="2", purpose="retire")]), None) == \
        [dict(utc="1", purpose="analysis")]


def test_tq4_scan_trace_masks():
    """TQ4: scan_trace masks outcome keys and numeric literals in message lines and keeps traceback frame lines."""
    tb = ('Traceback (most recent call last):\n  File "C:/x/run_c3.py", line 212, in run_unit\n    rows = f(0.5)\n'
          'ValueError: regret 0.0123 for outer_losses A2 = 1.5e-3 at f0_k2_F rule\n')
    out, masks = SL.scan_trace(tb)
    lines = out.splitlines()
    assert lines[1] == '  File "C:/x/run_c3.py", line 212, in run_unit'
    assert "0.0123" not in out and "1.5e-3" not in out and "regret" not in out and "outer_losses" not in out and "f0_k2_F" not in out
    assert " rule" not in lines[3] and "<key>" in lines[3] and "<num>" in lines[3] and "ValueError" in lines[3]
    assert all(m.startswith("L") and m.split(":")[1] in ("key", "num") for m in masks) and "0.0123" not in "".join(masks)


def _w3(R="A2", G="A4"):
    return dict(folds=[dict(fold=k, rule=dict(R=R, G=G), oracle="A2", outer_losses=dict(A2=0.5)) for k in range(5)])


def _stage_a_reference(root):
    """C3_STAGE_A.sha256 listing the identity reference (B3), as `manifest --stage A` writes it."""
    files = sorted(SL._rel(q) for q in (root / "runs/C3-dryrun/stub_w3").rglob("*") if q.is_file()) + ["runs/C3-dryrun/SEALED.sha256"]
    (root / C.MANIFEST_A).parent.mkdir(parents=True, exist_ok=True)
    (root / C.MANIFEST_A).write_text("".join(f"{sha((root / f).read_bytes())}  {f}\n" for f in files), encoding="utf-8")


def _identity_setup(root):
    SL.write_sealed("runs/C3-dryrun/stub_w3/9101/w3.json", SL.canon(_w3()))
    SL.write_sealed("runs/C3-main/sealed/7/w3.json", SL.canon(_w3("A4")))
    (root / "d.diff").write_text("--- a\n+++ b\n", encoding="utf-8")
    _stage_a_reference(root)
    return dict(tables={"7": dict(status="complete"), "8": dict(status="breached")})


def test_tq5_identity_check_equal_and_unequal(root):
    """TQ5: identity_check reports equal on an unchanged fixture and unequal when a fixture diff changes a rule field; reads go through
    open_sealed with purpose identity; the crashed (not complete) table is never rerun."""
    comp = _identity_setup(root)
    ran = []

    def unit_run(did, out_rel):
        ran.append(did)
        return SL.rule_fields(_w3("A4"), folds={0}), 12.0
    out = SL.identity_check(1, root / "d.diff", stub_run=lambda rel: {"9101": SL.rule_fields(_w3())}, unit_run=unit_run, complete=comp)
    assert out["all_equal"] and ran == [7] and len(out["units"]) == 2
    assert json.loads((root / "runs/C3-amend/AM1/identity.json").read_text(encoding="utf-8")) == out
    acc = (root / "runs/C3-main/SEALED_ACCESS.jsonl").read_text(encoding="utf-8")
    assert '"purpose":"identity"' in acc
    out2 = SL.identity_check(2, root / "d.diff", stub_run=lambda rel: {"9101": SL.rule_fields(_w3())},
                             unit_run=lambda did, rel: (SL.rule_fields(_w3("A2"), folds={0}), 1.0), complete=comp)
    assert not out2["all_equal"] and [u["equal"] for u in out2["units"]] == [True, False]


def test_tq5b_identity_check_one_shot(root):
    """TQ5b (12.1 X1): a second identity-check --amendment n exits 2; an unequal first result writes the void-log row
    run_code_identity_failed with the amendment number and the diff SHA-256; an exception after the start does the same."""
    comp = _identity_setup(root)
    SL.identity_check(3, root / "d.diff", stub_run=lambda rel: {"9101": b"different"}, unit_run=lambda d, r: (b"", 0.0), complete=comp)
    rows = [json.loads(x) for x in (root / C.VOID_LOG).read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["kind"] == "run_code_identity_failed" and rows[-1]["amendment"] == 3
    assert rows[-1]["diff_sha256"] == sha((root / "d.diff").read_bytes())
    with pytest.raises(SL.Refusal) as e:
        SL.identity_check(3, root / "d.diff", stub_run=lambda rel: {}, unit_run=lambda d, r: (b"", 0.0), complete=comp)
    assert e.value.code == 2

    def boom(rel):
        raise RuntimeError("crash")
    out = SL.identity_check(4, root / "d.diff", stub_run=boom, unit_run=lambda d, r: (b"", 0.0), complete=comp)
    assert not out["all_equal"] and len((root / C.VOID_LOG).read_text(encoding="utf-8").splitlines()) == 2


DIFF = "--- a/run_c3.py\n+++ b/run_c3.py\n@@ -1 +1 @@\n-old\n+new\n"


def _ready_setup(root, countersign="stat-session", receipts=True, equal=True, tweak=None):
    """A complete amendment 1 (R-C2 (vii) record bound to its identity check, B2); `tweak(entry, ident)` breaks one part of it."""
    rc = root / C.RUN_CODE[0]
    rc.parent.mkdir(parents=True, exist_ok=True)
    rc.write_bytes(b"old\n")
    (root / C.MANIFEST_A).parent.mkdir(parents=True, exist_ok=True)
    (root / C.MANIFEST_A).write_bytes(f"{sha(b'old')}  {C.RUN_CODE[0]}\n".replace(sha(b'old'), sha(b'old\n')).encode())
    rc.write_bytes(b"new\n")
    (root / "runs/C3-main/halt").mkdir(parents=True)
    (root / "runs/C3-main/halt/1.txt").write_text("masked traceback\n", encoding="utf-8")
    (root / "runs/C3-main/halt/1_code").mkdir()                   # red-team N19: run code at the halt
    (root / "runs/C3-main/halt/1_code" / Path(C.RUN_CODE[0]).name).write_bytes(b"old\n")
    code = SL.run_code_hashes()
    ident = dict(all_equal=equal, units=[], diff_sha256=sha(DIFF.encode()), run_code_sha256_start=code, run_code_sha256_end=dict(code))
    entry = {k: "" for k in SL.AMEND_FIELDS}
    entry.update(n=1, files=[dict(path=C.RUN_CODE[0], old_sha256=sha(b"old\n"), new_sha256=sha(b"new\n"))], trigger="defect",
                 halt_file="runs/C3-main/halt/1.txt", diff=DIFF, changed_lines=2,
                 fixer_session="fix-session", countersign_session=countersign, countersign_role="statistician")
    if tweak:
        tweak(entry, ident)
    identb = SL.canon(ident)
    (root / "runs/C3-amend/AM1").mkdir(parents=True)
    (root / "runs/C3-amend/AM1/identity.json").write_bytes(identb)
    entry["identity"] = sha(identb)
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    (root / C.AMENDMENTS).write_bytes((line + "\n").encode())
    first = b'{"id":"D1"}\n'
    row = json.dumps({"c3_label": "C3-AM-1", "c3_amendment_sha256": sha(line.encode()), C.LEDGER_CHAIN_KEY: sha(first)},
                     sort_keys=True, separators=(",", ":")).encode()
    (root / C.LEDGER).parent.mkdir(parents=True, exist_ok=True)
    (root / C.LEDGER).write_bytes(first + row + b"\n")
    if receipts:
        d = sha(row)
        (root / C.C3_DIR / "C3_RECEIPTS_AM1.json").write_bytes(SL.canon(dict(digest=d, records=[dict(ok=True, digest=d)] * 2)))


@pytest.mark.parametrize("case", ["ok", "no_countersign", "self_countersign", "no_receipts", "identity_unequal"])
def test_tq6_amendment_ready(root, case):
    """TQ6: amendment_ready is true for a complete amendment and false without the countersignature (or one by the fixing session), without
    the receipts, or without an all-equal identity check."""
    _ready_setup(root, countersign={"no_countersign": "", "self_countersign": "fix-session"}.get(case, "stat-session"),
                 receipts=case != "no_receipts", equal=case != "identity_unequal")
    assert SL.amendment_ready(1) is (case == "ok")


def _big_diff(k):
    return "--- a/run_c3.py\n+++ b/run_c3.py\n@@ -1 +1 @@\n" + "".join(f"+line {i}\n" for i in range(k))


TQ6B = {
    "other_diff": lambda e, i: i.update(diff_sha256=sha(b"a harmless diff")),                                  # identity ran another diff
    "other_code": lambda e, i: [i[k].update({C.RUN_CODE[0]: sha(b"other code\n")}) for k in ("run_code_sha256_start", "run_code_sha256_end")],
    "code_moved": lambda e, i: i["run_code_sha256_end"].update({C.RUN_CODE[0]: sha(b"later\n")}),             # code changed mid-check
    "too_long": lambda e, i: (e.update(diff=_big_diff(C.AMEND_MAX_LINES + 1), changed_lines=C.AMEND_MAX_LINES + 1),
                              i.update(diff_sha256=sha(_big_diff(C.AMEND_MAX_LINES + 1).encode()))),
    "lines_lie": lambda e, i: e.update(changed_lines=1),
    "trigger_dislike": lambda e, i: e.update(trigger="result the team dislikes"),
    "trigger_no_halt": lambda e, i: e.update(halt_file="runs/C3-main/halt/9.txt"),
    "trigger_fake_test": lambda e, i: e.update(trigger="tests/test_run_c3.py::test_does_not_exist"),
    "outside_run_code": lambda e, i: e["files"].append(dict(path="analysis/revamp/c3/c3_validate.py", old_sha256="0" * 64, new_sha256="1" * 64)),
}


TQ6B_WHY = {"other_diff": "another diff", "other_code": "other code", "code_moved": "changed during", "too_long": "> 20",
            "lines_lie": "changed_lines", "trigger_dislike": "neither defect", "trigger_no_halt": "without runs/C3-main/halt/1.txt",
            "trigger_fake_test": "neither defect", "outside_run_code": "outside RUN_CODE"}


@pytest.mark.parametrize("case", sorted(TQ6B))
def test_tq6b_amendment_bound_to_identity_and_limits(root, case):
    """TQ6 (red-team B2): amendment_ready (through accept_rehash) is false when the identity check ran on another diff or other code, the
    run code changed during the check, the diff exceeds AMEND_MAX_LINES or differs from changed_lines, the trigger is neither a defect with
    its halt file nor a frozen test id, or a listed file is outside RUN_CODE."""
    _ready_setup(root, tweak=TQ6B[case])
    assert SL.amendment_ready(1) is False
    import c3_draw as D
    why = D.accept_rehash(C.MANIFEST_A, C.AMENDMENTS, C.LEDGER, root=root)["mismatches"][0]["reason"]
    assert TQ6B_WHY[case] in why, why


def test_tq6c_frozen_test_trigger(root):
    """TQ6 (B2): a frozen test id of the suite is a valid trigger (no halt file needed)."""
    tests_dir = root / "analysis/revamp/c3/tests"
    tests_dir.mkdir(parents=True)
    (tests_dir / "test_run_c3.py").write_text("def test_tr1_example():\n    pass\n", encoding="utf-8")
    _ready_setup(root, tweak=lambda e, i: e.update(trigger="tests/test_run_c3.py::test_tr1_example", halt_file=""))
    assert SL.amendment_ready(1) is True


def test_tq5c_identity_reference_and_code_binding(root):
    """TQ5 (red-team B2, B3): identity_check exits 2 if the stage-A identity reference (stub_w3, SEALED.sha256) is missing from the stage-A
    manifest, does not re-hash, or holds a file the manifest does not list; it records the run-code SHA-256 at start and end, and a change of
    the run code during the check makes it not all equal."""
    comp = _identity_setup(root)
    ok = SL.identity_check(5, root / "d.diff", stub_run=lambda rel: {"9101": SL.rule_fields(_w3())},
                           unit_run=lambda did, rel: (SL.rule_fields(_w3("A4"), folds={0}), 1.0), complete=comp)
    assert ok["all_equal"] and ok["run_code_sha256_start"] == ok["run_code_sha256_end"] == SL.run_code_hashes()
    rc = root / C.RUN_CODE[1]
    rc.parent.mkdir(parents=True, exist_ok=True)

    def unit_edits(did, rel):
        rc.write_bytes(b"edited during the check\n")
        return SL.rule_fields(_w3("A4"), folds={0}), 1.0
    moved = SL.identity_check(6, root / "d.diff", stub_run=lambda rel: {"9101": SL.rule_fields(_w3())}, unit_run=unit_edits, complete=comp)
    assert not moved["all_equal"] and moved["run_code_sha256_start"] != moved["run_code_sha256_end"]
    ref = root / "runs/C3-dryrun/stub_w3/9101/w3.json"
    ref.write_bytes(SL.canon(_w3("A4")))                                  # regenerated reference
    with pytest.raises(SL.Refusal) as e:
        SL.identity_check(7, root / "d.diff", stub_run=lambda rel: {"9101": SL.rule_fields(_w3("A4"))}, unit_run=unit_edits, complete=comp)
    assert e.value.code == 2 and not (root / "runs/C3-amend/AM7").exists()
    ref.write_bytes(SL.canon(_w3()))
    (root / "runs/C3-dryrun/stub_w3/9102").mkdir()
    (root / "runs/C3-dryrun/stub_w3/9102/w3.json").write_bytes(b"{}")      # an unlisted extra reference file
    with pytest.raises(SL.Refusal):
        SL.check_identity_reference()
    (root / C.MANIFEST_A).unlink()
    with pytest.raises(SL.Refusal):
        SL.check_identity_reference()


def test_tq7_no_network():
    """TQ7: c3_seal has no network code (and runs under the socket block of conftest)."""
    src = Path(SL.__file__).read_text(encoding="utf-8")
    assert not any(w in src for w in ("import socket", "urllib", "import requests", "http.client"))


def test_tq8_retire_table(root, monkeypatch):
    """TQ8 (12.2 X2): retire-table moves the crashed table's sealed and checkpoint files without reading them (the access log shows retire
    only), adds RETIRED lines, refuses a completed table, and a restart then writes the same paths without exit 2."""
    SL.write_sealed("runs/C3-main/ckpt/8/w1_k0.npz", b"c")
    SL.write_sealed("runs/C3-main/floors/8.json", b"f")
    SL.write_sealed("runs/C3-main/sealed/7/w3.json", b"done")
    (root / "runs/C3-main/COMPLETE.json").write_text(json.dumps(dict(tables={"7": dict(status="complete")})), encoding="utf-8")
    reads = []
    orig = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (reads.append(self.as_posix()), orig(self))[1])
    moved = SL.retire_table(1, "8")
    monkeypatch.setattr(Path, "read_bytes", orig)
    assert not [r for r in reads if "/ckpt/8/" in r or r.endswith("floors/8.json")]
    assert sorted(moved) == ["runs/C3-main/retired/AM1/8/ckpt/8/w1_k0.npz", "runs/C3-main/retired/AM1/8/floors/8.json"]
    acc = [json.loads(x) for x in (root / "runs/C3-main/SEALED_ACCESS.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {a["purpose"] for a in acc} == {"retire"} and len(acc) == 2
    lines = (root / "runs/C3-main/SEALED.sha256").read_text(encoding="utf-8").splitlines()
    assert f"RETIRED {sha(b'c')} runs/C3-main/ckpt/8/w1_k0.npz" in lines
    with pytest.raises(SL.Refusal):
        SL.retire_table(1, "7")
    SL.write_sealed("runs/C3-main/ckpt/8/w1_k0.npz", b"c2")      # restart under the amended code
    st = SL.sealed_state("runs/C3-main")
    assert st["ok"] and st["n_retired"] == 2

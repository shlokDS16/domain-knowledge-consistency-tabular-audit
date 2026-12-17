"""Tests TD1 to TD23 of CONF_PLAN_FINAL.md Section 10.6 for c3_draw.py. Calendars, drand relays, the clock, sleep and the named-network check are
mocked (sockets are disabled); the only real beacon value is a recorded past round (tests/fixtures/drand_round_1000000.json, fetched at build
time), used for TD8 and as round R* of the draw fixtures. The attested Bitcoin proofs of TD15 are SYNTHETIC (built here to end in a Bitcoin
block-header attestation): the real attested dummy-proof fixture needs the step-1 calendar poll (`confirm --dummy`) and is pending."""
from __future__ import annotations

import base64
import datetime as dt
import email.utils
import hashlib
import json
import shutil
import subprocess

import pytest

import c3_constants as C
import c3_draw as D
from conftest import FIX

GEN, PER = C.DRAND_DEFAULT["genesis"], C.DRAND_DEFAULT["period"]
ROUND = json.loads((FIX / "drand_round_1000000.json").read_text(encoding="utf-8"))
INFO = json.loads((FIX / "drand_info.json").read_text(encoding="utf-8"))
RSTAR = 1_000_000
R_TIME = D.round_time(RSTAR, GEN, PER)
NET = lambda: "wlan/VIT"  # noqa: E731


class Clock:
    def __init__(self, t):
        self.t = float(t)
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


# ------------------------------------------------------------------------------------------------ helpers
def _tree(tmp_path):
    root = tmp_path / "root"
    (root / "d" / "sub").mkdir(parents=True)
    (root / "a.txt").write_bytes(b"alpha\n")
    (root / "d" / "z.txt").write_bytes(b"z")
    (root / "d" / "sub" / "b.txt").write_bytes(b"b")
    (root / "d" / "B.txt").write_bytes(b"B")
    return root


def _append(ledger, row):
    """Append a row carrying prev_ledger_sha256 = SHA-256 of the file as it stands (one step, as the controller does). Returns the line number."""
    data = ledger.read_bytes() if ledger.exists() else b""
    row = dict(row, prev_ledger_sha256=hashlib.sha256(data).hexdigest())
    with open(ledger, "ab") as f:
        f.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
    return len(data.splitlines()) + 1


def _last_body(ledger) -> bytes:
    return ledger.read_bytes().splitlines()[-1]


def _pending(uri: bytes) -> bytes:
    payload = D._enc_varuint(len(uri)) + uri
    return b"\x00" + D.PENDING_TAG + D._enc_varuint(len(payload)) + payload


def _receipt(nonce: bytes, uri: bytes) -> bytes:
    # append(nonce) -> sha256 -> pending attestation, as a calendar returns it
    return b"\xf0" + D._enc_varuint(len(nonce)) + nonce + b"\x08" + _pending(uri)


ROOTS: dict[int, bytes] = {}      # synthetic chain: block height -> Merkle root (internal byte order), filled by _attested


def _attested(commitment: bytes, height: int | None = None, x: bytes = b"\x07" * 8):
    """SYNTHETIC proof for `commitment`: append(x) -> sha256 -> Bitcoin block-header attestation at `height` (default: a height derived from
    the commitment, so that each synthetic block has one root). Returns (proof, merkle root); the root is registered in ROOTS."""
    height = 800_000 + int.from_bytes(commitment[:3], "big") if height is None else height
    payload = D._enc_varuint(height)
    proof = b"\xf0" + D._enc_varuint(len(x)) + x + b"\x08" + b"\x00" + D.BITCOIN_TAG + D._enc_varuint(len(payload)) + payload
    root = hashlib.sha256(commitment + x).digest()
    ROOTS[height] = root
    return proof, root


def _root_at(h):
    return ROOTS[h]


class _Resp:
    def __init__(self, body, date):
        self.status, self._b, self.headers = 200, body, {"Date": date}

    def read(self, n=-1):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _opener(date, n_ok=99, seen=None):
    seen = [] if seen is None else seen

    def op(req, timeout):
        seen.append((req.full_url, req.data, dict(req.header_items())))
        if len(seen) > n_ok:
            raise OSError("calendar down")
        return _Resp(_receipt(bytes([len(seen)]) * 16, req.full_url.encode()), date)
    op.seen = seen
    return op


def _date(t):
    return email.utils.formatdate(t, usegmt=True)


def _cfg():
    cfg = D.defaults()
    cfg.update(relay2="https://relay2.invalid", fetch_network=dict(interface="wlan", ssid="VIT"),
               fallback_chain=dict(chain_hash="ff" * 32, genesis=GEN, period=PER, api="https://fb.invalid", relay2="https://fb2.invalid"))
    return cfg


def _world(tmp_path, n_ids=25, confirmed=True):
    """A root ready for `draw` at R* = round 1,000,000: both stage manifests, ledger rows (hash chain), both receipts files (real `stamp` with
    mocked calendars), the signs file, and (confirmed=True) a C3_CONFIRM.json written by `run_confirm` with synthetic attested proofs."""
    root = tmp_path / "root"
    c3 = root / C.C3_DIR
    c3.mkdir(parents=True)
    (c3 / "C3_SIGNS.csv").write_text("id,feature_index,feature,sign\n" + "".join(f"{9000 + i},1,x,+\n" for i in range(n_ids)), encoding="utf-8")
    (c3 / "card.md").write_text("card\n", encoding="utf-8")
    ledger = root / "ledger.jsonl"
    cfg = _cfg()
    d_a = D.write_manifest([f"{C.C3_DIR}/card.md"], root, C.MANIFEST_A)
    _append(ledger, {"c3_label": "C3-STAGE-A", "c3_stageA_sha256": d_a, "c3_protocol_sha256": "00" * 32})
    D.stamp(cfg, "A", ledger, root, opener=_opener(_date(R_TIME - 3 * 86400)), net=NET)
    d_b = D.write_manifest([C.MANIFEST_A, f"{C.C3_DIR}/C3_SIGNS.csv"], root, C.MANIFEST_B)
    _append(ledger, {"c3_label": "C3-STAGE-B", "c3_stageB_sha256": d_b, "c3_stageA_sha256": d_a})
    D.stamp(cfg, "B", ledger, root, opener=_opener(_date(R_TIME - 86400)), net=NET)
    if confirmed:
        D.run_confirm(cfg, root, fetch=lambda cal, c: (200, _attested(c)[0]), net=NET, now=lambda: R_TIME - 10_000.0, sleep=lambda s: None,
                      root_at=_root_at)
    return root, ledger, cfg


def _get(rec_a, rec_b=None):
    def get(url):
        return dict(rec_b if (rec_b is not None and "relay2" in url) else rec_a)
    return get


def _synth(r):
    sig = hashlib.sha256(f"sig{r}".encode()).hexdigest()
    return dict(round=int(r), randomness=hashlib.sha256(bytes.fromhex(sig)).hexdigest(), signature=sig, previous_signature="00" * 48)


def _round_of(url):
    return int(url.rsplit("/", 1)[1])


def _redo_stage(root, ledger, cfg, stage):
    """Remove one stage's receipts to let a test stamp it again."""
    (root / C.C3_DIR / f"C3_RECEIPTS_{stage}.json").unlink()


LATE = lambda: float(R_TIME + 100)  # noqa: E731


# ------------------------------------------------------------------------------------------------ TD1 to TD4
def test_td1_manifest_determinism_and_sha256sum(tmp_path):
    """TD1: the manifest of each stage is deterministic, sorted by POSIX path bytes inside directories (no __pycache__ or .pytest_cache), passes
    sha256sum -c, and an existing manifest is never overwritten (exit 2)."""
    root = _tree(tmp_path)
    (root / "d" / "__pycache__").mkdir()
    (root / "d" / "__pycache__" / "x.pyc").write_bytes(b"junk")
    (root / "d" / ".pytest_cache").mkdir()
    (root / "d" / ".pytest_cache" / "y").write_bytes(b"junk")
    for out in (C.MANIFEST_A, C.MANIFEST_B):
        d1 = D.write_manifest(["a.txt", "d/"], root, out)
        b1 = (root / out).read_bytes()
        assert d1 == hashlib.sha256(b1).hexdigest()
        assert [ln.split("  ")[1] for ln in b1.decode().splitlines()] == ["a.txt", "d/B.txt", "d/sub/b.txt", "d/z.txt"]
        assert D.manifest_bytes(D.expand(["a.txt", "d/"], root, exclude=(out,)), root) == b1
        assert D.verify_manifest(root / out, root) == []
        with pytest.raises(D.Refusal) as e:
            D.write_manifest(["a.txt", "d/"], root, out)
        assert e.value.code == 2 and (root / out).read_bytes() == b1
        exe = shutil.which("sha256sum")
        if exe:
            r = subprocess.run([exe, "-c", out], cwd=root, capture_output=True)
            assert r.returncode == 0, r.stdout + r.stderr


def test_td2_round_known_answers():
    """TD2: round_at_or_after known answers, including t exactly on a round boundary; the recorded fixture round matches its time."""
    assert INFO["genesis_time"] == GEN and INFO["period"] == PER and INFO["hash"] == C.DRAND_DEFAULT["chain_hash"]
    assert D.round_at_or_after(GEN, GEN, PER) == 1
    assert D.round_at_or_after(GEN + 1, GEN, PER) == 2
    assert D.round_at_or_after(GEN + 29, GEN, PER) == 2
    assert D.round_at_or_after(GEN + 30, GEN, PER) == 2
    assert D.round_at_or_after(GEN + 31, GEN, PER) == 3
    t = D.round_time(1_000_000, GEN, PER)
    assert t == 1_625_431_020
    assert D.round_at_or_after(t, GEN, PER) == 1_000_000 and D.round_at_or_after(t + 1, GEN, PER) == 1_000_001


def test_td3_t_from_latest_date_and_clock_warning():
    """TD3: T_X is the latest Date header of the successful responses; a header more than 300 s outside its call's local interval writes a
    warning and does not change T_X."""
    def rec(date, before, after, ok=True):
        return dict(calendar="c", ok=ok, date_header=date, utc_before_unix=before, utc_after_unix=after)
    t = int(dt.datetime(2026, 12, 10, 9, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    recs = [rec(None, t, t + 1, ok=False), rec("Thu, 10 Dec 2026 09:00:05 GMT", t, t + 6), rec("Thu, 10 Dec 2026 09:00:00 GMT", t, t + 6)]
    assert D.t_from(recs) == (t + 5, [])
    far = rec("Thu, 10 Dec 2026 09:10:00 GMT", t, t + 6)
    tx, warns = D.t_from(recs + [far])
    assert tx == t + 600 and len(warns) == 1 and "outside the local interval" in warns[0]
    assert D.t_from(recs + [rec("Thu, 10 Dec 2026 09:00:00 GMT", t + 301 + 6, t + 400)])[1] != []
    with pytest.raises(ValueError):
        D.t_from([rec(None, t, t, ok=False)])


def _ledger(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_td4_ledger_refusals(tmp_path):
    """TD4: for both stages, a ledger with 0 rows, 2 rows, a different digest or a broken chain link refuses (exit 2); the single-row case
    passes; the v4 single-commit check keeps its refusals."""
    d = "ab" * 32
    for st in "AB":
        key, label = D.DIGEST_KEY[st], C.STAGE_LABELS[st]
        row = {"c3_label": label, key: d}
        lp = tmp_path / f"l{st}.jsonl"
        for rows in ([], [row, row]):
            _ledger(lp, rows)
            with pytest.raises(D.Refusal) as e:
                D.check_stage_row(lp, st, d, tmp_path)
            assert e.value.code == 2
        lp.unlink()
        _append(lp, {"other": 1})
        _append(lp, row)
        D.check_stage_row(lp, st, d, tmp_path)
        with pytest.raises(D.Refusal) as e:
            D.check_stage_row(lp, st, "cd" * 32, tmp_path)
        assert e.value.code == 2
        lp.write_bytes(lp.read_bytes().replace(b'"other": 1', b'"other": 2'))      # an earlier byte edited: the link breaks
        with pytest.raises(D.Refusal) as e:
            D.check_stage_row(lp, st, d, tmp_path)
        assert e.value.code == 2
    row = dict(c3_label="C3-COMMIT", c3_commitment_sha256=d)
    for rows in ([], [row, row], [dict(row, c3_commitment_sha256="cd" * 32)]):
        with pytest.raises(D.Refusal) as e:
            D.check_ledger_single(_ledger(tmp_path / "l.jsonl", rows), d)
        assert e.value.code == 2


# ------------------------------------------------------------------------------------------------ TD5 to TD7, TD12
def test_td5_receipt_digest_mismatch(tmp_path):
    """TD5: a receipt whose digest differs from the ledger refuses (either stage)."""
    for st in "AB":
        root, ledger, cfg = _world(tmp_path / st)
        p = root / C.C3_DIR / f"C3_RECEIPTS_{st}.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        r["records"][0]["digest"] = "00" * 32
        p.write_bytes(D.canon(r))
        with pytest.raises(D.Refusal) as e:
            D.draw(cfg, ledger, root, get=_get(ROUND), now=LATE, sleep=lambda s: None, net=NET)
        assert e.value.code == 2


def test_td6_modified_bundle_file(tmp_path):
    """TD6: a file of either bundle changed after its manifest refuses."""
    for rel in (f"{C.C3_DIR}/card.md", f"{C.C3_DIR}/C3_SIGNS.csv"):
        root, ledger, cfg = _world(tmp_path / rel.split("/")[-1])
        (root / rel).write_text("edited\n", encoding="utf-8")
        with pytest.raises(D.Refusal) as e:
            D.draw(cfg, ledger, root, get=_get(ROUND), now=LATE, sleep=lambda s: None, net=NET)
        assert e.value.code == 2


def test_td7_relay_mismatch_fails_attempt_and_is_logged(tmp_path):
    """TD7: two relays returning different records fail that attempt (logged with the reason); the loop retries and takes the first agreeing
    attempt."""
    root, ledger, cfg = _world(tmp_path)
    clk = Clock(R_TIME + 5)
    state = dict(n=0)
    other = dict(ROUND, randomness="00" * 32)

    def get(url):
        if "relay2" in url:
            state["n"] += 1
            return dict(other if state["n"] <= 2 else ROUND)
        return dict(ROUND)
    out = D.draw(cfg, ledger, root, get=get, now=clk.now, sleep=clk.sleep, net=NET)
    att = [json.loads(x) for x in (root / C.C3_DIR / "C3_DRAW_ATTEMPTS.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [a["ok"] for a in att[:2]] == [False, False] and "relay mismatch" in att[0]["reason"] and att[-1]["ok"]
    assert clk.slept[:2] == [C.DRAND_FETCH_INTERVAL_S] * 2
    assert len(json.loads(out)["attempts"]) == len(att)
    a, b = D.fetch_round("https://x", "ab", 1, lambda u: ROUND), D.fetch_round("https://y", "ab", 1, lambda u: other)
    with pytest.raises(D.Refusal) as e:
        D.compare_relays(a, b)
    assert e.value.code == 3


def test_td8_randomness_is_sha256_of_signature():
    """TD8: randomness = SHA-256(signature) on the recorded public round; a tampered copy fails."""
    assert ROUND["round"] == 1_000_000 and D.check_randomness(ROUND)
    sig = bytearray(bytes.fromhex(ROUND["signature"]))
    sig[0] ^= 1
    assert not D.check_randomness(dict(ROUND, signature=sig.hex()))


def test_td9_rank_known_answer_and_cap():
    """TD9: rank = ascending SHA-256 of '<signs sha>|<round>|<randomness>|<id>'; the first 20 run; ties impossible, order stable."""
    ids = list(range(9000, 9025))
    order = D.rank("ff" * 32, 1_000_000, ROUND["randomness"], ids)
    keys = sorted((hashlib.sha256(f"{'ff' * 32}|1000000|{ROUND['randomness']}|{i}".encode()).hexdigest(), i) for i in ids)
    assert [o["id"] for o in order] == [i for _, i in keys]
    assert D.select(order) == [i for _, i in keys][:20] and len(D.select(order)) == 20
    assert D.rank("ff" * 32, 1_000_000, ROUND["randomness"], list(reversed(ids))) == order


def test_td10_identical_bytes(tmp_path):
    """TD10: two draws give identical bytes, and the read-only run (--stdout, Codex) reproduces them from the attempts file."""
    root, ledger, cfg = _world(tmp_path)
    a = D.draw(cfg, ledger, root, get=_get(ROUND), now=LATE, sleep=lambda s: None, net=NET)
    b = D.draw(cfg, ledger, root, get=_get(ROUND), now=LATE, sleep=lambda s: None, net=NET)
    c = D.draw(cfg, ledger, root, get=_get(ROUND), now=lambda: R_TIME + 5.0, readonly=True)
    assert a == b == c
    js = json.loads(a)
    assert js["K"] == 20 and len(js["beyond_cap"]) == 5 and js["round_used"] == RSTAR and js["fallback"] is False
    assert all(js["checks"].values()) and len(js["checks"]) == 7 and js["chain_late_inserts"] == []
    (root / C.C3_DIR / "C3_DRAW_ATTEMPTS.jsonl").unlink()
    with pytest.raises(D.Refusal) as e:
        D.draw(cfg, ledger, root, get=_get(ROUND), now=LATE, readonly=True)
    assert e.value.code == 2


def _min_parse(b: bytes):
    """The test's own minimal parser of a detached .ots file: header, version, file-hash op, digest, then the timestamp body."""
    hdr = C.OTS_HEADER_MAGIC
    assert b[:len(hdr)] == hdr and b[len(hdr)] == 1 and b[len(hdr) + 1] == 0x08
    return b[len(hdr) + 2:len(hdr) + 34], b[len(hdr) + 34:]


def test_td11_ots_parses_back():
    """TD11: the assembled .ots parses back (header, major version 1, SHA-256 op 0x08, digest, 0xff fork markers between branches)."""
    digest = hashlib.sha256(b"manifest").digest()
    r1, r2 = _receipt(b"\x01" * 16, b"https://a.pool.opentimestamps.org"), _receipt(b"\x02" * 16, b"https://b.pool.opentimestamps.org")
    ots = D.assemble_ots(digest, [r1, r2])
    got, body = _min_parse(ots)
    assert got == digest and body[0] == 0xFF and body.count(D.PENDING_TAG) == 2
    node, i = D.parse_timestamp(body)
    assert i == len(body) and len(node["ops"]) == 2
    assert D.serialize_timestamp(node) == body
    same = D.assemble_ots(digest, [r1, r1])
    assert _min_parse(same)[1] == r1
    shared = D.assemble_ots(digest, [b"\x08" + _pending(b"https://a"), b"\x08" + _pending(b"https://b")])
    n2, _ = D.parse_timestamp(_min_parse(shared)[1])
    assert list(n2["ops"]) == [(0x08, b"")] and len(n2["ops"][(0x08, b"")]["atts"]) == 2


def test_td12_refusal_before_round_time(tmp_path):
    """TD12: `draw` refuses before R*'s publication time."""
    root, ledger, cfg = _world(tmp_path)
    with pytest.raises(D.Refusal) as e:
        D.draw(cfg, ledger, root, get=_get(ROUND), now=lambda: float(R_TIME - 1), net=NET)
    assert e.value.code == 2 and not (root / C.C3_DIR / "C3_DRAW_ATTEMPTS.jsonl").exists()


# ------------------------------------------------------------------------------------------------ TD13, TD14
def test_td13_stamp_needs_two_successes_and_one_submission(tmp_path):
    """TD13: `stamp` with mocked calendars: one success -> exit 3 and nothing written; two -> receipts, .ots, T_B and R* written; a second
    submission of the same stage -> exit 2; stage A writes no R*."""
    root, ledger, cfg = _world(tmp_path, confirmed=False)
    for st in "AB":
        _redo_stage(root, ledger, cfg, st)
        (root / (C.MANIFESTS[st] + ".ots")).unlink()
    date = "Thu, 10 Dec 2026 09:00:00 GMT"
    op = _opener(date, n_ok=1)
    with pytest.raises(D.Refusal) as e:
        D.stamp(cfg, "B", ledger, root, opener=op, net=NET)
    assert e.value.code == 3 and not (root / C.C3_DIR / "C3_RECEIPTS_B.json").exists()
    assert not (root / (C.MANIFEST_B + ".ots")).exists()
    digest = D.sha256_file(root / C.MANIFEST_B)
    assert op.seen[0][0] == "https://a.pool.opentimestamps.org/digest" and op.seen[0][1] == bytes.fromhex(digest)
    assert op.seen[0][2]["Accept"] == "application/vnd.opentimestamps.v1"
    out = D.stamp(cfg, "B", ledger, root, opener=_opener(date, n_ok=2), net=NET)
    t = int(dt.datetime(2026, 12, 10, 9, tzinfo=dt.timezone.utc).timestamp())
    assert out["T_B"] == t and out["R_star"] == D.round_at_or_after(t + 86400, GEN, PER) and out["R_star_time"] == D.round_time(out["R_star"], GEN, PER)
    assert D.recompute_round(json.loads((root / C.C3_DIR / "C3_RECEIPTS_B.json").read_text(encoding="utf-8"))) == out["R_star"]
    ots = (root / (C.MANIFEST_B + ".ots")).read_bytes()
    assert _min_parse(ots)[0] == bytes.fromhex(digest)
    assert sum(1 for r in out["records"] if r["ok"]) == 2 and all(base64.b64decode(r["receipt_b64"]) for r in out["records"] if r["ok"])
    with pytest.raises(D.Refusal) as e:
        D.stamp(cfg, "B", ledger, root, opener=_opener(date), net=NET)
    assert e.value.code == 2
    outa = D.stamp(cfg, "A", ledger, root, opener=_opener(date), net=NET)
    assert outa["T_A"] == t and "R_star" not in outa and (root / C.C3_DIR / "C3_RECEIPTS_A.json").is_file()


def test_td14_ledger_chain_check(tmp_path):
    """TD14: ledger_chain_check passes on a fixture chain, fails when an earlier byte is edited, and a row without the key is covered by the next
    link."""
    lp = tmp_path / "l.jsonl"
    _append(lp, {"c3_label": "r1"})
    lp.write_bytes(lp.read_bytes() + b'{"plain": "row without the key"}\n')
    _append(lp, {"c3_label": "r3"})
    res = D.ledger_chain_check(lp)
    assert [(c["line"], c["ok"], c["late_insert"]) for c in res] == [(1, True, []), (3, True, [])]
    assert D.link_verified(lp, 3) and not D.link_verified(lp, 2)
    lp.write_bytes(lp.read_bytes().replace(b"row without the key", b"row WITHOUT the key"))
    res = D.ledger_chain_check(lp)
    assert [c["ok"] for c in res] == [True, False] and res[1]["reason"] == "hash mismatch"


# ------------------------------------------------------------------------------------------------ TD15
def _confirm_fixture():
    digest = hashlib.sha256(b"stage digest").digest()
    receipt = _receipt(b"\x05" * 16, b"https://a.pool.opentimestamps.org")
    commitment = D.receipt_commitment(digest, receipt)
    return digest, receipt, commitment


def test_td15a_parser_and_proof_check():
    """TD15 (parser part; the real attested dummy-proof fixture is PENDING its step-1 calendar poll, so the Bitcoin-attestation branch is
    exercised on a SYNTHETIC proof built to end in a Bitcoin block-header attestation): the receipt commitment is the receipt's operations
    applied to the digest; a pending-only proof fails; the attested proof passes through the Bitcoin branch and returns the block height and
    the computed Merkle root; a proof built for another digest fails against the expected root."""
    digest, receipt, commitment = _confirm_fixture()
    assert commitment == hashlib.sha256(digest + b"\x05" * 16).digest()
    pending_only = b"\x08" + _pending(b"https://a.pool.opentimestamps.org")
    r = D.check_proof(digest, receipt, pending_only)
    assert not r["ok"] and "pending" in r["reason"] and r["height"] is None
    proof, root_hash = _attested(commitment, height=812_345)
    r = D.check_proof(digest, receipt, proof, expected_root=root_hash)
    assert r["ok"] and r["height"] == 812_345 and r["merkle_root"] == root_hash.hex() and r["reason"] == ""
    unchecked = D.check_proof(digest, receipt, proof)                                     # N1: no block root to compare -> never ok
    assert not unchecked["ok"] and "not shown to chain" in unchecked["reason"] and unchecked["height"] == 812_345
    assert D.check_proof(digest, receipt, proof, root_at=_root_at)["ok"]
    other_digest = hashlib.sha256(b"another digest").digest()
    other_receipt = _receipt(b"\x06" * 16, b"https://a.pool.opentimestamps.org")
    other_proof, other_root = _attested(D.receipt_commitment(other_digest, other_receipt))
    bad = D.check_proof(digest, receipt, other_proof, expected_root=other_root)
    assert not bad["ok"] and "differs" in bad["reason"]
    assert not D.check_proof(digest, receipt, proof[:-3])["ok"]                          # truncated proof
    assert not D.check_proof(digest, b"\x08" + b"\x00" + D.BITCOIN_TAG + b"\x01\x01", proof)["ok"]   # receipt without a pending attestation



def _blk():
    return json.loads((FIX / "btc_block_979566.json").read_text(encoding="utf-8"))


def _explorer(blk, tamper=None):
    """Mocked BTC_EXPLORERS answering from the recorded fixture; `tamper` = (api, merkle_root) to make one explorer disagree."""
    def get_text(url):
        for api, ans in blk["answers"].items():
            if url.startswith(api):
                hdr = dict(ans["header"])
                if tamper and tamper[0] == api:
                    hdr["merkle_root"] = tamper[1]
                return ans["block_hash"] if "/block-height/" in url else json.dumps(hdr)
        raise OSError("unknown explorer")
    return get_text


def test_td15d_real_attested_proof_chains_only_from_its_digest():
    """TD15 / red-team N1 on the REAL attested dummy proof (calendar a.pool, research/revamp/c3/dummy/, copied to tests/fixtures/ots_dummy/;
    block 979566 header recorded from two explorers): the proof chains from the dummy digest to the block's Merkle root and is confirmed; the
    same receipt and proof against a zero digest or another digest are rejected; explorers that disagree or fail leave it unconfirmed."""
    d = FIX / "ots_dummy"
    digest = bytes.fromhex(json.loads((d / "receipts.json").read_text(encoding="utf-8"))["digest"])
    assert digest == D.DUMMY_DIGEST
    receipt, proof = (d / "receipt_2.bin").read_bytes(), (d / "proof_2.bin").read_bytes()
    blk = _blk()
    root_at = lambda h: D.block_merkle_root(h, None, _explorer(blk))  # noqa: E731
    ok = D.check_proof(digest, receipt, proof, root_at=root_at)
    assert ok["ok"] and ok["height"] == 979566 and bytes.fromhex(ok["merkle_root"])[::-1].hex() == blk["answers"][D.C.BTC_EXPLORERS[0]]["header"]["merkle_root"]
    for other in (bytes(32), hashlib.sha256(b"another digest").digest()):
        bad = D.check_proof(other, receipt, proof, root_at=root_at)
        assert not bad["ok"] and "does not chain" in bad["reason"]
    assert not D.check_proof(bytes(32), receipt, proof)["ok"]                         # no root: never ok, also for the zero digest
    api2 = list(blk["answers"])[1]
    split = D.check_proof(digest, receipt, proof, root_at=lambda h: D.block_merkle_root(h, None, _explorer(blk, (api2, "00" * 32))))
    assert not split["ok"] and "disagree" in split["reason"]

    def down(url):
        raise OSError("explorer down")
    assert not D.check_proof(digest, receipt, proof, root_at=lambda h: D.block_merkle_root(h, None, down))["ok"]
    with pytest.raises(ValueError):
        D.block_merkle_root(979566, {"btc_explorers": ["https://one.invalid"]}, _explorer(blk))


def test_td15e_confirm_rejects_proof_for_another_digest(tmp_path):
    """N1 in `confirm`: a calendar that serves an attested proof made for another commitment leaves the receipt unconfirmed (recorded with
    its reason); the terminal rule then applies as before."""
    root, ledger, cfg = _world(tmp_path, confirmed=False)
    clk = Clock(R_TIME - 100)
    st = D.run_confirm(cfg, root, fetch=lambda cal, c: (200, _attested(hashlib.sha256(b"x" + c).digest())[0]), net=NET, now=clk.now,
                       sleep=clk.sleep, root_at=lambda h: hashlib.sha256(b"real block %d" % h).digest())
    assert not st["all_confirmed"] and st["confirmed"] == {} and all("does not chain" in a["reason"] for a in st["attempts"] if a["status"] == 200)

def test_td15b_confirm_draw_refusal_and_terminal_rule(tmp_path):
    """TD15 (confirm and draw): `confirm` writes C3_CONFIRM.json with every attempt; `draw` refuses while a receipt is unconfirmed before R*'s time
    and after it until the confirmation rule is met; (FINAL, red-team v5 F2) with the named network unavailable at R*'s time the terminal attempt
    waits and is made at the first check on the named network, unconfirmed receipts are then recorded and the draw proceeds."""
    root, ledger, cfg = _world(tmp_path, confirmed=False)
    clk = Clock(R_TIME - 1800)
    clock_net = dict(ok=lambda: clk.t < R_TIME - 600 or clk.t >= R_TIME + 700)

    def run(cmd):
        return json.dumps(dict(interface="wlan", ssid="VIT" if clock_net["ok"]() else "phone"))
    cfg["network_cfg"] = {"network_command": ["netcmd"]}
    calls = []

    def pending(cal, c):
        calls.append((clk.t, cal))
        return 404, b"Pending confirmation in Bitcoin blockchain"
    guard = D.make_net_guard(cfg, root, clk.sleep, clk.now, run)
    st = D.run_confirm(cfg, root, fetch=pending, net=guard, now=clk.now, sleep=clk.sleep)
    assert st["terminal"] is not None and st["all_confirmed"] is False and len(st["terminal"]["unconfirmed"]) == 6
    assert min(t for t, _ in calls[-6:]) >= R_TIME + 700 and all(a["terminal"] for a in st["attempts"][-6:])
    assert not any(a["terminal"] for a in st["attempts"][:-6]) and len(st["attempts"]) == 12
    assert all(a["network"] == "wlan/VIT" and a["reason"] == "HTTP 404" for a in st["attempts"])
    assert json.loads((root / C.C3_DIR / "C3_CONFIRM.json").read_bytes()) == st
    out = D.draw(cfg, ledger, root, get=_get(ROUND), now=lambda: float(R_TIME + 800), sleep=lambda s: None, net=NET)
    assert json.loads(out)["checks"]["vii_confirmation"] is True
    # before the terminal attempt and with unconfirmed receipts: refused
    root2, ledger2, cfg2 = _world(tmp_path / "b", confirmed=False)
    with pytest.raises(D.Refusal) as e:
        D.draw(cfg2, ledger2, root2, get=_get(ROUND), now=lambda: float(R_TIME + 5), sleep=lambda s: None, net=NET)
    checks2 = D.seven_checks(ledger2, root2)
    assert e.value.code == 2 and checks2["vii_confirmation"] is False and all(v for k, v in checks2.items() if not k.startswith("vii"))
    clk2 = Clock(R_TIME - 100)
    state = D.run_confirm(cfg2, root2, fetch=lambda cal, c: (200, _attested(c)[0]), net=NET, now=clk2.now, sleep=clk2.sleep, root_at=_root_at)
    assert state["all_confirmed"] and state["terminal"] is None and clk2.slept == []
    assert all(a["ok"] and a["height"] >= 800_000 for a in state["attempts"]) and D.seven_checks(ledger2, root2)["vii_confirmation"] is True


def test_td15c_confirm_sleeps_to_the_round_time(tmp_path):
    """TD15 (interval): between passes `confirm` waits CONFIRM_INTERVAL_S, but never past R*'s time (the next pass is at R*'s time)."""
    root, ledger, cfg = _world(tmp_path, confirmed=False)
    clk = Clock(R_TIME - 5000)
    D.run_confirm(cfg, root, fetch=lambda cal, c: (404, b""), net=NET, now=clk.now, sleep=clk.sleep)
    assert clk.slept == [C.CONFIRM_INTERVAL_S, 5000 - C.CONFIRM_INTERVAL_S]


# ------------------------------------------------------------------------------------------------ TD16
def test_td16_drand_fallback(tmp_path):
    """TD16: R* unavailable for 72 h gives the lowest round of the named chain at or after the deadline that both relays return; the fallback
    chain is used only when the named chain serves no round after the deadline; every attempt is logged; the 72 h clock runs from R*'s time."""
    deadline = R_TIME + C.DRAND_FALLBACK_S
    r0 = D.round_at_or_after(deadline, GEN, PER)
    # (a) the named chain serves rounds from r0 on
    root, ledger, cfg = _world(tmp_path / "a")
    clk = Clock(R_TIME)

    def serve(first):
        def get(url):
            if "fb" in url:
                raise OSError("fallback chain must not be used")
            r = _round_of(url)
            if r < first:
                raise OSError("round not served")
            return _synth(r)
        return get
    out = json.loads(D.draw(cfg, ledger, root, get=serve(r0), now=clk.now, sleep=clk.sleep, net=NET))
    assert out["round_used"] == r0 and out["fallback"] is True and out["fallback_chain_used"] is False and out["R_star"] == RSTAR
    att = out["attempts"]
    assert all(a["chain"] == "named" for a in att) and att[-1]["ok"] and att[-1]["phase"] == "fallback"
    assert sum(1 for a in att if a["phase"] == "primary") == C.DRAND_FALLBACK_S // C.DRAND_FETCH_INTERVAL_S and not any(a["ok"] for a in att[:-1])
    assert {a["round"] for a in att if a["phase"] == "primary"} == {RSTAR}
    assert D.fallback_round(att, D._chains(cfg), deadline) == r0
    # (b) the lowest round that both relays return (r0 itself is not served)
    root, ledger, cfg = _world(tmp_path / "b")
    clk = Clock(R_TIME)
    out = json.loads(D.draw(cfg, ledger, root, get=serve(r0 + 1), now=clk.now, sleep=clk.sleep, net=NET))
    assert out["round_used"] == r0 + 1 and out["fallback"] is True
    # (c) the named chain serves nothing after the deadline: the fallback chain, same rule
    root, ledger, cfg = _world(tmp_path / "c")
    clk = Clock(R_TIME)

    def only_fallback(url):
        if "fb" not in url:
            raise OSError("named chain down")
        return _synth(_round_of(url))
    out = json.loads(D.draw(cfg, ledger, root, get=only_fallback, now=clk.now, sleep=clk.sleep, net=NET))
    assert out["fallback_chain_used"] is True and out["round_used"] == r0 and out["chain_hash"] == "ff" * 32
    ch = [a["chain"] for a in out["attempts"] if a["phase"] == "fallback"]
    assert ch[0] == "named" and ch[-1] == "fallback" and "fallback" not in [a["chain"] for a in out["attempts"] if a["phase"] == "primary"]
    # the pure rule
    chains = D._chains(_cfg())
    hist = [dict(ok=True, chain="named", round=r0 + 2), dict(ok=True, chain="named", round=r0 + 1), dict(ok=True, chain="named", round=r0 - 1),
            dict(ok=True, chain="fallback", round=r0)]
    assert D.fallback_round(hist, chains, deadline) == r0 + 1
    assert D.fallback_round(hist[3:], chains, deadline) == r0 and D.fallback_round([], chains, deadline) is None
    # (a) again: in the late phase R* is still tried first at every attempt (phase late_primary) before any fallback round
    root, ledger, cfg = _world(tmp_path / "a2")
    clk = Clock(R_TIME)
    out = json.loads(D.draw(cfg, ledger, root, get=serve(r0), now=clk.now, sleep=clk.sleep, net=NET))
    late = [a for a in out["attempts"] if a["phase"] != "primary"]
    assert late[0]["phase"] == "late_primary" and late[0]["round"] == RSTAR and not late[0]["ok"] and late[1]["phase"] == "fallback"


def test_td16b_late_first_run_uses_rstar_when_fetchable(tmp_path):
    """TD16 (red-team B1): `draw` first run after R*'s time + 72 h, with R* fetchable from both relays, uses R* (no fallback), and the
    attempt is logged; the fallback rounds are never requested."""
    deadline = R_TIME + C.DRAND_FALLBACK_S
    root, ledger, cfg = _world(tmp_path)
    asked = []

    def get(url):
        asked.append(_round_of(url))
        return _synth(_round_of(url))
    clk = Clock(deadline + 5 * 86400)
    out = json.loads(D.draw(cfg, ledger, root, get=get, now=clk.now, sleep=clk.sleep, net=NET))
    assert out["round_used"] == RSTAR and out["fallback"] is False and out["fallback_chain_used"] is False
    assert len(out["attempts"]) == 1 and out["attempts"][0]["phase"] == "late_primary" and out["attempts"][0]["ok"]
    assert set(asked) == {RSTAR}


# ------------------------------------------------------------------------------------------------ TD17, TD18, TD19
def _small_bundles(monkeypatch, root):
    monkeypatch.setitem(C.BUNDLES, "A", (f"{C.C3_DIR}/card.md", f"{C.DATA_PRE}manifest_c3.jsonl", f"{C.DATA_PRE}f1.bin"))
    monkeypatch.setitem(C.BUNDLES, "B", (C.MANIFEST_A, f"{C.C3_DIR}/C3_SIGNS.csv"))


def _data(root, good=True):
    (root / "data" / "c3").mkdir(parents=True, exist_ok=True)
    (root / "data" / "c3" / "f1.bin").write_bytes(b"data1")
    h = hashlib.sha256(b"data1").hexdigest() if good else "00" * 32
    (root / "data" / "c3" / "manifest_c3.jsonl").write_text(json.dumps(dict(path="data/c3/f1.bin", sha256=h)) + "\n", encoding="utf-8")


def test_td17_stage_a_copy_in_stage_b(tmp_path, monkeypatch):
    """TD17: the copy of C3_STAGE_A.sha256 in stage B hashes to the stage-A digest of the ledger row, and a mismatch refuses (manifest --stage B
    and draw check (v))."""
    root, ledger, cfg = _world(tmp_path)
    assert D.seven_checks(ledger, root)["v_stage_a_copy"] is True
    (root / C.MANIFEST_B).unlink()
    raw = root / C.C3_DIR / "validator_raw"
    raw.mkdir()
    for i in range(C.N_POOL_DONE):
        (raw / f"{i}.done").write_text("", encoding="utf-8")
    monkeypatch.setitem(C.BUNDLES, "B", (C.MANIFEST_A, f"{C.C3_DIR}/C3_SIGNS.csv"))
    assert D.make_manifest("B", root, ledger) == D.sha256_file(root / C.MANIFEST_B)
    (root / C.MANIFEST_B).unlink()
    (root / C.MANIFEST_A).write_text("tampered\n", encoding="utf-8")
    with pytest.raises(D.Refusal) as e:
        D.make_manifest("B", root, ledger)
    assert e.value.code == 2 and not (root / C.MANIFEST_B).exists()
    root2, ledger2, cfg2 = _world(tmp_path / "w2")
    lines = (root2 / C.MANIFEST_B).read_text(encoding="utf-8").splitlines()
    lines[0] = "0" * 64 + "  " + lines[0].split("  ", 1)[1]
    (root2 / C.MANIFEST_B).write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert D.seven_checks(ledger2, root2)["v_stage_a_copy"] is False


def test_td18_manifest_stage_refusals(tmp_path, monkeypatch):
    """TD18: `manifest --stage A` refuses when a data-manifest file does not re-hash; `--stage B` refuses with a non-empty _staging/ or fewer
    than 51 .done markers; both refuse when the manifest exists."""
    root = tmp_path / "root"
    (root / C.C3_DIR).mkdir(parents=True)
    (root / C.C3_DIR / "card.md").write_text("card\n", encoding="utf-8")
    (root / C.C3_DIR / "C3_SIGNS.csv").write_text("id\n1\n", encoding="utf-8")
    _small_bundles(monkeypatch, root)
    _data(root, good=False)
    with pytest.raises(D.Refusal) as e:
        D.make_manifest("A", root)
    assert e.value.code == 2 and not (root / C.MANIFEST_A).exists()
    _data(root, good=True)
    (root / "data" / "c3" / "f1.bin").write_bytes(b"changed")
    with pytest.raises(D.Refusal):
        D.make_manifest("A", root)
    _data(root, good=True)
    d_a = D.make_manifest("A", root)
    assert d_a == D.sha256_file(root / C.MANIFEST_A)
    with pytest.raises(D.Refusal) as e:
        D.make_manifest("A", root)
    assert e.value.code == 2
    ledger = root / "ledger.jsonl"
    _append(ledger, {"c3_label": "C3-STAGE-A", "c3_stageA_sha256": d_a})
    raw = root / C.C3_DIR / "validator_raw"
    (raw / "_staging" / "9001").mkdir(parents=True)
    for i in range(C.N_POOL_DONE):
        (raw / f"{i}.done").write_text("", encoding="utf-8")
    with pytest.raises(D.Refusal) as e:                     # non-empty staging
        D.make_manifest("B", root, ledger)
    assert e.value.code == 2
    shutil.rmtree(raw / "_staging" / "9001")
    (raw / "0.done").unlink()
    with pytest.raises(D.Refusal) as e:                     # 50 markers
        D.make_manifest("B", root, ledger)
    assert e.value.code == 2 and not (root / C.MANIFEST_B).exists()
    (raw / "0.done").write_text("", encoding="utf-8")
    assert D.make_manifest("B", root, ledger) == D.sha256_file(root / C.MANIFEST_B)
    with pytest.raises(D.Refusal):
        D.make_manifest("B", root, ledger)


def test_td19_ledger_copy(tmp_path):
    """TD19: `ledger-copy` is byte-identical to the ledger, prints (returns) its SHA-256 and refuses to overwrite; the ledger is never written."""
    root = tmp_path / "root"
    root.mkdir()
    ledger = root / "l.jsonl"
    _append(ledger, {"a": 1})
    _append(ledger, {"a": 2})
    before = ledger.read_bytes()
    out = f"{C.C3_DIR}/ledger_snapshot_A.jsonl"
    h = D.copy_ledger(ledger, out, root)
    assert (root / out).read_bytes() == before == ledger.read_bytes() and h == hashlib.sha256(before).hexdigest()
    with pytest.raises(D.Refusal) as e:
        D.copy_ledger(ledger, out, root)
    assert e.value.code == 2
    with pytest.raises(D.Refusal):
        D.copy_ledger(root / "missing.jsonl", f"{C.C3_DIR}/other.jsonl", root)


# ------------------------------------------------------------------------------------------------ TD20
def test_td20_network_wait_and_record(tmp_path):
    """TD20: `stamp`, `confirm` and `draw` wait on a network mismatch (no request goes out meanwhile) and record the network per request."""
    def flaky(clk, bad_checks):
        state = dict(n=0)

        def run(cmd):
            state["n"] += 1
            return json.dumps(dict(interface="wlan", ssid="VIT" if state["n"] > bad_checks else "phone"))
        return run, state
    # stamp
    root, ledger, cfg = _world(tmp_path / "s", confirmed=False)
    (root / C.C3_DIR / "C3_RECEIPTS_A.json").unlink()
    (root / (C.MANIFEST_A + ".ots")).unlink()
    cfg["network_cfg"] = {"network_command": ["netcmd"]}
    clk = Clock(1000)
    run, st = flaky(clk, 2)
    op = _opener(_date(R_TIME))
    sent = []

    def op2(req, timeout):
        sent.append(st["n"])
        return op(req, timeout)
    out = D.stamp(cfg, "A", ledger, root, opener=op2, net=D.make_net_guard(cfg, root, clk.sleep, clk.now, run))
    assert clk.slept == [C.NETWORK_WAIT_S] * 2 and sent[0] == 3                  # the first request left only after the third check
    assert [r["network"] for r in out["records"]] == ["wlan/VIT"] * 3
    # confirm
    root, ledger, cfg = _world(tmp_path / "c", confirmed=False)
    cfg["network_cfg"] = {"network_command": ["netcmd"]}
    clk = Clock(R_TIME - 100)
    run, st = flaky(clk, 3)
    fetched = []
    state = D.confirm_once(cfg, root, fetch=lambda cal, c: fetched.append(st["n"]) or (404, b""),
                           net=D.make_net_guard(cfg, root, clk.sleep, clk.now, run), now=clk.now, sleep=clk.sleep)
    assert clk.slept == [C.NETWORK_WAIT_S] * 3 and fetched[0] == 4 and all(a["network"] == "wlan/VIT" for a in state["attempts"])
    # draw
    root, ledger, cfg = _world(tmp_path / "d")
    cfg["network_cfg"] = {"network_command": ["netcmd"]}
    clk = Clock(R_TIME + 1)
    run, st = flaky(clk, 2)
    out = json.loads(D.draw(cfg, ledger, root, get=_get(ROUND), now=clk.now, sleep=clk.sleep, net=D.make_net_guard(cfg, root, clk.sleep, clk.now, run)))
    assert clk.slept == [C.NETWORK_WAIT_S] * 2 and out["attempts"][0]["network"] == "wlan/VIT" and out["attempts"][0]["utc"] == D.utc_iso(R_TIME + 1 + 600)
    with pytest.raises(D.Refusal) as e:
        D.make_net_guard(dict(cfg, fetch_network=None), root)
    assert e.value.code == 2


# ------------------------------------------------------------------------------------------------ TD21 to TD23
def _amend_world(tmp_path, n_ledger_rows=True):
    """A root with a ledger, C3_AMENDMENTS.jsonl entry 1 (run_c3.py changed) and its chained C3-AM-1 ledger row."""
    root = tmp_path / "root"
    (root / C.C3_DIR).mkdir(parents=True)
    for f in C.RUN_CODE:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(f"# {f} stage A\n".encode())
    ledger = root / "ledger.jsonl"
    _append(ledger, {"c3_label": "C3-STAGE-A"})
    return root, ledger


def _bound_record(root, n, f, old_text, new_text) -> dict:
    """(red-team B2) The fields that bind amendment n to its one-shot identity check: a unified diff, its changed-line count, the defect
    trigger with halt/<n>.txt, and runs/C3-amend/AM<n>/identity.json (all equal, diff SHA-256, run-code SHA-256 at start = end)."""
    diff = f"--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-{old_text.rstrip()}\n+{new_text.rstrip()}\n"
    halt = root / C.RUN_MAIN / "halt" / f"{n}.txt"
    halt.parent.mkdir(parents=True, exist_ok=True)
    halt.write_text("masked\n", encoding="utf-8")
    hc = halt.parent / f"{n}_code"                               # red-team N19: the launcher's copy of the run code at halt n
    hc.mkdir(exist_ok=True)
    (hc / f.rsplit("/", 1)[-1]).write_bytes(old_text.encode())
    code = {x: (hashlib.sha256((root / x).read_bytes()).hexdigest() if (root / x).is_file() else None) for x in C.RUN_CODE}
    ident = D.canon(dict(amendment=n, all_equal=True, units=[], diff_sha256=hashlib.sha256(diff.encode()).hexdigest(),
                         run_code_sha256_start=code, run_code_sha256_end=code))
    d = root / C.AMEND_DIR / f"AM{n}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "identity.json").write_bytes(ident)
    return dict(diff=diff, changed_lines=D.diff_changed_lines(diff), trigger="defect", halt_file=f"{C.RUN_MAIN}/halt/{n}.txt",
                identity=hashlib.sha256(ident).hexdigest())


def _amend(root, ledger, n, f, old_text, new_text, *, countersign="S2", role="statistician", fixer="S1", row=True, receipts=True, ok_calendars=2,
           bad_hash=None, old_sha=None):
    """Change <f> to new_text and record amendment n for it (entry, chained ledger row, receipts file)."""
    p = root / f
    old = old_sha or hashlib.sha256(old_text.encode()).hexdigest()
    p.write_bytes(new_text.encode())
    entry = dict(n=n, files=[dict(path=f, old_sha256=old, new_sha256=bad_hash or hashlib.sha256(new_text.encode()).hexdigest())],
                 countersign_session=countersign, countersign_role=role, fixer_session=fixer)
    entry.update(_bound_record(root, n, f, old_text, new_text))
    line = json.dumps(entry, sort_keys=True)
    with open(root / C.AMENDMENTS, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")
    if row:
        _append(ledger, {"c3_label": C.AMEND_LABEL.format(n=n), "c3_amendment_sha256": hashlib.sha256(line.encode()).hexdigest()})
    if receipts:
        d = hashlib.sha256(_last_body(ledger)).hexdigest()
        recs = [dict(ok=i < ok_calendars, digest=d, calendar=f"c{i}") for i in range(3)]
        (root / C.C3_DIR / f"C3_RECEIPTS_AM{n}.json").write_bytes(D.canon(dict(digest=d, records=recs)))
    return entry, line


def _stage_manifest(root, files=None):
    D.write_manifest(list(files or C.RUN_CODE), root, C.MANIFEST_A)


def test_td21_stamp_amendment(tmp_path):
    """TD21: `stamp --amendment n` refuses without exactly one C3-AM-n row, with a broken link, with a record that differs from
    C3_AMENDMENTS.jsonl, for n above 3, and on a second submission; it submits the SHA-256 of the row's line bytes."""
    cfg = _cfg()
    root, ledger = _amend_world(tmp_path)
    run_c3 = C.RUN_CODE[0]
    with pytest.raises(D.Refusal) as e:                                              # no C3-AM-1 row, no entry
        D.stamp_amendment(cfg, 1, ledger, root=root, opener=_opener(_date(1e9)), net=NET)
    assert e.value.code == 2
    _amend(root, ledger, 1, run_c3, f"# {run_c3} stage A\n", "# amended\n", receipts=False)
    for bad in (0, 4, 7):
        with pytest.raises(D.Refusal) as e:
            D.stamp_amendment(cfg, bad, ledger, root=root, opener=_opener(_date(1e9)), net=NET)
        assert e.value.code == 2
    op = _opener(_date(1e9))
    out = D.stamp_amendment(cfg, 1, ledger, root=root, opener=op, net=NET)
    want = hashlib.sha256(_last_body(ledger)).digest()
    assert {s[1] for s in op.seen} == {want} and out["digest"] == want.hex() and out["amendment"] == 1
    assert (root / C.C3_DIR / "C3_RECEIPTS_AM1.json").is_file() and (root / C.C3_DIR / "C3_AM1.ots").is_file()
    assert _min_parse((root / C.C3_DIR / "C3_AM1.ots").read_bytes())[0] == want
    with pytest.raises(D.Refusal) as e:                                              # second submission
        D.stamp_amendment(cfg, 1, ledger, root=root, opener=_opener(_date(1e9)), net=NET)
    assert e.value.code == 2
    # two ledger rows for n = 2, then a record that differs, then a broken link
    entry, line = _amend(root, ledger, 2, run_c3, "# amended\n", "# amended twice\n", receipts=False)
    _append(ledger, {"c3_label": "C3-AM-2", "c3_amendment_sha256": "ee" * 32})
    with pytest.raises(D.Refusal) as e:
        D.stamp_amendment(cfg, 2, ledger, root=root, opener=_opener(_date(1e9)), net=NET)
    assert e.value.code == 2
    root2, ledger2 = _amend_world(tmp_path / "b")
    _amend(root2, ledger2, 1, run_c3, f"# {run_c3} stage A\n", "# amended\n", receipts=False)
    ledger2.write_bytes(ledger2.read_bytes().replace(b"C3-STAGE-A", b"C3-STAGE-X"))        # an earlier byte edited: the link breaks
    with pytest.raises(D.Refusal) as e:
        D.stamp_amendment(cfg, 1, ledger2, root=root2, opener=_opener(_date(1e9)), net=NET)
    assert e.value.code == 2
    root3, ledger3 = _amend_world(tmp_path / "c")
    _amend(root3, ledger3, 1, run_c3, f"# {run_c3} stage A\n", "# amended\n", receipts=False)
    (root3 / C.AMENDMENTS).write_text((root3 / C.AMENDMENTS).read_text(encoding="utf-8").replace("S2", "S9"), encoding="utf-8")
    with pytest.raises(D.Refusal) as e:                                              # record differs from the entry
        D.stamp_amendment(cfg, 1, ledger3, root=root3, opener=_opener(_date(1e9)), net=NET)
    assert e.value.code == 2
    root4, ledger4 = _amend_world(tmp_path / "d")
    _amend(root4, ledger4, 1, run_c3, f"# {run_c3} stage A\n", "# amended\n", receipts=False)
    op = _opener(_date(1e9), n_ok=1)
    with pytest.raises(D.Refusal) as e:                                              # one calendar only
        D.stamp_amendment(cfg, 1, ledger4, root=root4, opener=op, net=NET)
    assert e.value.code == 3 and not (root4 / C.C3_DIR / "C3_RECEIPTS_AM1.json").exists()
    # (red-team B2) a record whose identity check ran on another diff is never timestamped
    root5, ledger5 = _amend_world(tmp_path / "e")
    _amend(root5, ledger5, 1, run_c3, f"# {run_c3} stage A\n", "# amended\n", receipts=False)
    ip = root5 / C.AMEND_DIR / "AM1" / "identity.json"
    ip.write_bytes(ip.read_bytes().replace(b'"diff_sha256":"', b'"diff_sha256":"0'))
    op = _opener(_date(1e9))
    with pytest.raises(D.Refusal) as e:
        D.stamp_amendment(cfg, 1, ledger5, root=root5, opener=op, net=NET)
    assert e.value.code == 2 and op.seen == []


def test_td22_chain_late_insert(tmp_path):
    """TD22: `chain` accepts a late insert of key-less lines and lists it, and refuses an edited earlier byte or an inserted line that carries the
    key."""
    lp = tmp_path / "l.jsonl"
    _append(lp, {"c3_label": "r1"})
    h1 = hashlib.sha256(lp.read_bytes()).hexdigest()
    lp.write_bytes(lp.read_bytes() + b'{"late": 1}\n{"late": 2}\n')                  # two key-less lines appended by another session
    row = dict(c3_label="r2", prev_ledger_sha256=h1)                                 # hash taken before them
    with open(lp, "ab") as f:
        f.write((json.dumps(row, sort_keys=True) + "\n").encode())
    res = D.ledger_chain_check(lp)
    assert [(c["line"], c["ok"], c["late_insert"]) for c in res] == [(1, True, []), (4, True, [2, 3])]
    assert D.chain_verify(lp, tmp_path) == [res[1]]
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(lp.read_bytes().replace(b'"r1"', b'"R1"'))
    with pytest.raises(D.Refusal) as e:
        D.chain_verify(bad, tmp_path)
    assert e.value.code == 2
    forged = tmp_path / "forged.jsonl"
    _append(forged, {"c3_label": "r1"})
    h1 = hashlib.sha256(forged.read_bytes()).hexdigest()
    forged.write_bytes(forged.read_bytes() + (json.dumps(dict(c3_label="x", prev_ledger_sha256="00" * 32)) + "\n").encode())
    with open(forged, "ab") as f:
        f.write((json.dumps(dict(c3_label="r2", prev_ledger_sha256=h1)) + "\n").encode())
    with pytest.raises(D.Refusal) as e:                                              # the inserted line carries the key: no recovery
        D.chain_verify(forged, tmp_path)
    assert e.value.code == 2


def test_td23_accept_rehash(tmp_path):
    """TD23: accept_rehash accepts an unbroken amendment chain of run_c3.py and c3_launcher.py and rejects a broken chain, a fourth entry, a
    missing countersignature or receipts, and any amended file outside RUN_CODE; rehash_all reports what the void log does not name."""
    run_c3, launcher = C.RUN_CODE
    other = "analysis/revamp/c3/c3_validate.py"

    def fresh(name):
        root, ledger = _amend_world(tmp_path / name)
        (root / other).write_bytes(b"# validate\n")
        _stage_manifest(root, list(C.RUN_CODE) + [other])
        return root, ledger

    def check(root, ledger):
        return D.accept_rehash(C.MANIFEST_A, C.AMENDMENTS, ledger, root=root)
    a0, b0 = f"# {run_c3} stage A\n", f"# {launcher} stage A\n"
    # unchanged
    root, ledger = fresh("u")
    assert check(root, ledger)["ok"] and check(root, ledger)["amended_run_code"] == 0
    # two amendments of two files
    root, ledger = fresh("two")
    _amend(root, ledger, 1, run_c3, a0, "# run v2\n")
    _amend(root, ledger, 2, launcher, b0, "# launcher v2\n")
    r = check(root, ledger)
    assert r["ok"] and r["amended_run_code"] == 2 and r["run_code_amendments"] == [1, 2] and r["accepted"] == {run_c3: [1], launcher: [2]}
    # a chain of three on the same file
    root, ledger = fresh("chain")
    _amend(root, ledger, 1, run_c3, a0, "# v2\n")
    _amend(root, ledger, 2, run_c3, "# v2\n", "# v3\n")
    _amend(root, ledger, 3, run_c3, "# v3\n", "# v4\n")
    r = check(root, ledger)
    assert r["ok"] and r["accepted"] == {run_c3: [1, 2, 3]} and r["amended_run_code"] == 3
    # a fourth entry
    root, ledger = fresh("four")
    for n, (o, nw) in enumerate([(a0, "# v2\n"), ("# v2\n", "# v3\n"), ("# v3\n", "# v4\n"), ("# v4\n", "# v5\n")], 1):
        _amend(root, ledger, n, run_c3, o, nw)
    r = check(root, ledger)
    assert not r["ok"] and "more than" in r["mismatches"][0]["reason"]
    # a broken chain (old_sha256 does not continue)
    root, ledger = fresh("broken")
    _amend(root, ledger, 1, run_c3, a0, "# v2\n", old_sha="11" * 32)
    r = check(root, ledger)
    assert not r["ok"] and "does not continue" in r["mismatches"][0]["reason"]
    root, ledger = fresh("short")                                                    # chain ends before the current hash
    _amend(root, ledger, 1, run_c3, a0, "# v2\n", bad_hash="22" * 32)
    assert not check(root, ledger)["ok"]
    # countersignature missing, by the fixer, or by a wrong role
    for name, kw in (("nocs", dict(countersign="")), ("self", dict(countersign="S1")), ("role", dict(role="lab-engineer"))):
        root, ledger = fresh(name)
        _amend(root, ledger, 1, run_c3, a0, "# v2\n", **kw)
        r = check(root, ledger)
        assert not r["ok"] and "countersignature" in r["mismatches"][0]["reason"]
    # missing ledger row, missing receipts, one calendar only
    for name, kw, why in (("norow", dict(row=False), "ledger rows"), ("norec", dict(receipts=False), "receipts missing"),
                          ("onecal", dict(ok_calendars=1), "fewer than two")):
        root, ledger = fresh(name)
        _amend(root, ledger, 1, run_c3, a0, "# v2\n", **kw)
        r = check(root, ledger)
        assert not r["ok"] and why in r["mismatches"][0]["reason"]
    # a broken ledger link
    root, ledger = fresh("link")
    _amend(root, ledger, 1, run_c3, a0, "# v2\n")
    ledger.write_bytes(ledger.read_bytes().replace(b"C3-STAGE-A", b"C3-STAGE-X"))
    assert "chain link" in check(root, ledger)["mismatches"][0]["reason"]
    # an amended file outside RUN_CODE, even with a complete record
    root, ledger = fresh("other")
    _amend(root, ledger, 1, other, "# validate\n", "# validate v2\n")
    r = check(root, ledger)
    assert not r["ok"] and "outside RUN_CODE" in r["mismatches"][0]["reason"] and r["amended_run_code"] == 0
    assert D.rehash_all(ledger, root)["A"]["unrecorded"] and D.rehash_all(ledger, root)["A"]["ok"] is False
    (root / C.VOID_LOG).write_text(json.dumps(dict(kind="x", path=other)) + "\n", encoding="utf-8")
    assert D.void_recorded(other, root=root) and D.rehash_all(ledger, root)["A"]["unrecorded"] == []


def test_td24_data_manifest_latest_row_governs(tmp_path):
    """TD24 (card 16.3): the data manifest is append-only and the latest row for a path governs; a path whose latest row is quarantined
    or superseded is skipped; a live listed file that is missing or changed exits 2; a later normal row re-admits the path."""
    root = tmp_path
    d = root / "data/c3/raw"
    (d / "openml").mkdir(parents=True)
    (d / "quarantine").mkdir()
    (d / "openml/a.pq").write_bytes(b"A")
    (d / "quarantine/b.pq.bad").write_bytes(b"B")
    man = root / C.DATA_PRE / "manifest_c3.jsonl"
    rows = [dict(path="data/c3/raw/openml/a.pq", sha256=hashlib.sha256(b"A").hexdigest()),
            dict(path="data/c3/raw/openml/b.pq", sha256=hashlib.sha256(b"B").hexdigest()),            # moved away later
            dict(path="data/c3/raw/quarantine/b.pq.bad", sha256=hashlib.sha256(b"B").hexdigest(), kind="data_invalid")]
    man.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit) as e:                       # the stale row alone still refuses
        D.check_data_manifest(root=root)
    assert e.value.code == 2
    for status in ("quarantined", "superseded"):
        man.write_text("".join(json.dumps(r) + "\n" for r in rows + [dict(path="data/c3/raw/openml/b.pq", status=status)]), encoding="utf-8")
        assert D.check_data_manifest(root=root) == 2
    assert D.data_manifest_latest(root=root)["data/c3/raw/openml/b.pq"]["status"] == "superseded"
    with open(man, "a", encoding="utf-8") as f:                # a later normal row governs again: the file must exist
        f.write(json.dumps(dict(path="data/c3/raw/openml/b.pq", sha256=hashlib.sha256(b"B").hexdigest())) + "\n")
    with pytest.raises(SystemExit):
        D.check_data_manifest(root=root)
    (d / "openml/b.pq").write_bytes(b"B")
    assert D.check_data_manifest(root=root) == 3
    (d / "openml/a.pq").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        D.check_data_manifest(root=root)


def test_td25_post_stage_b_commands_never_append_to_bundle_b(tmp_path, monkeypatch):
    """TD25 (red-team R1): after C3_STAGE_B.sha256 exists, a network mismatch during `confirm` (the named-network guard) and a stray
    c3_validate log line or refusal leave every stage-B file re-hashing: guard checks go to c3_draw.log, other c3_validate lines to the
    unbundled c3_validate_postB.log; before stage B c3_validate.log is still the log."""
    import c3_validate as V
    root, ledger, cfg = _world(tmp_path, confirmed=False)
    c3 = root / C.C3_DIR
    monkeypatch.setattr(V, "LOG", c3 / "c3_validate.log")
    monkeypatch.setattr(D, "LOG", c3 / "c3_draw.log")
    (root / C.MANIFEST_B).unlink()                               # rebuild stage B so that it lists the live validation log
    V.log("pre-stage-B canary line")
    assert (c3 / "c3_validate.log").is_file() and V.log_path() == c3 / "c3_validate.log"
    D.write_manifest([C.MANIFEST_A, f"{C.C3_DIR}/C3_SIGNS.csv", f"{C.C3_DIR}/c3_validate.log"], root, C.MANIFEST_B)
    before = (c3 / "c3_validate.log").read_bytes()
    clk = Clock(R_TIME - 1800)
    nets = iter(["phone", "phone", "VIT"] + ["VIT"] * 1000)

    def run(cmd):
        return json.dumps(dict(interface="wlan", ssid=next(nets)))
    cfg["network_cfg"] = {"network_command": ["netcmd"]}
    guard = D.make_net_guard(cfg, root, clk.sleep, clk.now, run)
    assert guard() == "wlan/VIT"
    V.log("stray line after stage B")
    with pytest.raises(SystemExit):
        V.refuse(2, "stray refusal after stage B")
    assert D.verify_manifest(root / C.MANIFEST_B, root) == [] and (c3 / "c3_validate.log").read_bytes() == before
    assert (c3 / "c3_draw.log").read_text(encoding="utf-8").count("network check") == 2
    post = (c3 / V.POST_B_LOG).read_text(encoding="utf-8")
    assert "stray line after stage B" in post and "stray refusal" in post and "network check" not in post


def test_td16c_injected_fallback_line_is_refused(tmp_path):
    """TD16 (red-team B1r): `draw` does not trust C3_DRAW_ATTEMPTS.jsonl on its face. A hand-added successful fallback line is refused
    (exit 2) in both modes while R* can be fetched at draw time; with R* unfetchable, a log that does not show a failed two-relay try of R*
    at every attempt up to the fallback is refused too; a genuine fallback (drand_loop, R* never served) still draws."""
    deadline = R_TIME + C.DRAND_FALLBACK_S
    r0 = D.round_at_or_after(deadline, GEN, PER)
    root, ledger, cfg = _world(tmp_path / "a")
    ap = root / C.C3_DIR / "C3_DRAW_ATTEMPTS.jsonl"
    fake = dict(attempt=1, utc=D.utc_iso(deadline + 60), network="wlan/VIT", chain="named", round=r0, ok=True, reason="", phase="fallback",
                relays=[dict(relay="r1", ok=True, error=None), dict(relay="r2", ok=True, error=None)])
    ap.write_text(json.dumps(fake) + "\n", encoding="utf-8")
    everything = lambda url: _synth(_round_of(url))  # noqa: E731   R* and every other round are served
    for ro in (False, True):
        with pytest.raises(D.Refusal) as e:
            D.draw(cfg, ledger, root, get=everything, now=lambda: float(deadline + 3600), sleep=lambda s: None, net=NET, readonly=ro)
        assert e.value.code == 2
    # R* not fetchable now, but the log never shows R* failing: refused
    def no_rstar(url):
        if _round_of(url) == RSTAR:
            raise OSError("R* not served")
        return _synth(_round_of(url))
    with pytest.raises(D.Refusal):
        D.draw(cfg, ledger, root, get=no_rstar, now=lambda: float(deadline + 3600), sleep=lambda s: None, net=NET, readonly=True)
    # a failed R* try added for attempt 1, but the fallback line is dated before the deadline: refused
    miss = dict(fake, ok=False, round=RSTAR, phase="primary", reason="relay unavailable", utc=D.utc_iso(deadline - 600))
    ap.write_text(json.dumps(miss) + "\n" + json.dumps(dict(fake, utc=D.utc_iso(deadline - 60))) + "\n", encoding="utf-8")
    with pytest.raises(D.Refusal):
        D.draw(cfg, ledger, root, get=no_rstar, now=lambda: float(deadline + 3600), sleep=lambda s: None, net=NET, readonly=True)
    assert D.fallback_log_ok([miss, dict(fake, utc=D.utc_iso(deadline - 60))], dict(fake, utc=D.utc_iso(deadline - 60)), RSTAR, R_TIME,
                             D._chains(cfg)) == "the successful fallback line is earlier than R*'s time + 72 h"
    # a genuine fallback log (written by drand_loop with R* never served) draws, then is refused once R* becomes fetchable
    root2, ledger2, cfg2 = _world(tmp_path / "b")
    clk = Clock(R_TIME)
    out = json.loads(D.draw(cfg2, ledger2, root2, get=no_rstar, now=clk.now, sleep=clk.sleep, net=NET))
    assert out["fallback"] is True and out["round_used"] == r0
    with pytest.raises(D.Refusal):
        D.draw(cfg2, ledger2, root2, get=everything, now=clk.now, sleep=clk.sleep, net=NET, readonly=True)


def test_td15f_proof_fetched_from_the_pending_uri(tmp_path):
    """TD15 (controller PRP4-S36, 2026-12-11): the proof is requested from the URI inside the receipt's pending attestation (alice/bob
    behind the a.pool/b.pool aggregators), not from the submission host, in `confirm --dummy` and in `confirm`; a non-allowlisted host, an
    http URI or a malformed URI is recorded as "pending URI not allowed" and never requested; every attempt records the URI used."""
    digest = D.DUMMY_DIGEST
    uris = {"https://a.pool.opentimestamps.org": b"https://alice.btc.calendar.opentimestamps.org",
            "https://b.pool.opentimestamps.org": b"https://bob.btc.calendar.opentimestamps.org",
            "https://finney.calendar.eternitywall.com": b"https://finney.calendar.eternitywall.com",
            "https://c.invalid": b"https://evil.example.com",
            "https://d.invalid": b"http://alice.btc.calendar.opentimestamps.org",
            "https://e.invalid": b"https://alice.btc.calendar.opentimestamps.org/<x>"}
    recs = [dict(calendar=cal, ok=True, receipt_b64=base64.b64encode(_receipt(bytes([i + 1]) * 16, u)).decode())
            for i, (cal, u) in enumerate(uris.items())]
    root = tmp_path / "root"
    d = root / C.C3_DIR / "dummy"
    d.mkdir(parents=True)
    (d / "receipts.json").write_bytes(D.canon(dict(digest=digest.hex(), records=recs, submitted_unix=1000.0)))
    asked = []

    def fetch(url, c):
        asked.append(url)
        return 200, _attested(c)[0]
    out = D.confirm_dummy(D.defaults(), root, fetch=fetch, net=NET, now=lambda: 4600.0, sleep=lambda s: None, root_at=_root_at)
    assert asked == [u.decode() for u in list(uris.values())[:3]]                # the pending URIs, in order; none of the refused ones
    assert sorted(out["latency_s"]) == sorted(list(uris)[:3]) and all(v == 3600.0 for v in out["latency_s"].values())
    assert out["refused"] == sorted(list(uris)[3:]) and out["pending"] == []
    assert [a["proof_uri"] for a in out["attempts"]] == [u.decode() for u in uris.values()]
    assert [a["reason"] for a in out["attempts"][3:]] == ["pending URI not allowed"] * 3
    assert all((d / f"proof_{i}.bin").is_file() and (d / f"receipt_{i}.bin").is_file() for i in range(3))
    assert D.allowed_proof_uri("https://alice.btc.calendar.opentimestamps.org:8443") is None
    assert D.allowed_proof_uri("https://u@bob.btc.calendar.opentimestamps.org") is None
    assert D.allowed_proof_uri("https://bob.btc.calendar.opentimestamps.org?x") is None
    # `confirm` (production stage receipts): the same rule
    asked.clear()
    rs = [dict(stage="A", calendar=cal, digest=digest, receipt=base64.b64decode(r["receipt_b64"])) for cal, r in zip(uris, recs)]
    st = D.confirm_once(D.defaults(), root, fetch=fetch, net=NET, now=lambda: 5000.0, sleep=lambda s: None, receipts=rs,
                        state=dict(confirmed={}, attempts=[]), root_at=_root_at)
    assert asked == [u.decode() for u in list(uris.values())[:3]] and len(st["confirmed"]) == 3
    assert [a["proof_uri"] for a in st["attempts"]] == [u.decode() for u in uris.values()]
    assert all("pending URI not allowed" in a["reason"] and a["status"] is None for a in st["attempts"][3:])


@pytest.mark.parametrize("i,height", [(0, 979550), (1, 979550), (2, 979566)])
def test_td15g_all_three_real_attested_proofs(i, height):
    """TD15 (card 7 step 1, RT5 N3; red-team N1) on all three REAL attested dummy proofs (alice behind a.pool, bob behind b.pool,
    finney), copied from research/revamp/c3/dummy/ to tests/fixtures/ots_dummy/ with latency.json, and the two explorers' recorded
    answers for blocks 979550 and 979566: each proof chains from the dummy digest to its block's Merkle root; a zero digest and another
    digest are rejected; with no block root nothing is confirmed. latency.json records the URI each proof was fetched from."""
    d = FIX / "ots_dummy"
    digest = bytes.fromhex(json.loads((d / "receipts.json").read_text(encoding="utf-8"))["digest"])
    assert digest == D.DUMMY_DIGEST
    receipt, proof = (d / f"receipt_{i}.bin").read_bytes(), (d / f"proof_{i}.bin").read_bytes()
    blk = json.loads((FIX / f"btc_block_{height}.json").read_text(encoding="utf-8"))
    root_at = lambda h: D.block_merkle_root(h, None, _explorer(blk))  # noqa: E731
    ok = D.check_proof(digest, receipt, proof, root_at=root_at)
    assert ok["ok"] and ok["height"] == height
    assert bytes.fromhex(ok["merkle_root"])[::-1].hex() == blk["answers"][D.C.BTC_EXPLORERS[0]]["header"]["merkle_root"]
    for other in (bytes(32), hashlib.sha256(b"another digest").digest()):
        bad = D.check_proof(other, receipt, proof, root_at=root_at)
        assert not bad["ok"] and "does not chain" in bad["reason"]
    assert not D.check_proof(digest, receipt, proof)["ok"]
    lat = json.loads((d / "latency.json").read_text(encoding="utf-8"))
    cal = json.loads((d / "receipts.json").read_text(encoding="utf-8"))["records"][i]["calendar"]
    uri = D.receipt_pending(digest, receipt)[1]
    assert D.allowed_proof_uri(uri) == uri and cal in lat["latency_s"] and lat["pending"] == []
    assert any(a["calendar"] == cal and a["proof_uri"] == uri and a["ok"] and a["height"] == height for a in lat["attempts"])

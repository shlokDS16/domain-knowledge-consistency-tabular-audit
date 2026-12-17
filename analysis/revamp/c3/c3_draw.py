"""C-3 commitment, timestamps, receipts, round and ordering (CONF_PLAN_FINAL.md 6.10 items 2, 3, 9 to 11; Section 10.6; Section 7 steps 8 to 11).

Subcommands (stage X is A or B)
  ledger-copy --stage X   byte copy of the decisions ledger to research/revamp/c3/ledger_snapshot_X.jsonl; prints its SHA-256; exit 2 if it exists.
  manifest --stage X      C3_STAGE_X.sha256 (sha256sum format) of BUNDLE_X; stage A first checks data/c3/manifest_c3.jsonl; stage B refuses a
                          non-empty validator_raw/_staging/ or fewer than N_POOL_DONE .done markers; exit 2 if the manifest exists.
  stamp --stage X         refuse unless exactly one stage row (equal digest, chain link verified); submit the digest to every calendar by direct
                          HTTP (at least two must succeed, else exit 3); T_X = latest Date header; stage B: R* from T_B + 86,400 s; writes
                          C3_RECEIPTS_X.json and C3_STAGE_X.sha256.ots; exit 2 if the receipts file exists.
  stamp --amendment n     the same for the SHA-256 of the line bytes of ledger row C3-AM-n (C3_RECEIPTS_AM<n>.json, C3_AM<n>.ots).
  rehash                  accept_rehash on both stage manifests; exit 2 on any mismatch neither accepted nor recorded in C3_VOID_LOG.jsonl.
  round                   recompute R* from C3_RECEIPTS_B.json and print it.
  confirm [--dummy]       own-parser confirmation of every receipt of both stages against the calendars' proofs; C3_CONFIRM.json.
  chain                   ledger hash chain; late inserts are listed; exit 2 on any other broken link.
  draw [--stdout]         seven checks, drand fetch loop (every 600 s, 72 h fallback), ordering; C3_DRAW_LOG.json or stdout.

Chains, relays, calendars, endpoints and the named network come from the fenced json block of C3_COMMITMENT.md; the constants are test defaults.
Every request is preceded by the named-network check (c3_validate.require_network) and records the network. Network, clock and sleep are
injectable (tests run with sockets disabled). Refusal: exit 2 (precondition), exit 3 (external service); one log line, no output file.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import email.utils
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402

C3 = ROOT / C.C3_DIR
LOG = C3 / "c3_draw.log"
PENDING_TAG = bytes.fromhex("83dfe30d2ef90c8e")
BITCOIN_TAG = bytes.fromhex("0588960d73d71901")
UNARY_OPS = {0x02, 0x03, 0x08, 0x67, 0xF2, 0xF3}   # sha1, ripemd160, sha256, keccak256, reverse, hexlify
BINARY_OPS = {0xF0, 0xF1}                          # append, prepend
FALLBACK_SCAN = 3                                  # rounds tried per attempt in the fallback phase (lowest first)
PROOF_ENDPOINT_DEFAULT = "timestamp/"              # python-opentimestamps RemoteCalendar.get_timestamp: urljoin(url, 'timestamp/' + hex)
DUMMY_DIGEST = hashlib.sha256(b"PRP4 C-3 calendar dummy digest").digest()


class Refusal(SystemExit):
    pass


def utc_iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(line: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{utc_iso(time.time())} {line}\n")


def refuse(code: int, msg: str):
    log(f"REFUSE exit={code}: {msg}")
    print(f"REFUSE exit={code}: {msg}", file=sys.stderr)
    raise Refusal(code)


def canon(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ commitment file
def defaults() -> dict:
    d = C.DRAND_DEFAULT
    return dict(chain_hash=d["chain_hash"], genesis=d["genesis"], period=d["period"], api=d["api"], relay2=None, fallback_chain=None,
                calendars=list(C.OTS_CALENDARS), ots_submit_endpoint=C.OTS_ENDPOINT, ots_proof_endpoint=PROOF_ENDPOINT_DEFAULT,
                ots_headers=dict(C.OTS_HEADERS), fetch_network=None, bls_verifier=None, ledger_label="C3-COMMIT")


def read_commitment(path: Path) -> dict:
    """The fenced ```json block of C3_COMMITMENT.md, over the defaults (legacy key ots_endpoint = ots_submit_endpoint)."""
    txt = Path(path).read_text(encoding="utf-8")
    m = re.search(r"```json\s*\n(.*?)\n```", txt, re.S)
    if not m:
        refuse(2, f"no fenced json block in {path}")
    cfg = defaults()
    raw = json.loads(m.group(1))
    if "ots_endpoint" in raw and "ots_submit_endpoint" not in raw:
        raw["ots_submit_endpoint"] = raw["ots_endpoint"]
    cfg.update(raw)
    for k in ("chain_hash", "genesis", "period", "api", "relay2", "calendars", "ots_submit_endpoint", "ots_proof_endpoint", "ots_headers"):
        if cfg.get(k) in (None, "", []):
            refuse(2, f"commitment file lacks {k}")
    return cfg


def make_net_guard(cfg: dict, root: Path = None, sleep=time.sleep, now=time.time, run=None):
    """Named-network rule of 6.10 item 8 (the same require_network as c3_validate.py): returns guard() -> network label, which waits
    (NETWORK_WAIT_S, without limit) while the current network is not the named one, and never lets a request through meanwhile."""
    root = Path(root or ROOT)
    named = cfg.get("fetch_network")
    if not named:
        refuse(2, "C3_COMMITMENT.md names no fetch_network")
    named = named if isinstance(named, dict) else dict(interface=str(named), ssid=None)
    vcfg = cfg.get("network_cfg")
    if vcfg is None:
        vp = root / C.C3_DIR / "C3_VALIDATORS.json"
        if not vp.is_file():
            refuse(2, "no network_command: C3_VALIDATORS.json missing")
        vcfg = json.loads(vp.read_text(encoding="utf-8"))
    import c3_validate as V

    def guard() -> str:        # red-team R1: network mismatches go to c3_draw.log (no bundle), never to c3_validate.log (BUNDLE_B)
        return V.network_label(V.require_network(named, vcfg, sleep=sleep, now=now, run=run, log_fn=log))
    return guard


def _guard(cfg, net, root=None, sleep=time.sleep, now=time.time):
    return net if net is not None else make_net_guard(cfg, root, sleep, now)


# ------------------------------------------------------------------------------------------------ manifests (step 8)
def expand(bundle_list, root: Path = ROOT, exclude=()) -> list[str]:
    """Keep the list order; a directory entry (trailing /) expands to its files sorted by POSIX path bytes (no __pycache__, no .pytest_cache)."""
    out = []
    for item in bundle_list:
        p = root / item
        if item.endswith("/"):
            if not p.is_dir():
                refuse(2, f"bundle directory missing: {item}")
            files = [q.relative_to(root).as_posix() for q in p.rglob("*") if q.is_file() and "__pycache__" not in q.parts
                     and ".pytest_cache" not in q.parts]
            out += sorted(files, key=lambda s: s.encode("utf-8"))
        else:
            if not p.is_file():
                refuse(2, f"bundle file missing: {item}")
            out.append(item)
    return [f for f in out if f not in exclude]


def manifest_bytes(files, root: Path = ROOT) -> bytes:
    return "".join(f"{sha256_file(root / f)}  {f}\n" for f in files).encode("utf-8")


def write_manifest(bundle_list, root: Path = ROOT, out: str = C.MANIFEST_A, overwrite: bool = False) -> str:
    """Writes <out> in sha256sum text format (LF) and returns the stage digest = SHA-256 of the manifest file. Exit 2 if <out> exists."""
    p = root / out
    if p.exists() and not overwrite:
        refuse(2, f"manifest exists: {out}")
    files = expand(bundle_list, root, exclude=(out,))
    data = manifest_bytes(files, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return sha256_bytes(data)


def verify_manifest(path: Path, root: Path = ROOT) -> list[str]:
    """sha256sum -c semantics: every listed file must re-hash to its listed digest. Returns the failing paths."""
    bad = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, f = line.split("  ", 1)
        p = root / f
        if not p.is_file() or sha256_file(p) != digest:
            bad.append(f)
    return bad


RETIRED_STATUS = ("quarantined", "superseded")


def data_manifest_latest(manifest: str = C.DATA_PRE + "manifest_c3.jsonl", root: Path = ROOT) -> dict[str, dict]:
    """Card 16.3: the manifest is append-only and the latest row for a path governs. {path: latest row}, in file order."""
    p = Path(root) / manifest
    out: dict[str, dict] = {}
    for ln in (p.read_text(encoding="utf-8").splitlines() if p.is_file() else []):
        if ln.strip():
            row = json.loads(ln)
            out.pop(row["path"], None)
            out[row["path"]] = row
    return out


def check_data_manifest(manifest: str = C.DATA_PRE + "manifest_c3.jsonl", root: Path = ROOT) -> int:
    """Every path of data/c3/manifest_c3.jsonl exists and re-hashes to its latest row; exit 2 otherwise. A path whose latest row has
    status quarantined or superseded is skipped (card 16.3). Returns the number of paths checked."""
    p = root / manifest
    if not p.is_file():
        refuse(2, f"data manifest missing: {manifest}")
    n = 0
    for path, row in data_manifest_latest(manifest, root).items():
        if row.get("status") in RETIRED_STATUS:
            continue
        q = root / path
        if not q.is_file() or sha256_file(q) != row["sha256"]:
            refuse(2, f"data manifest: {path} missing or does not re-hash")
        n += 1
    return n


def check_stage_b_ready(root: Path = ROOT) -> None:
    raw = root / C.C3_DIR / "validator_raw"
    st = raw / "_staging"
    if st.is_dir() and any(st.iterdir()):
        refuse(2, "stage B: validator_raw/_staging/ is not empty")
    done = len(list(raw.glob("*.done"))) if raw.is_dir() else 0
    if done < C.N_POOL_DONE:
        refuse(2, f"stage B: {done} .done markers, {C.N_POOL_DONE} required")


def make_manifest(stage: str, root: Path = ROOT, ledger=C.LEDGER) -> str:
    """`manifest --stage X`. Stage A: data manifest check first. Stage B: _staging empty, N_POOL_DONE .done markers, and the copy of
    C3_STAGE_A.sha256 hashes to the stage-A digest of the stage-A ledger row (TD17)."""
    if (root / C.MANIFESTS[stage]).exists():
        refuse(2, f"manifest exists: {C.MANIFESTS[stage]}")
    if stage == "A":
        check_data_manifest(C.DATA_PRE + "manifest_c3.jsonl", root)
    else:
        check_stage_b_ready(root)
        ap = root / C.MANIFEST_A
        if not ap.is_file():
            refuse(2, "stage B: C3_STAGE_A.sha256 missing")
        hits = [r for _, _, r in _row_lines(_abs(ledger, root)) if r.get("c3_label") == C.STAGE_LABELS["A"]]
        if len(hits) != 1 or hits[0].get("c3_stageA_sha256") != sha256_file(ap):
            refuse(2, "stage B: the copy of C3_STAGE_A.sha256 does not hash to the stage-A digest of the ledger")
    d = write_manifest(C.BUNDLES[stage], root, C.MANIFESTS[stage])
    log(f"manifest stage {stage}: digest {d}")
    return d


def copy_ledger(ledger, out, root: Path = ROOT) -> str:
    """Byte copy of the ledger (never written to); exit 2 if the copy exists. Returns its SHA-256 (the stage row's prev_ledger_sha256)."""
    src, dst = _abs(ledger, root), _abs(out, root)
    if not src.is_file():
        refuse(2, "ledger missing")
    if dst.exists():
        refuse(2, f"ledger copy exists: {out}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return sha256_file(dst)


# ------------------------------------------------------------------------------------------------ ledger rows (6.10 item 10)
def _ledger_rows(ledger) -> list[dict]:
    p = Path(ledger)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def commit_rows(ledger, label="C3-COMMIT") -> list[dict]:
    return [r for r in _ledger_rows(ledger) if r.get("c3_label") == label]


def check_ledger_single(ledger, digest, label="C3-COMMIT") -> None:
    rows = commit_rows(ledger, label)
    if len(rows) != 1:
        refuse(2, f"ledger: {len(rows)} {label} rows (exactly one required)")
    if rows[0].get("c3_commitment_sha256") != digest:
        refuse(2, f"ledger digest {rows[0].get('c3_commitment_sha256')} differs from manifest digest {digest}")


DIGEST_KEY = {"A": "c3_stageA_sha256", "B": "c3_stageB_sha256"}


def check_stage_row(ledger, stage: str, digest: str, root: Path = ROOT) -> None:
    """Exactly one ledger row with c3_label = STAGE_LABELS[stage], its digest equal to `digest`, its chain link verified; else exit 2."""
    lp = _abs(ledger, root)
    label = C.STAGE_LABELS[stage]
    hits = [(ln, r) for ln, _b, r in _row_lines(lp) if r.get("c3_label") == label]
    if len(hits) != 1:
        refuse(2, f"ledger: {len(hits)} {label} rows (exactly one required)")
    ln, row = hits[0]
    if row.get(DIGEST_KEY[stage]) != digest:
        refuse(2, f"ledger {label} digest {row.get(DIGEST_KEY[stage])} differs from manifest digest {digest}")
    if not link_verified(lp, ln):
        refuse(2, f"ledger {label}: the chain link of the row does not verify")


# ------------------------------------------------------------------------------------------------ ledger hash chain (6.10 item 10; FINAL N5)
def _abs(p, root: Path = ROOT) -> Path:
    p = Path(p)
    return p if p.is_absolute() else root / p


def _carries_key(line: bytes) -> bool:
    return f'"{C.LEDGER_CHAIN_KEY}"'.encode("utf-8") in line


def ledger_chain_check(ledger) -> list[dict]:
    """For every row carrying prev_ledger_sha256: SHA-256 of the file bytes before that row's line must equal it. A failed link is accepted
    as a late insert only if removing one or more complete lines immediately preceding the row, none carrying the key, makes the hashes
    equal (FINAL, red-team v5 N5). Returns one record per link: line (1-based), ok, late_insert (removed line numbers) and reason."""
    p = _abs(ledger)
    lines = p.read_bytes().splitlines(keepends=True) if p.is_file() else []
    out = []
    for i, ln in enumerate(lines):
        if not ln.strip() or not _carries_key(ln):
            continue
        try:
            want = json.loads(ln.decode("utf-8")).get(C.LEDGER_CHAIN_KEY)
        except ValueError:
            out.append(dict(line=i + 1, ok=False, late_insert=[], reason="unparseable row"))
            continue
        rec = dict(line=i + 1, ok=False, late_insert=[], reason="hash mismatch", label=None)
        try:
            rec["label"] = json.loads(ln.decode("utf-8")).get("c3_label")
        except ValueError:
            pass
        if hashlib.sha256(b"".join(lines[:i])).hexdigest() == want:
            rec.update(ok=True, reason="")
        else:
            for k in range(1, i + 1):
                if _carries_key(lines[i - k]):
                    break
                if hashlib.sha256(b"".join(lines[:i - k])).hexdigest() == want:
                    rec.update(ok=True, late_insert=list(range(i - k + 1, i + 1)), reason="late insert")
                    break
        out.append(rec)
    return out


def _row_lines(ledger) -> list[tuple[int, bytes, dict]]:
    p = _abs(ledger)
    out = []
    for i, ln in enumerate(p.read_bytes().splitlines(keepends=True) if p.is_file() else []):
        body = ln.rstrip(b"\r\n")
        if not body.strip():
            continue
        try:
            out.append((i + 1, body, json.loads(body.decode("utf-8"))))
        except ValueError:
            continue
    return out


def link_verified(ledger, line_no: int, chain=None) -> bool:
    chain = ledger_chain_check(ledger) if chain is None else chain
    return any(c["line"] == line_no and c["ok"] for c in chain)


# ------------------------------------------------------------------------------------------------ R-C2 amendment chain (10.0 FINAL rule)
def read_manifest(manifest) -> list[tuple[str, str]]:
    out = []
    for line in _abs(manifest).read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, f = line.split("  ", 1)
            out.append((f, h))
    return out


def read_amendments(amendments) -> list[tuple[dict, bytes]]:
    p = _abs(amendments)
    if not p.is_file():
        return []
    return [(json.loads(ln), ln.encode("utf-8")) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


TEST_TRIGGER_RE = re.compile(r"^(?:analysis/revamp/c3/)?tests/(test_[A-Za-z0-9_]+\.py)::(test_[A-Za-z0-9_]+)$")


def diff_changed_lines(diff: str) -> int:
    """Body lines of a unified diff that add or remove a line ('+' or '-' first, not the '+++'/'---' file headers)."""
    return sum(1 for ln in str(diff).splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---")))


def _diff_matches_halt_code(n: int, files: list[dict], diff: str, root: Path) -> str:
    """(red-team N19) The launcher copies RUN_CODE to runs/C3-main/halt/<n>_code/ at halt n. Each amended file's copy must hash to its
    old_sha256, and while the file still has its new_sha256 the changed lines between the copy and the file (difflib, zero context) must
    equal the recorded diff's changed lines (each file's own count summed)."""
    import difflib
    d = root / C.RUN_MAIN / "halt" / f"{int(n)}_code"
    if not d.is_dir():
        return f"no copy of the run code at halt {n} ({d.relative_to(root).as_posix()})"
    real, checked = 0, True
    for f in files:
        cp = d / Path(f["path"]).name
        if not cp.is_file() or sha256_bytes(cp.read_bytes()) != f.get("old_sha256"):
            return f"halt-{n} copy of {f['path']} differs from old_sha256"
        cur = root / f["path"]
        if not cur.is_file() or sha256_bytes(cur.read_bytes()) != f.get("new_sha256"):
            checked = False
            continue
        real += diff_changed_lines("".join(difflib.unified_diff(cp.read_text(encoding="utf-8").splitlines(True),
                                                                 cur.read_text(encoding="utf-8").splitlines(True), n=0)))
    if checked and real != diff_changed_lines(diff):
        return f"the recorded diff ({diff_changed_lines(diff)} lines) is not the change from the halt copy ({real} lines)"
    return ""


def fallback_log_ok(history: list[dict], first_ok: dict, rstar: int, r_time: int, chains: dict) -> str:
    """(red-team B1r) '' if C3_DRAW_ATTEMPTS.jsonl shows that R* could never be fetched up to the successful fallback attempt; else the
    reason. Every attempt 1..k (k = the successful one) holds a failed try of R* on the named chain on both relays' record; attempts are
    numbered 1..k without a gap; the successful line is phase 'fallback', logged at or after R*'s time + 72 h, and its round is the
    fallback rule's round (fallback_round). The file is not trusted on its face: draw also re-fetches R* (see draw)."""
    deadline = r_time + C.DRAND_FALLBACK_S
    k = int(first_ok.get("attempt") or 0)
    if k < 1 or sorted({int(a.get("attempt") or 0) for a in history if int(a.get("attempt") or 0) <= k}) != list(range(1, k + 1)):
        return "attempts are not numbered 1..k"
    for i in range(1, k + 1):
        tries = [a for a in history if int(a.get("attempt") or 0) == i and a.get("chain") == "named" and int(a.get("round", -1)) == int(rstar)]
        if not tries or any(a.get("ok") for a in tries) or any(len(a.get("relays") or []) != 2 for a in tries):
            return f"attempt {i} has no failed two-relay try of R*"
    if first_ok.get("phase") != "fallback":
        return "the successful line is not a fallback-phase line"
    try:
        t = dt.datetime.strptime(str(first_ok.get("utc")), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    except ValueError:
        return "the successful line has no valid utc"
    if t < deadline:
        return "the successful fallback line is earlier than R*'s time + 72 h"
    if fallback_round(history, chains, deadline) != int(first_ok.get("round", -1)):
        return "the round used is not the fallback rule's round"
    return ""


def amendment_record_ok(n: int, entry: dict, root: Path = ROOT) -> str:
    """(red-team B2) '' if amendment entry n is bound to what its identity check ran and meets the R-C2 limits; else the reason:
    every files[].path in RUN_CODE; the unified `diff` has at most AMEND_MAX_LINES changed lines and exactly `changed_lines`; `trigger` is
    'defect' with runs/C3-main/halt/<n>.txt present and named in `halt_file`, or a test id of the frozen suite (tests/<file>::<test> defined
    in analysis/revamp/c3/tests/); runs/C3-amend/AM<n>/identity.json re-hashes to `identity`, is all equal, its diff_sha256 is SHA-256 of
    the entry's diff (UTF-8), the run code was unchanged during the check (start = end) and equals each file's `new_sha256`."""
    files = entry.get("files") or []
    if not files or any(f.get("path") not in C.RUN_CODE for f in files):
        return "amended file outside RUN_CODE"
    diff = entry.get("diff")
    if not isinstance(diff, str) or not diff:
        return "no diff in the record"
    k = diff_changed_lines(diff)
    if k > C.AMEND_MAX_LINES:
        return f"diff changes {k} lines (> {C.AMEND_MAX_LINES})"
    if entry.get("changed_lines") != k:
        return f"changed_lines {entry.get('changed_lines')} differs from the diff ({k})"
    trig = entry.get("trigger")
    if trig == "defect":
        halt = f"{C.RUN_MAIN}/halt/{int(n)}.txt"
        if not (root / halt).is_file() or entry.get("halt_file") != halt:
            return f"trigger defect without {halt}"
        why = _diff_matches_halt_code(n, files, diff, root)          # red-team N19
        if why:
            return why
    else:
        m = TEST_TRIGGER_RE.match(str(trig or ""))
        tf = root / "analysis" / "revamp" / "c3" / "tests" / m.group(1) if m else None
        if not m or not tf.is_file() or not re.search(rf"^def {re.escape(m.group(2))}\(", tf.read_text(encoding="utf-8"), re.M):
            return f"trigger {trig!r} is neither defect nor a frozen test id"
    ip = root / C.AMEND_DIR / f"AM{int(n)}" / "identity.json"
    if not ip.is_file():
        return "identity.json missing"
    idb = ip.read_bytes()
    if entry.get("identity") != sha256_bytes(idb):
        return "identity differs from SHA-256 of identity.json"
    ident = json.loads(idb)
    if not ident.get("all_equal"):
        return "identity check not all equal"
    if ident.get("diff_sha256") != sha256_bytes(diff.encode("utf-8")):
        return "identity check ran on another diff"
    start, end = ident.get("run_code_sha256_start") or {}, ident.get("run_code_sha256_end") or {}
    if not start or start != end:
        return "run code changed during the identity check"
    for f in files:
        if start.get(f["path"]) != f.get("new_sha256"):
            return f"identity check ran on other code than new_sha256 of {f['path']}"
    return ""


def _amendment_ok(n: int, entry: dict, entry_line: bytes, ledger, rows, chain, receipts_dir: Path, root: Path = ROOT) -> str:
    """'' if entry n has a valid countersignature, one chained ledger row C3-AM-n carrying the same record and >= 2 calendar receipts for
    the SHA-256 of that row's line bytes, and (B2) amendment_record_ok; else the reason."""
    cs, role, fixer = entry.get("countersign_session"), entry.get("countersign_role"), entry.get("fixer_session")
    if not cs or role not in C.COUNTERSIGN_ROLES or cs == fixer:
        return "countersignature"
    label = C.AMEND_LABEL.format(n=n)
    hits = [(ln, body, r) for ln, body, r in rows if r.get("c3_label") == label]
    if len(hits) != 1:
        return f"{len(hits)} ledger rows {label}"
    ln, body, row = hits[0]
    if not link_verified(ledger, ln, chain):
        return "ledger chain link"
    if row.get("c3_amendment_sha256") != hashlib.sha256(entry_line).hexdigest():
        return "ledger row record differs from C3_AMENDMENTS.jsonl entry"
    rp = receipts_dir / f"C3_RECEIPTS_AM{n}.json"
    if not rp.is_file():
        return "receipts missing"
    rec = json.loads(rp.read_text(encoding="utf-8"))
    d = hashlib.sha256(body).hexdigest()
    good = [r for r in rec.get("records", []) if r.get("ok") and r.get("digest", rec.get("digest")) == d]
    if rec.get("digest") != d or len(good) < C.OTS_MIN_SUCCESS:
        return "fewer than two calendar receipts for the row digest"
    return amendment_record_ok(n, entry, root)


def accept_rehash(manifest, amendments=C.AMENDMENTS, ledger=C.LEDGER, root: Path = ROOT, receipts_dir: Path | None = None) -> dict:
    """Re-hash every file of a stage manifest. A mismatch is accepted only for a RUN_CODE file whose hash chain of numbered, consecutive,
    countersigned, ledger-chained and timestamped amendments (at most MAX_RUN_AMENDMENTS) runs from the listed hash to the current one
    (10.0, exact rule). Returns ok, mismatches (not accepted, with reason), accepted (path: [n...]), amended_run_code (number of entries
    used) and run_code_amendments (their numbers). The caller decides exit 2 or commitment_void (C3_VOID_LOG.jsonl)."""
    receipts_dir = Path(receipts_dir) if receipts_dir else root / C.C3_DIR
    listed = read_manifest(_abs(manifest, root))
    entries = read_amendments(_abs(amendments, root))
    rows = _row_lines(_abs(ledger, root))
    chain = ledger_chain_check(_abs(ledger, root)) if rows else []
    ns = [int(e.get("n", -1)) for e, _ in entries]
    seq_ok = ns == list(range(1, len(ns) + 1)) and len(ns) <= C.MAX_RUN_AMENDMENTS
    mism, accepted, used = [], {}, set()
    for f, h in listed:
        p = root / f
        cur = sha256_file(p) if p.is_file() else None
        if cur == h:
            continue
        if f not in C.RUN_CODE:
            mism.append(dict(path=f, listed=h, current=cur, reason="changed file outside RUN_CODE"))
            continue
        if not entries:
            mism.append(dict(path=f, listed=h, current=cur, reason="no amendment record"))
            continue
        if not seq_ok:
            mism.append(dict(path=f, listed=h, current=cur, reason=f"amendment numbers {ns} not 1..n or more than {C.MAX_RUN_AMENDMENTS}"))
            continue
        prev, chain_ns, why = h, [], ""
        for (e, line), n in zip(entries, ns):
            fe = [x for x in e.get("files", []) if x.get("path") == f]
            if not fe:
                continue
            if fe[0].get("old_sha256") != prev:
                why = f"AM-{n} old_sha256 does not continue the chain"
                break
            why = _amendment_ok(n, e, line, ledger=_abs(ledger, root), rows=rows, chain=chain, receipts_dir=receipts_dir, root=root)
            if why:
                why = f"AM-{n}: {why}"
                break
            prev = fe[0].get("new_sha256")
            chain_ns.append(n)
        if not why and (not chain_ns or prev != cur):
            why = "amendment chain does not end at the current hash"
        if why:
            mism.append(dict(path=f, listed=h, current=cur, reason=why))
        else:
            accepted[f] = chain_ns
            used.update(chain_ns)
    return dict(ok=not mism, mismatches=mism, accepted=accepted, amended_run_code=len(used), run_code_amendments=sorted(used))


def void_recorded(path_rel: str, void_log=C.VOID_LOG, root: Path = ROOT) -> bool:
    """True if C3_VOID_LOG.jsonl holds an entry naming this file (a recorded change sets commitment_void instead of exit 2)."""
    p = _abs(void_log, root)
    if not p.is_file():
        return False
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if path_rel == e.get("path") or path_rel in (e.get("files") or []):
                return True
    return False


# ------------------------------------------------------------------------------------------------ OpenTimestamps serialisation
def _varuint(b: bytes, i: int) -> tuple[int, int]:
    v, shift = 0, 0
    while True:
        if i >= len(b):
            raise ValueError("truncated varuint")
        x = b[i]
        i += 1
        v |= (x & 0x7F) << shift
        if not x & 0x80:
            return v, i
        shift += 7


def _enc_varuint(v: int) -> bytes:
    out = bytearray()
    while True:
        x = v & 0x7F
        v >>= 7
        if v:
            out.append(x | 0x80)
        else:
            out.append(x)
            return bytes(out)


def _varbytes(b: bytes, i: int) -> tuple[bytes, int]:
    n, i = _varuint(b, i)
    if i + n > len(b):
        raise ValueError("truncated varbytes")
    return b[i:i + n], i + n


def parse_timestamp(b: bytes, i: int = 0, depth: int = 0) -> tuple[dict, int]:
    """Timestamp tree as python-opentimestamps serialises it: (0xff branch)* final-branch; a branch is 0x00 + attestation (8-byte tag,
    varbytes payload) or an op (unary tag, or binary tag + varbytes argument) followed by the child timestamp."""
    if depth > 256:
        raise ValueError("recursion limit")
    node = {"atts": [], "ops": {}}

    def branch(tag, i):
        if tag == 0x00:
            atag = b[i:i + 8]
            if len(atag) != 8:
                raise ValueError("truncated attestation tag")
            payload, i = _varbytes(b, i + 8)
            node["atts"].append((atag, payload))
            return i
        if tag in UNARY_OPS:
            key = (tag, b"")
        elif tag in BINARY_OPS:
            arg, i = _varbytes(b, i)
            if not arg:
                raise ValueError("empty op argument")
            key = (tag, arg)
        else:
            raise ValueError(f"unknown tag 0x{tag:02x}")
        if key in node["ops"]:
            raise ValueError("op repeated")
        child, i = parse_timestamp(b, i, depth + 1)
        node["ops"][key] = child
        return i

    if i >= len(b):
        raise ValueError("truncated timestamp")
    tag = b[i]
    i += 1
    while tag == 0xFF:
        i = branch(b[i], i + 1)
        tag = b[i]
        i += 1
    i = branch(tag, i)
    return node, i


def _att_key(a):
    tag, payload = a
    if tag == PENDING_TAG:
        uri, _ = _varbytes(payload, 0)
        return (tag, 0, uri)
    if tag == BITCOIN_TAG:
        return (tag, _varuint(payload, 0)[0], b"")
    return (tag, 0, payload)


def serialize_timestamp(node: dict) -> bytes:
    """Same layout as opentimestamps.core.timestamp.Timestamp.serialize (attestations sorted, ops sorted by tag then argument)."""
    atts = sorted(set(node["atts"]), key=_att_key)
    ops = sorted(node["ops"].items(), key=lambda kv: (kv[0][0], kv[0][1]))
    if not atts and not ops:
        raise ValueError("empty timestamp")
    out = bytearray()

    def att(a):
        return b"\x00" + a[0] + _enc_varuint(len(a[1])) + a[1]

    for a in atts[:-1] if len(atts) > 1 else []:
        out += b"\xff" + att(a)
    if not ops:
        out += att(atts[-1])
        return bytes(out)
    if atts:
        out += b"\xff" + att(atts[-1])

    def op(k):
        tag, arg = k
        return bytes([tag]) + (_enc_varuint(len(arg)) + arg if tag in BINARY_OPS else b"")

    for k, child in ops[:-1]:
        out += b"\xff" + op(k) + serialize_timestamp(child)
    k, child = ops[-1]
    out += op(k) + serialize_timestamp(child)
    return bytes(out)


def merge_nodes(a: dict, b: dict) -> dict:
    out = {"atts": list(dict.fromkeys(a["atts"] + b["atts"])), "ops": dict(a["ops"])}
    for k, child in b["ops"].items():
        out["ops"][k] = merge_nodes(out["ops"][k], child) if k in out["ops"] else child
    return out


def parse_receipt(receipt: bytes) -> dict:
    node, i = parse_timestamp(receipt, 0)
    if i != len(receipt):
        raise ValueError("trailing bytes after timestamp")
    return node


def assemble_ots(digest: bytes, receipts) -> bytes:
    """Detached timestamp file: magic, major version 1, SHA-256 file-hash op (0x08), the 32-byte digest, then the merged calendar
    timestamps (fork marker 0xff before every branch but the last)."""
    if len(digest) != 32:
        raise ValueError("digest must be 32 bytes")
    root = None
    for r in receipts:
        n = parse_receipt(r)
        root = n if root is None else merge_nodes(root, n)
    if root is None:
        raise ValueError("no receipt")
    return C.OTS_HEADER_MAGIC + bytes([C.OTS_MAJOR_VERSION]) + C.OTS_OP_SHA256 + digest + serialize_timestamp(root)


# ------------------------------------------------------------------------------------------------ calendar submission (step 10)
class _SameHostHttpsRedirect(urllib.request.HTTPRedirectHandler):
    """As the reference client: follow redirects only to https URLs on the same host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlparse(req.full_url), urlparse(newurl)
        if new.scheme != "https" or new.hostname != old.hostname:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(req, timeout):
    return urllib.request.build_opener(_SameHostHttpsRedirect).open(req, timeout=timeout)


def submit(calendar: str, digest: bytes, headers=None, endpoint=C.OTS_ENDPOINT, opener=_open, network: str = "") -> dict:
    """POST the 32-byte digest to urljoin(calendar, endpoint). Record: URL, network, local UTC before and after, HTTP status, Date header,
    receipt bytes (base64) and SHA-256, and whether the receipt parses as a timestamp."""
    url = urljoin(calendar, endpoint)
    rec = dict(calendar=calendar, url=url, digest=bytes(digest).hex(), ok=False, status=None, date_header=None, receipt_b64=None,
               receipt_sha256=None, error=None, network=network)
    t0 = time.time()
    rec.update(utc_before=utc_iso(t0), utc_before_unix=t0)
    try:
        req = urllib.request.Request(url, data=bytes(digest), headers=dict(headers or C.OTS_HEADERS))
        with opener(req, C.OTS_TIMEOUT_S) as resp:
            body = resp.read(C.OTS_MAX_RESPONSE + 1)
            rec.update(status=int(resp.status), date_header=resp.headers.get("Date"))
        if len(body) > C.OTS_MAX_RESPONSE:
            raise ValueError("calendar response exceeded size limit")
        rec.update(receipt_b64=base64.b64encode(body).decode("ascii"), receipt_sha256=sha256_bytes(body))
        parse_receipt(body)
        rec["ok"] = rec["status"] == 200 and bool(rec["date_header"])
    except urllib.error.HTTPError as e:
        rec.update(status=e.code, error=f"HTTPError {e.code}")
    except Exception as e:  # noqa: BLE001  (network or parse failure of one calendar)
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    t1 = time.time()
    rec.update(utc_after=utc_iso(t1), utc_after_unix=t1)
    return rec


def t_from(records) -> tuple[int, list[str]]:
    """T_X = the latest Date header (RFC 7231, one-second resolution) among the successful responses, as Unix seconds, and one warning for
    each header more than CLOCK_WARN_S outside its call's local before-and-after interval (T_X is not changed by a warning)."""
    ok = [r for r in records if r.get("ok")]
    if not ok:
        raise ValueError("no successful calendar response")
    best, warns = None, []
    for r in ok:
        d = int(email.utils.parsedate_to_datetime(r["date_header"]).timestamp())
        best = d if best is None else max(best, d)
        lo, hi = r.get("utc_before_unix"), r.get("utc_after_unix")
        if lo is not None and hi is not None and (d < lo - C.CLOCK_WARN_S or d > hi + C.CLOCK_WARN_S):
            warns.append(f"{r.get('calendar')}: Date header {r['date_header']} is outside the local interval "
                         f"[{utc_iso(lo)}, {utc_iso(hi)}] by more than {C.CLOCK_WARN_S} s")
    return best, warns


def round_at_or_after(t, genesis, period) -> int:
    """First round r with genesis + (r - 1) x period >= t: ceil((t - genesis) / period) + 1 (integer arithmetic)."""
    t, genesis, period = int(t), int(genesis), int(period)
    return -(-(t - genesis) // period) + 1


def round_time(r, genesis, period) -> int:
    return int(genesis) + (int(r) - 1) * int(period)


def _submit_all(cfg: dict, digest: bytes, opener, net) -> list[dict]:
    recs = []
    for cal in cfg["calendars"]:
        label = net()
        r = submit(cal, digest, cfg["ots_headers"], cfg["ots_submit_endpoint"], opener, network=label)
        log(f"calendar {r['calendar']}: ok={r['ok']} status={r['status']} date={r['date_header']} network={label} error={r['error']}")
        recs.append(r)
    return recs


def _write_stamp(records, digest, ots_rel, receipts_rel, extra, root):
    good = [r for r in records if r["ok"]]
    if len(good) < C.OTS_MIN_SUCCESS:
        refuse(3, f"only {len(good)} calendar(s) succeeded; at least {C.OTS_MIN_SUCCESS} required; nothing written")
    ots = assemble_ots(digest, [base64.b64decode(r["receipt_b64"]) for r in good])
    out = dict(digest=bytes(digest).hex(), records=records, ots_file=ots_rel, ots_sha256=sha256_bytes(ots), **extra)
    (root / ots_rel).write_bytes(ots)
    (root / receipts_rel).write_bytes(canon(out))
    return out


def stamp(cfg: dict, stage: str, ledger=C.LEDGER, root: Path = ROOT, opener=_open, net=None, now=time.time, sleep=time.sleep) -> dict:
    """`stamp --stage X` (6.10 item 9). Exit 2 if C3_RECEIPTS_X.json exists, the manifest is missing or the ledger row check fails; exit 3 if
    fewer than two calendars succeed (nothing written)."""
    receipts_rel = f"{C.C3_DIR}/C3_RECEIPTS_{stage}.json"
    if (root / receipts_rel).exists():
        refuse(2, f"{receipts_rel} exists: one submission per stage")
    mpath = root / C.MANIFESTS[stage]
    if not mpath.is_file():
        refuse(2, f"manifest missing: {C.MANIFESTS[stage]}")
    digest_hex = sha256_file(mpath)
    check_stage_row(ledger, stage, digest_hex, root)
    digest = bytes.fromhex(digest_hex)
    records = _submit_all(cfg, digest, opener, _guard(cfg, net, root, sleep, now))
    if sum(1 for r in records if r["ok"]) < C.OTS_MIN_SUCCESS:
        refuse(3, f"only {sum(1 for r in records if r['ok'])} calendar(s) succeeded; at least {C.OTS_MIN_SUCCESS} required; nothing written")
    tx, warns = t_from(records)
    extra = dict(stage=stage, manifest=C.MANIFESTS[stage], **{f"T_{stage}": tx, f"T_{stage}_utc": utc_iso(tx)}, warnings=warns)
    if stage == "B":
        rstar = round_at_or_after(tx + C.DRAND_OFFSET_S, cfg["genesis"], cfg["period"])
        rt = round_time(rstar, cfg["genesis"], cfg["period"])
        extra.update(offset_s=C.DRAND_OFFSET_S, R_star=rstar, R_star_time=rt, R_star_time_utc=utc_iso(rt),
                     chain=dict(chain_hash=cfg["chain_hash"], genesis=cfg["genesis"], period=cfg["period"], api=cfg["api"], relay2=cfg["relay2"]))
    out = _write_stamp(records, digest, C.MANIFESTS[stage] + ".ots", receipts_rel, extra, root)
    log(f"stamp stage {stage}: T {tx}" + (f" R* {out['R_star']} at {out['R_star_time_utc']}" if stage == "B" else ""))
    return out


def stamp_amendment(cfg: dict, n: int, ledger=C.LEDGER, amendments=C.AMENDMENTS, root: Path = ROOT, opener=_open, net=None,
                    now=time.time, sleep=time.sleep) -> dict:
    """`stamp --amendment n` (FINAL; R-C2 (vii)). Exit 2 unless n <= MAX_RUN_AMENDMENTS, exactly one ledger row C3-AM-n exists with a verified
    chain link and a record equal to entry n of C3_AMENDMENTS.jsonl, and C3_RECEIPTS_AM<n>.json does not exist. Submits the SHA-256 of that
    row's line bytes (UTF-8, without the line end)."""
    n = int(n)
    if not 1 <= n <= C.MAX_RUN_AMENDMENTS:
        refuse(2, f"amendment number {n} outside 1..{C.MAX_RUN_AMENDMENTS}")
    receipts_rel = f"{C.C3_DIR}/C3_RECEIPTS_AM{n}.json"
    if (root / receipts_rel).exists():
        refuse(2, f"{receipts_rel} exists: one submission per amendment")
    lp = _abs(ledger, root)
    label = C.AMEND_LABEL.format(n=n)
    hits = [(ln, body, r) for ln, body, r in _row_lines(lp) if r.get("c3_label") == label]
    if len(hits) != 1:
        refuse(2, f"ledger: {len(hits)} {label} rows (exactly one required)")
    ln, body, row = hits[0]
    if not link_verified(lp, ln):
        refuse(2, f"ledger {label}: the chain link of the row does not verify")
    ents = [(e, line) for e, line in read_amendments(_abs(amendments, root)) if int(e.get("n", -1)) == n]
    if len(ents) != 1:
        refuse(2, f"C3_AMENDMENTS.jsonl holds {len(ents)} entries n={n}")
    if row.get("c3_amendment_sha256") != sha256_bytes(ents[0][1]):
        refuse(2, f"{label}: the ledger record differs from entry {n} of C3_AMENDMENTS.jsonl")
    why = amendment_record_ok(n, ents[0][0], root)                      # B2: never timestamp a record its identity check does not bind
    if why:
        refuse(2, f"{label}: {why}")
    digest = hashlib.sha256(body).digest()
    records = _submit_all(cfg, digest, opener, _guard(cfg, net, root, sleep, now))
    out = _write_stamp(records, digest, f"{C.C3_DIR}/C3_AM{n}.ots", receipts_rel, dict(amendment=n, ledger_line=ln), root)
    log(f"stamp amendment {n}: row line {ln}")
    return out


def recompute_round(receipts: dict) -> int:
    ch = receipts["chain"]
    return round_at_or_after(t_from(receipts["records"])[0] + int(receipts.get("offset_s", C.DRAND_OFFSET_S)), ch["genesis"], ch["period"])


# ------------------------------------------------------------------------------------------------ rehash (10.0 exact rule; D10 `rehash`)
def rehash_all(ledger=C.LEDGER, root: Path = ROOT, amendments=C.AMENDMENTS) -> dict:
    """accept_rehash on every stage manifest that exists. Returns {stage: result}; `unrecorded` lists the mismatches that C3_VOID_LOG.jsonl
    does not name."""
    out = {}
    for st, man in C.MANIFESTS.items():
        if (root / man).is_file():
            res = accept_rehash(man, amendments, ledger, root=root)
            res["unrecorded"] = [m for m in res["mismatches"] if not void_recorded(m["path"], root=root)]
            out[st] = res
    return out


# ------------------------------------------------------------------------------------------------ confirmation (own parser; 6.10 item 9)
def _apply_op(tag: int, arg: bytes, msg: bytes) -> bytes:
    if tag == 0x08:
        return hashlib.sha256(msg).digest()
    if tag == 0x02:
        return hashlib.sha1(msg).digest()  # noqa: S324 (protocol operation, not a security use)
    if tag == 0x03:
        try:
            return hashlib.new("ripemd160", msg).digest()
        except ValueError as e:
            raise ValueError("ripemd160 unavailable") from e
    if tag == 0xF0:
        return msg + arg
    if tag == 0xF1:
        return arg + msg
    if tag == 0xF2:
        return msg[::-1]
    if tag == 0xF3:
        return msg.hex().encode("ascii")
    raise ValueError(f"operation 0x{tag:02x} not supported")


def walk(node: dict, msg: bytes):
    """Yield (message at the node, attestation) for every attestation reachable from `node` starting with message `msg`."""
    for a in node["atts"]:
        yield msg, a
    for (tag, arg), child in node["ops"].items():
        yield from walk(child, _apply_op(tag, arg, msg))


def receipt_commitment(digest: bytes, receipt: bytes) -> bytes:
    """The receipt's operations applied to the digest, giving the commitment the calendar indexes (the message at its pending attestation)."""
    node = parse_receipt(receipt)
    for msg, (tag, _payload) in walk(node, bytes(digest)):
        if tag == PENDING_TAG:
            return msg
    raise ValueError("receipt carries no pending attestation")


# Hosts a proof may be fetched from (controller PRP4-S36, 2026-12-11): the aggregators a.pool and b.pool hand the commitment to these
# calendars, whose URI the receipt's pending attestation carries; the configured submission calendars are also allowed. Receipts are
# untrusted input: any other host, a non-https URI or a malformed one is never requested.
PROOF_HOSTS = ("alice.btc.calendar.opentimestamps.org", "bob.btc.calendar.opentimestamps.org", "finney.calendar.eternitywall.com")
PENDING_URI_CHARS = re.compile(r"[A-Za-z0-9._/:\-]{1,1000}")        # opentimestamps PendingAttestation allowed characters, max length


def receipt_pending(digest: bytes, receipt: bytes) -> tuple[bytes, str]:
    """(commitment, pending URI): the message at the receipt's first pending attestation and the URI in its payload (varbytes)."""
    node = parse_receipt(receipt)
    for msg, (tag, payload) in walk(node, bytes(digest)):
        if tag == PENDING_TAG:
            uri, _ = _varbytes(payload, 0)
            return msg, uri.decode("ascii", "replace")
    raise ValueError("receipt carries no pending attestation")


def allowed_proof_uri(uri: str, cfg: dict | None = None) -> str | None:
    """The pending URI if it may be requested: https, host on PROOF_HOSTS or a configured submission calendar's host, no user info, port
    or query, only the OTS URI characters; else None."""
    if not isinstance(uri, str) or not PENDING_URI_CHARS.fullmatch(uri):
        return None
    try:
        u = urlparse(uri)
        port = u.port
    except ValueError:
        return None
    hosts = set(PROOF_HOSTS) | {(urlparse(c).hostname or "").lower() for c in ((cfg or {}).get("calendars") or C.OTS_CALENDARS)}
    if u.scheme != "https" or not u.hostname or u.hostname.lower() not in hosts or u.username or u.password or port not in (None, 443) \
            or u.query or u.fragment or u.params:
        return None
    return uri


def fetch_proof(calendar: str, commitment: bytes, cfg: dict | None = None, opener=_open) -> tuple[int, bytes]:
    """The calendar's proof for a commitment: GET urljoin(calendar, <ots_proof_endpoint> + hex). Returns (HTTP status, body); 404 = not yet."""
    ep = (cfg or {}).get("ots_proof_endpoint", PROOF_ENDPOINT_DEFAULT)
    url = urljoin(calendar if calendar.endswith("/") else calendar + "/", ep + bytes(commitment).hex())
    req = urllib.request.Request(url, headers=dict((cfg or {}).get("ots_headers", C.OTS_HEADERS)))
    try:
        with opener(req, C.OTS_TIMEOUT_S) as resp:
            return int(resp.status), resp.read(C.OTS_MAX_RESPONSE + 1)[:C.OTS_MAX_RESPONSE]
    except urllib.error.HTTPError as e:
        return int(e.code), (e.read(C.OTS_MAX_RESPONSE) if hasattr(e, "read") else b"")


def _get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": C.FETCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(100_000).decode("utf-8", "replace")


def block_merkle_root(height: int, cfg: dict | None = None, get_text=None) -> bytes:
    """(red-team N1) The Merkle root of the Bitcoin block at `height`, in the internal byte order an OpenTimestamps proof computes (the
    explorer's display hex reversed), read from every explorer of C.BTC_EXPLORERS (or cfg['btc_explorers']): GET <api>/block-height/<h>
    gives the block hash, GET <api>/block/<hash> the header JSON. Every explorer must answer and all must agree on hash, height and Merkle
    root; otherwise ValueError (the proof is then not confirmed at this attempt)."""
    get_text = get_text or _get_text
    apis = list((cfg or {}).get("btc_explorers") or C.BTC_EXPLORERS)
    if len(apis) < 2:
        raise ValueError("fewer than two block explorers")
    seen = []
    for api in apis:
        try:
            bh = get_text(f"{api.rstrip('/')}/block-height/{int(height)}").strip()
            hdr = json.loads(get_text(f"{api.rstrip('/')}/block/{bh}"))
            if int(hdr["height"]) != int(height) or str(hdr.get("id", bh)) != bh:
                raise ValueError("header does not match the height")
            seen.append((bh, str(hdr["merkle_root"]).lower()))
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as e:
            raise ValueError(f"block explorer {api} failed: {type(e).__name__}") from e
    if len(set(seen)) != 1 or not re.fullmatch(r"[0-9a-f]{64}", seen[0][1]):
        raise ValueError("block explorers disagree on the block header")
    return bytes.fromhex(seen[0][1])[::-1]


def check_proof(digest: bytes, receipt: bytes, proof: bytes, expected_root: bytes | None = None, root_at=None) -> dict:
    """The receipt's operations, then the proof's operations, applied from the stage digest; ok only if they end in a Bitcoin block-header
    attestation whose computed message equals the Merkle root of that block. Returns ok, height, merkle_root (the computed message at that
    attestation, hex, internal byte order), reason. The block's root is `expected_root` (a fixture whose block was checked) or
    root_at(height) (production: block_merkle_root, two explorers). (red-team N1) Without either, the proof is never ok: an OpenTimestamps
    proof applied to ANY start message (a zero digest included) reaches an attestation, so only the comparison with the real block root
    shows that the proof chains from this digest."""
    res = dict(ok=False, height=None, merkle_root=None, reason="")
    try:
        commitment = receipt_commitment(digest, receipt)
        node, i = parse_timestamp(proof, 0)
        if i != len(proof):
            raise ValueError("trailing bytes after proof")
        walked = list(walk(node, commitment))
        btc = [(m, p) for m, (t, p) in walked if t == BITCOIN_TAG]
        if not btc:
            res["reason"] = ("proof still pending (no Bitcoin attestation)" if any(t == PENDING_TAG for _m, (t, _p) in walked)
                             else "proof holds no Bitcoin attestation")
            return res
        if expected_root is None and root_at is None:
            res.update(height=_varuint(btc[0][1], 0)[0], merkle_root=btc[0][0].hex(),
                       reason="no block Merkle root to compare: the proof is not shown to chain from the digest")
            return res
        for m, p in btc:
            h = _varuint(p, 0)[0]
            want = expected_root if expected_root is not None else root_at(h)
            if m == want:
                res.update(ok=True, height=h, merkle_root=m.hex(), reason="")
                return res
        res.update(height=_varuint(btc[0][1], 0)[0], merkle_root=btc[0][0].hex(),
                   reason="computed Merkle root differs from the block's Merkle root (the proof does not chain from this digest)")
    except ValueError as e:
        res["reason"] = f"parse or chain failure: {e}"
    return res


def _load_receipts(root: Path) -> list[dict]:
    out = []
    for st in ("A", "B"):
        p = root / C.C3_DIR / f"C3_RECEIPTS_{st}.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        for rec in r.get("records", []):
            if rec.get("ok") and rec.get("receipt_b64"):
                out.append(dict(stage=st, calendar=rec["calendar"], digest=bytes.fromhex(r["digest"]),
                                receipt=base64.b64decode(rec["receipt_b64"])))
    return out


def _rkey(r: dict) -> str:
    return f"{r['stage']}|{r['calendar']}"


def _confirm_state(root: Path) -> dict:
    p = root / C.C3_DIR / "C3_CONFIRM.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else dict(attempts=[], confirmed={}, terminal=None)


def confirm_once(cfg: dict, root: Path = ROOT, fetch=None, net=None, now=time.time, sleep=time.sleep, terminal: bool = False,
                 receipts: list | None = None, state: dict | None = None, root_at=None) -> dict:
    """One confirmation pass over every receipt of both stages (a receipt already confirmed is not requested again). The named-network
    check precedes every request; every request is appended to the history with its UTC, network, status and result."""
    fetch = fetch or (lambda cal, c: fetch_proof(cal, c, cfg))
    root_at = root_at or (lambda h: block_merkle_root(h, cfg))          # N1: the proof must chain to the real block's Merkle root
    guard = _guard(cfg, net, root, sleep, now)
    state = state if state is not None else _confirm_state(root)
    for r in (receipts if receipts is not None else _load_receipts(root)):
        key = _rkey(r)
        if key in state["confirmed"]:
            continue
        label = guard()
        att = dict(stage=r["stage"], calendar=r["calendar"], utc=utc_iso(now()), network=label, status=None, ok=False, height=None,
                   merkle_root=None, reason="", terminal=bool(terminal))
        try:
            c, uri = receipt_pending(r["digest"], r["receipt"])
            att.update(commitment=c.hex(), proof_uri=uri)
            if allowed_proof_uri(uri, cfg) is None:             # untrusted receipt: never request a host off the allowlist
                raise PermissionError("pending URI not allowed")
            status, proof = fetch(uri, c)
            att["status"] = status
            if status == 200:
                chk = check_proof(r["digest"], r["receipt"], proof, root_at=root_at)
                att.update(ok=chk["ok"], height=chk["height"], merkle_root=chk["merkle_root"], reason=chk["reason"])
            else:
                att["reason"] = f"HTTP {status}"
        except Exception as e:  # noqa: BLE001  (a failed request is recorded, never raised)
            att["reason"] = f"{type(e).__name__}: {e}"[:200]
        state["attempts"].append(att)
        if att["ok"]:
            state["confirmed"][key] = dict(utc=att["utc"], height=att["height"], merkle_root=att["merkle_root"])
    return state


def confirmation_met(state: dict, receipts: list) -> bool:
    """6.10 item 9: every receipt of both stages confirmed, or the terminal attempt (first named-network check at or after R*'s time) made."""
    keys = {_rkey(r) for r in receipts}
    return bool(keys) and (keys <= set(state.get("confirmed", {})) or state.get("terminal") is not None)


def run_confirm(cfg: dict, root: Path = ROOT, fetch=None, net=None, now=time.time, sleep=time.sleep, root_at=None) -> dict:
    """`confirm`: a pass every CONFIRM_INTERVAL_S until every receipt is confirmed or the terminal attempt is made. Terminal rule (FINAL,
    red-team v5 F2): the last attempt is the first check on the named network at or after R*'s publication time (the network check waits
    while the named network is unavailable, so that attempt is made when it returns); a receipt still unconfirmed is then recorded as
    unconfirmed and the draw may proceed. Rewrites C3_CONFIRM.json canonically with the full history."""
    rb = root / C.C3_DIR / "C3_RECEIPTS_B.json"
    if not rb.is_file():
        refuse(2, "C3_RECEIPTS_B.json missing")
    r_time = int(json.loads(rb.read_text(encoding="utf-8"))["R_star_time"])
    receipts = _load_receipts(root)
    guard = _guard(cfg, net, root, sleep, now)
    state = _confirm_state(root)
    out = root / C.C3_DIR / "C3_CONFIRM.json"
    keys = {_rkey(r) for r in receipts}
    while True:
        label = guard()                                   # waits while the named network is unavailable
        is_terminal = now() >= r_time
        state = confirm_once(cfg, root, fetch, lambda: label, now, sleep, terminal=is_terminal, receipts=receipts, state=state, root_at=root_at)
        state["all_confirmed"] = keys <= set(state["confirmed"])
        state["stages"] = {st: any(k.startswith(st + "|") for k in state["confirmed"]) for st in ("A", "B")}
        if is_terminal:
            state["terminal"] = dict(utc=utc_iso(now()), network=label, r_star_time=r_time, unconfirmed=sorted(keys - set(state["confirmed"])))
        out.write_bytes(canon(state))
        if state["all_confirmed"] or is_terminal:
            return state
        sleep(max(1, min(C.CONFIRM_INTERVAL_S, r_time - now())))


def dummy_submit(cfg: dict, root: Path = ROOT, opener=_open, net=None, now=time.time, sleep=time.sleep) -> dict:
    """Step 1: submit the fixed dummy digest (not a stage digest) to every calendar; save the receipts under research/revamp/c3/dummy/."""
    p = root / C.C3_DIR / "dummy" / "receipts.json"
    if p.exists():
        refuse(2, "dummy receipts exist")
    records = _submit_all(cfg, DUMMY_DIGEST, opener, _guard(cfg, net, root, sleep, now))
    p.parent.mkdir(parents=True, exist_ok=True)
    out = dict(digest=DUMMY_DIGEST.hex(), records=records, submitted_unix=now())
    p.write_bytes(canon(out))
    return out


def confirm_dummy(cfg: dict, root: Path = ROOT, fetch=None, net=None, now=time.time, sleep=time.sleep, max_polls: int | None = None,
                  root_at=None) -> dict:
    """`confirm --dummy` (step 1): polls the dummy digest's proof at every calendar every CONFIRM_INTERVAL_S until each ends in a Bitcoin
    block-header attestation; writes the per-calendar latency (submission to first attested proof) to dummy/latency.json and saves each
    attested proof and its receipt as dummy/proof_<n>.bin and dummy/receipt_<n>.bin (the TD15 fixture for the Bitcoin-attestation branch)."""
    d = root / C.C3_DIR / "dummy"
    rp = d / "receipts.json"
    if not rp.is_file():
        refuse(2, "dummy receipts missing (submit first)")
    rec = json.loads(rp.read_text(encoding="utf-8"))
    digest = bytes.fromhex(rec["digest"])
    t_sub = float(rec.get("submitted_unix", now()))
    fetch = fetch or (lambda cal, c: fetch_proof(cal, c, cfg))
    root_at = root_at or (lambda h: block_merkle_root(h, cfg))          # N1
    guard = _guard(cfg, net, root, sleep, now)
    todo = {i: r for i, r in enumerate(rec["records"]) if r.get("ok")}
    lat, polls, attempts, refused = {}, 0, [], []
    while todo:
        for i, r in list(todo.items()):
            label = guard()
            receipt = base64.b64decode(r["receipt_b64"])
            att = dict(calendar=r["calendar"], utc=utc_iso(now()), network=label, status=None, ok=False, reason="")
            try:
                c, uri = receipt_pending(digest, receipt)
                att["proof_uri"] = uri
                if allowed_proof_uri(uri, cfg) is None:         # untrusted receipt: recorded, never requested, not polled again
                    att["reason"] = "pending URI not allowed"
                    refused.append(r["calendar"])
                    del todo[i]
                else:
                    status, proof = fetch(uri, c)
                    att["status"] = status
                    chk = check_proof(digest, receipt, proof, root_at=root_at) if status == 200 else dict(ok=False, reason=f"HTTP {status}")
                    att.update(ok=chk["ok"], reason=chk["reason"])
                    if chk["ok"]:
                        lat[r["calendar"]] = round(now() - t_sub, 1)
                        att.update(height=chk.get("height"), merkle_root=chk.get("merkle_root"))
                        (d / f"proof_{i}.bin").write_bytes(proof)
                        (d / f"receipt_{i}.bin").write_bytes(receipt)
                        del todo[i]
            except Exception as e:  # noqa: BLE001  (recorded, polled again)
                att["reason"] = f"{type(e).__name__}: {e}"[:200]
            attempts.append(att)
        polls += 1
        if todo:
            if max_polls is not None and polls >= max_polls:
                break
            sleep(C.CONFIRM_INTERVAL_S)
    out = dict(latency_s=lat, polls=polls, pending=sorted(r["calendar"] for r in todo.values()), refused=sorted(refused), attempts=attempts,
               submitted_unix=t_sub)
    (d / "latency.json").write_bytes(canon(out))
    return out


# ------------------------------------------------------------------------------------------------ chain (6.10 item 10)
def chain_verify(ledger=C.LEDGER, root: Path = ROOT) -> list[dict]:
    """`chain`: exit 2 on any link that is neither intact nor a late insert; returns the late inserts (line, removed line numbers)."""
    res = ledger_chain_check(_abs(ledger, root))
    bad = [c for c in res if not c["ok"]]
    if bad:
        refuse(2, f"ledger chain: broken link(s) at line(s) {[c['line'] for c in bad]}")
    return [c for c in res if c["late_insert"]]


# ------------------------------------------------------------------------------------------------ draw (step 11)
def seven_checks(ledger=C.LEDGER, root: Path = ROOT, confirm_state: dict | None = None, receipts: list | None = None) -> dict:
    """6.10 item 10 (i to vii), each a bool: (i) exactly one stage-A and one stage-B ledger row; (ii) each row's digest equals the digest of its
    receipts file and of every record in it; (iii) each equals the SHA-256 of its manifest on disk; (iv) every file of both manifests re-hashes
    (accept_rehash: an R-C2 amendment of a RUN_CODE file is accepted); (v) the copy of C3_STAGE_A.sha256 listed in stage B hashes to the
    stage-A digest; (vi) the ledger chain check passes; (vii) the confirmation rule of item 9 is met."""
    lp = _abs(ledger, root)
    rows = _row_lines(lp)
    hits = {st: [r for _ln, _b, r in rows if r.get("c3_label") == C.STAGE_LABELS[st]] for st in "AB"}
    dig = {st: (hits[st][0].get(DIGEST_KEY[st]) if len(hits[st]) == 1 else None) for st in "AB"}
    out = dict(i_stage_rows=all(len(hits[st]) == 1 for st in "AB"))
    ii = iii = iv = True
    for st in "AB":
        rp, mp = root / C.C3_DIR / f"C3_RECEIPTS_{st}.json", root / C.MANIFESTS[st]
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
            ii = ii and bool(dig[st]) and rec.get("digest") == dig[st] and all(r.get("digest", rec["digest"]) == dig[st] for r in rec["records"])
        except (OSError, ValueError, KeyError):
            ii = False
        iii = iii and bool(dig[st]) and mp.is_file() and sha256_file(mp) == dig[st]
        try:
            iv = iv and accept_rehash(C.MANIFESTS[st], C.AMENDMENTS, ledger, root=root)["ok"]
        except (OSError, ValueError):
            iv = False
    out.update(ii_receipts_match=bool(ii), iii_manifest_digest=bool(iii), iv_files_rehash=bool(iv))
    try:
        listed = dict(read_manifest(_abs(C.MANIFEST_B, root)))
        out["v_stage_a_copy"] = bool(dig["A"]) and listed.get(C.MANIFEST_A) == dig["A"]
    except (OSError, ValueError):
        out["v_stage_a_copy"] = False
    try:
        chain = ledger_chain_check(lp)
        stage_lines = [ln for ln, _b, r in rows if r.get("c3_label") in C.STAGE_LABELS.values()]
        out["vi_chain"] = bool(chain) and all(c["ok"] for c in chain) and all(link_verified(lp, ln, chain) for ln in stage_lines)
    except (OSError, ValueError):
        out["vi_chain"] = False
    st = confirm_state if confirm_state is not None else _confirm_state(root)
    out["vii_confirmation"] = confirmation_met(st, receipts if receipts is not None else _load_receipts(root))
    return out


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": C.FETCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fetch_round(base: str, chain_hash: str, r: int, get=_get_json) -> dict:
    js = get(f"{base.rstrip('/')}/{chain_hash}/public/{int(r)}")
    return {k: js.get(k) for k in ("round", "randomness", "signature", "previous_signature")}


def compare_relays(a: dict, b: dict) -> None:
    """Exit 3 on a mismatch for a direct caller; the draw loop logs it as a failed attempt and retries."""
    for k in ("round", "randomness", "signature", "previous_signature"):
        if a.get(k) != b.get(k):
            refuse(3, f"relay mismatch on {k}")


def check_randomness(rec: dict) -> bool:
    return sha256_bytes(bytes.fromhex(rec["signature"])) == rec["randomness"]


def bls_verify(*_a, **_k):
    """Run only when a verifier is pinned in the bundle (bls_verifier in C3_COMMITMENT.md); none is pinned in this build."""
    raise NotImplementedError("no BLS verifier pinned; the two-relay identity is the gate (6.10 item 11)")


def rank(signs_sha, r, randomness, ids) -> list:
    keys = [(sha256_bytes(f"{signs_sha}|{int(r)}|{randomness}|{int(i)}".encode("utf-8")), int(i)) for i in ids]
    return [dict(id=i, key=k) for k, i in sorted(keys)]


def select(order, cap=C.DRAW_CAP) -> list:
    return [o["id"] for o in order[:cap]]


def accepted_ids(signs_csv: Path) -> list[int]:
    with open(signs_csv, encoding="utf-8", newline="") as f:
        return sorted({int(r["id"]) for r in csv.DictReader(f)})


def _chains(cfg: dict) -> dict:
    chains = {"named": dict(chain_hash=cfg["chain_hash"], genesis=cfg["genesis"], period=cfg["period"], api=cfg["api"], relay2=cfg["relay2"])}
    fb = cfg.get("fallback_chain")
    if fb:
        chains["fallback"] = dict(api=fb.get("api", cfg["api"]), relay2=fb.get("relay2", cfg["relay2"]),
                                  **{k: fb[k] for k in ("chain_hash", "genesis", "period")})
    return chains


def fallback_choice(attempts: list, chains: dict, deadline: float):
    """(chain name, round): the lowest round of the named chain published at or after `deadline` that both relays returned identically
    (a logged successful attempt); if the named chain served none, the same on the fallback chain; None if neither."""
    for name in ("named", "fallback"):
        ch = chains.get(name)
        if not ch:
            continue
        ok = [a["round"] for a in attempts if a.get("ok") and a.get("chain") == name
              and round_time(a["round"], ch["genesis"], ch["period"]) >= deadline]
        if ok:
            return name, min(ok)
    return None


def fallback_round(attempts: list, chains: dict, deadline: float):
    """The 72 h rule of 6.10 item 11 over the logged attempts: the round of fallback_choice, or None."""
    c = fallback_choice(attempts, chains, deadline)
    return None if c is None else c[1]


def _read_attempts(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.is_file() else []


def _try_round(chain: dict, r: int, get) -> tuple[dict | None, list[dict], str]:
    """Fetch round r from both relays; returns (the record or None, per-relay results, reason of failure)."""
    res, recs = [], []
    for base in (chain["api"], chain["relay2"]):
        try:
            recs.append(fetch_round(base, chain["chain_hash"], r, get))
            res.append(dict(relay=base, ok=True, error=None))
        except Exception as e:  # noqa: BLE001
            recs.append(None)
            res.append(dict(relay=base, ok=False, error=f"{type(e).__name__}: {e}"[:200]))
    if recs[0] is None or recs[1] is None:
        return None, res, "relay unavailable"
    for k in ("round", "randomness", "signature", "previous_signature"):
        if recs[0].get(k) != recs[1].get(k):
            return None, res, f"relay mismatch on {k}"
    if recs[0].get("round") != int(r):
        return None, res, f"relay returned round {recs[0].get('round')} for {r}"
    try:
        if not check_randomness(recs[0]):
            return None, res, "randomness != SHA-256(signature)"
    except (TypeError, ValueError):
        return None, res, "malformed record"
    return recs[0], res, ""


def drand_loop(cfg: dict, rstar: int, r_time: int, attempts_path: Path, get=_get_json, now=time.time, sleep=time.sleep, net=None,
               root: Path = ROOT) -> dict:
    """From R*'s publication time, every DRAND_FETCH_INTERVAL_S: named-network check, then fetch round R* from both relays (identical round,
    randomness, signature and previous signature); every try is appended to C3_DRAW_ATTEMPTS.jsonl. From R*'s time + 72 h (DRAND_FALLBACK_S)
    (red-team B1) every attempt still tries R* first on both relays (drand serves past rounds indefinitely; phase "late_primary") and uses it
    whenever both return it identically; only if R* fails at that attempt is the fallback rule applied: the lowest round of the named chain
    published at or after the deadline which both relays return (up to FALLBACK_SCAN rounds per attempt), and only if the named chain serves
    none, the same on the fallback chain. Every try is logged. Returns the first successful try."""
    chains = _chains(cfg)
    deadline = r_time + C.DRAND_FALLBACK_S
    guard = _guard(cfg, net, root, sleep, now)
    n = max([a.get("attempt", 0) for a in _read_attempts(attempts_path)] + [0])
    while True:
        n += 1
        label = guard()
        t = now()
        late = t >= deadline
        plans = [("named", [rstar], "late_primary")] if late else []     # B1: R* first, also after the deadline
        for name in ("named", "fallback") if late else ("named",):
            ch = chains.get(name)
            if not ch:
                continue
            rounds = ([rstar] if not late else [r for r in range(round_at_or_after(deadline, ch["genesis"], ch["period"]),
                                                              round_at_or_after(deadline, ch["genesis"], ch["period"]) + FALLBACK_SCAN)
                                                if round_time(r, ch["genesis"], ch["period"]) <= t])
            plans.append((name, rounds, "fallback" if late else "primary"))
        for name, rounds, phase in plans:
            for r in rounds:
                rec, res, why = _try_round(chains[name], r, get)
                line = dict(attempt=n, utc=utc_iso(now()), network=label, chain=name, round=r, ok=rec is not None, reason=why, relays=res,
                            phase=phase)
                with open(attempts_path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(line, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
                if rec is not None:
                    return dict(chain=name, round=r, record=rec, fallback=(name != "named" or r != rstar))
            if phase == "fallback" and name == "named" and not rounds:
                break                                        # nothing published yet on the named chain: never fall to the other chain
        sleep(C.DRAND_FETCH_INTERVAL_S)


def draw(cfg: dict, ledger=C.LEDGER, root: Path = ROOT, get=_get_json, now=time.time, sleep=time.sleep, net=None, readonly: bool = False) -> bytes:
    """`draw`. Refuses (exit 2) before R*'s publication time and, from then on, until the seven checks pass (the confirmation rule included);
    runs the drand loop unless C3_DRAW_ATTEMPTS.jsonl already holds a successful attempt (then that round is re-fetched from both relays and
    everything else recomputed); `readonly` (--stdout, Codex's run) never writes the attempts file and needs a successful attempt in it."""
    c3 = root / C.C3_DIR
    rp = c3 / "C3_RECEIPTS_B.json"
    if not rp.is_file() or not (c3 / "C3_RECEIPTS_A.json").is_file():
        refuse(2, "C3_RECEIPTS_A.json or C3_RECEIPTS_B.json missing")
    rb = json.loads(rp.read_text(encoding="utf-8"))
    rstar = recompute_round(rb)
    if rstar != rb.get("R_star"):
        refuse(2, f"R* in C3_RECEIPTS_B.json {rb.get('R_star')} differs from recomputed {rstar}")
    r_time = round_time(rstar, cfg["genesis"], cfg["period"])
    if now() < r_time:
        refuse(2, f"round {rstar} is not published yet")
    checks = seven_checks(ledger, root)
    if not all(checks.values()):
        refuse(2, f"seven checks failed: {checks}")
    late = chain_verify(ledger, root)
    chains = _chains(cfg)
    ap = c3 / "C3_DRAW_ATTEMPTS.jsonl"
    first_ok = next((a for a in _read_attempts(ap) if a.get("ok")), None)
    if first_ok is None:
        if readonly:
            refuse(2, "no successful attempt in C3_DRAW_ATTEMPTS.jsonl")
        drand_loop(cfg, rstar, r_time, ap, get, now, sleep, net, root)
    history = _read_attempts(ap)
    first_ok = next(a for a in history if a.get("ok"))
    name, used = first_ok["chain"], int(first_ok["round"])
    if name != "named" or used != rstar:                 # red-team B1r: a fallback only if R* never could be and still cannot be fetched
        why_not = fallback_log_ok(history, first_ok, rstar, r_time, chains)
        if why_not:
            refuse(2, f"fallback not admissible: {why_not}")
        _guard(cfg, net, root, sleep, now)()
        rs, _rres, _rwhy = _try_round(chains["named"], rstar, get)       # both relays, identical record, randomness = SHA-256(signature)
        if rs is not None:
            refuse(2, f"R* (round {rstar}) is available; a fallback is not admissible")
    rec, _res, why = _try_round(chains[name], used, get)
    if rec is None:
        refuse(3, f"re-fetch of round {used} failed: {why}")
    ch = chains[name]
    signs = c3 / "C3_SIGNS.csv"
    signs_sha = sha256_file(signs)
    ids = accepted_ids(signs)
    order = rank(signs_sha, used, rec["randomness"], ids)
    run = select(order)
    out = dict(chain_hash=ch["chain_hash"], relays=[ch["api"], ch["relay2"]], R_star=rstar, R_star_time=r_time, round_used=used,
               fallback=(name != "named" or used != rstar), fallback_chain_used=name != "named", T_B=rb.get("T_B"),
               randomness=rec["randomness"], signature=rec["signature"], previous_signature=rec["previous_signature"],
               bls="not pinned (two-relay identity)", checks=checks, chain_late_inserts=late,
               stage_a_sha256=json.loads((c3 / "C3_RECEIPTS_A.json").read_text(encoding="utf-8"))["digest"], stage_b_sha256=rb["digest"],
               signs_sha256=signs_sha, k_pass=len(ids), order=order, run_set=run, K=len(run),
               beyond_cap=[o["id"] for o in order[C.DRAW_CAP:]], attempts=history)
    return canon(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ledger-copy", "manifest", "stamp", "rehash", "round", "confirm", "chain", "draw"))
    ap.add_argument("--stage", choices=("A", "B"))
    ap.add_argument("--amendment", type=int)
    ap.add_argument("--dummy", action="store_true")
    ap.add_argument("--stdout", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("ledger-copy", "manifest") and not a.stage:
        refuse(2, f"{a.cmd} needs --stage A|B")
    if a.cmd == "ledger-copy":
        print(copy_ledger(C.LEDGER, f"{C.C3_DIR}/ledger_snapshot_{a.stage}.jsonl"))
        return 0
    if a.cmd == "manifest":
        print(make_manifest(a.stage))
        return 0
    if a.cmd == "chain":
        print(json.dumps(chain_verify(), sort_keys=True))
        return 0
    if a.cmd == "rehash":
        res = rehash_all()
        print(json.dumps(res, sort_keys=True, default=str))
        if any(r["unrecorded"] for r in res.values()):
            refuse(2, "files do not re-hash and are not accepted or recorded")
        return 0
    if a.cmd == "round":
        print(recompute_round(json.loads((C3 / "C3_RECEIPTS_B.json").read_text(encoding="utf-8"))))
        return 0
    cfg = read_commitment(C3 / "C3_COMMITMENT.md")
    if a.cmd == "stamp":
        if a.amendment is not None:
            stamp_amendment(cfg, a.amendment)
        elif a.stage:
            stamp(cfg, a.stage)
        else:
            refuse(2, "stamp needs --stage A|B or --amendment n")
        return 0
    if a.cmd == "confirm":
        if a.dummy:
            if not (C3 / "dummy" / "receipts.json").is_file():
                dummy_submit(cfg)
            confirm_dummy(cfg)
        else:
            run_confirm(cfg)
        return 0
    data = draw(cfg, readonly=a.stdout)
    if a.stdout:
        sys.stdout.buffer.write(data)
        print(sha256_bytes(data))
    else:
        (C3 / "C3_DRAW_LOG.json").write_bytes(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())

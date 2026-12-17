"""C-3 sealed outputs and run-code amendments (CONF_PLAN_FINAL.md 10.5, 10.0 rows E1 to E4, Section 11 R-C2, Section 12 X1, X2, M2).
Stage-A code, never amendable. No network.

Every outcome byte of the C-3 run (sealed files, checkpoints holding outcome values, floors) is written only by `write_sealed` and read only by
`open_sealed`, which logs the read (who, purpose, path, pid, UTC) to the run's SEALED_ACCESS.jsonl before reading. The run directory of a path
is runs/<X>/ (runs/C3-amend/AM<n>/ for identity checks); its SEALED.sha256 lists `<sha256>  <path>  <utc>` for every file written and
`RETIRED <sha256> <path>` for every file moved away by `retire_table` (12.2). Paths are POSIX, relative to the project root.

Subcommands
  state           --run runs/C3-main                          print sealed_state (canonical JSON)
  identity-check  --amendment n --diff <file>                 one-shot identity check of R-C2 (iv) (12.1 X1); writes runs/C3-amend/AM<n>/
  retire-table    --amendment n --table <id>                  move a crashed table's sealed and checkpoint files to runs/C3-main/retired/AM<n>/<id>/
  ready           --amendment n                               print amendment_ready(n)
Refusal: exit 2 (precondition), one log line to stderr, no output file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402

FRAME_RE = re.compile(r'^\s*File ".*", line \d+(, in .*)?\s*$')
NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])|\b(?:nan|inf|NaN|Inf)\b")
KEY_RE = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(sorted((re.escape(k) for k in C.OUTCOME_KEYS), key=len, reverse=True))
                    + r"|" + "|".join(C.OUTCOME_KEY_PATTERNS) + r")(?![A-Za-z0-9_])")
AMEND_FIELDS = ("n", "utc", "trigger", "halt_file", "scan_trace", "diff", "changed_lines", "files", "files_opened", "sealed_state",
                "controller_statement", "identity", "completed_tables", "fixer_session", "countersign_session", "countersign_role")


class Refusal(SystemExit):
    pass


def refuse(code: int, msg: str):
    print(f"REFUSE exit={code}: {msg}", file=sys.stderr)
    raise Refusal(code)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canon(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _root() -> Path:
    return Path(ROOT)


def _rel(p) -> str:
    p = Path(p)
    if p.is_absolute():
        p = p.resolve().relative_to(_root().resolve())
    s = p.as_posix()
    if s.startswith("../") or "/../" in s or s.startswith("/"):
        refuse(2, f"path escapes the project root: {s}")
    return s


def run_dir_of(rel: str) -> str:
    """runs/<X> for a sealed path; runs/C3-amend/AM<n> for identity-check outputs."""
    parts = _rel(rel).split("/")
    if len(parts) < 3 or parts[0] != "runs":
        refuse(2, f"sealed path outside runs/: {rel}")
    if parts[1] == Path(C.AMEND_DIR).name and len(parts) >= 4:
        return "/".join(parts[:3])
    return "/".join(parts[:2])


def _fsync_append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _listing(run_rel: str) -> tuple[dict, dict]:
    """(live, retired): live = {path: sha} of files written and not retired; retired = {path: sha}."""
    p = _root() / run_rel / "SEALED.sha256"
    live, retired = {}, {}
    if not p.is_file():
        return live, retired
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        if ln.startswith("RETIRED "):
            _, h, path = ln.split(" ", 2)
            live.pop(path, None)
            retired[path] = h
        else:
            h, path, _utc = ln.split("  ", 2)
            live[path] = h
    return live, retired


def write_sealed(rel: str, data: bytes) -> str:
    """The only writer of outcome bytes. Refuses (exit 2) to overwrite a listed (live) file. Writes atomically, fsyncs, then appends the
    hash line to the run's SEALED.sha256. Returns the SHA-256."""
    rel = _rel(rel)
    run = run_dir_of(rel)
    live, _ = _listing(run)
    if rel in live:
        refuse(2, f"sealed file already written: {rel}")
    p = _root() / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    h = sha256_bytes(data)
    _fsync_append(_root() / run / "SEALED.sha256", f"{h}  {rel}  {utc_now()}")
    return h


def _access(run: str, who: str, purpose: str, path: str) -> None:
    _fsync_append(_root() / run / "SEALED_ACCESS.jsonl",
                  json.dumps(dict(utc=utc_now(), who=who, purpose=purpose, path=path, pid=os.getpid()), sort_keys=True, separators=(",", ":")))


def open_sealed(rel: str, who: str, purpose: str) -> bytes:
    """The only reader of outcome bytes: purpose must be in ALLOWED_SEALED_PURPOSES; the access entry is appended and flushed BEFORE the read."""
    if purpose not in C.ALLOWED_SEALED_PURPOSES:
        refuse(2, f"sealed read with purpose {purpose!r} (allowed: {C.ALLOWED_SEALED_PURPOSES})")
    rel = _rel(rel)
    _access(run_dir_of(rel), who, purpose, rel)
    return (_root() / rel).read_bytes()


def exists_sealed(rel: str) -> bool:
    """Whether a live listed file exists (resume decisions read the listing, never the bytes)."""
    rel = _rel(rel)
    live, _ = _listing(run_dir_of(rel))
    return rel in live and (_root() / rel).is_file()


def _sealed_files_on_disk(run_rel: str) -> list[str]:
    base = _root() / run_rel
    out = []
    for sub in ("sealed", "ckpt", "floors", "retired"):
        d = base / sub
        if d.is_dir():
            out += [_rel(q) for q in d.rglob("*") if q.is_file() and not q.name.endswith(".tmp")]
    return sorted(out)


def sealed_state(run_dir: str = C.RUN_MAIN) -> dict:
    """SHA-256 of SEALED.sha256, a full re-hash of every listed file (missing, changed, unlisted named) and the access log."""
    run = _rel(run_dir)
    sp = _root() / run / "SEALED.sha256"
    live, retired = _listing(run)
    missing, changed = [], []
    for path, h in sorted(live.items()):
        p = _root() / path
        if not p.is_file():
            missing.append(path)
        elif sha256_bytes(p.read_bytes()) != h:
            changed.append(path)
    listed = set(live)
    retired_dest = {}
    for path in retired:
        retired_dest[path] = None
    on_disk = _sealed_files_on_disk(run)
    retired_root = _rel(_root() / C.RETIRED_DIR) if run == C.RUN_MAIN else run + "/retired"
    unlisted = [p for p in on_disk if p not in listed and not p.startswith(retired_root + "/")]
    ap = _root() / run / "SEALED_ACCESS.jsonl"
    access = [json.loads(x) for x in ap.read_text(encoding="utf-8").splitlines() if x.strip()] if ap.is_file() else []
    return dict(run=run, sealed_sha256=sha256_bytes(sp.read_bytes()) if sp.is_file() else None, n_listed=len(live),
                n_retired=len(retired), retired=sorted(retired), missing=missing, changed=changed, unlisted=unlisted, access=access,
                ok=not (missing or changed or unlisted))


def access_warnings(state: dict, complete_utc: str | None) -> list[dict]:
    """R-C2 (ii) as amended by 12.2: every access entry before COMPLETE.json other than resume, identity or retire."""
    return [e for e in state.get("access", []) if e.get("purpose") not in C.PRE_COMPLETE_PURPOSES
            and (complete_utc is None or e.get("utc", "") < complete_utc)]


def outcome_opened(state: dict) -> bool:
    """12.5 M2: a read with purpose identity or analysis counts as 'a sealed outcome has been opened' (F4 and R-C2 (ii))."""
    return any(e.get("purpose") in ("identity", "analysis") for e in state.get("access", []))


# ------------------------------------------------------------------------------------------------ traceback masking (R-C2 (ii), T-R7)
def scan_trace(text: str) -> tuple[str, list[str]]:
    """Mask every OUTCOME_KEYS token and every numeric literal in lines that are not traceback frame lines (`File "...", line N, in f`).
    Returns the masked text and the list of masks as `L<line>:key` / `L<line>:num` (never the masked value)."""
    out, masks = [], []
    for i, ln in enumerate(text.splitlines(), 1):
        if FRAME_RE.match(ln):
            out.append(ln)
            continue
        nk = len(KEY_RE.findall(ln))
        ln2 = KEY_RE.sub("<key>", ln)
        nn = len(NUM_RE.findall(ln2))
        ln2 = NUM_RE.sub("<num>", ln2)
        masks += [f"L{i}:key"] * nk + [f"L{i}:num"] * nn
        out.append(ln2)
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), masks


# ------------------------------------------------------------------------------------------------ amendments (R-C2, 12.1, 12.2)
def amend_dir(n: int) -> Path:
    return _root() / C.AMEND_DIR / f"AM{int(n)}"


def _amendments() -> list[dict]:
    p = _root() / C.AMENDMENTS
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def rule_fields(w3: dict, folds=None) -> bytes:
    """Canonical bytes of the RULE_FIELDS of a w3.json record, per fold (fold, rule, oracle), optionally restricted to some folds."""
    rows = []
    for f in w3.get("folds", []):
        if folds is not None and int(f.get("fold", -1)) not in folds:
            continue
        rows.append(dict(fold=int(f.get("fold", -1)), **{k: f.get(k) for k in C.RULE_FIELDS}))
    return canon(rows)


def _void(kind: str, **fields) -> None:
    _fsync_append(_root() / C.VOID_LOG, json.dumps(dict(utc=utc_now(), kind=kind, **fields), sort_keys=True, separators=(",", ":")))


def run_code_hashes() -> dict:
    """SHA-256 of each RUN_CODE file as it is on disk now (None if missing)."""
    out = {}
    for f in C.RUN_CODE:
        p = _root() / f
        out[f] = sha256_bytes(p.read_bytes()) if p.is_file() else None
    return out


IDENTITY_REFERENCE = ("runs/C3-dryrun/stub_w3/", "runs/C3-dryrun/SEALED.sha256")


def check_identity_reference() -> int:
    """(red-team B3) Every file of the stage-A identity reference (runs/C3-dryrun/stub_w3/ recursively, runs/C3-dryrun/SEALED.sha256) is
    listed in C3_STAGE_A.sha256 and re-hashes to its line, and every listed reference file exists; exit 2 otherwise. Returns the count."""
    man = _root() / C.MANIFEST_A
    if not man.is_file():
        refuse(2, f"{C.MANIFEST_A} missing: the identity reference cannot be checked")
    listed = {}
    for line in man.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, f = line.split("  ", 1)
            listed[f] = h
    want = {f: h for f, h in listed.items() if f.startswith(IDENTITY_REFERENCE[0]) or f == IDENTITY_REFERENCE[1]}
    d = _root() / IDENTITY_REFERENCE[0]
    disk = {_rel(q) for q in d.rglob("*") if q.is_file() and "__pycache__" not in q.parts} if d.is_dir() else set()
    if (_root() / IDENTITY_REFERENCE[1]).is_file():
        disk.add(IDENTITY_REFERENCE[1])
    if IDENTITY_REFERENCE[1] not in want or not any(f.startswith(IDENTITY_REFERENCE[0]) for f in want):
        refuse(2, "identity reference not listed in the stage-A manifest")
    if disk != set(want):
        refuse(2, f"identity reference files differ from the stage-A manifest: {sorted(disk ^ set(want))[:5]}")
    for f, h in want.items():
        if sha256_bytes((_root() / f).read_bytes()) != h:
            refuse(2, f"identity reference {f} does not re-hash to its stage-A line")
    return len(want)


def identity_check(n: int, diff_path, stub_run=None, unit_run=None, complete=None) -> dict:
    """R-C2 (iv), one-shot (12.1 X1). Exit 2 if anything exists under runs/C3-amend/AM<n>/. With the amended run code:
    (a) reruns the StubTFM dry run of W3 (`stub_run(out_rel) -> {id: rule_bytes}`) and compares its rule fields byte for byte with the
        stage-A dry run (runs/C3-dryrun/stub_w3/<id>/w3.json, read with purpose identity);
    (b) reruns the W3 unit of outer fold 0 of every completed table (`unit_run(did, out_rel) -> (rule_bytes, gpu_wall_s)`) and compares it
        with the sealed fold-0 rule fields (runs/C3-main/sealed/<id>/w3.json, purpose identity); never the crashed table (not complete).
    Writes only equal/unequal per unit, both SHA-256 and the wall time to identity.json. Any unequal unit, a unit that cannot be rerun, or a
    non-zero exit after the start writes a void-log row `run_code_identity_failed` (amendment n, diff SHA-256) at once.
    (red-team B2) identity.json also records the SHA-256 of both RUN_CODE files at start and at end (run_code_sha256_start/_end); if they
    differ the check is not all equal (void). (B3) Before anything runs, every stage-A reference file (runs/C3-dryrun/stub_w3/ and
    SEALED.sha256) must re-hash to its line in C3_STAGE_A.sha256 (exit 2 otherwise)."""
    import run_c3 as R
    d = amend_dir(n)
    if d.exists() and any(d.rglob("*")):
        refuse(2, f"identity check AM{n} already run (files under {_rel(d)}); its first result is final (12.1 X1)")
    check_identity_reference()
    diff_sha = sha256_bytes(Path(diff_path).read_bytes())
    code_start = run_code_hashes()
    d.mkdir(parents=True, exist_ok=True)
    stub_run = stub_run or R.stub_w3_rule_fields
    unit_run = unit_run or R.w3_fold0_rule_fields
    if complete is None:
        cp = _root() / C.RUN_MAIN / "COMPLETE.json"
        complete = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {"tables": {}}
    units, failed = [], False
    try:
        ref_dir = _root() / "runs" / "C3-dryrun" / "stub_w3"
        new = stub_run(f"{_rel(d)}/sealed/stub_w3")
        for did in sorted(new, key=int):
            ref_rel = f"runs/C3-dryrun/stub_w3/{did}/w3.json"
            if not (ref_dir / str(did) / "w3.json").is_file():
                units.append(dict(unit=f"stub:{did}", equal=False, reason="no stage-A dry-run file"))
                continue
            ref = rule_fields(json.loads(open_sealed(ref_rel, "identity-check", "identity")))
            units.append(dict(unit=f"stub:{did}", equal=ref == new[did], sha256_ref=sha256_bytes(ref), sha256_new=sha256_bytes(new[did])))
        for did, st in sorted(complete.get("tables", {}).items(), key=lambda kv: int(kv[0])):
            if st.get("status") != "complete":
                continue
            ref = rule_fields(json.loads(open_sealed(f"{C.SEALED_DIR}{did}/w3.json", "identity-check", "identity")), folds={0})
            got, wall = unit_run(int(did), f"{_rel(d)}/sealed")
            units.append(dict(unit=f"w3:{did}:fold0", equal=ref == got, sha256_ref=sha256_bytes(ref), sha256_new=sha256_bytes(got),
                              gpu_wall_s=round(float(wall), 1)))
    except BaseException as e:  # noqa: BLE001  (any non-zero exit after the start is a failure, 12.1)
        failed = True
        units.append(dict(unit="run", equal=False, reason=f"exception {type(e).__name__}"))
    code_end = run_code_hashes()
    all_equal = (not failed) and bool(units) and all(u.get("equal") for u in units) and code_start == code_end
    out = dict(amendment=int(n), diff_sha256=diff_sha, all_equal=all_equal, units=units, run_code_sha256_start=code_start,
               run_code_sha256_end=code_end)
    (d / "identity.json").write_bytes(canon(out))
    if not all_equal:
        _void("run_code_identity_failed", amendment=int(n), diff_sha256=diff_sha)
    return out


def amendment_ready(n: int) -> bool:
    """True only when C3_AMENDMENTS.jsonl entry n exists with every R-C2 (vii) field, its identity check is all equal and its SHA-256 is
    the entry's `identity`, accept_rehash accepts the current run-code hashes on the stage-A manifest, and C3_RECEIPTS_AM<n>.json exists."""
    import c3_draw as D
    ents = [e for e in _amendments() if int(e.get("n", -1)) == int(n)]
    if len(ents) != 1 or any(k not in ents[0] for k in AMEND_FIELDS):
        return False
    ip = amend_dir(n) / "identity.json"
    if not ip.is_file():
        return False
    idb = ip.read_bytes()
    if not json.loads(idb).get("all_equal") or ents[0].get("identity") != sha256_bytes(idb):
        return False
    if not (_root() / C.C3_DIR / f"C3_RECEIPTS_AM{int(n)}.json").is_file():
        return False
    man = _root() / C.MANIFEST_A
    if not man.is_file():
        return False
    res = D.accept_rehash(man, _root() / C.AMENDMENTS, _root() / C.LEDGER, root=_root())
    run_code_ok = all(m["path"] not in C.RUN_CODE for m in res["mismatches"])
    return bool(run_code_ok and int(n) in res["run_code_amendments"])


def table_files(did, run: str = C.RUN_MAIN) -> list[str]:
    """Every sealed and checkpoint file of a table (listed or on disk): sealed/<id>/, ckpt/<id>/, floors/<id>.json."""
    live, _ = _listing(run)
    pre = (f"{run}/sealed/{did}/", f"{run}/ckpt/{did}/")
    fl = f"{run}/floors/{did}.json"
    out = {p for p in live if p.startswith(pre) or p == fl}
    for sub in ("sealed", "ckpt"):
        dd = _root() / run / sub / str(did)
        if dd.is_dir():
            out |= {_rel(q) for q in dd.rglob("*") if q.is_file()}
    if (_root() / fl).is_file():
        out.add(fl)
    return sorted(out)


def retire_table(n: int, table_id, who: str = "c3_seal retire-table") -> list[str]:
    """12.2 X2: move every sealed and checkpoint file of the crashed table to runs/C3-main/retired/AM<n>/<id>/ without opening it; one
    `retire` access entry per file and a `RETIRED <sha256> <path>` line in SEALED.sha256 (the listed hash; an unlisted file gets `-`).
    Refuses (exit 2) a table that COMPLETE.json lists as complete. The paths become writable again for the restart."""
    run = C.RUN_MAIN
    cp = _root() / run / "COMPLETE.json"
    comp = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {"tables": {}}
    if comp.get("tables", {}).get(str(table_id), {}).get("status") == "complete" or (_root() / run / "done" / f"{table_id}.done").exists():
        refuse(2, f"table {table_id} is complete; only the crashed table is retired")
    live, _ = _listing(run)
    moved = []
    for path in table_files(table_id, run):
        src = _root() / path
        dst = _root() / C.RETIRED_DIR / f"AM{int(n)}" / str(table_id) / Path(path).relative_to(run)
        dst.parent.mkdir(parents=True, exist_ok=True)
        _access(run, who, "retire", path)
        os.replace(src, dst)
        _fsync_append(_root() / run / "SEALED.sha256", f"RETIRED {live.get(path, '-')} {path}")
        moved.append(_rel(dst))
    return moved


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("state", "identity-check", "retire-table", "ready"))
    ap.add_argument("--run", default=C.RUN_MAIN)
    ap.add_argument("--amendment", type=int)
    ap.add_argument("--diff")
    ap.add_argument("--table")
    a = ap.parse_args(argv)
    if a.cmd == "state":
        sys.stdout.buffer.write(canon(sealed_state(a.run)))
        return 0
    if a.amendment is None:
        refuse(2, "--amendment n is required")
    if a.cmd == "identity-check":
        if not a.diff:
            refuse(2, "--diff <file> is required")
        out = identity_check(a.amendment, a.diff)
        print(json.dumps(dict(all_equal=out["all_equal"], units=len(out["units"]))))
        return 0 if out["all_equal"] else 2
    if a.cmd == "retire-table":
        if not a.table:
            refuse(2, "--table is required")
        print(len(retire_table(a.amendment, a.table)))
        return 0
    print(json.dumps(amendment_ready(a.amendment)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""C-3 sign-validation runner (CONF_PLAN_FINAL.md 6.10 items 4, 7, 8; Section 10.3 and deltas D4 to D6, E6; Section 7 steps 4, 5, 8, 9).

Network: the two validator CLIs and the source fetches only, and only on the named network (require_network before every call and every
fetch attempt; a mismatch is a wait of NETWORK_WAIT_S, never a failure, and nothing is fetched or called meanwhile).

Subcommands (python -I analysis/revamp/c3/c3_validate.py <cmd>):
  lock      write research/revamp/c3/C3_PROTOCOL_LOCK.sha256 for C.PROTOCOL_FILES (exit 2 if it exists) and print the protocol digest
  canary    --phase pre_lock|post_lock [--validator V1]: canary call(s); post_lock requires check_stage_a
  userhash  print the SHA-256 of the user-level files of C.USER_LEVEL_FILES as the 'user_level_files' object of C3_VALIDATORS.json (13.4)
  validate  check_stage_a, both post-lock canaries, resume_state, then the tables without a .done marker in OpenML id order; returns only
            when C.N_POOL_DONE .done markers exist

Unit and resume rule (6.10 item 4, D5). A table's unit = both validator calls plus the fetches of every source they cite. The unit's files
are written to validator_raw/_staging/<id>/ (answers `<id>_<V>.json`, transcripts `<id>_<V>.transcript.jsonl`, `<id>_status.json`, source
snapshots under sources/ and their INDEX rows in sources_rows.jsonl). record_unit moves them to validator_raw/ and sources/, appends
`<sha256>  <path>  <utc>` to RAW.sha256 and the rows to sources/INDEX.csv, fsyncs, and writes `<id>.done` LAST. On every start,
resume_state re-hashes every `.done` unit (a mismatch exits 2) and quarantines every staging directory to _interrupted/<id>_<n>/ with a
line in VALIDATION_LOG.jsonl. quarantine and resume_state hash and move staged files; they never parse, print or otherwise read them (E6).

Validators configuration (C3_VALIDATORS.json; every key is read here, nothing else):
  {"network_command": [argv...],          # prints the current interface/SSID: JSON {"interface","ssid"} or `Name : x` / `SSID : y` lines
   "user_level_files": {"~/.codex/AGENTS.md": "<sha256>", ...},   # 13.4: every C.USER_LEVEL_FILES entry (exit 2 if one is missing)
   "paths": {optional overrides for check_stage_a: root, protocol_lock, stage_a_manifest, amendments, receipts_a, protocol_files},
   "validators": {"V1": {"argv": [...],                       # prompt goes on stdin, cwd = the clean directory
                         "transcript_format": "codex-jsonl" | "claude-stream-json",
                         "cli_version": "<exact stripped stdout of version_argv>", "version_argv": [...],
                         "model_requested": "...",            # flag value, recorded only
                         "model_reported": "...",             # model id string as the tool reports it (compared at every call; optional)
                         "config_home_env": "ENVVAR",         # optional: set to an empty per-call directory inside the clean directory
                         "env_drop": ["ENVVAR", ...],         # optional: removed from the child environment
                         "transport_patterns": ["regex", ...] # rate-limit, quota, authentication, network error texts (case-insensitive)
                        }, "V2": {...}}}
Refusal = exit code (2 precondition, 3 external service), one log line, no output file.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402

C3 = ROOT / C.C3_DIR
RAW_DIR = C3 / "validator_raw"
SRC_DIR = C3 / "sources"
CANARY_DIR = C3 / "canary"
VOID_LOG_PATH = ROOT / C.VOID_LOG
LOG = C3 / "c3_validate.log"
STAGING = "_staging"
INTERRUPTED = "_interrupted"
CONFIG_HOME_DIR = "cfg_home"
ALLOWED_FILES = ("C3_SIGN_PROTOCOL.md", "prompt.txt", "table_meta.json")     # 6.10 item 7: protocol, rendered prompt, table metadata
OUTPUT_KEYS = {"column", "sign", "class", "citation", "passage", "term", "cue", "cut"}
INDEX_COLUMNS = ("ref", "request_url", "final_url", "http_status", "utc", "content_type", "size", "sha256", "path", "text_sha256",
                 "text_path", "attempts", "outcome", "reason", "user_agent", "proxy_env", "extractor", "network", "fetch_utc", "attempt_log")
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy")
# tool, file or web activity in either CLI's machine-readable transcript (walked recursively over every JSON event)
TOOL_TYPE_RE = re.compile(r"(tool_use|tool_call|tool_result|function_call|command_execution|exec_command|local_shell|web_search|web_fetch|"
                          r"mcp|file_change|file_read|read_file|patch_apply|server_tool_use)", re.I)


class Refusal(SystemExit):
    pass


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_MUTED = []     # red-team B4: non-empty while a unit holds staged answers (fetch phase); log() then writes nothing


POST_B_LOG = "c3_validate_postB.log"     # red-team R1: not in any bundle


def log_path() -> Path:
    """(red-team R1) c3_validate.log is BUNDLE_B item 12: once C3_STAGE_B.sha256 exists beside it, every later line goes to the unbundled
    c3_validate_postB.log, so no post-stage-B command (confirm, draw, stamp, a stray refusal) changes a stage-B file."""
    return LOG.parent / POST_B_LOG if (LOG.parent / Path(C.MANIFEST_B).name).is_file() else LOG


def log(line: str) -> None:
    if _MUTED:
        return
    p = log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{utc_now()} {line}\n")


def refuse(code: int, msg: str):
    log(f"REFUSE exit={code}: {msg}")
    print(f"REFUSE exit={code}: {msg}", file=sys.stderr)
    raise Refusal(code)


def canon(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _hash_file(p: Path) -> str:
    """The only way this module opens a staged or discarded file: streamed, hashed, never decoded or returned."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line if line.endswith("\n") else line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _raw(raw_dir) -> Path:
    return Path(raw_dir) if raw_dir else RAW_DIR


def _src(src_dir) -> Path:
    return Path(src_dir) if src_dir else SRC_DIR


# ------------------------------------------------------------------------------------------------ protocol lock (6.10 item 4, D4)
def protocol_manifest(files, root: Path | None = None) -> bytes:
    """sha256sum-format manifest (<hex>  <posix path>, LF) of the protocol files, in the given order."""
    root = Path(root) if root else ROOT
    lines = []
    for f in files:
        p = root / f
        if not p.is_file():
            refuse(2, f"protocol file missing: {f}")
        lines.append(f"{sha256_bytes(p.read_bytes())}  {f}\n")
    return "".join(lines).encode("utf-8")


def write_protocol_lock(files=None, root: Path | None = None, out: Path | None = None) -> str:
    """Writes C3_PROTOCOL_LOCK.sha256 (sha256sum format) for the protocol files (default C.PROTOCOL_FILES) and returns the protocol digest
    (SHA-256 of that manifest). Exit 2 if the file exists (the lock is written once)."""
    root = Path(root) if root else ROOT
    out = Path(out) if out else root / C.PROTOCOL_LOCK
    if out.exists():
        refuse(2, f"{out.name} exists; the protocol lock is written once")
    data = protocol_manifest(list(files if files is not None else C.PROTOCOL_FILES), root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    log(f"protocol lock written: {rel(out)} digest {sha256_bytes(data)}")
    return sha256_bytes(data)


def _ledger_rows(ledger) -> list[dict]:
    p = Path(ledger)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_stage_a(ledger, cfg=None) -> None:
    """Exit 2 unless: exactly one ledger row with c3_label == STAGE_LABELS['A']; its c3_protocol_sha256 equals the SHA-256 of
    C3_PROTOCOL_LOCK.sha256, the lock lists exactly the protocol files and each re-hashes; its c3_stageA_sha256 equals the SHA-256 of
    C3_STAGE_A.sha256 and every stage-A file re-hashes through c3_draw.accept_rehash (an R-C2 amendment of a run-code file is accepted,
    nothing else); its ledger chain link verifies; C3_RECEIPTS_A.json records at least two successful calendars. cfg: optional overrides
    (root, protocol_lock, stage_a_manifest, amendments, receipts_a, protocol_files), directly or under cfg['paths']."""
    import c3_draw as D
    cfg = dict(cfg or {})
    cfg = {**cfg, **(cfg.get("paths") or {})}
    root = Path(cfg.get("root", ROOT))
    lp = D._abs(ledger, root)
    label = C.STAGE_LABELS["A"]
    hits = [(ln, row) for ln, _b, row in D._row_lines(lp) if row.get("c3_label") == label]
    if len(hits) != 1:
        refuse(2, f"stage A: {len(hits)} ledger rows {label} (exactly one required)")
    ln, row = hits[0]
    lock = root / cfg.get("protocol_lock", C.PROTOCOL_LOCK)
    if not lock.is_file():
        refuse(2, "stage A: protocol lock file missing")
    if sha256_bytes(lock.read_bytes()) != row.get("c3_protocol_sha256"):
        refuse(2, "stage A: protocol digest of the ledger row differs from C3_PROTOCOL_LOCK.sha256")
    listed = [line.split("  ", 1) for line in lock.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [f for _h, f in listed] != list(cfg.get("protocol_files", C.PROTOCOL_FILES)):
        refuse(2, "stage A: the protocol lock does not list exactly the protocol files")
    for h, f in listed:
        p = root / f
        if not p.is_file() or sha256_bytes(p.read_bytes()) != h:
            refuse(2, f"stage A: protocol file does not re-hash: {f}")
    man = cfg.get("stage_a_manifest", C.MANIFEST_A)
    mp = root / man
    if not mp.is_file():
        refuse(2, "stage A: manifest missing")
    if sha256_bytes(mp.read_bytes()) != row.get("c3_stageA_sha256"):
        refuse(2, "stage A: stage-A digest of the ledger row differs from C3_STAGE_A.sha256")
    res = D.accept_rehash(man, cfg.get("amendments", C.AMENDMENTS), lp, root=root, receipts_dir=root / C.C3_DIR)
    if not res["ok"]:
        refuse(2, "stage A: files do not re-hash: " + "; ".join(f"{m['path']} ({m['reason']})" for m in res["mismatches"]))
    if not D.link_verified(lp, ln):
        refuse(2, "stage A: the ledger chain link of the stage-A row does not verify")
    rp = root / cfg.get("receipts_a", f"{C.C3_DIR}/C3_RECEIPTS_A.json")
    try:
        recs = json.loads(rp.read_text(encoding="utf-8")).get("records", [])
    except (OSError, ValueError):
        recs = []
    if sum(1 for r in recs if r.get("ok")) < C.OTS_MIN_SUCCESS:
        refuse(2, "stage A: C3_RECEIPTS_A.json records fewer than two successful calendars")


# ------------------------------------------------------------------------------------------------ prompt and clean directory (6.10 item 7)
def column_list(frame_row: dict) -> list[dict]:
    """Eligible columns (OpenML index order) with ctrl_a and ctrl_b inserted at their recorded positions."""
    elig = json.loads(frame_row["eligible_json"])
    cols = [dict(name=n, data_type=t, control=False) for _, n, t in elig]
    task, pos, target = frame_row["task"], frame_row["pos_label"], frame_row["target"]
    ta, tb = (s.format(pos=pos, target=target) for s in C.CONTROL_TEXT[task])
    for key, want in (("ctrl_a_text", ta), ("ctrl_b_text", tb)):      # 13.1: C3_FRAMES.csv records the wording; it must equal the constants
        if frame_row.get(key) not in (None, "") and frame_row[key] != want:
            refuse(2, f"table {frame_row.get('id')}: {key} of the frame row differs from CONTROL_TEXT")
    cols.insert(int(frame_row["ctrl_a_pos"]), dict(name="ctrl_a", data_type="numeric", control=True, text=ta))
    cols.insert(int(frame_row["ctrl_b_pos"]), dict(name="ctrl_b", data_type="numeric", control=True, text=tb))
    return cols


def inline_protocol(template: str, protocol) -> str:
    """13.2: the protocol text replaces {{PROTOCOL}} (neither CLI reads files once tools are off; the clean-directory files are a record)."""
    if C.PROTOCOL_PLACEHOLDER not in template:
        return template
    if protocol is None:
        refuse(2, "the template has {{PROTOCOL}} but no protocol text was given")
    text = protocol.decode("utf-8") if isinstance(protocol, bytes) else str(protocol)
    return template.replace(C.PROTOCOL_PLACEHOLDER, text.rstrip("\n"))


def render_prompt(template: str, frame_row: dict, description: str, protocol=None) -> str:
    """Deterministic. Placeholders {{PROTOCOL}} (13.2), {{OPENML_ID}}, {{NAME}}, {{FRAME_SENTENCE}}, {{COLUMNS}}, {{DESCRIPTION}}; nothing
    else varies by table. 13.3: the rendered prompt must end with the line C.PROMPT_FINAL_LINE (exit 2 otherwise)."""
    template = inline_protocol(template, protocol)
    lines = []
    for c in column_list(frame_row):
        lines.append(f"- {c['name']} ({c['data_type']})" + (f": {c['text']}" if c["control"] else ""))
    out = template
    for k, v in (("{{OPENML_ID}}", str(int(frame_row["id"]))), ("{{NAME}}", frame_row["name"]),
                 ("{{FRAME_SENTENCE}}", frame_row["frame_sentence"]), ("{{COLUMNS}}", "\n".join(lines)),
                 ("{{DESCRIPTION}}", description)):
        out = out.replace(k, v)
    last = [ln for ln in out.splitlines() if ln.strip()]
    if not last or last[-1].strip() != C.PROMPT_FINAL_LINE:
        refuse(2, f"the validator prompt does not end with the line {C.PROMPT_FINAL_LINE!r} (13.3)")
    return out


def table_meta(frame_row: dict, description: str) -> dict:
    return dict(openml_id=int(frame_row["id"]), name=frame_row["name"], task=frame_row["task"], description=description,
                columns=[{k: v for k, v in c.items() if k != "control"} for c in column_list(frame_row)],
                frame_sentence=frame_row["frame_sentence"], source_link=f"https://www.openml.org/d/{int(frame_row['id'])}")


def make_clean_dir(base: Path, did: int, validator: str, files: dict | None = None, cfg: dict | None = None) -> Path:
    """A new directory outside the project tree holding exactly the three ALLOWED_FILES (files: name -> bytes) and, where the validator
    config names config_home_env, an empty per-call configuration directory `cfg_home`. Asserts its listing."""
    base = Path(base).resolve()
    try:
        base.relative_to(ROOT.resolve())
        refuse(2, f"clean directory base {base} is inside the project tree")
    except ValueError:
        pass
    files = files or {}
    if set(files) != set(ALLOWED_FILES):
        refuse(2, f"clean directory needs exactly {ALLOWED_FILES}, got {sorted(files)}")
    base.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=f"c3_{int(did)}_{validator}_", dir=base))
    for name, data in files.items():
        (d / name).write_bytes(data if isinstance(data, bytes) else str(data).encode("utf-8"))
    want = list(ALLOWED_FILES)
    if cfg and cfg.get("config_home_env"):
        (d / CONFIG_HOME_DIR).mkdir()
        want.append(CONFIG_HOME_DIR)
    if sorted(p.name for p in d.iterdir()) != sorted(want) or any((d / CONFIG_HOME_DIR).iterdir() if CONFIG_HOME_DIR in want else ()):
        refuse(2, f"clean directory listing {sorted(p.name for p in d.iterdir())}")
    return d


# ------------------------------------------------------------------------------------------------ named network (6.10 item 8, D6)
def _network_output(cfg: dict, run=None) -> str:
    cmd = (cfg or {}).get("network_command")
    if not cmd:
        refuse(2, "no network_command recorded in C3_VALIDATORS.json")
    if run is not None:
        return run(list(cmd))
    r = subprocess.run(list(cmd), capture_output=True, timeout=60)
    return r.stdout.decode("utf-8", "replace")


def parse_network(text: str) -> dict:
    """Interface and SSID from the command output: a JSON object {interface, ssid}, or lines `Name : x` (or `Interface : x`) and `SSID : y`."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return dict(interface=obj.get("interface"), ssid=obj.get("ssid"), raw_sha256=sha256_bytes(text.encode("utf-8")))
    except ValueError:
        pass
    m1 = re.search(r"^\s*(?:Name|Interface(?: name)?)\s*:\s*(.+?)\s*$", text, re.M | re.I)
    m2 = re.search(r"^\s*SSID\s*:\s*(.*?)\s*$", text, re.M | re.I)
    return dict(interface=m1.group(1) if m1 else None, ssid=(m2.group(1) or None) if m2 else None,
                raw_sha256=sha256_bytes(text.encode("utf-8")))


def current_network(cfg: dict, run=None) -> dict:
    """Interface and SSID by the command recorded in C3_VALIDATORS.json (network_command)."""
    return parse_network(_network_output(cfg, run))


def network_label(net: dict | None) -> str:
    return "" if not net else f"{net.get('interface')}/{net.get('ssid')}"


def require_network(named: dict, cfg: dict, sleep=time.sleep, now=time.time, run=None, log_fn=None) -> dict:
    """Returns the current network at once if it equals the named one (every key given in `named`); otherwise logs the check (to log_fn,
    default this module's log) and waits NETWORK_WAIT_S before checking again, without limit. Never fetches or calls meanwhile."""
    while True:
        cur = current_network(cfg, run)
        if all(cur.get(k) == v for k, v in (named or {}).items() if v is not None):
            return cur
        (log_fn or log)(f"network check at {now():.0f}: on {network_label(cur)!r}, named {network_label(named)!r}; waiting {C.NETWORK_WAIT_S} s")
        sleep(C.NETWORK_WAIT_S)


def read_named_network(commitment: Path) -> dict:
    """fetch_network from the first JSON block of C3_COMMITMENT.md ({interface, ssid} or a string interface name)."""
    txt = Path(commitment).read_text(encoding="utf-8")
    m = re.search(r"```json\s*\n(.*?)\n```", txt, re.S)
    if not m:
        refuse(2, "C3_COMMITMENT.md has no JSON block")
    fn = json.loads(m.group(1)).get("fetch_network")
    if not fn:
        refuse(2, "C3_COMMITMENT.md names no fetch_network")
    return fn if isinstance(fn, dict) else dict(interface=str(fn), ssid=None)


def clear_proxy_env() -> None:
    for k in PROXY_VARS:
        os.environ.pop(k, None)


# ------------------------------------------------------------------------------------------------ validator call (6.10 item 7)
def _events(transcript: bytes) -> list:
    out = []
    for line in transcript.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            out.append({"_unparsed": line})
    return out


def _walk(o):
    yield o
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def extract_final_text(v: str, transcript: bytes, fmt: str) -> bytes:
    """Final answer text: Claude stream-json 'result' event; Codex JSONL last completed agent_message item."""
    ev = _events(transcript)
    if fmt == "claude-stream-json":
        res = [e for e in ev if isinstance(e, dict) and e.get("type") == "result" and isinstance(e.get("result"), str)]
        return res[-1]["result"].encode("utf-8") if res else b""
    if fmt == "codex-jsonl":
        msgs = [o.get("text") for e in ev for o in _walk(e)
                if isinstance(o, dict) and o.get("type") == "agent_message" and isinstance(o.get("text"), str)]
        return msgs[-1].encode("utf-8") if msgs else b""
    raise ValueError(fmt)


def reported_model(transcript: bytes) -> str | None:
    for e in _events(transcript):
        for o in _walk(e):
            if isinstance(o, dict) and isinstance(o.get("model"), str):
                return o["model"]
    return None


def _build_env(cfg: dict, workdir: Path) -> dict | None:
    """Child environment: os.environ without cfg['env_drop'], and cfg['config_home_env'] pointing at the empty per-call directory."""
    if not (cfg.get("env_drop") or cfg.get("config_home_env")):
        return None
    env = dict(os.environ)
    for k in cfg.get("env_drop") or []:
        env.pop(k, None)
    if cfg.get("config_home_env"):
        home = Path(workdir) / CONFIG_HOME_DIR
        home.mkdir(exist_ok=True)
        env[cfg["config_home_env"]] = str(home)
    return env


def _subprocess_call(argv, workdir, prompt, timeout, env=None):
    exe = shutil.which(argv[0], path=(env or os.environ).get("PATH")) or argv[0]
    t0 = utc_now()
    try:
        r = subprocess.run([exe] + list(argv[1:]), cwd=str(workdir), input=prompt.encode("utf-8"), capture_output=True, timeout=timeout,
                           env=env)
        return r.stdout, r.stderr, r.returncode, t0, utc_now(), None
    except (subprocess.TimeoutExpired, OSError) as e:
        out = getattr(e, "stdout", None) or b""
        return out, (getattr(e, "stderr", None) or b""), None, t0, utc_now(), type(e).__name__


def _version_call(argv) -> str | None:
    try:
        exe = shutil.which(argv[0]) or argv[0]          # npm shims (claude.cmd) are found only through PATHEXT
        r = subprocess.run([exe] + list(argv[1:]), capture_output=True, timeout=60)
        return r.stdout.decode("utf-8", "replace").strip() or r.stderr.decode("utf-8", "replace").strip() or None
    except (subprocess.TimeoutExpired, OSError):
        return None


def _looks_like_answer(raw: bytes) -> bool:
    t = raw.lstrip()
    return t.startswith(b"[") or t.startswith(b"```")


def classify_transport(returncode, raw: bytes, stderr: bytes, cfg: dict) -> bool:
    """True for a transport failure (no model answer): zero output bytes, or a non-zero exit whose output or stderr matches a pattern of
    cfg['transport_patterns'] (rate limit, quota, authentication, network). An output shaped like an answer is never a transport failure."""
    if not raw:
        return True
    if returncode == 0 or _looks_like_answer(raw):
        return False
    text = (stderr or b"").decode("utf-8", "replace") + "\n" + raw.decode("utf-8", "replace")
    return any(re.search(p, text, re.I) for p in (cfg.get("transport_patterns") or []))


def run_validator(v: str, workdir: Path, prompt: str, cfg: dict, call=_subprocess_call, sleep=time.sleep, version_call=_version_call,
                  before_attempt=None, network=None) -> tuple[bytes, bytes, dict]:
    """One validator call with the argv recorded in the config; cwd = workdir; timeout VALIDATOR_TIMEOUT_S (900 s). A transport failure
    (classify_transport) is retried after TRANSPORT_WAITS_S (the last wait repeats, no limit), every attempt logged; a call with a model
    answer is final and never retried. before_attempt() runs before every attempt (the named-network check). Returns (raw = final answer
    text, transcript = stdout of the answered attempt, metadata incl. the observed CLI version, the reported model id, UTC times, network)."""
    env = _build_env(cfg, workdir)
    attempts, i = [], 0
    while True:
        if before_attempt is not None:
            before_attempt()
        args = (cfg["argv"], workdir, prompt, C.VALIDATOR_TIMEOUT_S)
        stdout, stderr, rc, t0, t1, err = call(*args) if env is None else call(*args, env)
        raw = extract_final_text(v, stdout, cfg["transcript_format"])
        transport = classify_transport(rc, raw, stderr, cfg)
        attempts.append(dict(attempt=i + 1, start_utc=t0, end_utc=t1, returncode=rc, error=err, stdout_bytes=len(stdout),
                             stderr_sha256=sha256_bytes(stderr or b""), transport_failure=transport))
        log(f"{v} attempt {i + 1}: rc={rc} transport_failure={transport}")     # B4: no byte count, no error text (they stay in meta)
        if not transport:
            break
        wait = C.TRANSPORT_WAITS_S[min(i, len(C.TRANSPORT_WAITS_S) - 1)]
        log(f"{v}: waiting {wait} s before attempt {i + 2}")
        sleep(wait)
        i += 1
    observed = version_call(cfg["version_argv"]) if cfg.get("version_argv") else None
    meta = dict(validator=v, cli_version=cfg.get("cli_version"), cli_version_observed=observed, argv=list(cfg["argv"]),
                model_requested=cfg.get("model_requested"),
                model_reported=("" if cfg.get("transcript_format") == "codex-jsonl" else reported_model(stdout)),   # 13.4: empty for V1
                attempts=attempts,
                retried=len(attempts) > 1, transport_failures=len(attempts) - 1, start_utc=attempts[0]["start_utc"],
                end_utc=attempts[-1]["end_utc"], network=network_label(network) if isinstance(network, dict) else network)
    return raw, stdout, meta


def check_versions(meta: dict, cfg: dict, void_log: Path | None = None) -> list[str]:
    """CLI version (observed) or reported model id different from the record in C3_VALIDATORS.json: each difference is appended to
    C3_VOID_LOG.jsonl (a change to a stage-A item, 6.10 item 2); the answer is kept. Returns the differences."""
    diffs = []
    for field, kind, recorded, observed in (
            ("cli_version", "validator_cli_version", cfg.get("cli_version"), meta.get("cli_version_observed")),
            ("model_reported", "validator_model_id", cfg.get("model_reported"), meta.get("model_reported"))):
        if recorded is not None and observed is not None and str(recorded).strip() != str(observed).strip():
            diffs.append(f"{field}: recorded {recorded!r}, observed {observed!r}")
            _append_line(Path(void_log) if void_log else VOID_LOG_PATH,
                         json.dumps(dict(utc=utc_now(), kind=kind, validator=meta.get("validator"), table=meta.get("table"), field=field,
                                         recorded=recorded, observed=observed), sort_keys=True, ensure_ascii=False))
    for d in diffs:
        log(f"{meta.get('validator')} table {meta.get('table')}: version difference: {d}")
    return diffs


def scan_transcript(v: str, transcript: bytes) -> list[str]:
    """Tool calls, file reads, web access: any JSON object in any event whose 'type' (or an item's 'type') names such an action."""
    flags = []
    for i, e in enumerate(_events(transcript)):
        for o in _walk(e):
            if isinstance(o, dict):
                t = o.get("type")
                if isinstance(t, str) and TOOL_TYPE_RE.search(t):
                    flags.append(f"{v} event {i}: {t}")
    return flags


# ------------------------------------------------------------------------------------------------ Codex pins and user-level files (13.4)
USER_HOME = None   # tests redirect the user home here; None = Path.home()


def _user_path(item: str, home: Path | None = None) -> Path:
    base = Path(home) if home else (Path(USER_HOME) if USER_HOME else Path.home())
    return base / item[2:] if item.startswith("~/") else Path(item)


def codex_config_effort(path=None, home: Path | None = None) -> str | None:
    """model_reasoning_effort of ~/.codex/config.toml (None if the file or the key is absent)."""
    import tomllib
    p = Path(path) if path else _user_path(C.CODEX_CONFIG, home)
    if not p.is_file():
        return None
    v = tomllib.loads(p.read_text(encoding="utf-8")).get("model_reasoning_effort")
    return str(v) if v is not None else None


def v1_pin_args(model: str = C.V1_MODEL, effort: str = C.V1_REASONING_EFFORT) -> list[str]:
    return ["-m", model, "-c", f'model_reasoning_effort="{effort}"']


def check_pins(cfgs: dict, home: Path | None = None) -> None:
    """13.4: V1's argv carries -m V1_MODEL and -c model_reasoning_effort="V1_REASONING_EFFORT" (each once), the effort equals the one in
    ~/.codex/config.toml when that file names one, model_requested is V1_MODEL and model_reported is empty or absent. Exit 2 otherwise."""
    v1 = (cfgs or {}).get("V1") or {}
    argv = list(v1.get("argv") or [])
    pairs = list(zip(argv, argv[1:]))
    m = [b for a, b in pairs if a in ("-m", "--model")]
    eff = [b for a, b in pairs if a in ("-c", "--config") and b.startswith("model_reasoning_effort=")]
    if m != [C.V1_MODEL]:
        refuse(2, f"V1 argv must pin -m {C.V1_MODEL} once (13.4); found {m}")
    if eff != [f'model_reasoning_effort="{C.V1_REASONING_EFFORT}"']:
        refuse(2, f"V1 argv must pin model_reasoning_effort=\"{C.V1_REASONING_EFFORT}\" once (13.4); found {eff}")
    cur = codex_config_effort(home=home)
    if cur is not None and cur != C.V1_REASONING_EFFORT:
        refuse(2, f"~/.codex/config.toml names reasoning effort {cur!r}, the pin is {C.V1_REASONING_EFFORT!r}")
    if v1.get("model_requested") != C.V1_MODEL:
        refuse(2, f"V1 model_requested must be {C.V1_MODEL!r} (13.4)")
    if v1.get("model_reported") not in (None, ""):
        refuse(2, "V1 model_reported must stay empty: Codex reports no model id (13.4)")


def user_files_sha256(home: Path | None = None) -> dict:
    """SHA-256 of each C.USER_LEVEL_FILES entry, keyed by its '~/' name (None if absent). Recorded in C3_VALIDATORS.json 'user_level_files'
    (BUNDLE_A item 21), so the hashes enter the stage-A bundle (13.4; residual disclosed in 6.13 item 18)."""
    out = {}
    for f in C.USER_LEVEL_FILES:
        p = _user_path(f, home)
        out[f] = _hash_file(p) if p.is_file() else None
    return out


def check_user_files(cfg_all: dict, home: Path | None = None, void_log: Path | None = None) -> list[str]:
    """Exit 2 if C3_VALIDATORS.json lacks 'user_level_files' for every C.USER_LEVEL_FILES entry. A current hash that differs from the record
    is a change to a stage-A item: appended to C3_VOID_LOG.jsonl (kind user_level_file) and returned; the run continues (as check_versions)."""
    rec = (cfg_all or {}).get("user_level_files")
    if not isinstance(rec, dict) or set(rec) != set(C.USER_LEVEL_FILES):
        refuse(2, f"C3_VALIDATORS.json must record user_level_files for {list(C.USER_LEVEL_FILES)} (13.4)")
    diffs = []
    for f, h in user_files_sha256(home).items():
        if h != rec[f]:
            diffs.append(f)
            _append_line(Path(void_log) if void_log else VOID_LOG_PATH,
                         json.dumps(dict(utc=utc_now(), kind="user_level_file", path=f, recorded=rec[f], observed=h), sort_keys=True))
            log(f"user-level file changed since the record: {f}")
    return diffs


# ------------------------------------------------------------------------------------------------ canary (6.10 item 7, D6)
def canary_tokens(text: str) -> list[str]:
    low = text.lower()
    return [t for t in C.CANARY_TOKENS if t.lower() in low]


def canary_files(c3dir: Path | None = None) -> dict:
    """The three files of a canary directory: protocol, canary prompt (as prompt.txt), dummy table metadata."""
    c3dir = Path(c3dir) if c3dir else C3
    dummy = json.loads((c3dir / "prompts" / "canary_table.json").read_text(encoding="utf-8"))
    protocol = (c3dir / "C3_SIGN_PROTOCOL.md").read_bytes()
    prompt = inline_protocol((c3dir / "prompts" / "canary_prompt.txt").read_text(encoding="utf-8"), protocol)     # 13.2
    return {"C3_SIGN_PROTOCOL.md": protocol, "prompt.txt": prompt.encode("utf-8"), "table_meta.json": canon(dummy)}


def canary_controls_ok(parsed) -> bool:
    """13.2: the dummy-table answer parses and both frame controls carry their expected signs (ctrl_a +, ctrl_b -)."""
    if parsed is None:
        return False
    sg = {e["column"]: e["sign"] for e in parsed}
    return all(sg.get(k) == want for k, want in C.CONTROL_EXPECTED.items())


def run_canary(v: str, phase: str, cfg: dict | None = None, files: dict | None = None, base: Path | None = None, out_dir: Path | None = None,
               runner=run_validator, ledger=None, stage_cfg: dict | None = None, named: dict | None = None, net_cfg: dict | None = None,
               sleep=time.sleep) -> dict:
    """Canary call from a fresh clean directory on a dummy table; fails on any CANARY_TOKENS hit in the answer, a transcript flag, an empty
    answer, or (13.2) an answer that does not parse or whose frame controls are not ctrl_a + and ctrl_b -. phase 'pre_lock': no stage-A check, records <out_dir>/<V>_<n>.json (n = attempt) with the raw answer and transcript beside it
    (default out_dir canary/pre_lock). phase 'post_lock': requires check_stage_a(ledger, stage_cfg), records <out_dir>/<V>.json once (exit 2
    if it exists; default out_dir canary/post_lock). `base` (clean-directory base, outside the project) and `out_dir` can be redirected."""
    if phase not in ("pre_lock", "post_lock"):
        refuse(2, f"canary phase {phase!r}")
    if phase == "post_lock":
        check_stage_a(ledger if ledger is not None else C.LEDGER, stage_cfg)
    out_dir = Path(out_dir) if out_dir else CANARY_DIR / phase
    if phase == "post_lock" and (out_dir / f"{v}.json").exists():
        refuse(2, f"post-lock canary for {v} exists: {rel(out_dir / (v + '.json'))}")
    if phase == "post_lock":                                               # red-team B5: once only, deleting the record does not reopen it
        for q in (f"{v}.started", f"{v}.raw.txt", f"{v}.transcript.jsonl"):
            if (out_dir / q).exists():
                refuse(2, f"post-lock canary for {v} was started before: {rel(out_dir / q)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg is None:
        cfg = json.loads((C3 / "C3_VALIDATORS.json").read_text(encoding="utf-8"))["validators"][v]
    files = files if files is not None else canary_files()
    n = 1 + len(list(out_dir.glob(f"{v}_*.json"))) if phase == "pre_lock" else 0
    stem = f"{v}_{n}" if phase == "pre_lock" else v
    if named is not None:
        require_network(named, net_cfg or {}, sleep=sleep)
    if phase == "post_lock":
        _write_new(out_dir / f"{v}.started", canon(dict(validator=v, utc=utc_now(), argv_sha256=sha256_bytes(canon(list(cfg.get("argv", [])))))))
        log(f"canary post_lock {v}: started")
    wd = make_clean_dir(base or Path(tempfile.gettempdir()) / "c3val", 0, f"canary{v}", files, cfg)
    prompt = files["prompt.txt"].decode("utf-8") if isinstance(files["prompt.txt"], bytes) else files["prompt.txt"]
    raw, tr, meta = runner(v, wd, prompt, cfg)
    shutil.rmtree(wd, ignore_errors=True)
    flags = scan_transcript(v, tr)
    toks = canary_tokens(raw.decode("utf-8", "replace"))
    put = _write_new if phase == "post_lock" else (lambda p, b: p.write_bytes(b))     # B5: post-lock files are never overwritten
    put(out_dir / f"{stem}.raw.txt", raw)
    put(out_dir / f"{stem}.transcript.jsonl", tr)
    parsed = parse_output(raw)
    ctl = canary_controls_ok(parsed)
    res = dict(validator=v, phase=phase, attempt=n or 1, passed=bool(len(raw) > 0 and not toks and not flags and ctl), tokens_found=toks,
               transcript_flags=flags, parsed_ok=parsed is not None, controls_ok=ctl, raw_sha256=sha256_bytes(raw), transcript_sha256=sha256_bytes(tr), meta=meta, utc=utc_now())
    put(out_dir / f"{stem}.json", canon(res))
    log(f"canary {phase} {v} attempt {res['attempt']}: passed={res['passed']} tokens={toks} flags={len(flags)} parsed={parsed is not None} "
        f"controls_ok={ctl}")
    return res


def _write_new(p: Path, data: bytes) -> None:
    """Create p (mode x: exit 2 if it exists), flushed to disk."""
    try:
        with open(p, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        refuse(2, f"file exists, never overwritten: {rel(p)}")


def canaries_passed(phase: str = "post_lock", out_dir: Path | None = None) -> bool:
    """Both validators' canary records passed; post_lock (B5) also needs exactly one start marker per validator whose validator matches,
    and no other answer file of that validator in the directory (one call each)."""
    out_dir = Path(out_dir) if out_dir else CANARY_DIR / phase
    for v in C.VALIDATORS:
        p = out_dir / f"{v}.json"
        if not p.is_file() or not json.loads(p.read_text(encoding="utf-8")).get("passed"):
            return False
        if phase == "post_lock":
            s = out_dir / f"{v}.started"
            if not s.is_file() or json.loads(s.read_text(encoding="utf-8")).get("validator") != v:
                return False
            if sorted(q.name for q in out_dir.glob(f"{v}*.raw.txt")) != [f"{v}.raw.txt"]:
                return False
    return True


# ------------------------------------------------------------------------------------------------ output schema (6.10 item 7)
def json_arrays(text: str) -> list:
    """13.3: every top-level JSON array in the text, left to right. At each '[' a JSON value is decoded; a list is kept and the scan resumes
    after it, anything else moves the scan on by one character. Prose and code fences around the arrays are ignored."""
    dec, out, i = json.JSONDecoder(), [], 0
    while True:
        i = text.find("[", i)
        if i < 0:
            return out
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, list):
            out.append(obj)
            i = end
        else:
            i += 1


def parse_output(raw: bytes) -> list[dict] | None:
    """13.3: exactly one JSON array, bare or inside a single fenced code block; prose outside it is ignored. Zero arrays, more than one
    array, or an array that fails the schema: None (void; no retry). Schema: objects with keys from {column, sign, class, citation, passage,
    term, cue, cut}; column and sign required; sign in {+, -, none}; for + or - on a real column: class in {D, B} and non-empty citation,
    passage, term, cue; cut optional {value: number, passage: str} or null; no duplicate column."""
    try:
        txt = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    arrays = json_arrays(txt)
    if len(arrays) != 1:
        return None
    data = arrays[0]
    seen = set()
    for e in data:
        if not isinstance(e, dict) or not set(e) <= OUTPUT_KEYS or "column" not in e or "sign" not in e:
            return None
        if not isinstance(e["column"], str) or e["column"] in seen or e["sign"] not in C.SIGN_VALUES:
            return None
        seen.add(e["column"])
        if e["sign"] in ("+", "-") and not e["column"] in C.CONTROL_NAMES:
            if e.get("class") not in C.SOURCE_CLASSES:
                return None
            for k in ("citation", "passage", "term", "cue"):
                if not isinstance(e.get(k), str) or not e[k].strip():
                    return None
        cut = e.get("cut")
        if cut is not None and not (isinstance(cut, dict) and set(cut) == {"value", "passage"} and isinstance(cut["value"], (int, float))
                                    and not isinstance(cut["value"], bool) and isinstance(cut["passage"], str)):
            return None
    return data


# ------------------------------------------------------------------------------------------------ sources (6.10 item 8)
URL_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)")


def source_ref(citation: str) -> str | None:
    """Request URL of a citation: its first URL, else https://doi.org/<DOI>; None if it has neither."""
    m = URL_RE.search(citation or "")
    if m:
        return m.group(0).rstrip(".,;:")
    m = DOI_RE.search(citation or "")
    if m:
        return "https://doi.org/" + m.group(1).rstrip(".,;:")
    return None


def in_quiet_window(t: float) -> bool:
    ist = dt.datetime.fromtimestamp(t, dt.timezone.utc) + dt.timedelta(seconds=C.IST_OFFSET_S)
    hm = ist.hour * 60 + ist.minute
    a = int(C.QUIET_WINDOW_IST[0][:2]) * 60 + int(C.QUIET_WINDOW_IST[0][3:])
    b = int(C.QUIET_WINDOW_IST[1][:2]) * 60 + int(C.QUIET_WINDOW_IST[1][3:])
    return hm >= a or hm < b


def seconds_to_window_end(t: float) -> float:
    ist = dt.datetime.fromtimestamp(t, dt.timezone.utc) + dt.timedelta(seconds=C.IST_OFFSET_S)
    end = ist.replace(hour=int(C.QUIET_WINDOW_IST[1][:2]), minute=int(C.QUIET_WINDOW_IST[1][3:]), second=0, microsecond=0)
    if end <= ist:
        end += dt.timedelta(days=1)
    return (end - ist).total_seconds()


def wait_quiet(now=time.time, sleep=time.sleep) -> None:
    t = now()
    if in_quiet_window(t):
        s = seconds_to_window_end(t)
        log(f"quiet window: waiting {s:.0f} s")
        sleep(s)


def _http_get(url: str):
    """One GET with the fixed user agent and no proxy (an empty ProxyHandler; proxy variables are also cleared by main)."""
    req = urllib.request.Request(url, headers={"User-Agent": C.FETCH_USER_AGENT})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=60) as r:
            return r.status, r.geturl(), r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.geturl() if hasattr(e, "geturl") else url, e.headers.get("Content-Type", "") if e.headers else "", b""


def extract_text(body: bytes, content_type: str) -> tuple[str, str]:
    """Pinned extractors: pypdf for PDF, lxml.html for HTML (script and style removed), UTF-8 decode for plain text."""
    ct = (content_type or "").lower()
    if body[:5] == b"%PDF-" or "pdf" in ct:
        import pypdf
        rd = pypdf.PdfReader(io.BytesIO(body))
        return "\n".join((p.extract_text() or "") for p in rd.pages), f"pypdf {pypdf.__version__}"
    if "html" in ct or body.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        import lxml
        import lxml.html
        doc = lxml.html.fromstring(body)
        for bad in doc.xpath("//script|//style|//noscript"):
            bad.drop_tree()
        return doc.text_content(), f"lxml {lxml.__version__}"
    return body.decode("utf-8", "replace"), "utf-8 decode"


def fetch_source(ref: str, outdir: Path, cfg: dict | None = None, http=_http_get, now=time.time, sleep=time.sleep, named: dict | None = None,
                 run=None) -> dict:
    """The fetch rule of 6.10 item 8: at most three attempts at 0, 60 and 600 s after the first; the quiet window is waited out and, when
    `named` is given, the named network is required (waited for, never fetched on another) before every attempt; fixed user agent
    FETCH_USER_AGENT. Saves bytes as <sha256>.<ext> and the extracted text as <sha256>.txt. Unavailable: three failed attempts, a non-2xx
    final status, or no extractable text. The returned INDEX row records network, fetch_utc and attempt_log."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    row = {k: "" for k in INDEX_COLUMNS}
    row.update(ref=ref, request_url=ref, user_agent=C.FETCH_USER_AGENT,
               proxy_env=";".join(f"{k}={'set' if os.environ.get(k) else ''}" for k in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")))
    start = None
    reason = ""
    att_log: list[str] = []

    def stamp(i, what, net):
        row["fetch_utc"] = row["utc"] = dt.datetime.fromtimestamp(now(), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row["network"] = net
        att_log.append(f"{i + 1}|{row['utc']}|{what}|{net}")
        row["attempt_log"] = ";".join(att_log)

    for i, off in enumerate(C.FETCH_ATTEMPTS_S):
        wait_quiet(now, sleep)
        if start is None:
            start = now()
        else:
            gap = start + off - now()
            if gap > 0:
                sleep(gap)
            wait_quiet(now, sleep)
        net = network_label(require_network(named, cfg or {}, sleep=sleep, now=now, run=run)) if named is not None else ""
        row["attempts"] = i + 1
        try:
            status, final, ctype, body = http(ref)
        except Exception as e:  # noqa: BLE001  (network failure is an attempt failure)
            reason = f"network error {type(e).__name__}"
            stamp(i, reason, net)                       # B4: attempts go only to the staged INDEX row (attempt_log), never to the log
            continue
        row.update(http_status=status, final_url=final, content_type=ctype, size=len(body))
        if not (200 <= int(status) < 300):
            reason = f"http {status}"
            stamp(i, reason, net)
            continue
        try:
            text, extractor = extract_text(body, ctype)
        except Exception as e:  # noqa: BLE001
            text, extractor = "", f"extract error {type(e).__name__}"
        if not text.strip():
            reason = "no extractable text"
            row["extractor"] = extractor
            stamp(i, reason, net)
            continue
        h = sha256_bytes(body)
        ext = "pdf" if body[:5] == b"%PDF-" else ("html" if "html" in (ctype or "").lower() else "bin")
        p = outdir / f"{h}.{ext}"
        if not p.exists():
            p.write_bytes(body)
        tb = text.encode("utf-8")
        tp = outdir / f"{h}.txt"
        if not tp.exists():
            tp.write_bytes(tb)
        stamp(i, f"ok {status}", net)
        row.update(sha256=h, path=rel(p), text_sha256=sha256_bytes(tb), text_path=rel(tp), outcome="ok", reason="", extractor=extractor)
        return row
    row.update(outcome="unavailable", reason=reason)
    return row


def append_index(outdir: Path, row: dict) -> None:
    p = Path(outdir) / "INDEX.csv"
    new = not p.is_file()
    with open(p, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in INDEX_COLUMNS})
        f.flush()
        os.fsync(f.fileno())


def read_index(outdir: Path) -> dict:
    p = Path(outdir) / "INDEX.csv"
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8", newline="") as f:
        return {r["ref"]: r for r in csv.DictReader(f)}


# ------------------------------------------------------------------------------------------------ units, resume rule (6.10 item 4, D5, E6)
def staging_dir(did: int, raw_dir=None) -> Path:
    return _raw(raw_dir) / STAGING / str(int(did))


def done_path(did: int, raw_dir=None) -> Path:
    return _raw(raw_dir) / f"{int(did)}.done"


def stage_write(did: int, name: str, data: bytes, raw_dir=None) -> Path:
    """A new staged file (never overwritten), flushed to disk."""
    p = staging_dir(did, raw_dir) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return p


def record_unit(did: int, raw_dir=None, src_dir=None) -> None:
    """Moves the completed unit from validator_raw/_staging/<id>/ into validator_raw/ and sources/, appends `<sha256>  <path>  <utc>` lines
    to validator_raw/RAW.sha256 and the staged rows to sources/INDEX.csv, flushes to disk, and writes validator_raw/<id>.done last."""
    raw, srcd = _raw(raw_dir), _src(src_dir)
    st = staging_dir(did, raw)
    if not st.is_dir():
        refuse(2, f"no staging directory for table {did}")
    if done_path(did, raw).exists():
        refuse(2, f"table {did} is already complete")
    names = sorted(p.name for p in st.iterdir() if p.is_file() and p.name != "sources_rows.jsonl")
    for n in names:
        if (raw / n).exists():
            refuse(2, f"raw file exists: {rel(raw / n)}")
    sums = raw / "RAW.sha256"
    for n in names:
        h = _hash_file(st / n)
        shutil.move(str(st / n), str(raw / n))
        _append_line(sums, f"{h}  {rel(raw / n)}  {utc_now()}")
    sd = st / "sources"
    if sd.is_dir():
        srcd.mkdir(parents=True, exist_ok=True)
        for p in sorted(sd.iterdir()):
            if (srcd / p.name).exists():
                p.unlink()
            else:
                shutil.move(str(p), str(srcd / p.name))
    rows_p = st / "sources_rows.jsonl"
    if rows_p.is_file():
        for line in rows_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                for k in ("path", "text_path"):
                    if row.get(k):
                        row[k] = rel(srcd / Path(row[k]).name)
                append_index(srcd, row)
    shutil.rmtree(st, ignore_errors=True)
    data = canon(dict(id=int(did), utc=utc_now(), files=names))
    with open(done_path(did, raw), "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    log(f"table {did}: unit recorded")


def quarantine(did: int, raw_dir=None) -> Path:
    """Moves validator_raw/_staging/<id>/ to validator_raw/_interrupted/<id>_<n>/ (n the next free integer) and appends an interruption record
    (UTC, table, the calls that had returned an answer, SHA-256 of each moved file) to VALIDATION_LOG.jsonl. The staged files are hashed
    and moved; they are never parsed, decoded or printed (E6, TV16)."""
    raw = _raw(raw_dir)
    st = staging_dir(did, raw)
    if not st.is_dir():
        refuse(2, f"no staging directory for table {did}")
    n = 1
    while (raw / INTERRUPTED / f"{int(did)}_{n}").exists():
        n += 1
    dest = raw / INTERRUPTED / f"{int(did)}_{n}"
    answered = [v for v in C.VALIDATORS if (st / f"{int(did)}_{v}.json").is_file()]
    hashes = {p.relative_to(st).as_posix(): _hash_file(p) for p in sorted(st.rglob("*")) if p.is_file()}
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(st), str(dest))
    _append_line(raw / "VALIDATION_LOG.jsonl", json.dumps(dict(utc=utc_now(), table=int(did), interruption=n, calls_answered=answered,
                                                               files=hashes, moved_to=rel(dest)), sort_keys=True))
    log(f"table {did}: interrupted unit moved to {rel(dest)}; calls answered {answered}")
    return dest


def _read_sums(raw: Path) -> dict:
    out = {}
    p = raw / "RAW.sha256"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("  ")
            if len(parts) >= 2 and not line.startswith("#"):
                out[parts[1]] = parts[0]
    return out


def resume_state(raw_dir=None, src_dir=None) -> dict:
    """Tables with a .done marker whose files re-hash to RAW.sha256 (a failure exits 2); every staging directory (a table without .done) is
    quarantined. Returns dict(done=[ids], quarantined=[(id, destination)])."""
    raw = _raw(raw_dir)
    sums = _read_sums(raw)
    done = []
    for p in sorted(raw.glob("*.done")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        for n in meta["files"]:
            f = raw / n
            if not f.is_file() or sums.get(rel(f)) != _hash_file(f):
                refuse(2, f"table {meta['id']}: .done marker present but {n} does not re-hash to RAW.sha256")
        done.append(int(meta["id"]))
    quarantined = []
    sd = raw / STAGING
    if sd.is_dir():
        for d in sorted((x for x in sd.iterdir() if x.is_dir()), key=lambda x: int(x.name)):
            did = int(d.name)
            if did in done:
                refuse(2, f"table {did} has both a .done marker and a staging directory")
            quarantined.append((did, quarantine(did, raw)))
    return dict(done=sorted(done), quarantined=quarantined)


def n_done(raw_dir=None) -> int:
    return len(list(_raw(raw_dir).glob("*.done")))


def unit_source(ref: str, did: int, cfg: dict, http=_http_get, now=time.time, sleep=time.sleep, named=None, run=None, raw_dir=None,
                src_dir=None) -> dict:
    """The INDEX row of a cited source: reused when a completed unit snapshotted it (sources/INDEX.csv) or this unit already staged it,
    else fetched into the unit's staging directory. A snapshot made in an interrupted unit is discarded with it."""
    done = read_index(_src(src_dir))
    if ref in done:
        return done[ref]
    rows_p = staging_dir(did, raw_dir) / "sources_rows.jsonl"
    if rows_p.is_file():
        for line in rows_p.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("ref") == ref:
                return json.loads(line)
    row = fetch_source(ref, staging_dir(did, raw_dir) / "sources", cfg, http=http, now=now, sleep=sleep, named=named, run=run)
    with open(rows_p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return row


def validate_table(frame_row: dict, description: str, cfgs: dict, protocol_bytes: bytes, template: str, base: Path, runner=run_validator,
                   now=time.time, sleep=time.sleep, named: dict | None = None, net_cfg: dict | None = None, http=_http_get, run=None,
                   raw_dir=None, src_dir=None, void_log=None) -> dict:
    """One unit: both validator calls (each answer staged the moment the call returns), the fetch of every source they cite, the status
    file, then record_unit. Refuses (exit 2) if a staging directory exists: resume_state runs first."""
    did = int(frame_row["id"])
    raw = _raw(raw_dir)
    if staging_dir(did, raw).exists() or done_path(did, raw).exists():
        refuse(2, f"table {did}: staging directory or .done marker exists; run resume_state first")
    prompt = render_prompt(template, frame_row, description, protocol_bytes)
    files = {"C3_SIGN_PROTOCOL.md": protocol_bytes, "prompt.txt": prompt.encode("utf-8"), "table_meta.json": canon(table_meta(frame_row, description))}
    status = dict(id=did, prompt_sha256=sha256_bytes(prompt.encode("utf-8")), validators={}, sources=[])
    answers = {}
    for v in C.VALIDATORS:
        wait_quiet(now, sleep)
        hook = (lambda: require_network(named, net_cfg or {}, sleep=sleep, now=now, run=run)) if named is not None else None
        net = require_network(named, net_cfg or {}, sleep=sleep, now=now, run=run) if named is not None else None
        wd = make_clean_dir(base, did, v, files, cfgs[v])
        if runner is run_validator:
            rawb, tr, meta = runner(v, wd, prompt, cfgs[v], sleep=sleep, before_attempt=hook, network=net)
        else:
            rawb, tr, meta = runner(v, wd, prompt, cfgs[v])
        shutil.rmtree(wd, ignore_errors=True)
        meta = dict(meta, table=did)
        stage_write(did, f"{did}_{v}.json", rawb, raw)
        stage_write(did, f"{did}_{v}.transcript.jsonl", tr, raw)
        check_versions(meta, cfgs[v], void_log)
        answers[v] = rawb
        status["validators"][v] = dict(raw_sha256=sha256_bytes(rawb), transcript_sha256=sha256_bytes(tr),
                                       transcript_flags=scan_transcript(v, tr), parsed=parse_output(rawb) is not None, meta=meta)
    _MUTED.append(did)          # B4: from the parse of the staged answers to the .done marker nothing derived from them reaches the log
    try:
        refs = sorted({source_ref(e.get("citation", "")) for v in C.VALIDATORS for e in (parse_output(answers[v]) or [])
                       if e.get("sign") in ("+", "-")} - {None})
        for ref in refs:
            row = unit_source(ref, did, net_cfg or {}, http=http, now=now, sleep=sleep, named=named, run=run, raw_dir=raw, src_dir=src_dir)
            status["sources"].append(dict(ref=ref, outcome=row.get("outcome"), sha256=row.get("sha256")))
        stage_write(did, f"{did}_status.json", canon(status), raw)
        record_unit(did, raw, src_dir)
    finally:
        _MUTED.clear()
    log(f"table {did}: complete")
    return status


def load_frames(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return sorted(csv.DictReader(f), key=lambda r: int(r["id"]))


def main(argv=None, runner=run_validator, http=_http_get, now=time.time, sleep=time.sleep, run=None) -> int:
    global C3, RAW_DIR, SRC_DIR, CANARY_DIR, VOID_LOG_PATH, LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("lock", "canary", "validate", "userhash"))
    ap.add_argument("--c3dir", default=None, help="directory of the C-3 files (default research/revamp/c3)")
    ap.add_argument("--base", default=str(Path(tempfile.gettempdir()) / "c3val"), help="clean-directory base, outside the project")
    ap.add_argument("--phase", choices=("pre_lock", "post_lock"), default="pre_lock")
    ap.add_argument("--validator", choices=C.VALIDATORS, default=None)
    ap.add_argument("--ledger", default=C.LEDGER)
    ap.add_argument("--out-dir", default=None, help="canary output directory (default <c3dir>/canary/<phase>)")
    ap.add_argument("--named-network", default=None, help='JSON {"interface":..., "ssid":...}; default: fetch_network of C3_COMMITMENT.md')
    a = ap.parse_args(argv)
    if a.c3dir:
        C3 = Path(a.c3dir)
        RAW_DIR, SRC_DIR, CANARY_DIR = C3 / "validator_raw", C3 / "sources", C3 / "canary"
        VOID_LOG_PATH = C3 / "C3_VOID_LOG.jsonl"
        LOG = C3 / "c3_validate.log"
    clear_proxy_env()
    if a.cmd == "userhash":      # 13.4: the 'user_level_files' object for C3_VALIDATORS.json (stdout only; writes nothing)
        print(json.dumps(user_files_sha256(), indent=1, sort_keys=True))
        return 0
    if a.cmd == "lock":
        print(write_protocol_lock(C.PROTOCOL_FILES))
        return 0
    cfg_all = json.loads((C3 / "C3_VALIDATORS.json").read_text(encoding="utf-8"))
    cfgs = cfg_all["validators"]
    check_pins(cfgs)
    check_user_files(cfg_all)
    named = json.loads(a.named_network) if a.named_network else read_named_network(C3 / "C3_COMMITMENT.md")
    if a.cmd == "canary":
        for v in ([a.validator] if a.validator else list(C.VALIDATORS)):
            run_canary(v, a.phase, cfgs[v], base=Path(a.base), out_dir=Path(a.out_dir) if a.out_dir else None, runner=runner,
                       ledger=a.ledger, stage_cfg=cfg_all, named=named, net_cfg=cfg_all, sleep=sleep)
        return 0
    check_stage_a(a.ledger, cfg_all)
    if not canaries_passed("post_lock"):
        refuse(2, "post-lock canary not passed for both validators")
    frames = load_frames(C3 / "C3_FRAMES.csv")
    if len(frames) != C.N_POOL_DONE:
        refuse(2, f"C3_FRAMES.csv has {len(frames)} tables, expected {C.N_POOL_DONE}")
    cache = json.loads((C3 / "c3_openml_frames_cache.json").read_text(encoding="utf-8"))
    template = (C3 / "prompts" / "validator_prompt.txt").read_text(encoding="utf-8")
    protocol_bytes = (C3 / "C3_SIGN_PROTOCOL.md").read_bytes()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    state = resume_state()
    log(f"resume: {len(state['done'])} tables complete, {len(state['quarantined'])} interrupted units moved")
    for fr in frames:
        did = int(fr["id"])
        if done_path(did).is_file():
            continue
        validate_table(fr, cache["description"][str(did)]["description"], cfgs, protocol_bytes, template, Path(a.base), runner=runner,
                       now=now, sleep=sleep, named=named, net_cfg=cfg_all, http=http, run=run)
    if n_done() != C.N_POOL_DONE:
        refuse(2, f"{n_done()} .done markers, expected {C.N_POOL_DONE}")
    log("validation complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())

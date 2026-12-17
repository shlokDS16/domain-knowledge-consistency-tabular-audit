"""C-3 launcher (CONF_PLAN_FINAL.md 6.9 item 2, 6.11, 10.5, 10.0 rows D9 and E4, Section 11 R-C2, Section 12 X2).

Blindness: progress.jsonl carries only unit identifiers, events, wall times, completion flags, attempts and the code state of each unit
(keys PROGRESS_KEYS); every value is checked against c3_seal's outcome-key pattern before it is written (T-R4, T-R7). launcher.log carries
the same kind of line. A traceback is written only after c3_seal.scan_trace masks it (runs/<run>/halt/<k>.txt).

Exceptions (classified by run_c3.classify_exception, 6.9 item 2): defect (innermost frame in project code) -> halt every table, exit 4, the
masked traceback in halt/<k>.txt; the launcher refuses to resume (exit 2) until c3_seal.amendment_ready(k) holds (R-C2) and the crashed table
was retired (c3_seal retire-table, 12.2); breach (memory cap, or the same library exception on two consecutive attempts) -> the table is
written to COMPLETE.json as breached; free-RAM floor -> exit 3 (the PowerShell wrapper waits and relaunches; resume from checkpoints); a
kill or power loss -> rerun resumes from the last listed checkpoint.

COMPLETE.json lists every table as complete, breached, dropped_no_feature, dropped_negative_control or dropped_cost.

Red-team code check B6 to B8 (PRP4-S36): the blind cost stop of 6.11 (cost_plan: projected cumulative GPU time from progress.jsonl wall
times and the identity-check GPU time; tables above GPU_CEILING_H dropped from the end of the rank order as dropped_cost); every production
start re-hashes the stage-A bundle with c3_draw.accept_rehash and refuses an unaccepted, unrecorded mismatch, and every start record carries
the SHA-256 of both RUN_CODE files; after halt n the launcher also refuses until the crashed table has no live sealed or checkpoint file
(retired); main_run runs only the run set of C3_DRAW_LOG.json, byte-identical to Codex's C3_DRAW_LOG_codex.json, in its order.
GPU and RAM guard (as the AM-17 launcher): before every unit, free RAM >= the frozen launch floor of its memory class (run_main.launch_check),
and before every TFM unit on the GPU no other GPU compute process above 2 GB (else exit 3 and wait in the wrapper launch_c3.ps1).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402
import c3_seal as SL  # noqa: E402
import run_c3 as R  # noqa: E402

PROGRESS_KEYS = ("table", "unit", "event", "utc", "wall_s", "complete", "attempt", "code_state", "status", "device", "run_code_sha256",
                 "gpu_h_used", "gpu_h_per_table", "gpu_h_projected")
GPU_OTHER_MAX_MB = 2048


class Halt(SystemExit):
    pass


def _utc(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _blind(rec: dict) -> None:
    bad = set(rec) - set(PROGRESS_KEYS)
    if bad:
        raise ValueError(f"progress record may carry only {PROGRESS_KEYS}; got {sorted(bad)}")
    for v in rec.values():
        if isinstance(v, str) and SL.KEY_RE.search(v):
            raise ValueError("progress record value matches an outcome key")


def write_progress(path: Path, rec: dict) -> None:
    _blind(rec)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def log_line(run_dir: Path, text: str) -> None:
    masked, _ = SL.scan_trace(text)
    with open(Path(run_dir) / "launcher.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{_utc(time.time())} {masked.strip()}\n")


def _complete(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"tables": {}}


def _save_complete(path: Path, comp: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(comp, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def code_state(root: Path | None = None) -> str:
    """'A', or 'AM-n' for the latest amendment record n (the launcher only resumes when that amendment is ready)."""
    p = Path(root or SL.ROOT) / C.AMENDMENTS
    n = sum(1 for x in p.read_text(encoding="utf-8").splitlines() if x.strip()) if p.is_file() else 0
    return "A" if n == 0 else f"AM-{n}"


def halts(run_dir: Path) -> list[Path]:
    d = Path(run_dir) / "halt"
    return sorted(d.glob("*.txt"), key=lambda p: int(p.stem)) if d.is_dir() else []


def write_halt(run_dir: Path, exc: BaseException) -> Path:
    d = Path(run_dir) / "halt"
    d.mkdir(parents=True, exist_ok=True)
    k = len(halts(run_dir)) + 1
    masked, masks = SL.scan_trace("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    p = d / f"{k}.txt"
    p.write_text(masked + f"\n# scan_trace masks: {len(masks)}\n", encoding="utf-8", newline="\n")
    cd = d / f"{k}_code"                                        # red-team N19: the run code at the halt, for the amendment diff check
    cd.mkdir(exist_ok=True)
    for f in C.RUN_CODE:
        src = Path(SL.ROOT) / f
        if src.is_file():
            (cd / src.name).write_bytes(src.read_bytes())
    return p


def _progress(run_dir: Path) -> list[dict]:
    p = Path(run_dir) / "progress.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def halted_table(run_dir: Path, n: int) -> str | None:
    """The table of the n-th halt event in progress.jsonl (the crashed table of halt n)."""
    hs = [r["table"] for r in _progress(run_dir) if r.get("event") == "halt"]
    return hs[n - 1] if len(hs) >= n else None


def check_resume_allowed(run_dir: Path, ready=None) -> None:
    """After a halt k the launcher resumes only when amendment k is ready (R-C2) and (red-team B7, 12.2 X2) the crashed table of halt k has
    no live sealed or checkpoint file (c3_seal retire-table moved them to retired/AM<k>/) — else exit 2."""
    hs = halts(run_dir)
    if not hs:
        return
    ready = ready or SL.amendment_ready
    n = len(hs)
    if not ready(n):
        print(f"REFUSE exit=2: halt {n} has no ready run-code amendment AM-{n} (R-C2); not resuming", file=sys.stderr)
        raise Halt(2)
    t = halted_table(run_dir, n)
    try:
        run_rel = Path(run_dir).resolve().relative_to(Path(SL.ROOT).resolve()).as_posix()
    except ValueError:
        run_rel = None
    if t is None or run_rel is None or SL.table_files(t, run_rel):
        print(f"REFUSE exit=2: halt {n}: the crashed table {t} is not retired (c3_seal retire-table --amendment {n}); not resuming",
              file=sys.stderr)
        raise Halt(2)


def identity_gpu_s(root: Path | None = None) -> float:
    """GPU wall time of the R-C2 identity checks (gpu_wall_s of every unit of runs/C3-amend/AM<n>/identity.json): counts toward the stop."""
    tot = 0.0
    for p in sorted((Path(root or SL.ROOT) / C.AMEND_DIR).glob("AM*/identity.json")):
        tot += sum(float(u.get("gpu_wall_s") or 0.0) for u in json.loads(p.read_text(encoding="utf-8")).get("units", []))
    return tot


def cost_plan(records: list[dict], comp: dict, order, identity_s: float = 0.0, ceiling_h: float = C.GPU_CEILING_H) -> dict | None:
    """Blind cost stop of 6.11 from wall times only: used = GPU wall time of every finished cuda unit in progress.jsonl (device from its
    unit_start record) plus the identity-check GPU time; per_table = mean GPU time of the tables COMPLETE.json lists as complete (None,
    i.e. no projection, until one such table carries GPU time: the timing information). The tables not yet in COMPLETE.json are kept in rank
    order while used + per_table x kept <= ceiling; the rest, from the end of the rank order, are dropped (never cheapest first)."""
    dev = {(r.get("table"), r.get("unit"), r.get("attempt")): r.get("device") for r in records if r.get("event") == "unit_start"}
    per = {}
    for r in records:
        if r.get("event") == "unit_end" and dev.get((r.get("table"), r.get("unit"), r.get("attempt"))) == "cuda":
            per[r["table"]] = per.get(r["table"], 0.0) + float(r.get("wall_s") or 0.0)
    done = [str(t) for t in order if comp["tables"].get(str(t), {}).get("status") == "complete" and per.get(str(t), 0.0) > 0]
    if not done:
        return None
    per_table = sum(per[t] for t in done) / len(done)
    used = sum(per.values()) + float(identity_s)
    remaining = [str(t) for t in order if str(t) not in comp["tables"]]
    keep = len(remaining)
    while keep > 0 and used + per_table * keep > ceiling_h * 3600.0:
        keep -= 1
    return dict(used_h=used / 3600.0, per_table_h=per_table / 3600.0, projected_h=(used + per_table * len(remaining)) / 3600.0,
                keep=remaining[:keep], drop=remaining[keep:])


def gpu_others_mb() -> int:
    """Largest GPU memory (MB) held by another compute process (nvidia-smi); 0 if none or no GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    worst = 0
    for ln in out.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) == 3 and parts[0].isdigit() and int(parts[0]) != os.getpid() and "blender" not in parts[1].lower():
            try:
                worst = max(worst, int(float(parts[2])))
            except ValueError:
                pass
    return worst


def resource_guard(unit: str, device: str, gpu_check=gpu_others_mb, free_gb=None) -> None:
    """Memory class of the unit (roster.memory_limits; TFM units = item tfm_grid, trees = gbdt_lgb) and the launch floor; on the GPU no other
    compute process above GPU_OTHER_MAX_MB. Raises models.MemGuard(kind='free') -> exit 3, the wrapper waits and relaunches."""
    import models as M
    import roster as RO
    import run_main as RM
    item = "gbdt_lgb" if device == "cpu" and unit.startswith(("a3_", "w3t_", "seal")) else "tfm_grid"
    lim = RO.memory_limits(item, device)
    os.environ["C02_USS_CAP_GB"] = str(lim["cap_gb"])
    os.environ["C02_FREE_MIN_GB"] = str(lim["min_free_gb"])
    RM.launch_check(lim, free_gb)
    if device == "cuda" and gpu_check() > GPU_OTHER_MAX_MB:
        e = M.MemGuard("another GPU compute process holds more than 2 GB")
        e.kind = "free"
        raise e


def apply_cost_stop(prog: Path, cp: Path, comp: dict, tables, state: str, now=time.time, identity_s=None) -> dict | None:
    """B6: the cost stop before a table: dropped tables go to COMPLETE.json as dropped_cost (with a progress record each)."""
    plan = cost_plan(_progress(prog.parent), comp, tables, identity_gpu_s() if identity_s is None else identity_s)
    if plan is None or not plan["drop"]:
        return plan
    for d in plan["drop"]:
        comp["tables"][d] = dict(status="dropped_cost", code_state=state)
        write_progress(prog, dict(table=d, event="cost_stop", utc=_utc(now()), status="dropped_cost", code_state=state,
                                  gpu_h_used=round(plan["used_h"], 4), gpu_h_per_table=round(plan["per_table_h"], 4),
                                  gpu_h_projected=round(plan["projected_h"], 4)))
    _save_complete(cp, comp)
    log_line(prog.parent, f"cost stop: {len(plan['drop'])} tables dropped from the end of the rank order (dropped_cost)")
    return plan


def run(tables, unit_fn, run_dir, now=time.time, max_attempts=2, ready=None, guard=None, cost_stop: bool = False, identity_s=None) -> dict:
    """unit_fn(table, before_unit, after_unit) runs one table and returns its status string ('complete' or 'dropped_negative_control');
    the launcher never sees outcome values. Tables already in COMPLETE.json are skipped (resume). cost_stop (the C-3 run): the blind cost
    stop of 6.11 is applied before every table (B6). Every start record carries the RUN_CODE SHA-256 at this start (B7)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    check_resume_allowed(run_dir, ready)
    prog, cp = run_dir / "progress.jsonl", run_dir / "COMPLETE.json"
    comp = _complete(cp)
    state = code_state()
    code = SL.run_code_hashes()
    for t in tables:
        if cost_stop:
            apply_cost_stop(prog, cp, comp, tables, state, now, identity_s)
        if str(t) in comp["tables"]:
            continue
        prev, status = None, None
        for attempt in range(1, max_attempts + 1):
            t0 = now()
            write_progress(prog, dict(table=str(t), event="start", utc=_utc(t0), attempt=attempt, code_state=state, run_code_sha256=code))

            def before(u, device, t=t, attempt=attempt):
                if guard is not None:
                    guard(u, device)
                write_progress(prog, dict(table=str(t), unit=u, event="unit_start", utc=_utc(now()), attempt=attempt, code_state=state,
                                          device=device))

            def after(u, wall, t=t, attempt=attempt):
                write_progress(prog, dict(table=str(t), unit=u, event="unit_end", utc=_utc(now()), wall_s=round(float(wall), 3),
                                          complete=True, attempt=attempt, code_state=state))
            try:
                status = unit_fn(t, before, after)
            except R.Crash:
                raise
            except Exception as e:  # noqa: BLE001  (classified below)
                cls = R.classify_exception(e, prev)
                if cls == "free":
                    log_line(run_dir, f"table {t} free-RAM or GPU guard: exit 3, relaunch resumes")
                    raise Halt(3)
                if cls == "defect":
                    hp = write_halt(run_dir, e)
                    write_progress(prog, dict(table=str(t), event="halt", utc=_utc(now()), wall_s=round(now() - t0, 3), complete=False,
                                              attempt=attempt, code_state=state))
                    log_line(run_dir, f"table {t} defect {type(e).__name__}: halt {hp.name}; all tables stop (R-C2)")
                    raise Halt(4)
                prev = R.exc_signature(e)
                log_line(run_dir, f"table {t} attempt {attempt} {cls} {type(e).__name__}")
                if cls == "breach" or attempt == max_attempts:
                    status = "breached"
            t1 = now()
            write_progress(prog, dict(table=str(t), event="end", utc=_utc(t1), wall_s=round(t1 - t0, 3), complete=status == "complete",
                                      attempt=attempt, code_state=state, status=status))
            if status is not None:
                break
        comp["tables"][str(t)] = dict(status=status, code_state=state)
        _save_complete(cp, comp)
    return comp


# ------------------------------------------------------------------------------------------------ entry points
def _rel(p: Path) -> str:
    return Path(p).resolve().relative_to(Path(SL.ROOT).resolve()).as_posix()


def _pool_ids() -> set[str]:
    with open(Path(SL.ROOT) / "research/revamp/design/c3_eligibility_final.csv", encoding="utf-8", newline="") as f:
        return {r["id"] for r in csv.DictReader(f) if not r["removal_reason"].strip()}


def environment_ok(run_dir: Path, tfm_device: str) -> None:
    import run_main as RM
    bad = RM.check_environment()
    if bad:
        print("REFUSE exit=2: environment differs from analysis/revamp/main/requirements.lock: " + "; ".join(bad), file=sys.stderr)
        raise Halt(2)
    RM.check_device_lock(run_dir, tfm_device)


def drawn_run_set(ids: str = "", root: Path | None = None) -> list[str]:
    """(red-team B8) The run set in rank order from C3_DRAW_LOG.json, which must exist together with Codex's C3_DRAW_LOG_codex.json, byte
    for byte; `ids` (optional) is only a checked echo and must equal it. Exit 2 otherwise: no pool table is loaded or run before the draw."""
    c3 = Path(root or SL.ROOT) / C.C3_DIR
    a, b = c3 / C.DRAW_LOG, c3 / C.DRAW_LOG_CODEX
    if not a.is_file() or not b.is_file():
        print(f"REFUSE exit=2: {C.DRAW_LOG} and {C.DRAW_LOG_CODEX} are required (no pool table runs before the draw)", file=sys.stderr)
        raise Halt(2)
    if a.read_bytes() != b.read_bytes():
        print(f"REFUSE exit=2: {C.DRAW_LOG} and {C.DRAW_LOG_CODEX} differ", file=sys.stderr)
        raise Halt(2)
    run_set = [str(x) for x in json.loads(a.read_text(encoding="utf-8"))["run_set"]]
    given = [i.strip() for i in str(ids or "").split(",") if i.strip()]
    if given and given != run_set:
        print("REFUSE exit=2: --ids differs from the run set of C3_DRAW_LOG.json (order included)", file=sys.stderr)
        raise Halt(2)
    return run_set


def check_stage_a_rehash(root: Path | None = None) -> dict:
    """(red-team B7) At every production start: c3_draw.accept_rehash on C3_STAGE_A.sha256; any mismatch it does not accept (an
    amendment chain) and that C3_VOID_LOG.jsonl does not record exits 2."""
    import c3_draw as D
    root = Path(root or SL.ROOT)
    if not (root / C.MANIFEST_A).is_file():
        print(f"REFUSE exit=2: {C.MANIFEST_A} missing", file=sys.stderr)
        raise Halt(2)
    res = D.accept_rehash(C.MANIFEST_A, C.AMENDMENTS, C.LEDGER, root=root)
    bad = [m for m in res["mismatches"] if not D.void_recorded(m["path"], root=root)]
    if bad:
        print("REFUSE exit=2: stage-A file does not re-hash and is neither an accepted amendment nor recorded in C3_VOID_LOG.jsonl: "
              + "; ".join(f"{m['path']} ({m['reason']})" for m in bad), file=sys.stderr)
        raise Halt(2)
    return res


def main_run(ids: str, run_dir: str, signs: str, frames: str, S, load_only=False) -> int:
    """The C-3 run on the drawn tables in rank order (runs/C3-main): the run set of C3_DRAW_LOG.json only (B8), after the stage-A re-hash (B7),
    with the cost stop (B6)."""
    root = Path(SL.ROOT)
    try:
        order = drawn_run_set(ids, root)
        check_stage_a_rehash(root)
    except Halt as h:
        return int(h.code)
    rd = root / run_dir
    rd.mkdir(parents=True, exist_ok=True)
    environment_ok(rd, S.tfm_device)
    with open(root / signs, encoding="utf-8", newline="") as f:
        sign_rows = list(csv.DictReader(f))
    meta = R.c3_table_meta(root / frames, root)
    recs = {}
    for did in order:
        fp = rd / "features" / f"{did}.json"
        recs[did] = json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else R.load_only(did, R.load_c3_table(did, meta[did], rd),
                                                                                                  sign_rows, rd)
    if load_only:
        return 0
    comp = _complete(rd / "COMPLETE.json")
    for did in order:
        if not recs[did]["features"] and did not in comp["tables"]:
            comp["tables"][did] = dict(status="dropped_no_feature", code_state=code_state())
    _save_complete(rd / "COMPLETE.json", comp)

    def unit_fn(did, before, after):
        t = R.load_c3_table(did, meta[did], rd)
        return R.TableRun(did, t, R.feats_from_record(recs[did]), _rel(rd), S).run(before, after)
    try:
        run(order, unit_fn, rd, guard=resource_guard, cost_stop=True)
    except Halt as h:
        return int(h.code)
    return 0


def smoke(tid: str, run_dir: str, S, reps: int = 1, tfm_cpu_cap_gb: float | None = None) -> int:
    """Real-model smoke run on ONE non-C-3 main-study table under runs/C3-smoke/ (Section 7 step 1). Writes <run_dir>/smoke_output.json
    (canonical): settings, environment, per-unit wall time and device, sealed-file SHA-256 (not outcomes of C-3: the table is not a C-3
    table)."""
    root = Path(SL.ROOT)
    if str(tid) in _pool_ids():
        print(f"REFUSE exit=2: {tid} is a C-3 pool table", file=sys.stderr)
        return 2
    rd = root / run_dir
    if not _rel(rd).startswith("runs/C3-smoke"):
        print("REFUSE exit=2: smoke runs write only under runs/C3-smoke/", file=sys.stderr)
        return 2
    rd.mkdir(parents=True, exist_ok=True)
    import run_main as RM
    bad = RM.check_environment()
    t, signs = R.load_study_table(tid)
    rec = R.load_only(tid, t, signs, rd)
    times = []

    def unit_fn(did, before, after):
        def after2(u, wall):
            times.append(dict(unit=u, wall_s=round(float(wall), 3), device=R.TableRun.device_of(u, S.tfm_device)))
            after(u, wall)
        return R.TableRun(tid, t, R.feats_from_record(rec), _rel(rd), S).run(before, after2)

    def guard(u, device):
        """Smoke only: a TFM unit on the CPU holds its working memory on the host, so the CPU-class USS cap (2.5 GB) is replaced by
        tfm_cpu_cap_gb when given (recorded in smoke_output.json). The study run keeps the frozen caps."""
        resource_guard(u, device)
        if tfm_cpu_cap_gb and device == "cpu" and not u.startswith(("a3_", "w3t_", "seal")):
            os.environ["C02_USS_CAP_GB"] = str(float(tfm_cpu_cap_gb))
    comp = run([tid], unit_fn, rd, guard=guard)
    live, _ = SL._listing(SL.run_dir_of(_rel(rd) + "/x"))
    live = {k: v for k, v in live.items() if k.startswith(_rel(rd) + "/")}
    import platform
    out = dict(table=str(tid), is_c3_table=False, settings=dict(probe=S.probe, ngrid=S.ngrid, max_folds=S.max_folds, K=S.K,
               tfm_device=S.tfm_device, tfm_cpu_cap_gb=tfm_cpu_cap_gb), n_features=len(rec["features"]), n_rows=int(len(t["y"])), task=t["task"],
               status=comp["tables"][str(tid)]["status"], units=times, sealed={p: h for p, h in sorted(live.items())},
               environment=dict(python=platform.python_version(), lock_mismatches=bad, platform=platform.platform()))
    (rd / "smoke_output.json").write_bytes(R.canon(out))
    return 0

"""AM-13 (item 1): E4 predict-time multiple per repair (plan s3 line 143: "E4: predict-time multiple = (probe + repair time) / plain batch predict time per constrained
feature, per repair"; s4 "E4 reported for every repair; no threshold"). Stored results carry no timing, so this is a NEW CPU timing run. Nothing in engine.py, executors.py,
models.py or constants.py is changed: the base learners are refit with the frozen search protocol (executors.tfm_fit, models.gbdt_fit_fns, executors.student_fit), the deployed
repaired predictors are built by the very constructors run_repair_suite uses (engine.compose_additive_repair for A2, A5, A8a, A8b; engine.a15_predictor for A15a, A15b;
engine.a16_fit for A16a, A16b), and only their predict calls are timed.

    python run_e4_timing.py --out runs/C02-am13-e4 [--tables 1510,196] [--features first|all] [--batch 200] [--reps 3] [--reps-fast 11] [--dry-run]
    python run_e4_timing.py --out runs/C02-am13-e4 --summarise            (re-reads the per-table files, writes e4_timing.json, e4_multiples.csv, E4_TIMING.md)

DEFINITIONS (every number carries them).
  batch   = B probe rows of outer fold 0, seed 0 (engine.probe_rows(seed * 100 + fold, len(te), B)), B = min(128, rows of the fold's test part) by default (128 = models.BS, the TFM prediction chunk; 196, 982, 1480, 1510 have 61 to 114 test rows). WHY 128: on CPU a TabPFN
            call costs about one context pass per 128-row chunk (dry run 1510: 16 rows 1.0 s, 336 rows 3.2 s), so the multiple of a TFM repair is close to the ratio of chunk counts and
            depends on B; with B = 128 the plain call is exactly one full chunk (the least flattering, asymptotic multiple: about 21x for a 21-node repair, 51x for A15). The B = 200 probe
            rows of the study would give 2 chunks plain and 33 for A2 (16.5x); --batch changes it and every output carries B.
  plain   = one call of the unrepaired base predictor on the batch (A1 = TabPFN-3.5 n_estimators 2 for the TFM family; A3 = tuned LightGBM for the LightGBM family).
  repaired= one call of the deployed repaired predictor g(batch). g contains the probe (the base model evaluated on the repair's grid or reference points) and the repair
            (monotone fit, read-off, reshaping or offset) for ONE constrained feature (cols = [c], k = 1; the additive rule costs about 1 + 21 k base rows per row for k >= 2).
  multiple= median(time of g over reps) / median(time of plain over reps, measured before and after the repairs of the unit).
  Natives (A4 against A3) and the student (A22 against A3 and against A1) are timed the same way; they are reported as multiples of plain, not as repairs.
One-off costs (base refit, A16 proper-train refit and calibration, student refit, A15 reference draw) are recorded as setup seconds and never enter a multiple.
Per call the number of base-model rows evaluated is recorded (counting wrapper), so the probe count is data, not an assumption.
RESUMABLE: one file results/<table>__s<seed>__f<fold>.json per table; an existing file is skipped. CPU only: CUDA_VISIBLE_DEVICES=-1, torch.cuda must be unavailable, refuses to
start when free RAM < --min-free-gb (4.5) or free disk on the output drive < --min-disk-gb (20). A memory-guard exception in a cell (models.guard) is recorded as MEMCAP for that
cell, as in the study, and the other cells continue.

AM-14 (D0038, D0041): `--device {cpu,cuda}` (default cpu). With cpu every line of behaviour, the preflight and every output field is the AM-13 one (the CPU strata stay valid).
With cuda: the GPU is visible, torch.cuda must be available, TFM-family arms (A1, A2, A8a, A15a, A16a) are configured on cuda, LightGBM-family arms (A3, A4, A5, A8b, A15b, A16b, A22
student) stay on CPU (stated in every record), torch.cuda.synchronize() runs immediately before starting and before stopping every timed TFM call, every TFM predictor gets an untimed
full-batch warm-up call, --tfm-max-train defaults to no limit, a VRAM guard (nvidia-smi free memory >= --min-free-vram-gb, torch.cuda.set_per_process_memory_fraction) protects the driver,
a CUDA OOM is recorded as an error for that cell, and the run must hold the GPU lock (--lock-held-by NAME; the script only CHECKS the locks, it never writes them). The cuda run writes
to its own --out directory; a directory holding results of the other device is refused (GPU timings are never pooled with CPU timings, in the files or in the summary).
    python run_e4_timing.py --device cuda --out runs/C02-am14-e4-gpu --features first --stop-at 11:10 --lock-held-by PRP4-S28
"""
from __future__ import annotations

import os
import sys


def early_device(argv):
    """--device read from argv BEFORE torch can be imported (CUDA_VISIBLE_DEVICES must be set first). Anything but an explicit cuda is cpu."""
    for i, x in enumerate(argv):
        if x == "--device" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--device="):
            return x.split("=", 1)[1]
    return "cpu"


EARLY_DEVICE = early_device(sys.argv[1:])
if EARLY_DEVICE != "cuda":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                  # docs/cli-cheatsheet.md: "" does not hide the GPU from torch on Windows; -1 does
    os.environ.setdefault("C02_USS_CAP_GB", "3.5")             # CPU TabPFN on a 4200-row probe batch; breach = MEMCAP for the cell, never retried
else:
    os.environ.setdefault("C02_USS_CAP_GB", "6.0")             # AM-14: host-side cap with the TFM on cuda (weights and activations live in VRAM); breach = MEMCAP for the cell
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("C02_FREE_MIN_GB", "0.5")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MAIN = Path(os.environ.get("AM13_FROZEN_DIR", HERE if (HERE / "engine.py").is_file() else HERE.parents[3] / "analysis" / "revamp" / "main"))
for _p in (MAIN, HERE):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import constants as K  # noqa: E402

FORBIDDEN_NAMES = ("C02-main", "C02-am11", "C02-am11-overlay")
TFM_ARMS = ("A2", "A8a", "A15a", "A16a")
LGB_ARMS = ("A5", "A8b", "A15b", "A16b")
DEFAULT_ARMS = TFM_ARMS + LGB_ARMS + ("A4", "A22")
PLAIN_OF = {"A2": "A1", "A8a": "A1", "A15a": "A1", "A16a": "A1", "A5": "A3", "A8b": "A3", "A15b": "A3", "A16b": "A3", "A4": "A3", "A22": "A3"}
EXTRA_DENOM = {"A22": "A1"}     # A22 is also reported as a multiple of the TFM it replaces
KIND = {"A2": "pava", "A8a": "sort", "A5": "pava", "A8b": "sort"}
HEADLINE_B = 128           # models.BS; the headline batch (STAT_AM13_READING_S27 s3); cells with B < 128 are a separate stratum
DRIFT_FACTOR = 1.5         # reporting-quality flag (not a test): plain pre-series median vs post-series median differ by more than this factor
SUB_MS = 1e-3              # a plain median under 1 ms: ratio indicative only


class Counting:
    """Wraps a predictor; counts calls and rows evaluated (the probe count of a repaired predictor is data)."""

    def __init__(self, fn):
        self.fn, self.calls, self.rows = fn, 0, 0

    def __call__(self, X):
        self.calls += 1
        self.rows += len(X)
        return self.fn(X)

    def reset(self):
        self.calls = self.rows = 0


def median_time(fn, X, reps, counter=None, warm_rows=8, sync=None, warm_calls=1, info=None):
    """(times list, base rows per call, base calls per call) of `fn(X)`. `counter` = the Counting wrapper of the BASE model the call evaluates (None: fn itself is one).
    One tiny warm-up call on the first `warm_rows` rows (lazy initialisation), then `reps` timed calls.
    AM-14: `sync` (None on cpu: nothing changes) is called before and after every warm-up call and immediately before the clock starts and again before it stops (torch.cuda.synchronize on cuda);
    `warm_calls` untimed warm-up calls; `info` (dict, optional) receives the warm-up times separately (warmup_s, first-call load or compile is shown, never in the series) and UTC start/end."""
    base = counter if counter is not None else (fn if isinstance(fn, Counting) else None)
    if warm_rows:
        for _ in range(max(1, warm_calls)):
            if sync is not None:
                sync()
            tw = time.perf_counter()
            fn(X[:warm_rows])
            if sync is not None:
                sync()
            if info is not None:
                info.setdefault("warmup_s", []).append(time.perf_counter() - tw)
                info["warmup_rows"] = int(min(warm_rows, len(X)))
    if info is not None:
        info["utc_start"] = dt.datetime.now(dt.timezone.utc).isoformat()
    ts, rows, calls = [], None, None
    for _ in range(reps):
        if base is not None:
            base.reset()
        if sync is not None:
            sync()
        t = time.perf_counter()
        fn(X)
        if sync is not None:
            sync()
        ts.append(time.perf_counter() - t)
        if base is not None:
            rows, calls = base.rows, base.calls
    if info is not None:
        info["utc_end"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return ts, rows, calls


def multiple(t_arm, t_plain):
    """median(arm) / median(plain); NaN when either is empty."""
    if not len(t_arm) or not len(t_plain):
        return float("nan")
    return float(np.median(t_arm) / np.median(t_plain))


def cell_diagnostics(cl, plain, batch, headline=HEADLINE_B):
    """Reporting fields of one cell (R2 of STAT_AM13_READING_S27; no change in how times are measured). `plain` = rec['plain'][denominator] (times_s, optional times_post_s,
    t_median_s, base_rows_per_call) or None. drift = pre and post plain medians differ by more than DRIFT_FACTOR (flag, not a test); plain_sub_ms = plain median < 1 ms."""
    ts = cl["times_s"]
    d = dict(batch_below_headline=bool(batch < headline), repaired_min_s=float(min(ts)) if ts else None, repaired_max_s=float(max(ts)) if ts else None)
    if plain:
        pre = float(np.median(plain["times_s"]))
        post = float(np.median(plain["times_post_s"])) if plain.get("times_post_s") else None
        allp = list(plain["times_s"]) + list(plain.get("times_post_s", []))
        ratio = (post / pre) if (post is not None and pre > 0) else None
        d.update(plain_pre_median_s=pre, plain_post_median_s=post, plain_min_s=float(min(allp)), plain_max_s=float(max(allp)), drift_ratio=ratio,
                 drift=bool(ratio is not None and (ratio > DRIFT_FACTOR or ratio < 1.0 / DRIFT_FACTOR)), added_ms=float((cl["t_median_s"] - plain["t_median_s"]) * 1e3),
                 plain_sub_ms=bool(plain["t_median_s"] < SUB_MS),
                 row_ratio=(float(cl["base_rows_per_call"] / plain["base_rows_per_call"]) if cl.get("base_rows_per_call") and plain.get("base_rows_per_call") else None))
    return d


# ------------------------------------------------------------------------------------------------------------------ AM-14 helpers (cuda device, locks, deadline, atomic write)

CPU_TFM_MAX_TRAIN = 1200                       # AM-13 / D0038 default; the cuda run has no limit unless --tfm-max-train is given
LOCK_DIR = Path("C:/Users/Shlok/.claude/gpu-locks")
LOCK_MD = Path("C:/Users/Shlok/Downloads/DR Frontiers papers/shared/GPU_LOCK.md")
TFM_DEVICE_ARMS = TFM_ARMS                      # A2, A8a, A15a, A16a (and the plain A1) run on the selected device; every other arm is LightGBM-family and stays on CPU
RESULT_FILES = ("e4_timing.json", "run_meta.json", "e4_timing_gpu.json")
# AM-14 fixed table order for --device cuda (declared before any GPU outcome; STAT_AM14_GPU_READING_S28 ruling 3 and s9). RULE: alternate a table the CPU run could not time (n_train 2400, ascending
# table id; D0038 tfm_skipped) with a CPU-timed table (ascending n_train); UCI-304 (MEMCAP 9.1 GB on CPU, the highest memory and driver-crash risk) is last. WHY: a clock stop mid-run then leaves a mix
# of small and large tables (a size-ascending order would leave every large table unmeasured) and the CPU-skipped tables, the point of the GPU run, come early. Only the clock stops the run.
CUDA_TABLE_ORDER = ("1590", "982", "42192", "196", "46919", "1510", "46929", "1480", "46932", "1068", "46950", "44972", "1050", "UCI-304")
CUDA_ORDER_RULE = ("alternate a CPU-skipped table (n_train 2400, ascending id) with a CPU-timed table (ascending n_train: 982 241, 196 318, 1510 455, 1480 456, 1068 763, 44972 1087, 1050 1151); "
                   "UCI-304 last (largest memory, highest driver-crash risk); fixed before the run, stopped by the clock only")
ANCHOR_TABLE = "196"
MIN_REPS_CUDA, MIN_REPS_PLAIN_CUDA = 5, 11


class DeadlineStop(Exception):
    """Raised between arms when the next arm would end after --stop-at; the table in progress is discarded (never written part-way)."""


def result_device(rec):
    """Device of a stored record or meta file; AM-13 CPU files carry no device field and are cpu."""
    return (rec.get("device") if isinstance(rec, dict) else None) or "cpu"


def check_device_dir(out, device):
    """Refuse to write into or summarise a directory whose stored results have another device (GPU timings are never pooled with CPU timings)."""
    out = Path(out)
    files = sorted((out / "results").glob("*.json")) if (out / "results").is_dir() else []
    files += [out / f for f in RESULT_FILES if (out / f).is_file()]
    for sub in ("sessions", "anchors", "interrupted"):
        files += sorted((out / sub).glob("*.json")) if (out / sub).is_dir() else []
    for f in files:
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"refused: cannot read {f} to establish its device ({e!r})")
        d = result_device(rec)
        if d != device:
            raise SystemExit(f"refused: {f} holds device={d} results, this run is device={device}; CPU and GPU timings are never pooled (use a separate --out directory)")


def atomic_write(path, text):
    """Temp file in the same directory, flushed and fsynced, then os.replace: a reader or a resume never sees a partial result file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def parse_stop_at(txt, now=None):
    """'HH:MM' local time today -> datetime. A time already past is returned as is (the run then stops before its first table)."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", txt or "")
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise SystemExit(f"refused: --stop-at must be HH:MM (24 h local time), got {txt!r}")
    now = now or dt.datetime.now()
    return now.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)


def would_pass_deadline(now, deadline, last_duration_s):
    """True when starting a unit of work now, taking about last_duration_s (None = unknown, 0), would end after the deadline."""
    if deadline is None:
        return False
    return now + dt.timedelta(seconds=float(last_duration_s or 0.0)) > deadline


def nvsmi():
    """nvidia-smi snapshot: dict(name, driver, total_mb, free_mb, used_mb, procs=[(pid, used_mb or None)]). Raises on failure (callers refuse)."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30, check=True).stdout
    name, drv, tot, free, used = [x.strip() for x in q.strip().splitlines()[0].split(",")]
    procs = []
    try:
        pq = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        for line in pq.strip().splitlines():
            if line.strip():
                pid, mem = [x.strip() for x in line.split(",")[:2]]
                procs.append((pid, float(mem) if re.fullmatch(r"[\d.]+", mem) else None))
    except Exception:  # noqa: BLE001
        pass
    return dict(name=name, driver=drv, total_mb=float(tot), free_mb=float(free), used_mb=float(used), procs=procs)


def check_gpu_locks(holder=None, lock_dir=None, lock_md=None):
    """The script never writes a lock; it only checks. holder None: every lock must be free (no file in the lock dir, GPU_LOCK.md `holder: none`). holder NAME: GPU_LOCK.md must say
    `holder: NAME` (first word) AND at least one file in the lock dir must name NAME (whole token in the file stem or contents) AND no lock file may name only another holder."""
    lock_dir = Path(lock_dir) if lock_dir is not None else LOCK_DIR
    lock_md = Path(lock_md) if lock_md is not None else LOCK_MD
    files = sorted(f for f in lock_dir.iterdir() if f.is_file()) if lock_dir.is_dir() else []
    try:
        txt = lock_md.read_text(encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"refused: cannot read {lock_md} ({e!r})")
    m = re.search(r"^holder:[ \t]*(\S*)", txt, flags=re.M)
    if not m:
        raise SystemExit(f"refused: no `holder:` line in {lock_md}")
    md_holder = m.group(1).strip()
    named = {}
    for f in files:
        try:
            body = f.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            body = ""
        named[f.name] = (holder is not None) and bool(re.search(r"(?<![\w-])" + re.escape(holder) + r"(?![\w-])", f.stem + " " + body))     # whole-token match: PRP4-S2 does not name PRP4-S28
    if holder is None:
        if files:
            raise SystemExit(f"refused: GPU lock file(s) present in {lock_dir}: {[f.name for f in files]}")
        if md_holder.lower() != "none":
            raise SystemExit(f"refused: {lock_md} holder is {md_holder!r}, not none")
        return dict(lock_files=[], md_holder=md_holder, held_by=None)
    if md_holder != holder:
        raise SystemExit(f"refused: --lock-held-by {holder} but {lock_md} holder is {md_holder!r}")
    if not any(named.values()):
        raise SystemExit(f"refused: --lock-held-by {holder} but no lock file in {lock_dir} names it")
    other = [n for n, ok in named.items() if not ok]
    if other:
        raise SystemExit(f"refused: lock file(s) {other} in {lock_dir} are held by another holder")
    return dict(lock_files=sorted(named), md_holder=md_holder, held_by=holder)


def is_cuda_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in repr(e).lower()


def free_cuda():
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def cuda_sync():
    import torch
    torch.cuda.synchronize()


def gpu_info(snapshot=None):
    """GPU name, driver, VRAM, torch and CUDA versions for every cuda record."""
    snap = snapshot if snapshot is not None else nvsmi()
    d = dict(name=snap["name"], driver=snap["driver"], vram_total_gb=round(snap["total_mb"] / 1024, 2))
    try:
        import torch
        d.update(torch_version=torch.__version__, cuda_version=torch.version.cuda, cudnn=(torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None))
        if torch.cuda.is_available():
            d["torch_device_name"] = torch.cuda.get_device_name(0)
            d["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except Exception:  # noqa: BLE001
        pass
    return d


def own_pids():
    """This process and its children (a TFM helper process would otherwise count as a foreign GPU user)."""
    pids = {str(os.getpid())}
    try:
        import psutil
        pids |= {str(c.pid) for c in psutil.Process().children(recursive=True)}
    except Exception:  # noqa: BLE001
        pass
    return pids


def gpu_state():
    """nvidia-smi snapshot around a table: memory, utilisation, temperature, power, clocks, P-state, compute processes; `other_procs` = every compute process that is not this one
    (STAT_AM14 s4 (ii): any other-process compute use during the timing window = contended). Best effort: an unreadable field is None, never an exception."""
    snap = nvsmi()
    d = dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), mem_used_mb=snap["used_mb"], mem_free_mb=snap["free_mb"], procs=snap["procs"],
             other_procs=[(pid, m) for pid, m in snap["procs"] if str(pid) not in own_pids()])
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem,pstate", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        vals = [x.strip() for x in q.strip().splitlines()[0].split(",")]
        for k, v in zip(("util_pct", "temp_c", "power_w", "clock_sm_mhz", "clock_mem_mhz", "pstate"), vals):
            d[k] = v
    except Exception:  # noqa: BLE001
        pass
    return d


def tfm_model_device(fn):
    """Device the fitted TFM object reports at run time (TabPFN: devices_ / device_), read from the predictor's closure; None when it cannot be read.
    Used to ASSERT the device of a cuda cell from the model, not from the flag (STAT_AM14 ruling 5)."""
    fn = getattr(fn, "fn", fn)
    for c in (getattr(fn, "__closure__", None) or ()):
        try:
            m = c.cell_contents
        except ValueError:
            continue
        for attr in ("devices_", "device_"):
            v = getattr(m, attr, None)
            if v:
                v = v[0] if isinstance(v, (list, tuple)) else v
                return str(getattr(v, "type", v))
    return None


def session_environment():
    """Run-time environment of a cuda session (STAT_AM14 s9 per session): versions, threads, precision, plugged-in state."""
    d = dict(versions={}, python=sys.version.split()[0])
    try:
        from importlib.metadata import version
        for mod in ("numpy", "torch", "tabpfn", "lightgbm", "scikit-learn", "psutil"):
            try:
                d["versions"][mod] = version(mod)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        d.update(torch_threads=torch.get_num_threads(), tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
                 float32_matmul_precision=torch.get_float32_matmul_precision(), default_dtype=str(torch.get_default_dtype()))
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil
        b = psutil.sensors_battery()
        d["ac_plugged_in"] = None if b is None else bool(b.power_plugged)
    except Exception:  # noqa: BLE001
        d["ac_plugged_in"] = None
    return d


def code_md5s():
    import hashlib
    d = {}
    for f in (Path(__file__), MAIN / "engine.py", MAIN / "executors.py", MAIN / "models.py", MAIN / "constants.py"):
        try:
            d[f.name] = hashlib.md5(Path(f).read_bytes()).hexdigest()
        except Exception:  # noqa: BLE001
            d[f.name] = None
    return d


def arm_device(arm, device):
    return device if arm in TFM_DEVICE_ARMS else "cpu"


def hardware(device="cpu"):
    cpu = platform.processor()
    try:
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=30).stdout.strip() or cpu
    except Exception:  # noqa: BLE001
        pass
    import psutil
    d = dict(cpu=cpu, logical_cpus=os.cpu_count(), ram_total_gb=round(psutil.virtual_memory().total / 2 ** 30, 2), platform=platform.platform(), python=sys.version.split()[0],
             env={k: os.environ.get(k) for k in ("LOKY_MAX_CPU_COUNT", "C02_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "C02_USS_CAP_GB")})
    for mod in ("numpy", "torch", "tabpfn", "lightgbm", "xgboost", "scikit-learn"):
        try:
            from importlib.metadata import version
            d.setdefault("versions", {})[mod] = version(mod)
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch
        d["torch_threads"] = torch.get_num_threads()
        d["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        d["torch_cuda_available"] = None
    if device == "cuda":
        d["device"] = "cuda"
        d["tfm_family_device"] = "cuda"
        d["lgb_family_device"] = "cpu"
    return d


def preflight(out, min_free_gb, min_disk_gb, hw, device="cpu", min_free_vram_gb=4.0, lock_held_by=None, snapshot=None):
    import psutil
    if device == "cuda":
        if hw.get("torch_cuda_available") is not True:
            raise SystemExit("refused: --device cuda but torch.cuda.is_available() is not True")
        snap = snapshot if snapshot is not None else nvsmi()
        free_vram = snap["free_mb"] / 1024
        if free_vram < min_free_vram_gb:
            raise SystemExit(f"refused: free VRAM {free_vram:.2f} GB < --min-free-vram-gb {min_free_vram_gb} (nvidia-smi); the GPU is shared and its driver has crashed this machine")
        foreign = [(pid, m) for pid, m in snap.get("procs", []) if str(pid) not in own_pids()]
        if foreign:                                                  # RULE: any foreign compute process at the start refuses the session (a small persistent one would mark every table contended)
            raise SystemExit(f"refused: another process is using the GPU ({foreign}); stop it or ask the orchestrator first. Within a session a process that appears later marks that table contended")
        locks = check_gpu_locks(lock_held_by)
    elif hw.get("torch_cuda_available") is not False:
        raise SystemExit("refused: torch sees a CUDA device, or its CUDA state could not be read; this run is CPU only")
    free = psutil.virtual_memory().available / 2 ** 30
    if free < min_free_gb:
        raise SystemExit(f"refused: free RAM {free:.2f} GB < {min_free_gb} GB")
    Path(out).mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(out).free / 2 ** 30
    if disk < min_disk_gb:
        raise SystemExit(f"refused: free disk {disk:.1f} GB < {min_disk_gb} GB")
    pf = dict(free_ram_gb=round(free, 2), free_disk_gb=round(disk, 1), cpu_percent_at_start=psutil.cpu_percent(interval=1.0))
    if device == "cuda":
        pf.update(free_vram_gb=round(free_vram, 2), gpu_lock=locks, gpu_procs_at_start=snap.get("procs", []))
    return pf


def check_out(out):
    out = Path(out).resolve()
    for parent in [out] + list(out.parents):
        if parent.name in FORBIDDEN_NAMES:
            raise SystemExit(f"refused: --out {out} is inside {parent.name}")
    return out


def find_labels(table, seed, fold, dirs):
    for d in dirs:
        p = Path(d) / "labels" / f"{table}__s{seed}__f{fold}.npz"
        if p.is_file():
            return p
    return None


def a16_build(fit_fn, Xtr, ytr, cols, signs, seed, f, alpha, fit_cal=None):
    """The A16 deployed predictor, built as engine.run_repair_suite builds it (70/30 split with the same RandomState, proper-train fit, a16_fit)."""
    import engine as EN
    ncal = int(round(K.A16_CAL_FRACTION * len(Xtr)))
    rs = np.random.RandomState(seed * 100 + f + 7)
    perm = rs.permutation(len(Xtr))
    cal_i, prop_i = perm[:ncal], perm[ncal:]
    pp = Counting((fit_cal or fit_fn)(Xtr[prop_i], ytr[prop_i]))
    g, ws = EN.a16_fit(pp, Xtr[cal_i], Xtr[prop_i], cols, signs, alpha, seed * 100 + f)
    return g, pp


def repaired(arm, predict, Xtr, cat, cols, signs, task, seed, f):
    """Deployed predictor of a node or A15 arm (k = len(cols))."""
    import engine as EN
    if arm in KIND:
        return EN.compose_additive_repair(predict, Xtr, cat, cols, signs, KIND[arm], clip=(task == "clf"))
    if arm in ("A15a", "A15b"):
        return EN.a15_predictor(predict, Xtr, cols, signs, seed * 100 + f)
    raise KeyError(arm)


def assert_device(counter, info):
    """(device, source) asserted at run time. Model object read when possible (source `model`); otherwise CUDA allocation above the resident baseline during the timed calls
    (source `cuda_allocation_above_baseline`; a bare peak > 0 is NOT used: the resident weights make it always true)."""
    md = tfm_model_device(counter) if counter is not None else None
    if md is not None:
        return md, "model"
    return ("cuda" if info.get("alloc_above_baseline") else "unknown"), "cuda_allocation_above_baseline"


def tfm_param_device(fn):
    """One-time health check: device of the first parameter of the fitted TabPFN network (module found via the predictor closure; attributes model_ / models_). None when not found."""
    fn = getattr(fn, "fn", fn)
    for c in (getattr(fn, "__closure__", None) or ()):
        try:
            m = c.cell_contents
        except ValueError:
            continue
        for attr in ("model_", "models_"):
            obj = getattr(m, attr, None)
            obj = obj[0] if isinstance(obj, (list, tuple)) and obj else obj
            if obj is not None and hasattr(obj, "parameters"):
                try:
                    return str(next(iter(obj.parameters())).device)
                except StopIteration:
                    return None
    return None


def time_table(table_id, cfg, sign_rows, a, hw):
    """All timings of one table (seed a.seed, fold a.fold). Returns the unit record."""
    import executors as EX
    import models as M
    import roster as RO
    from data_loader import load_table
    from engine import probe_rows
    t00 = time.time()
    cuda = getattr(a, "device", "cpu") == "cuda"
    tier = "A"
    tb = load_table(cfg, table_id, a.seed, after_freeze=True, root=a.root)
    unit = RO.Unit(table_id, tier, "", a.seed, "e4_timing")
    stage = Path(a.out) / "labels_in" / table_id
    ctx = EX.build_ctx(unit, tb, sign_rows, "cuda" if cuda else "cpu", probe=a.batch, opts=dict(K=K.K_CONFIGS, max_folds=a.fold + 1), out_dir=stage)
    M.configure(seed=a.seed, device=("cuda" if cuda else "cpu"), fast=False)    # LightGBM-family fits do not read the device (models.py): they stay on CPU
    tr, te = ctx.folds[a.fold]
    Xtr, ytr, Xte = ctx.X[tr], ctx.y[tr], ctx.X[te]
    pi = probe_rows(a.seed * 100 + a.fold, len(te), a.batch)
    Xp = Xte[pi]
    feats = ctx.feats[:K.MAX_CONSTRAINED_FEATURES]
    use = feats if a.features == "all" else feats[:1]
    print(f"table {table_id}: task={ctx.task} n_train={len(tr)} batch B={len(Xp)} (requested {a.batch}; headline {HEADLINE_B}{'' if len(Xp) >= HEADLINE_B else '; B < headline: separate stratum'}) timed features={[f[0] for f in use]}", flush=True)
    rec = dict(table=table_id, seed=a.seed, fold=a.fold, task=ctx.task, n_train=int(len(tr)), batch=int(len(Xp)), batch_requested=int(a.batch), n_features=int(ctx.X.shape[1]), k_constrained=len(feats),
               features=[f[0] for f in feats], timed_features=[f[0] for f in use], reps=a.reps, reps_fast=a.reps_fast, reps_plain=a.reps_plain, tfm_max_train=a.tfm_max_train, cells=[], setup_s={}, errors={})
    last_arm = [None, time.time()]
    a.current_rec = rec                                          # main() writes a partial table to interrupted/ (never results/) on a deadline or an interrupt
    if cuda:
        import torch
        torch.cuda.reset_peak_memory_stats()
        rec.update(device="cuda", tfm_family_device="cuda", lgb_family_device="cpu", gpu=hw.get("gpu"), session_id=getattr(a, "session_id", None), order_index=getattr(a, "order_index", None),
                   table_order_rule=CUDA_ORDER_RULE, failed_cells=[], gpu_before=gpu_state(), interrupted=None,
                   lgb_family="not run on cuda (STAT_AM14 ruling 6): the AM-13 CPU values are the only citable LightGBM-family E4 numbers")

    gate_calls = [0]
    table_peak = [0.0]

    def arm_gate():
        """Before every arm: if now + (the longest arm of this table so far, plus the end-anchor reserve) would pass --stop-at, stop (the table in progress goes to interrupted/).
        The first arm has no estimate (0); the table-level check in main() uses the previous table's duration."""
        now = time.time()
        if gate_calls[0] > 0:
            last_arm[0] = max(last_arm[0] or 0.0, now - last_arm[1])
        gate_calls[0] += 1
        last_arm[1] = now
        est = (last_arm[0] or 0.0) + (getattr(a, "anchor_reserve_s", 0.0) or 0.0)
        if getattr(a, "deadline", None) is not None and would_pass_deadline(dt.datetime.now(), a.deadline, est):
            raise DeadlineStop(f"{table_id}: next arm would end after --stop-at")

    def meas(fn, X, reps, counter, tfm):
        """AM-13 call on cpu (and for every non-TFM call); on cuda, a TFM call gets full-batch warm-ups, synchronize around every call, peak memory reset per call."""
        meas.last = {}
        if not (cuda and tfm):
            return median_time(fn, X, reps, counter=counter)
        import torch
        info = {}
        info["baseline_gpu_mem_gb"] = float(torch.cuda.memory_allocated() / 2 ** 30)        # resident bytes (TabPFN weights, context) just before the reset
        torch.cuda.reset_peak_memory_stats()
        out = median_time(fn, X, reps, counter=counter, warm_rows=len(X), sync=cuda_sync, warm_calls=2, info=info)
        info["peak_gpu_mem_gb"] = float(torch.cuda.max_memory_allocated() / 2 ** 30)       # peak allocated in this cell's warm-up and timed calls
        info["alloc_above_baseline"] = bool(info["peak_gpu_mem_gb"] > info["baseline_gpu_mem_gb"])
        table_peak[0] = max(table_peak[0], info["peak_gpu_mem_gb"])
        meas.last = info
        return out

    def guarded(label, fn):
        try:
            return fn()
        except (KeyboardInterrupt, DeadlineStop):
            raise
        except Exception as e:  # noqa: BLE001
            if cuda and is_cuda_oom(e):
                rec["errors"][label] = f"CUDA_OOM {str(e)[:250]}"
                rec["failed_cells"].append(dict(label=label, cell_status="oom", error_class="CUDA_OOM", message=str(e)[:250]))
                free_cuda()                                     # no fallback to a smaller B, no retry, no CPU fallback (STAT_AM14 ruling 5)
            elif getattr(e, "kind", None) in ("cap", "free"):
                rec["errors"][label] = f"MEMCAP {e}"
                if cuda:
                    rec["failed_cells"].append(dict(label=label, cell_status="error", error_class="MEMCAP", message=str(e)[:250]))
            else:
                rec["errors"][label] = repr(e)[:300]
                if cuda:
                    rec["failed_cells"].append(dict(label=label, cell_status="error", error_class=type(e).__name__, message=repr(e)[:250]))
                    if "cuda" in repr(e).lower():
                        free_cuda()
            return None

    def cell(arm, feature, fn, X, reps, denom_key, extra=None, counter=None):
        out = guarded(f"{arm}:{feature}", lambda: meas(fn, X, reps, counter, arm in TFM_ARMS))
        if out is None:
            return
        ts, rows, calls = out
        cl = dict(arm=arm, feature=feature, times_s=ts, t_median_s=float(np.median(ts)), base_rows_per_call=rows, base_calls_per_call=calls, denominator=denom_key, **(extra or {}))
        if cuda:
            dev, src = assert_device(counter, meas.last)
            cl.update(meas.last, device_asserted=dev, device_assertion_source=src,
                      device_name=(hw.get("gpu") or {}).get("name"), arm_device=arm_device(arm, "cuda"), reps=int(reps), session_id=getattr(a, "session_id", None), order_index=getattr(a, "order_index", None))
        rec["cells"].append(cl)

    plains = {}
    # --- TFM family -------------------------------------------------------------------------------------------------
    need_tfm = any(x in a.arms for x in TFM_ARMS) and (a.tfm_max_train is None or len(tr) <= a.tfm_max_train)
    if any(x in a.arms for x in TFM_ARMS) and not need_tfm:
        rec["tfm_skipped"] = f"n_train {len(tr)} > --tfm-max-train {a.tfm_max_train}: CPU TabPFN memory (pre-declared scope, not a failure)"
    tfm_pred = None
    if need_tfm:
        t0 = time.perf_counter()
        st = {}
        raw = guarded("fit_A1", lambda: EX.tfm_fit("tabpfn", ctx.task, 2, a.seed, st)(Xtr, ytr))
        rec["setup_s"]["fit_A1"] = time.perf_counter() - t0
        rec["n_estimators_resolved"] = st.get("n_estimators_resolved")
        if raw is not None:
            tfm_pred = Counting(raw)
            o = guarded("plain_A1", lambda: meas(tfm_pred, Xp, a.reps_plain, None, True))
            if o is None:
                tfm_pred = None
            else:
                plains["A1"] = dict(times_s=o[0], base_rows_per_call=o[1])
                if cuda:
                    dev, src = assert_device(tfm_pred, meas.last)
                    plains["A1"].update(meas.last, device_asserted=dev, device_assertion_source=src)
                    if getattr(a, "param_device", None) is None:                  # one-time real-object check at the first table of the session (health; written to the session file)
                        a.param_device = dict(table=table_id, parameter_device=tfm_param_device(tfm_pred), model_device=tfm_model_device(tfm_pred))
                        print("param device check: " + json.dumps(a.param_device), flush=True)
    # --- LightGBM family ---------------------------------------------------------------------------------------------
    lgb_pred, lgb_fit_cal = None, None
    need_lgb = any(x in a.arms for x in LGB_ARMS + ("A4", "A22"))
    if need_lgb:
        fit3, fit_cal, state = M.gbdt_fit_fns("lgb", ctx.task, None, ctx.K)
        t0 = time.perf_counter()
        raw = guarded("fit_A3", lambda: fit3(Xtr, ytr))
        rec["setup_s"]["fit_A3"] = time.perf_counter() - t0
        if raw is not None:
            lgb_pred, lgb_fit_cal = Counting(raw), fit_cal
            o = guarded("plain_A3", lambda: median_time(lgb_pred, Xp, a.reps_fast))
            if o is None:
                lgb_pred = None
            else:
                plains["A3"] = dict(times_s=o[0], base_rows_per_call=o[1])
    # --- repairs, one constrained feature at a time ------------------------------------------------------------------
    for name, c, s in use:
        for arm in a.arms:
            arm_gate()
            if arm in TFM_ARMS and tfm_pred is not None:
                pred, reps, fam = tfm_pred, a.reps, "A1"
            elif arm in LGB_ARMS and lgb_pred is not None:
                pred, reps, fam = lgb_pred, a.reps_fast, "A3"
            else:
                continue
            if arm in ("A16a", "A16b"):
                if arm == "A16a":
                    fit = lambda X_, y_: EX.tfm_fit("tabpfn", ctx.task, 2, a.seed)(X_, y_)  # noqa: E731
                    fc = None
                else:
                    fit, fc = (lambda X_, y_: lgb_fit_cal(X_, y_)), None  # noqa: E731
                t0 = time.perf_counter()
                built = guarded(f"{arm}:{name}:setup", lambda: a16_build(fit, Xtr, ytr, [c], [s], a.seed, a.fold, 0.05, fc))
                rec["setup_s"][f"{arm}:{name}"] = time.perf_counter() - t0
                if built is None:
                    continue
                g, pp = built
                cell(arm, name, g, Xp, reps, fam, extra=dict(alpha=0.05, note="alpha 0.01 uses the same predict-time code path (offset widths only)"), counter=pp)
                continue
            g = repaired(arm, pred, Xtr, ctx.cat, [c], [s], ctx.task, a.seed, a.fold)
            cell(arm, name, g, Xp, reps, fam, counter=pred)
    # --- native A4 (monotone LightGBM) and student A22 ---------------------------------------------------------------
    if "A4" in a.arms and lgb_pred is not None:
        mono = list(ctx.mono)
        fit4 = M.gbdt_fit_fns("lgb", ctx.task, mono, ctx.K)[0]
        t0 = time.perf_counter()
        r4 = guarded("fit_A4", lambda: fit4(Xtr, ytr))
        rec["setup_s"]["fit_A4"] = time.perf_counter() - t0
        if r4 is not None:
            cell("A4", "all_constrained", Counting(r4), Xp, a.reps_fast, "A3")
    if "A22" in a.arms:
        lab = find_labels(table_id, a.seed, a.fold, a.labels_dirs)
        if lab is None:
            rec["errors"]["A22"] = "TabPFN teacher labels file not found in --labels-dirs"
        else:
            (stage / "labels").mkdir(parents=True, exist_ok=True)
            shutil.copy2(lab, stage / "labels" / lab.name)
            rec["a22_labels_from"] = str(lab)
            fitS = EX.student_fit(ctx, "A22")
            t0 = time.perf_counter()
            rs_ = guarded("fit_A22", lambda: fitS(Xtr, ytr, fold=a.fold, tr=tr))
            rec["setup_s"]["fit_A22"] = time.perf_counter() - t0
            if rs_ is not None:
                cell("A22", "all_constrained", Counting(rs_), Xp, a.reps_fast, "A3", extra=dict(also_vs="A1"))
    # --- the plain denominator again after the repairs (drift) ---------------------------------------------------------
    for key, pred, reps in (("A1", tfm_pred, a.reps_plain), ("A3", lgb_pred, a.reps_fast)):
        if pred is not None and key in plains:
            o = guarded(f"plain_{key}_post", lambda: meas(pred, Xp, reps, None, key == "A1"))
            if o is not None:
                plains[key]["times_post_s"] = o[0]
                if cuda and key == "A1":
                    plains[key]["post_info"] = dict(meas.last)
                    dev, src = assert_device(pred, meas.last)
                    plains[key]["post_device_asserted"], plains[key]["post_device_assertion_source"] = dev, src
    rec["plain"] = {k: dict(v, t_median_s=float(np.median(v["times_s"] + v.get("times_post_s", [])))) for k, v in plains.items()}
    for cl in rec["cells"]:
        pl = rec["plain"].get(cl["denominator"])
        cl["multiple"] = float(cl["t_median_s"] / pl["t_median_s"]) if pl else float("nan")
        if cl.get("also_vs") and cl["also_vs"] in rec["plain"]:
            cl["multiple_vs_" + cl["also_vs"]] = float(cl["t_median_s"] / rec["plain"][cl["also_vs"]]["t_median_s"])
        cl.update(cell_diagnostics(cl, pl, rec["batch"]))
    if cuda:
        after = gpu_state()
        rec["gpu_after"] = after
        rec["contended"] = bool(rec["gpu_before"].get("other_procs") or after.get("other_procs"))
        rec["gpu_peak_mem_gb_table"] = float(table_peak[0])                       # max over every TFM series of the table (plain pre, arms, plain post)
        p1 = rec["plain"].get("A1")
        rec["plain_device_ok"] = bool(p1 and p1.get("device_asserted") == "cuda" and p1.get("post_device_asserted", p1.get("device_asserted")) == "cuda") if p1 else None
        for cl in rec["cells"]:
            cl["cell_status"] = "error" if (cl.get("device_asserted") != "cuda" or rec["plain_device_ok"] is False) else ("contended" if rec["contended"] else "ok")
            if cl["cell_status"] == "error":
                cl["error_class"], cl["message"] = "device_assertion", f"device asserted at run time: arm {cl.get('device_asserted')!r}, plain A1 ok={rec['plain_device_ok']}, expected cuda (never enters the GPU stratum)"
        rec["cell_status_counts"] = {k: sum(1 for c in rec["cells"] if c["cell_status"] == k) for k in ("ok", "contended", "error")}
        rec["cell_status_counts"]["oom"] = sum(1 for f in rec["failed_cells"] if f["cell_status"] == "oom")
        rec["cell_status_counts"]["failed_other"] = sum(1 for f in rec["failed_cells"] if f["cell_status"] != "oom")
    rec["wall_s"] = time.time() - t00
    return rec


def _stats(v):
    v = [x for x in v if x == x]
    if not v:
        return None
    return dict(n=len(v), median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))


def _read_dir(d):
    d = Path(d)
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.is_dir() else []


ENV_FIELDS = ("gpu_name", "driver", "torch", "cuda", "tabpfn", "lightgbm", "tf32_matmul", "tf32_cudnn", "float32_matmul_precision", "default_dtype", "code_md5", "ac_plugged_in")


def _env_signature(meta):
    gpu, env = meta.get("hardware", {}).get("gpu", {}) or {}, meta.get("environment", {}) or {}
    return dict(gpu_name=gpu.get("name"), driver=gpu.get("driver"), torch=gpu.get("torch_version"), cuda=gpu.get("cuda_version"), tabpfn=env.get("versions", {}).get("tabpfn"),
                lightgbm=env.get("versions", {}).get("lightgbm"), tf32_matmul=env.get("tf32_matmul"), tf32_cudnn=env.get("tf32_cudnn"), float32_matmul_precision=env.get("float32_matmul_precision"),
                default_dtype=env.get("default_dtype"), code_md5=json.dumps(meta.get("code_md5"), sort_keys=True), ac_plugged_in=env.get("ac_plugged_in"))


def summarise_cuda(out, units, cpu_reference=None):
    """GPU-stratum summary (STAT_AM14_GPU_READING_S28 s3, s4, s9). TFM-family arms only, never pooled with CPU, written to e4_timing_gpu.json, e4_multiples_gpu.csv, E4_TIMING_GPU.md.
    Complete table = all four TFM arms with a valid (status ok) cell and plain pre AND post. Medians use complete tables only, drift cells excluded and listed."""
    out = Path(out)
    metas = _read_dir(out / "sessions")
    anchors = _read_dir(out / "anchors")
    interrupted = [u.get("table") for u in _read_dir(out / "interrupted")]
    sigs = {m["session_id"]: _env_signature(m) for m in metas if m.get("session_id")}
    differs = sorted({k for sg in sigs.values() for k in ENV_FIELDS if len({json.dumps(x[k], default=str) for x in sigs.values()}) > 1})
    env_agrees = not differs
    rows, tinfo, absolute = [], {}, {}
    for u in units:
        sid = u.get("session_id")
        ok_arms = {c["arm"] for c in u["cells"] if c.get("cell_status") == "ok"}
        pl = u["plain"].get("A1", {})
        complete = bool(set(TFM_ARMS) <= ok_arms and pl.get("times_s") and pl.get("times_post_s") and u.get("plain_device_ok") is True)
        tinfo[u["table"]] = dict(task=u["task"], n_train=u["n_train"], batch=u["batch"], stratum=("B>=128" if u["batch"] >= HEADLINE_B else "B<128"), session_id=sid, order_index=u.get("order_index"),
                                 complete=complete, arms_ok=sorted(ok_arms), contended=u.get("contended"), plain_device_ok=u.get("plain_device_ok"),
                                 short_denominator=bool(pl.get("t_median_s") is not None and pl["t_median_s"] < 0.05), failed=[f"{f['label']}:{f['cell_status']}" for f in u.get("failed_cells", [])],
                                 plain_pre_median_s=(float(np.median(pl["times_s"])) if pl.get("times_s") else None), plain_post_median_s=(float(np.median(pl["times_post_s"])) if pl.get("times_post_s") else None),
                                 plain_t_median_s=pl.get("t_median_s"), peak_gpu_mem_gb=u.get("gpu_peak_mem_gb_table"), tfm_skipped=u.get("tfm_skipped"), n_train_above_cpu_limit=bool(u["n_train"] > CPU_TFM_MAX_TRAIN))
        for cl in u["cells"]:
            rows.append(dict(table=u["table"], task=u["task"], arm=cl["arm"], feature=cl["feature"], device=cl.get("device_asserted"), device_name=cl.get("device_name"), arm_device=cl.get("arm_device"),
                             session_id=sid, order_index=u.get("order_index"), cell_status=cl.get("cell_status"), complete_table=complete, multiple=cl["multiple"], t_median_s=cl["t_median_s"],
                             plain_t_median_s=pl.get("t_median_s"), plain_pre_median_s=cl.get("plain_pre_median_s"), plain_post_median_s=cl.get("plain_post_median_s"), drift_ratio=cl.get("drift_ratio"),
                             drift=bool(cl.get("drift", False)), batch=u["batch"], n_train=u["n_train"], stratum=tinfo[u["table"]]["stratum"], row_ratio=cl.get("row_ratio"), added_ms=cl.get("added_ms"),
                             base_rows_per_call=cl["base_rows_per_call"], reps=cl.get("reps"), per_rep_times_s=json.dumps(cl["times_s"]), warmup_s=json.dumps(cl.get("warmup_s")), plain_per_rep_times_s=json.dumps(pl.get("times_s")),
                             plain_post_per_rep_times_s=json.dumps(pl.get("times_post_s")), utc_start=cl.get("utc_start"), utc_end=cl.get("utc_end"), peak_gpu_mem_gb=cl.get("peak_gpu_mem_gb"),
                             baseline_gpu_mem_gb=cl.get("baseline_gpu_mem_gb"), device_assertion_source=cl.get("device_assertion_source"), alloc_above_baseline=cl.get("alloc_above_baseline"),
                             plain_device_ok=u.get("plain_device_ok"), short_denominator=tinfo[u["table"]]["short_denominator"], contended=u.get("contended"), multiple_vs_A1=""))     # empty by rule: LightGBM-family arms are not run on cuda and no mixed-device ratio is reported
        ab = absolute.setdefault(sid, {})
        for cl in u["cells"]:
            ab.setdefault(cl["arm"], []).append(cl["t_median_s"])
        if pl.get("t_median_s") is not None:
            ab.setdefault("A1_plain", []).append(pl["t_median_s"])
    key_of = (lambda r: (r["arm"], r["stratum"], "all")) if env_agrees else (lambda r: (r["arm"], r["stratum"], r["session_id"]))
    groups = {}
    for r in rows:
        if r["cell_status"] == "ok" and r["complete_table"]:
            groups.setdefault(key_of(r), []).append(r)
    strata = {}
    for (arm, st, sess), rr in sorted(groups.items(), key=lambda kv: str(kv[0])):
        used = [r for r in rr if not r["drift"]]
        strata[f"{arm}|{st}|{sess}"] = dict(arm=arm, stratum=st, session=sess, denominator="A1 (same device, same table, same session)", n_cells=len(rr), n_used=len(used), n_drift=len(rr) - len(used),
                                            drift_tables=[r["table"] for r in rr if r["drift"]], multiple=(_stats([r["multiple"] for r in used]) if len(used) >= 3 else None),
                                            multiple_note=("n used < 3: no median or range (STAT_AM14 ruling 1); cells listed in cell_multiples" if len(used) < 3 else ""),
                                            cell_multiples={r["table"]: r["multiple"] for r in used}, tables=[r["table"] for r in rr],
                                            n_above_10x=sum(1 for r in used if r["multiple"] > 10), added_ms=(_stats([r["added_ms"] for r in used if r["added_ms"] is not None]) if len(used) >= 3 else None),
                                            peak_gpu_mem_gb_max=max([r["peak_gpu_mem_gb"] or 0 for r in rr]))
    complete = sorted(t for t, i in tinfo.items() if i["complete"])
    partial = sorted(t for t, i in tinfo.items() if not i["complete"])
    n_b128 = sum(1 for t in complete if tinfo[t]["stratum"] == "B>=128")
    cov_by_session = {}
    for sid_ in sorted({i["session_id"] for i in tinfo.values()}, key=str):
        ct = [t for t in complete if tinfo[t]["session_id"] == sid_]
        cov_by_session[str(sid_)] = dict(n_complete=len(ct), n_complete_B128=sum(1 for t in ct if tinfo[t]["stratum"] == "B>=128"), tables=ct)
    if env_agrees:
        cov_n, cov_b = len(complete), n_b128
        cov_basis = "all sessions pooled (environment fields agree)"
    else:                                                          # ruling 4: the larger session alone
        big = max(cov_by_session.values(), key=lambda v: (v["n_complete"], v["n_complete_B128"]), default=dict(n_complete=0, n_complete_B128=0))
        cov_n, cov_b = big["n_complete"], big["n_complete_B128"]
        cov_basis = "the larger session alone (environment fields differ: " + ", ".join(differs) + ")"
    src_counts = {}
    for r in rows:
        src_counts.setdefault(r["arm"], {}).setdefault(str(r["device_assertion_source"]), 0)
        src_counts[r["arm"]][str(r["device_assertion_source"])] += 1
    not_run = [t for t in CUDA_TABLE_ORDER if t not in tinfo]
    cpu_skipped = None
    if cpu_reference and Path(cpu_reference, "e4_timing.json").is_file():
        cpu_skipped = sorted(json.loads(Path(cpu_reference, "e4_timing.json").read_text(encoding="utf-8")).get("tfm_skipped", {}))
    if cpu_skipped is None:
        cpu_skipped = sorted(t for t, i in tinfo.items() if i["n_train_above_cpu_limit"])
    covered = [t for t in cpu_skipped if t in tinfo and tinfo[t]["arms_ok"]]
    status_counts = {}
    for r in rows:
        status_counts[r["cell_status"]] = status_counts.get(r["cell_status"], 0) + 1
    failed = [dict(table=u["table"], **f) for u in units for f in u.get("failed_cells", [])]
    anchor_out, anchor_flags = [], []
    for sid in sorted({x.get("session_id") for x in anchors}):
        st = next((x for x in anchors if x.get("session_id") == sid and x.get("which") == "start"), None)
        en = next((x for x in anchors if x.get("session_id") == sid and x.get("which") == "end"), None)
        r_ = None
        if st and en and st.get("plain_median_s") and en.get("plain_median_s"):
            r_ = en["plain_median_s"] / st["plain_median_s"]
            if r_ > DRIFT_FACTOR or r_ < 1 / DRIFT_FACTOR:
                anchor_flags.append(f"{sid}: end/start anchor plain ratio {r_:.2f} outside 1/{DRIFT_FACTOR} to {DRIFT_FACTOR}: device state differs within the session")
        anchor_out.append(dict(session_id=sid, start=st, end=en, end_over_start=r_, note=("no end anchor" if st and not en else "")))
    starts = [x for x in anchors if x.get("which") == "start" and x.get("plain_median_s")]
    if len(starts) > 1:
        lo, hi = min(x["plain_median_s"] for x in starts), max(x["plain_median_s"] for x in starts)
        if hi / lo > DRIFT_FACTOR:
            anchor_flags.append(f"start anchors differ across sessions by {hi / lo:.2f}x: device state differs; absolute times are NOT pooled across sessions")
    res = dict(device="cuda", gpu=(units[0].get("gpu") if units else None), n_tables=len(units), complete_tables=complete, partial_tables=partial, interrupted_tables=interrupted, not_run_tables=not_run,
               n_complete=len(complete), n_complete_B128=n_b128, citable_by_ruling3=bool(cov_n >= 7 and cov_b >= 3), coverage_basis=cov_basis, coverage_by_session=cov_by_session, coverage_counts_used=dict(n_complete=cov_n, n_complete_B128=cov_b),
               device_source_counts_by_arm=src_counts, coverage_rule="cite the GPU stratum only with >= 7 of 14 tables complete and >= 3 complete at B = 128",
               table_order=list(CUDA_TABLE_ORDER), table_order_rule=CUDA_ORDER_RULE, summary_strata=strata, table_info=tinfo, cells=rows, cell_status_counts=status_counts, failed_cells=failed,
               cpu_skipped_tables_now_covered=covered, cpu_skipped_reference=cpu_skipped, sessions=metas, environment_agrees_across_sessions=env_agrees, environment_fields_that_differ=differs,
               anchors=anchor_out, anchor_flags=anchor_flags, absolute_median_s_by_session={k: {a_: float(np.median(v)) for a_, v in d.items()} for k, d in absolute.items()},
               lgb_family="not run on cuda; AM-13 CPU values are the only citable LightGBM-family E4 numbers", scope="GPU stratum, TFM-family arms (A2, A8a, A15a, A16a) over plain A1 on the same device, one seed, one fold, k = 1; never pooled with CPU",
               definition="multiple = median predict time of the deployed repaired TFM predictor on the batch / median plain A1 batch predict time, both on cuda with torch.cuda.synchronize() before and after every timed call")
    atomic_write(out / "e4_timing_gpu.json", json.dumps(res, indent=1, default=float))
    with open(out / "e4_multiples_gpu.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["table"])
        w.writeheader()
        w.writerows(rows)
    f2 = lambda x: "" if x is None else f"{x:.2f}"  # noqa: E731
    L = ["# E4 predict-time multiple per TFM repair, GPU stratum (AM-14)", "",
         "DEVICE cuda only. Nothing here is pooled with the AM-13 CPU run. LightGBM-family arms were not run (AM-13 CPU values stay the only citable ones). Same-device, same-table, same-session ratios.", "",
         f"Table order (fixed before the run): {', '.join(CUDA_TABLE_ORDER)}. Rule: {CUDA_ORDER_RULE}.",
         f"Complete tables ({len(complete)} of 14; {n_b128} at B = 128): {', '.join(complete) or 'none'}. Partial: {', '.join(partial) or 'none'}. Interrupted: {', '.join(map(str, interrupted)) or 'none'}. Not run: {', '.join(not_run) or 'none'}.",
         f"Citable by the coverage rule (>= 7 complete and >= 3 at B = 128; basis: {cov_basis}; counts used {cov_n} / {cov_b}; by session {json.dumps({k: (v['n_complete'], v['n_complete_B128']) for k, v in cov_by_session.items()})}): {'yes' if res['citable_by_ruling3'] else 'NO'}.",
         f"Device assertion source per arm (cells): {json.dumps(src_counts)}. A source other than `model` means: device confirmed by CUDA allocation above the resident baseline during the timed calls.",
         f"CPU-skipped tables now covered by the GPU run: {', '.join(covered) or 'none'}.",
         f"Environment fields agree across sessions: {'yes' if env_agrees else 'NO, differing: ' + ', '.join(differs) + '; strata are per session'}. Cell status counts: {json.dumps(status_counts)}.", ""]
    if res["gpu"]:
        L += [f"GPU: {json.dumps(res['gpu'])}", ""]
    L += ["| arm | B stratum | session | n cells | n used | median multiple | IQR | min - max | cells above 10x | drift cells | max peak GPU mem GB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in strata.values():
        m = v["multiple"]
        L.append(f"| {v['arm']} | {v['stratum']} | {v['session']} | {v['n_cells']} | {v['n_used']} | {('%.2fx' % m['median']) if m else 'n<3: ' + ', '.join(f'{t} {x:.2f}x' for t, x in v['cell_multiples'].items())} | {(f2(m['q25']) + ' - ' + f2(m['q75'])) if m else ''} | "
                 f"{(f2(m['min']) + ' - ' + f2(m['max'])) if m else ''} | {v['n_above_10x']} | {v['n_drift']}{(' (' + ', '.join(v['drift_tables']) + ')') if v['drift_tables'] else ''} | {v['peak_gpu_mem_gb_max']:.2f} |")
    L += ["", "| table | order | session | task | n_train | B | plain A1 pre s | plain A1 post s | peak GPU GB | complete | contended | arms ok | failed cells | above CPU limit (1200) | plain < 50 ms (ratio indicative only) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, i in sorted(tinfo.items(), key=lambda kv: (kv[1]["order_index"] if kv[1]["order_index"] is not None else 99)):
        L.append(f"| {t} | {i['order_index']} | {i['session_id']} | {i['task']} | {i['n_train']} | {i['batch']} | {f2(i['plain_pre_median_s'])} | {f2(i['plain_post_median_s'])} | {f2(i['peak_gpu_mem_gb'])} | {i['complete']} | {i['contended']} | "
                 f"{','.join(i['arms_ok'])} | {'; '.join(i['failed'])} | {i['n_train_above_cpu_limit']} | {i['short_denominator']} |")
    if failed:
        L += ["", "Failed cells (disclosed, never imputed): " + "; ".join(f"{f['table']} {f['label']} {f['cell_status']} {f['error_class']}" for f in failed)]
    if anchor_out:
        L += ["", "Anchors (table " + ANCHOR_TABLE + "; plain A1 median s, A2 median s): " + "; ".join(f"{x['session_id']}: start {json.dumps((x['start'] or {}).get('plain_median_s'))}/{json.dumps((x['start'] or {}).get('A2_median_s'))}, end {json.dumps((x['end'] or {}).get('plain_median_s'))}/{json.dumps((x['end'] or {}).get('A2_median_s'))} {x['note']}" for x in anchor_out)]
    for fl in anchor_flags:
        L.append("Flag: " + fl)
    atomic_write(out / "E4_TIMING_GPU.md", "\n".join(L) + "\n")
    return res


def summarise(out, cpu_reference=None):
    out = Path(out)
    units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "results").glob("*.json"))]
    devs = {result_device(u) for u in units}
    if len(devs) > 1:
        raise SystemExit(f"refused: {out} mixes devices {sorted(devs)}; CPU and GPU timings are never pooled")
    if devs == {"cuda"}:
        return summarise_cuda(out, units, cpu_reference)
    rows = []
    for u in units:
        for cl in u["cells"]:
            pl = u["plain"].get(cl["denominator"], {})
            rows.append(dict(table=u["table"], task=u["task"], arm=cl["arm"], feature=cl["feature"], multiple=cl["multiple"], t_median_s=cl["t_median_s"], base_rows_per_call=cl["base_rows_per_call"],
                             plain_t_median_s=pl.get("t_median_s"), denominator=cl["denominator"], batch=u["batch"], n_train=u["n_train"], multiple_vs_A1=cl.get("multiple_vs_A1"),
                             stratum=("B>=128" if u["batch"] >= HEADLINE_B else "B<128"), row_ratio=cl.get("row_ratio"), added_ms=cl.get("added_ms"), repaired_min_s=cl.get("repaired_min_s"),
                             repaired_max_s=cl.get("repaired_max_s"), plain_pre_median_s=cl.get("plain_pre_median_s"), plain_post_median_s=cl.get("plain_post_median_s"),
                             plain_min_s=cl.get("plain_min_s"), plain_max_s=cl.get("plain_max_s"), drift_ratio=cl.get("drift_ratio"), drift=bool(cl.get("drift", False)),
                             plain_sub_ms=bool(cl.get("plain_sub_ms", False))))
    by_arm, strata = {}, {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r["multiple"])
        strata.setdefault((r["arm"], r["stratum"]), []).append(r)
    # pooled over strata: kept for back-compatibility and FLAGGED, never the headline (STAT_AM13_READING_S27 s3 R2)
    summ = {a: dict(_stats(v), pooled_over_B_strata=True, mixes_B=len({r["stratum"] for r in rows if r["arm"] == a}) > 1) for a, v in by_arm.items() if _stats(v)}
    strat_out = {}
    for (arm, st), rr in sorted(strata.items()):
        lgb_den = rr[0]["denominator"] == "A3"
        used = [r for r in rr if not (lgb_den and r["drift"])]          # LightGBM-family cells with drift are listed, not used in the median (reading s4 (iii)); TFM-family drift is stated only
        pl_med = float(np.median([r["plain_t_median_s"] for r in rr if r["plain_t_median_s"] is not None])) if any(r["plain_t_median_s"] is not None for r in rr) else None
        strat_out[f"{arm}|{st}"] = dict(arm=arm, stratum=st, denominator=rr[0]["denominator"], n_cells=len(rr), n_used=len(used), n_drift=sum(r["drift"] for r in rr),
                                        drift_tables=[r["table"] for r in rr if r["drift"]], multiple=_stats([r["multiple"] for r in used]),
                                        added_ms=_stats([r["added_ms"] for r in used if r["added_ms"] is not None]), batch_min=min(r["batch"] for r in rr), batch_max=max(r["batch"] for r in rr),
                                        n_train_min=min(r["n_train"] for r in rr), n_train_max=max(r["n_train"] for r in rr), plain_median_s=pl_med,
                                        repaired_median_s=float(np.median([r["t_median_s"] for r in rr])), row_ratio_median=(float(np.median([r["row_ratio"] for r in rr if r["row_ratio"] is not None])) if any(r["row_ratio"] is not None for r in rr) else None),
                                        sub_ms_note=bool(pl_med is not None and pl_med < SUB_MS), tables=[r["table"] for r in rr], tasks={r["table"]: r["task"] for r in rr})
    errs = {u["table"]: u["errors"] for u in units if u["errors"]}
    tfm_skipped = {u["table"]: u["tfm_skipped"] for u in units if u.get("tfm_skipped")}
    tfm_timed = [u["table"] for u in units if any(c["arm"] in TFM_ARMS for c in u["cells"])]
    table_info = {u["table"]: dict(task=u["task"], n_train=u["n_train"], batch=u["batch"], batch_requested=u.get("batch_requested"), timed_features=u.get("timed_features"),
                                   n_constrained_features=u.get("k_constrained"), tfm_skipped=u.get("tfm_skipped")) for u in units}
    res = dict(n_tables=len(units), tables=[u["table"] for u in units], summary_by_arm=summ, summary_strata=strat_out, cells=rows, errors=errs, hardware=units[0]["hardware"] if units else None,
               table_info=table_info, tfm_skipped=tfm_skipped, tfm_timed_tables=tfm_timed,
               n_cells_above_10x=int(sum(1 for r in rows if r["multiple"] == r["multiple"] and r["multiple"] > 10)), n_cells_above_100x=int(sum(1 for r in rows if r["multiple"] == r["multiple"] and r["multiple"] > 100)),
               scope="one seed, one fold, one timed feature per table (k = 1) unless --features all; CPU measurement (the study ran TFM arms on cuda)",
               definition="multiple = median predict time of the deployed predictor on the batch / median plain batch predict time (see run_e4_timing.py docstring)")
    (out / "e4_timing.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with open(out / "e4_multiples.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["table"])
        w.writeheader()
        w.writerows(rows)
    f2 = lambda x: "" if x is None else f"{x:.2f}"  # noqa: E731
    L = ["# E4 predict-time multiple per repair (AM-13)", "", "multiple = median time of the deployed predictor on the probe batch / median time of the plain base predictor on the same batch; one constrained feature (k = 1);",
         "seed 0, outer fold 0; setup costs excluded. Numbers are citable only from the applied, hash-controlled run after statistician sign-off.",
         "CPU measurement; the study ran TFM arms on cuda. No threshold; descriptive only. One seed, one fold, one timed feature per table.", ""]
    if units:
        hw = units[0]["hardware"]
        L.append(f"Hardware: {hw['cpu']}; {hw['logical_cpus']} logical CPUs; env {json.dumps(hw['env'])}; torch threads {hw.get('torch_threads')}; versions {json.dumps(hw.get('versions'))}")
        L.append("")
    L.append(f"Headline batch B = {HEADLINE_B} (one TFM chunk). Cells with B < {HEADLINE_B} (tables whose test fold has fewer rows) are a separate stratum; the multiple is lower by construction there; strata are never pooled in one median here.")
    L.append(f"Drift flag: plain pre-series median vs post-series median differ by more than {DRIFT_FACTOR}x (reporting flag, not a test). LightGBM-family (denominator A3) cells with drift are listed and not used in the median; TFM-family drift is stated, cell kept.")
    L.append("")
    L.append("| arm | denominator | B stratum | B min-max | n_train min-max | n cells | n used | median multiple | IQR | min - max | median plain s | median repaired s | median added ms (min - max) | base-row ratio (median) | drift cells | note |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in strat_out.items():
        m = v["multiple"]
        ad = v["added_ms"]
        note = "sub-millisecond denominator, ratio indicative only" if v["sub_ms_note"] else ""
        L.append(f"| {v['arm']} | {v['denominator']} | {v['stratum']} | {v['batch_min']}-{v['batch_max']} | {v['n_train_min']}-{v['n_train_max']} | {v['n_cells']} | {v['n_used']} | "
                 f"{('%.2fx' % m['median']) if m else 'n/a'} | {(f2(m['q25']) + ' - ' + f2(m['q75'])) if m else ''} | {(f2(m['min']) + ' - ' + f2(m['max'])) if m else ''} | "
                 f"{('%.4g' % v['plain_median_s']) if v['plain_median_s'] is not None else ''} | {v['repaired_median_s']:.4g} | {(f2(ad['median']) + ' (' + f2(ad['min']) + ' - ' + f2(ad['max']) + ')') if ad else ''} | {f2(v['row_ratio_median'])} | {v['n_drift']}"
                 f"{(' (' + ', '.join(v['drift_tables']) + ')') if v['drift_tables'] else ''} | {note} |")
    L += ["", f"Cells above 10x: {res['n_cells_above_10x']} of {len(rows)}; above 100x: {res['n_cells_above_100x']} (descriptive count, no test).", ""]
    L.append("Timed feature: first documented constrained feature per table (k = 1) unless the run used --features all. A16a and A16b are timed in addition to the repairs named in D0038 (A2, A8a, A15a).")
    L.append(f"TFM-family coverage: timed on {len(tfm_timed)} table(s): {', '.join(tfm_timed) if tfm_timed else 'none'}.")
    if tfm_skipped:
        L.append("TFM-family not timed (pre-declared memory rule, not a failure; no value extrapolated): " + "; ".join(f"{t}: {c}" for t, c in tfm_skipped.items()))
    L.append("")
    L.append("| table | task | n_train | B (requested) | timed feature(s) | TFM family timed |")
    L.append("|---|---|---|---|---|---|")
    for t, ti in table_info.items():
        L.append(f"| {t} | {ti['task']} | {ti['n_train']} | {ti['batch']} ({ti['batch_requested']}) | {', '.join(ti['timed_features'] or [])} | {'no (' + ti['tfm_skipped'] + ')' if ti['tfm_skipped'] else ('yes' if t in tfm_timed else 'no')} |")
    if errs:
        L += ["", "Cells without a timing: " + "; ".join(f"{t}: {json.dumps(e)}" for t, e in errs.items())]
    (out / "E4_TIMING.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return res


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(MAIN / "main_config.json"))
    ap.add_argument("--root", default=".")
    ap.add_argument("--tables", default="", help="comma list; default every tier-A table (cuda: the fixed AM-14 order CUDA_TABLE_ORDER)")
    ap.add_argument("--features", default="first", choices=["first", "all"])
    ap.add_argument("--arms", default=None, help="default cpu: all ten arms; cuda: the four TFM arms (LightGBM-family arms are refused on cuda)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128, help="= models.BS (one TFM chunk); see the docstring")
    ap.add_argument("--tfm-max-train", type=int, default=None, help="cpu default 1200 (CPU TabPFN needs > 4 GB USS above it: dry run 46950, 2400 x 64 -> 4.3 GB; UCI-304 MEMCAP 9.1 GB); cuda default: no limit")
    ap.add_argument("--reps", type=int, default=None, help="timed calls of every TFM-family predictor (median); cpu default 3; cuda default 5 (minimum 5)")
    ap.add_argument("--reps-fast", type=int, default=11, help="timed calls of every LightGBM-family predictor (median); cpu only")
    ap.add_argument("--reps-plain", type=int, default=None, help="timed calls of the plain TFM predictor, before AND after the repairs; cpu default 7; cuda default 11 (minimum 11)")
    ap.add_argument("--labels-dirs", default="runs/C02-am11,runs/C02-main", help="where the A22 teacher labels live (first hit wins; AM-11 replaced units win)")
    ap.add_argument("--min-free-gb", type=float, default=4.5)
    ap.add_argument("--min-disk-gb", type=float, default=20.0)
    ap.add_argument("--dry-run", action="store_true", help="print the scope and the preflight, run nothing")
    ap.add_argument("--summarise", action="store_true")
    # AM-14
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cpu = AM-13 behaviour, unchanged; cuda = AM-14 GPU stratum (own --out directory)")
    ap.add_argument("--min-free-vram-gb", type=float, default=4.0, help="cuda: refuse when nvidia-smi free memory is below this")
    ap.add_argument("--vram-fraction", type=float, default=0.8, help="cuda: torch.cuda.set_per_process_memory_fraction")
    ap.add_argument("--stop-at", default=None, help="HH:MM local time; exit cleanly (rc 0) before a table that would end after it; resume with the same command")
    ap.add_argument("--lock-held-by", default=None, help="cuda: the holder named in BOTH GPU lock places (the script only checks the locks, the controller writes them)")
    ap.add_argument("--anchor-table", default=ANCHOR_TABLE, help="cuda: table of the start and end anchor measurement of each session ('' disables, tests only)")
    ap.add_argument("--first-table-estimate-s", type=float, default=300.0, help="cuda: duration assumed for the first table of a session when no table has finished yet (stop-at rule); default 300 s")
    ap.add_argument("--cpu-reference", default="runs/C02-am13-e4", help="summary only: AM-13 directory read for the list of CPU-skipped tables (never modified, never pooled)")
    return ap


def resolve_args(a):
    """Device-dependent defaults. cpu resolves to exactly the AM-13 values."""
    cuda = a.device == "cuda"
    if a.tfm_max_train is None and not cuda:
        a.tfm_max_train = CPU_TFM_MAX_TRAIN
    if a.reps is None:
        a.reps = MIN_REPS_CUDA if cuda else 3
    if a.reps_plain is None:
        a.reps_plain = MIN_REPS_PLAIN_CUDA if cuda else 7
    if a.arms is None:
        a.arms = ",".join(TFM_ARMS if cuda else DEFAULT_ARMS)
    return a


def install_interrupt_handlers():
    """SIGBREAK (Ctrl+Break, Windows) and SIGTERM become KeyboardInterrupt so the run stops between writes; result files are atomic."""
    def _h(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt(f"signal {signum}")
    for name in ("SIGBREAK", "SIGTERM"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), _h)
            except Exception:  # noqa: BLE001
                pass


def run_anchor(which, cfg, sign_rows, a, hw):
    """Start or end anchor of a cuda session: plain TabPFN predict (>= 11 reps) and A2 (>= 3 reps) on one fixed small table; written to anchors/, never to results/."""
    import copy
    b = copy.copy(a)
    b.arms, b.reps, b.reps_plain, b.features, b.deadline, b.order_index = ["A2"], max(3, MIN_REPS_CUDA), MIN_REPS_PLAIN_CUDA, "first", None, None
    rec = time_table(a.anchor_table, cfg, sign_rows, b, hw)
    pl = rec["plain"].get("A1", {})
    a2 = next((c for c in rec["cells"] if c["arm"] == "A2"), None)
    anc = dict(which=which, session_id=a.session_id, table=a.anchor_table, device="cuda", plain_median_s=pl.get("t_median_s"), plain_times_s=pl.get("times_s"), plain_post_times_s=pl.get("times_post_s"),
               A2_median_s=(a2 or {}).get("t_median_s"), A2_times_s=(a2 or {}).get("times_s"), batch=rec["batch"], errors=rec["errors"], utc=dt.datetime.now(dt.timezone.utc).isoformat())
    (Path(a.out) / "anchors").mkdir(parents=True, exist_ok=True)
    atomic_write(Path(a.out) / "anchors" / f"{a.session_id}__{which}.json", json.dumps(anc, indent=1, default=float))
    print(f"anchor {which} table {a.anchor_table}: plain median {anc['plain_median_s']} s, A2 median {anc['A2_median_s']} s", flush=True)
    return anc


def main(argv=None):
    ap = build_parser()
    a = resolve_args(ap.parse_args(argv))
    cuda = a.device == "cuda"
    out = check_out(a.out)
    a.out = str(out)
    check_device_dir(out, a.device)                                      # never write into or summarise a directory of the other device
    if a.summarise:
        summarise(out, a.cpu_reference)
        f = out / ("E4_TIMING_GPU.md" if cuda else "E4_TIMING.md")
        print(f.read_text(encoding="utf-8"))
        return 0
    a.arms = [x for x in a.arms.split(",") if x]
    a.labels_dirs = [x for x in a.labels_dirs.split(",") if x]
    if cuda:
        bad_arms = [x for x in a.arms if x not in TFM_ARMS]
        if bad_arms:
            raise SystemExit(f"refused: arms {bad_arms} are LightGBM-family (CPU); they are not run in the GPU session (STAT_AM14 ruling 6; AM-13 CPU values stay the citable ones)")
        if a.reps < MIN_REPS_CUDA or a.reps_plain < MIN_REPS_PLAIN_CUDA:
            raise SystemExit(f"refused: on cuda --reps >= {MIN_REPS_CUDA} and --reps-plain >= {MIN_REPS_PLAIN_CUDA} (STAT_AM14 s9)")
    a.deadline = parse_stop_at(a.stop_at) if a.stop_at else None
    import roster as RO
    cfg = RO.load_config(a.config)
    tabs = [t for t, _ in RO.tier_a_tables(cfg)]
    sel = [x for x in a.tables.split(",") if x] or ([t for t in CUDA_TABLE_ORDER if t in tabs] if cuda else tabs)
    bad = [t for t in sel if t not in tabs]
    if bad:
        raise SystemExit(f"not tier-A tables: {bad}")
    if cuda:
        check_gpu_locks(a.lock_held_by)                                 # first GPU-related step: refuse before torch touches the device
    import models  # noqa: F401  (sets OMP/MKL/OPENBLAS threads from C02_THREADS, default 8, as the frozen CPU items do) BEFORE torch is imported by hardware()
    hw = hardware(a.device)
    if cuda:
        hw["gpu"] = gpu_info()
        env0 = session_environment()
        if env0.get("ac_plugged_in") is False:                          # C8: an unplugged laptop throttles and splits the strata; null (unreadable) is allowed and printed
            raise SystemExit("refused: the laptop reports it is NOT plugged in (psutil.sensors_battery().power_plugged is False); plug in AC for a cuda session")
    pf = preflight(out, a.min_free_gb, a.min_disk_gb, hw, device=a.device, min_free_vram_gb=a.min_free_vram_gb, lock_held_by=a.lock_held_by)
    print("hardware: " + json.dumps(hw, default=float))
    scope = dict(tables=sel, features=a.features, arms=a.arms, batch=a.batch, tfm_max_train=a.tfm_max_train, reps=a.reps, reps_fast=a.reps_fast, seed=a.seed, fold=a.fold)
    if cuda:
        scope.update(device="cuda", reps_plain=a.reps_plain, stop_at=a.stop_at, table_order_rule=CUDA_ORDER_RULE, anchor_table=a.anchor_table, vram_fraction=a.vram_fraction)
    print(json.dumps(dict(scope=scope, preflight=pf), default=float))
    if a.dry_run:
        return 0
    if cuda:
        import torch
        torch.cuda.set_per_process_memory_fraction(a.vram_fraction, 0)
        a.session_id = dt.datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + (a.lock_held_by or "nolock")
    sp = Path(cfg["sign_file"])
    sign_rows = list(csv.DictReader(open(sp if sp.is_absolute() else Path(a.root) / sp, encoding="utf-8")))
    (out / "results").mkdir(parents=True, exist_ok=True)
    for stale in (out / "results").glob("*.tmp"):                       # a killed earlier run may leave a temp file; it is never a result
        stale.unlink()
    meta = dict(argv=sys.argv, started=time.strftime("%Y-%m-%d %H:%M:%S"), hardware=hw, preflight=pf)
    if cuda:
        meta.update(device="cuda", session_id=a.session_id, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), environment=session_environment(), code_md5=code_md5s(), scope=scope,
                    stop_at=a.stop_at, lock_held_by=a.lock_held_by, tables_done=[], tables_not_run=[], tables_interrupted=[], anchors={})
        (out / "sessions").mkdir(exist_ok=True)
        meta_path = out / "sessions" / f"{a.session_id}.json"
    else:
        meta_path = out / "run_meta.json"
    atomic_write(meta_path, json.dumps(meta, indent=1, default=float))
    if cuda:
        install_interrupt_handlers()                                    # cpu: AM-13 behaviour (a KeyboardInterrupt is a traceback, nothing is summarised)
    a.anchor_reserve_s = 0.0
    rc, last_dur, stop_reason = 0, None, None
    try:
        if cuda and a.anchor_table:
            if would_pass_deadline(dt.datetime.now(), a.deadline, 0):
                print("stopped at deadline; resume with the same command", flush=True)
                return 0
            t_anchor = time.time()
            meta["anchors"]["start"] = run_anchor("start", cfg, sign_rows, a, hw)
            a.anchor_reserve_s = max(30.0, time.time() - t_anchor)      # the end anchor must fit before --stop-at: tables stop this much earlier
        for idx, t in enumerate(sel):
            p = out / "results" / f"{t}__s{a.seed}__f{a.fold}.json"
            if p.is_file():
                print("skip (exists)", t)
                meta.setdefault("tables_done", []).append(t) if cuda else None
                continue
            if cuda:                                                    # F6: the lock is re-checked before every table (another session may have taken the GPU)
                try:
                    check_gpu_locks(a.lock_held_by)
                except SystemExit as e:
                    stop_reason, rc = "lock_lost", 3
                    print(f"stopped: GPU lock check failed before {t}: {e}; resume with the same command once the lock is held again", flush=True)
                    break
            est = last_dur if last_dur is not None else (a.first_table_estimate_s if cuda else None)
            if would_pass_deadline(dt.datetime.now(), a.deadline, (est or 0.0) + a.anchor_reserve_s if (est is not None or a.anchor_reserve_s) else None):
                stop_reason = "deadline"
                print("stopped at deadline; resume with the same command", flush=True)
                break
            a.order_index = (list(CUDA_TABLE_ORDER).index(t) if t in CUDA_TABLE_ORDER else idx) if cuda else idx
            a.current_rec = None
            try:
                rec = time_table(t, cfg, sign_rows, a, hw)
            except (DeadlineStop, KeyboardInterrupt) as e:
                if isinstance(e, KeyboardInterrupt) and not cuda:
                    raise
                part = a.current_rec
                if part is not None:
                    part["interrupted"] = f"{type(e).__name__}: {e}"
                    if cuda:
                        part.setdefault("device", "cuda")
                        for c in part.get("cells", []):
                            c["cell_status"] = "interrupted"
                    (out / "interrupted").mkdir(exist_ok=True)
                    atomic_write(out / "interrupted" / f"{t}__s{a.seed}__f{a.fold}__{int(time.time())}.json", json.dumps(dict(part, hardware=hw), indent=1, default=float))
                meta.setdefault("tables_interrupted", []).append(t)
                if isinstance(e, KeyboardInterrupt):
                    stop_reason, rc = "interrupt", 130
                    print(f"interrupted during {t}; no partial result file written (partial kept in interrupted/); resume with the same command", flush=True)
                else:
                    stop_reason = "deadline"
                    print("stopped at deadline; resume with the same command", flush=True)
                break
            rec["hardware"] = hw
            rec["free_ram_gb_after"] = round(__import__("psutil").virtual_memory().available / 2 ** 30, 2)
            atomic_write(p, json.dumps(rec, indent=1, default=float))
            last_dur = rec["wall_s"]
            if cuda:
                meta.setdefault("tables_done", []).append(t)
            print(f"done {t} B={rec['batch']} n_train={rec['n_train']} wall_s={rec['wall_s']:.1f} cells={len(rec['cells'])} errors={list(rec['errors'])}", flush=True)
        if cuda and a.anchor_table and stop_reason not in ("interrupt", "lock_lost"):
            if would_pass_deadline(dt.datetime.now(), a.deadline, a.anchor_reserve_s):     # the end anchor runs only if it fits before --stop-at
                print("no end anchor: it would end after --stop-at", flush=True)
                meta["anchors"]["end"] = None
                meta["end_anchor_skipped"] = "would end after --stop-at"
            else:
                try:
                    meta["anchors"]["end"] = run_anchor("end", cfg, sign_rows, a, hw)
                except Exception as e:  # noqa: BLE001
                    print(f"no end anchor: {e!r}", flush=True)
                    meta["anchors"]["end"] = None
    except KeyboardInterrupt:
        if not cuda:
            raise
        rc, stop_reason = 130, "interrupt"
        print("interrupted (outside a table); no partial result file written; resume with the same command", flush=True)
    finally:
        if cuda:
            meta.update(param_device_check=getattr(a, "param_device", None), ended=time.strftime("%Y-%m-%d %H:%M:%S"), ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(), stop_reason=stop_reason or "completed",
                        tables_not_run=[t for t in sel if t not in meta.get("tables_done", [])])
            atomic_write(meta_path, json.dumps(meta, indent=1, default=float))
    if rc == 0:
        summarise(out, a.cpu_reference)
    return rc


if __name__ == "__main__":
    sys.exit(main())

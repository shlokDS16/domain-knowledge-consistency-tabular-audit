"""AM-18 / PG4 run driver (STAGED, not applied, not frozen): neighbour-count sensitivity (iii) of plan s3 line 135, k = 20 and 100 against the registered k = 50,
for the arms A1 (TabPFN-3.5, n_estimators 2) and A3 (tuned LightGBM, K = 16) on the 13 tier-A tables that enter H1 and H1c. Proposal: research/revamp/design/AM18_PG4_PROPOSAL.md.

    python -I am18_pg4_run.py --dry-run [--arm tfm|lgb|both] [--device cpu|cuda] [--k 20,100] [--tables 982,196] [--seeds 0,1,2] [--selfcheck] [--out runs/C02-am18-pg4]
    <prp4-p07 python, NO -I> am18_pg4_run.py --out runs/C02-am18-pg4 --after-freeze --arm lgb --device cpu --k 20,100 --drive
    <prp4-p07 python, NO -I> am18_pg4_run.py --out runs/C02-am18-pg4 --after-freeze --arm tfm --device cuda --k 20,100 --lock-held-by <session> --drive
    <prp4-p07 python, NO -I> am18_pg4_run.py --out runs/C02-am18-pg4 --after-freeze --arm tfm --device cuda --selfcheck --lock-held-by <session> --drive   # A1 k = 50 on 982 and 196 first

One unit = (table, seed, arm, k). The unit builds the frozen context (executors.build_ctx), calls the frozen suite (executors._suite -> engine.run_repair_suite) with
grid_fn = engine.knn_grid at that k (base arm only: no repair arm, dominance=False, stop_rule=False, exactly as executors.ex_e1_marg_tfm / ex_e1_marg_lgb), and writes
    <out>/results/<table>__s<seed>__e1_nn<k>_<tfm|lgb>.json   (tidy rows with arm A1_nn<k> / A3_nn<k>) and the matching .curves.npz
each through a temporary file and an atomic rename; the .json is written last and is the done marker. An existing .json is skipped (resumable per unit). One fresh process per
unit (--one-item exits 4; --drive relaunches until the plan is complete and waits at exit 3 for free RAM, as run_main). Nothing in analysis/revamp/main is edited; every frozen
module is imported. Floors are copied from runs/C02-am11-overlay/floors (never overwritten): the flat-row set at k = 20 and 100 is judged with the registered k = 50 floors.

Refusals: --out inside runs/C02-main, C02-am11, C02-am11-overlay (and the AM-11 e1sens / dens directories); a TFM launch on a device different from <out>/device_lock.json (run_main.
check_device_lock, F4); --arm lgb with --device cuda; --device cuda without --lock-held-by, with the GPU locks not held by that name, with free VRAM below --min-free-vram-gb or more than
--max-foreign-vram-gb already used by another process (the GPU is shared and its driver has crashed this machine); free RAM below C02_FREE_MIN_GB = 3.0 at launch (peak estimate added)
or during a unit (models.guard raises MemGuard: exit 3, no result, a relaunch resumes). --dry-run imports no numpy, torch or lightgbm and writes nothing.
Exit codes: 0 plan complete, 4 one unit done (relaunch), 3 free-RAM guard, 2 errors, 1 refusal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file()), HERE.parents[2])
MAIN = Path(os.environ.get("AM18_FROZEN_DIR", HERE if (HERE / "data_loader.py").is_file() else ROOT / "analysis" / "revamp" / "main"))
for _p in (HERE, MAIN):                      # MAIN ends up first: the frozen modules are never shadowed by anything in this folder
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

STATUS = "AM-18 / PG4 run driver (STAGED, unfrozen until the apply step of AM18_PG4_PROPOSAL.md s9)"
K_PRIMARY = 50                               # constants.N_NEIGHBOURS (checked at run time, never changed here)
K_SENS = (20, 100)
ARM_LABEL = {"tfm": "A1", "lgb": "A3"}
NOT_RUN_TABLES = ("UCI-304",)                # the primary drops it (MEMCAP): m = 13 of the 14 tier-A tables
SEEDS = (0, 1, 2)
SELFCHECK_TABLES = {"tfm": ("982", "196"), "lgb": ("982", "196", "1068")}   # s6(b): 982 and one of 196 / 1068 on cuda; s6(a): three tables for LightGBM [the proposal names only 982: 196 and 1068 added here]
FORBIDDEN_OUT = ("C02-main", "C02-am11", "C02-am11-overlay", "C02-am11-dens", "C02-am11-e1sens")
FLOORS_SRC = "runs/C02-am11-overlay/floors"
MAX_FOREIGN_UTIL_PCT = 30.0                  # gate AM18 F1: a small foreign job at high utilisation also refuses a cuda unit
FREE_MIN_GB = 3.0                            # owner rule: free RAM >= 3 GB at all times (models.guard, C02_FREE_MIN_GB)
LAUNCH_PEAK_GB = {"tfm": 2.7, "lgb": 0.4}    # measured peak USS 2.2-2.64 GB (TabPFN) / 0.15-0.3 GB (LightGBM) plus 0.1 GB: launch needs FREE_MIN + this
PROBE = 200
LOCK_DIR = Path("C:/Users/Shlok/.claude/gpu-locks")
LOCK_MD = Path("C:/Users/Shlok/Downloads/DR Frontiers papers/shared/GPU_LOCK.md")
INTERPRETER = "C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe"


# ------------------------------------------------------------------------------------------------------------------ units
@dataclass(frozen=True)
class Pg4Unit:
    """Duck-types roster.Unit for executors.build_ctx (table, tier, seed, item) and for the file name (key)."""
    table: str
    seed: int
    arm: str          # tfm | lgb
    k: int

    @property
    def tier(self):
        return "A"

    @property
    def item(self):
        return f"e1_nn{self.k}_{self.arm}"

    @property
    def key(self):
        return f"{self.table}__s{self.seed}__e1_nn{self.k}_{self.arm}"

    @property
    def arm_label(self):
        return f"{ARM_LABEL[self.arm]}_nn{self.k}"


def table_sort_key(t):
    return (0, int(t), "") if str(t).isdigit() else (1, 0, str(t))


def read_config():
    return json.loads((MAIN / "main_config.json").read_text(encoding="utf-8"))


def study_tables(cfg=None):
    """The 13 tier-A tables of m = 13 (main_config tier_a without UCI-304), in table-id order."""
    cfg = cfg or read_config()
    ids = [t for ts in cfg["tier_a"].values() for t in ts if t not in NOT_RUN_TABLES]
    return sorted(ids, key=table_sort_key)


def read_constant(name):
    m = re.search(rf"^{name}\s*=\s*([0-9.eE+-]+)", (MAIN / "constants.py").read_text(encoding="utf-8"), re.M)
    return float(m.group(1)) if m else None


def plan_units(tables, seeds, arms, ks, selfcheck=False):
    """Ordered units: table (id order), seed, arm (tfm first), k. selfcheck=True: only the k = 50 self-check units of s6 (seed 0; tfm: SELFCHECK_TABLES['tfm'], lgb: ... ['lgb'],
    restricted to `tables` when the caller narrowed them, see main)."""
    out = []
    if selfcheck:
        for t in sorted(tables, key=table_sort_key):
            for arm in arms:
                if t in SELFCHECK_TABLES[arm]:
                    out.append(Pg4Unit(t, 0, arm, K_PRIMARY))
        return out
    for t in sorted(tables, key=table_sort_key):
        for s in seeds:
            for arm in arms:
                for k in ks:
                    out.append(Pg4Unit(t, s, arm, k))
    return out


def unit_json(out, u):
    return Path(out) / "results" / f"{u.key}.json"


def unit_error(out, u):
    return Path(out) / "results" / f"{u.key}.ERROR.txt"


def is_done(out, u):
    return unit_json(out, u).exists()


def check_out_dir(out):
    """Refuse every study run directory (resolved path or any part of it)."""
    p = Path(out)
    parts = set(p.parts) | set(p.resolve().parts)
    bad = [f for f in FORBIDDEN_OUT if f in parts]
    if bad:
        raise SystemExit(f"refused: --out {out} is inside a study run directory ({bad[0]}); PG4 writes only to its own directory")
    return p


def atomic_write_json(p, rec):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, p)


def save_curves(out, unit, sink):
    """Same keys as executors._save_curves (arm__feature__f<fold>__x|f), through a temp file and an atomic rename. Returns the file name or None."""
    if not sink:
        return None
    import numpy as np
    p = Path(out) / "results" / f"{unit.key}.curves.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as fh:                  # a file object: numpy does not append a suffix
        np.savez_compressed(fh, **{f"{a}__{n}__f{f}__{k}": v for (a, n, f), (xg, F) in sink.items() for k, v in (("x", xg), ("f", F))})
    os.replace(tmp, p)
    return p.name


def copy_floors(src, out, tables):
    """floors/<table>.json from the registered AM-11 overlay run into <out>/floors; an existing destination is never overwritten. Returns (copied, kept, missing)."""
    src, dst = Path(src), Path(out) / "floors"
    copied, kept, missing = [], [], []
    for t in tables:
        s, d = src / f"{t}.json", dst / f"{t}.json"
        if d.exists():
            kept.append(t)
        elif s.is_file():
            dst.mkdir(parents=True, exist_ok=True)
            tmp = d.with_suffix(".tmp")
            tmp.write_bytes(s.read_bytes())
            os.replace(tmp, d)
            copied.append(t)
        else:
            missing.append(t)
    return copied, kept, missing


# ------------------------------------------------------------------------------------------------------------------ the unit body (heavy modules injected for tests)
def make_grid_fn(k, knn_grid):
    """grid_fn for engine.run_repair_suite: called as grid_fn(Xtr, Xp, col, cat, ngrid=, lo=, hi=) (engine.py l.458); everything but k is the registered knn_grid."""
    def grid_fn(Xtr, Xq, col, catmask, ngrid=21, lo=0.05, hi=0.95):
        return knn_grid(Xtr, Xq, col, catmask, k=k, ngrid=ngrid, lo=lo, hi=hi)
    grid_fn.k = k
    return grid_fn


def execute_pg4(unit, table, sign_rows, device, out_dir, probe=PROBE, mods=None):
    """One unit on an already loaded table. mods: namespace with EX (executors), M (models), knn_grid (tests inject stubs); default = the frozen modules."""
    if mods is None:
        import executors as EX
        import models as M
        from engine import knn_grid
        mods = type("Mods", (), dict(EX=EX, M=M, knn_grid=staticmethod(knn_grid)))
    EX, M = mods.EX, mods.M
    ctx = EX.build_ctx(unit, table, sign_rows, device, probe, None, out_dir)
    t0 = time.time()
    sink, state = {}, {}
    if unit.arm == "tfm":
        fit = EX.tfm_fit("tabpfn", ctx.task, 2, ctx.seed, state)
    else:
        fit, _, _ = M.gbdt_fit_fns("lgb", ctx.task, None, ctx.K)
    rows = EX._suite(ctx, fit, unit.arm_label, {}, grid_fn=make_grid_fn(unit.k, mods.knn_grid), dominance=False, stop_rule=False, curve_sink=sink)
    rec = dict(rows=rows, features=[f[0] for f in ctx.feats], device=device if unit.arm == "tfm" else "cpu", curves_file=save_curves(out_dir, unit, sink),
               k=unit.k, arm_label=unit.arm_label, n_train=int(len(ctx.folds[0][0])), K=ctx.K, flat_floor_used=ctx.floor, **state)
    rec["exec_s"] = time.time() - t0
    rec["peak_uss_gb"] = M.S.peak_uss / 2 ** 30
    return rec


# ------------------------------------------------------------------------------------------------------------------ guards (cuda, RAM, device lock)
def nvsmi():
    """nvidia-smi snapshot: dict(name, driver, total_mb, free_mb, used_mb, procs=[(pid, used_mb or None)]). Raises on failure (callers refuse)."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30, check=True).stdout
    name, drv, tot, free, used, util = [x.strip() for x in q.strip().splitlines()[0].split(",")]
    procs = []
    try:
        pq = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        for line in pq.strip().splitlines():
            if line.strip():
                pid, mem = [x.strip() for x in line.split(",")[:2]]
                procs.append((pid, float(mem) if re.fullmatch(r"[\d.]+", mem) else None))
    except Exception:  # noqa: BLE001
        pass
    return dict(name=name, driver=drv, total_mb=float(tot), free_mb=float(free), used_mb=float(used), util_pct=float(util) if re.fullmatch(r"[\d.]+", util) else None, procs=procs)


def check_gpu_locks(holder=None, lock_dir=None, lock_md=None):
    """Only CHECKS (never writes) the two GPU lock places, as AM-14: GPU_LOCK.md must say `holder: NAME` and a file in the lock dir must name NAME; no file may name only another holder."""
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
    if holder is None:
        raise SystemExit("refused: --device cuda needs --lock-held-by NAME (the GPU lock holder; the controller writes the locks, this script only checks them)")
    named = {}
    for f in files:
        try:
            body = f.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            body = ""
        named[f.name] = bool(re.search(r"(?<![\w-])" + re.escape(holder) + r"(?![\w-])", f.stem + " " + body))
    if md_holder != holder:
        raise SystemExit(f"refused: --lock-held-by {holder} but {lock_md} holder is {md_holder!r}")
    if not any(named.values()):
        raise SystemExit(f"refused: --lock-held-by {holder} but no lock file in {lock_dir} names it")
    other = [n for n, ok in named.items() if not ok]
    if other:
        raise SystemExit(f"refused: lock file(s) {other} in {lock_dir} are held by another holder")
    return dict(lock_files=sorted(named), md_holder=md_holder, held_by=holder)


def check_cuda(holder, min_free_vram_gb=4.0, max_foreign_vram_gb=2.0, snapshot=None, lock_dir=None, lock_md=None):
    """Before torch touches the device: locks held, enough free VRAM, no other process already holding more than max_foreign_vram_gb (this process has not started any GPU work yet)."""
    locks = check_gpu_locks(holder, lock_dir, lock_md)
    snap = snapshot if snapshot is not None else nvsmi()
    if snap["free_mb"] / 1024 < min_free_vram_gb:
        raise SystemExit(f"refused: free VRAM {snap['free_mb'] / 1024:.2f} GB < --min-free-vram-gb {min_free_vram_gb} (nvidia-smi); the GPU is shared and its driver has crashed this machine")
    if snap["used_mb"] / 1024 > max_foreign_vram_gb:
        raise SystemExit(f"refused: {snap['used_mb'] / 1024:.2f} GB of VRAM are already held by another process (limit {max_foreign_vram_gb} GB); ask the orchestrator first")
    foreign = [(p, m) for p, m in snap.get("procs", []) if str(p) != str(os.getpid())]
    if foreign:                                                              # AM-14 rule (gate AM18 F1): ANY foreign compute process refuses
        raise SystemExit(f"refused: another process is using the GPU {foreign}; ask the orchestrator first")
    if snap.get("util_pct") is not None and snap["util_pct"] > MAX_FOREIGN_UTIL_PCT:
        raise SystemExit(f"refused: GPU utilisation {snap['util_pct']:.0f} % > {MAX_FOREIGN_UTIL_PCT:.0f} % before this job started (another session is computing); ask the orchestrator first")
    return dict(locks=locks, free_vram_gb=round(snap["free_mb"] / 1024, 2), used_vram_gb=round(snap["used_mb"] / 1024, 2))


def launch_limits(arm, device, free_min=FREE_MIN_GB, uss_cap_gb=None, peak_gb=None):
    """Memory class of a unit: cap_gb = run_main/roster rule for the e1_marg_tfm item (4.0 GB host cap on cuda, 2.5 GB on cpu), LightGBM the CPU class; min_free_gb = the owner's 3 GB floor
    during the unit; launch_free_gb = floor + the arm's measured peak (a unit is not started that the guard would stop at once)."""
    import roster as RO
    base = RO.memory_limits("e1_marg_tfm", "cuda" if (arm == "tfm" and device == "cuda") else "cpu")
    return dict(cap_gb=float(uss_cap_gb) if uss_cap_gb else base["cap_gb"], min_free_gb=free_min, launch_free_gb=max(base["launch_free_gb"], free_min + (LAUNCH_PEAK_GB[arm] if peak_gb is None else float(peak_gb))))


# ------------------------------------------------------------------------------------------------------------------ the loop (resume, one-item, MemGuard)
def run_loop(units, execute, out, one_item=False, retry_errors=False, log=print):
    """Execute pending units in order. execute(unit) -> record. An exception with .kind == 'cap' is recorded as MEMCAP (rows empty, never retried), .kind == 'free' ends the loop cleanly
    (status free_ram, no result, a relaunch resumes), any other exception writes <key>.ERROR.txt and is skipped later unless retry_errors. Same semantics as run_main.run_plan."""
    res = dict(status="complete", done=[], skipped=[], errors=[], memcap=[])
    for u in units:
        if is_done(out, u):
            res["skipped"].append(u.key)
            continue
        if unit_error(out, u).exists() and not retry_errors:
            res["skipped"].append(u.key)
            res["errors"].append(u.key)
            log("skip (earlier error, --retry-errors to rerun)", u.key)
            continue
        t0 = time.time()
        log("start", u.key)
        try:
            rec = execute(u)
            rec["wall_s"] = time.time() - t0
            rec = dict(rec, unit=u.key, table=u.table, tier=u.tier, seed=u.seed, item=u.item, arm=u.arm, k=u.k, arm_label=u.arm_label)
            atomic_write_json(unit_json(out, u), rec)
            res["done"].append(u.key)
            log("done", u.key, f"{rec['wall_s']:.0f}s")
        except Exception as e:  # noqa: BLE001
            kind = getattr(e, "kind", None)
            if kind == "cap":
                rec = dict(memcap_exceeded=str(e), rows=[], wall_s=time.time() - t0, unit=u.key, table=u.table, tier=u.tier, seed=u.seed, item=u.item, arm=u.arm, k=u.k, arm_label=u.arm_label)
                atomic_write_json(unit_json(out, u), rec)
                res["memcap"].append(u.key)
                log("MEMCAP recorded, never retried:", u.key, e)
            elif kind == "free":
                res["status"] = "free_ram"
                log("free-RAM guard: exit cleanly, relaunch resumes:", u.key, e)
                return res
            else:
                unit_error(out, u).parent.mkdir(parents=True, exist_ok=True)
                unit_error(out, u).write_text(traceback.format_exc(), encoding="utf-8")
                res["errors"].append(u.key)
                log("ERROR", u.key, traceback.format_exc()[-300:])
        if one_item:
            res["status"] = "one_item"
            return res
    if res["errors"]:
        res["status"] = "errors"
    return res


EXIT = {"one_item": 4, "free_ram": 3, "errors": 2, "complete": 0}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ dry run
def planned_commands(a, ks):
    kk = ",".join(str(k) for k in ks)
    base = f'{INTERPRETER} "{ROOT.as_posix()}/analysis/revamp/main/am18_pg4_run.py" --out {a.out} --after-freeze'
    cmds = []
    if a.arm in ("lgb", "both"):
        cmds.append(f"CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 {base} --arm lgb --device cpu --k {kk}{' --selfcheck' if a.selfcheck else ''} --drive")
    if a.arm in ("tfm", "both"):
        dev = "cuda" if a.device == "cuda" else "cpu"
        extra = f" --lock-held-by {a.lock_held_by or '<session>'}" if dev == "cuda" else ""
        pre = "" if dev == "cuda" else "CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 "
        cmds.append(f"{pre}{base} --arm tfm --device {dev} --k {kk}{' --selfcheck' if a.selfcheck else ''}{extra} --drive")
    return cmds


def dry_run(a, units, tables, ks, seeds, out):
    print(f"{STATUS}")
    print(f"mode: dry run (imports no numpy, torch or lightgbm; writes nothing); registered k = {K_PRIMARY:.0f} (constants.N_NEIGHBOURS = {read_constant('N_NEIGHBOURS')}); sensitivity k = {list(ks)}")
    assert read_constant("N_NEIGHBOURS") == K_PRIMARY, "constants.N_NEIGHBOURS is not 50"
    print(f"tables ({len(tables)}): {','.join(tables)}; seeds {list(seeds)}; arms {a.arm}; selfcheck units only: {a.selfcheck}")
    n_t, n_l = sum(1 for u in units if u.arm == "tfm"), sum(1 for u in units if u.arm == "lgb")
    done = [u for u in units if is_done(out, u)]
    print(f"units: {len(units)} ({n_t} TFM = A1, {n_l} LightGBM = A3); result files: <out>/results/<table>__s<seed>__e1_nn<k>_<tfm|lgb>.json (+ .curves.npz); labels {sorted({u.arm_label for u in units})}")
    print(f"resume state of {a.out}: " + ("absent (nothing done)" if not out.is_dir() else f"{len(done)} of {len(units)} result files exist (skipped); {len(units) - len(done)} pending"))
    lock = out / "device_lock.json"
    if lock.is_file():
        print(f"device_lock.json: tfm_device = {json.loads(lock.read_text(encoding='utf-8')).get('tfm_device')!r} (a TFM launch on another device is refused)")
    else:
        print("device_lock.json: absent (written at the first TFM launch of the run, F4)")
    src = ROOT / FLOORS_SRC
    have = [t for t in tables if (src / f"{t}.json").is_file()]
    print(f"floors: {len(have)} of {len(tables)} present in {FLOORS_SRC} (copied to <out>/floors, never overwritten)")
    print(f"memory rule: C02_FREE_MIN_GB = {FREE_MIN_GB} set in the unit process; launch needs {FREE_MIN_GB} + peak (TFM {LAUNCH_PEAK_GB['tfm']} GB, LightGBM {LAUNCH_PEAK_GB['lgb']} GB); MemGuard -> exit 3, --drive waits 60 s up to 60 times")
    print("device rule: --device cuda only for --arm tfm, with --lock-held-by (locks only CHECKED), nvidia-smi free VRAM and foreign VRAM limits, owner approval; this script never starts a GPU job by itself")
    print("commands (planned; the controller runs them one at a time):")
    for c in planned_commands(a, ks):
        print("  " + c)
    pend = [u.key for u in units if not is_done(out, u)]
    print("first pending: " + (", ".join(pend[:3]) if pend else "none"))
    return 0


# ------------------------------------------------------------------------------------------------------------------ main
def parse(argv=None):
    ap = argparse.ArgumentParser(description=STATUS)
    ap.add_argument("--out", default="runs/C02-am18-pg4")
    ap.add_argument("--arm", default="both", choices=["tfm", "lgb", "both"], help="a real run needs one arm (one device per process); both is for --dry-run")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="device of the TFM arm; the LightGBM arm is CPU only")
    ap.add_argument("--k", default=",".join(str(k) for k in K_SENS))
    ap.add_argument("--tables", default="")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--lock-held-by", default=None, help="cuda: the holder named in BOTH GPU lock places (this script only checks them)")
    ap.add_argument("--drive", action="store_true", help="relaunch this script per unit (--one-item) until the plan is complete; wait at exit 3")
    ap.add_argument("--one-item", action="store_true", help="run one pending unit, then exit 4")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--after-freeze", action="store_true", help="required to open any held-out table")
    ap.add_argument("--selfcheck", action="store_true", help="run only the k = 50 self-check units of s6 (A1 on 982 and 196, A3 on 982, 196, 1068; seed 0)")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--floors-src", default=FLOORS_SRC)
    ap.add_argument("--free-min-gb", type=float, default=FREE_MIN_GB)
    ap.add_argument("--uss-cap-gb", type=float, default=None, help="override of the host USS cap (default: roster.memory_limits of the e1_marg_tfm item)")
    ap.add_argument("--launch-peak-gb", type=float, default=None, help="override of the peak estimate added to the free-RAM floor at launch (default: TFM 2.7, LightGBM 0.4); the in-process floor is never lowered")
    ap.add_argument("--min-free-vram-gb", type=float, default=4.0)
    ap.add_argument("--max-foreign-vram-gb", type=float, default=2.0)
    ap.add_argument("--probe", type=int, default=PROBE)
    return ap.parse_args(argv)


def build_plan(a):
    cfg = read_config()
    allowed = study_tables(cfg)
    tabs = [x for x in a.tables.split(",") if x] or allowed
    unknown = [t for t in tabs if t not in allowed]
    if unknown:
        raise SystemExit(f"refused: table(s) {unknown} are not among the {len(allowed)} tables of PG4 ({','.join(allowed)}; UCI-304 is dropped by the primary)")
    ks = [int(x) for x in a.k.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]
    arms = ["tfm", "lgb"] if a.arm == "both" else [a.arm]
    return cfg, tabs, ks, seeds, plan_units(tabs, seeds, arms, ks, selfcheck=a.selfcheck)


def main(argv=None):
    a = parse(argv)
    if a.free_min_gb < FREE_MIN_GB:                                         # gate AM18 F2: the owner's 3 GB RAM floor is never lowered
        raise SystemExit(f"refused: --free-min-gb {a.free_min_gb} is below the owner floor of {FREE_MIN_GB} GB")
    out = check_out_dir(a.out)
    out = out if out.is_absolute() else ROOT / out        # a relative --out is relative to the project root (as data_loader and the dry run read it)
    if a.arm == "lgb" and a.device == "cuda":
        raise SystemExit("refused: the LightGBM arm is CPU only (use --device cpu)")
    cfg, tabs, ks, seeds, units = build_plan(a)
    if a.dry_run:
        return dry_run(a, units, tabs, ks, seeds, out)
    if a.arm == "both":
        raise SystemExit("refused: a real run needs --arm tfm or --arm lgb (one device per process)")
    if a.device == "cpu" or a.arm == "lgb":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""          # a CPU launch can never touch the GPU (before any torch import)
    if a.drive:
        cmd = [sys.executable, __file__] + [x for x in (argv if argv is not None else sys.argv[1:]) if x != "--drive"] + ["--one-item"]
        waits = 0
        while True:
            rc = subprocess.call(cmd)
            if rc == 4:
                waits = 0                                                    # gate AM18 F3: the wait budget is per stall, not per drive
                continue
            if rc == 3 and waits < 60:
                waits += 1
                time.sleep(60)
                continue
            return rc
    if not a.after_freeze:
        raise SystemExit("refusing to run: no held-out table may be opened before the freeze (pass --after-freeze; plan s9)")
    import run_main as RM
    bad = RM.check_environment()
    if bad:
        raise SystemExit("refusing a confirmatory run: environment differs from analysis/revamp/main/requirements.lock: " + "; ".join(bad))
    if read_constant("N_NEIGHBOURS") != K_PRIMARY:
        raise SystemExit("refused: constants.N_NEIGHBOURS is not 50")
    if a.arm == "tfm":
        try:
            RM.check_device_lock(out, a.device)
        except RM.DeviceLockError as e:
            raise SystemExit(f"refused: {e}")
    pending = [u for u in units if not is_done(out, u)]
    if not pending:
        print("complete", dict(done=0, skipped=len(units)))
        return 0
    from data_loader import check_table_meta, load_table
    check_table_meta(cfg, {u.table for u in pending})
    copied, kept, missing = copy_floors(ROOT / a.floors_src, out, tabs)
    if missing:
        raise SystemExit(f"refused: floors missing for {missing} in {a.floors_src}")
    import csv
    sp = Path(cfg["sign_file"])
    sign_rows = list(csv.DictReader(open(sp if sp.is_absolute() else ROOT / sp, encoding="utf-8")))
    (out / "results").mkdir(parents=True, exist_ok=True)
    meta = dict(command=" ".join([sys.executable] + sys.argv), argv=sys.argv, arm=a.arm, device=a.device, k=ks, tables=tabs, seeds=seeds, selfcheck=a.selfcheck,
                config_md5=md5(MAIN / "main_config.json"), constants_md5=md5(MAIN / "constants.py"), driver_md5=md5(__file__), python=sys.version,
                packages=RM.installed_versions(), floors=dict(copied=copied, kept=kept, source=a.floors_src), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        meta["git_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20, cwd=ROOT).stdout.strip() or None
    except Exception:  # noqa: BLE001
        meta["git_sha"] = None
    atomic_write_json(out / f"run_meta_{time.strftime('%Y%m%d_%H%M%S')}.json", meta)
    lim = launch_limits(a.arm, a.device, a.free_min_gb, a.uss_cap_gb, a.launch_peak_gb)

    def execute(u):
        import psutil
        free = psutil.virtual_memory().available / 2 ** 30
        if free < lim["launch_free_gb"]:
            from models import MemGuard
            raise MemGuard(f"launch: free={free:.2f} GB < {lim['launch_free_gb']:.2f} GB")
        guard = check_cuda(a.lock_held_by, a.min_free_vram_gb, a.max_foreign_vram_gb) if (a.device == "cuda" and u.arm == "tfm") else None
        os.environ["C02_USS_CAP_GB"] = str(lim["cap_gb"])
        os.environ["C02_FREE_MIN_GB"] = str(lim["min_free_gb"])
        table = load_table(cfg, u.table, u.seed, after_freeze=True)
        rec = execute_pg4(u, table, sign_rows, a.device if u.arm == "tfm" else "cpu", out, probe=a.probe)
        rec["memory_limits"] = lim
        if guard:
            rec["cuda_guard"] = guard
        return rec

    res = run_loop(units, execute, out, one_item=a.one_item, retry_errors=a.retry_errors)
    atomic_write_json(out / f"STATUS_{a.arm}.json", {k: (v if not isinstance(v, list) else len(v)) for k, v in res.items()})
    print(res["status"], {k: len(v) for k, v in res.items() if isinstance(v, list)})
    return EXIT[res["status"]]


if __name__ == "__main__":
    sys.exit(main())

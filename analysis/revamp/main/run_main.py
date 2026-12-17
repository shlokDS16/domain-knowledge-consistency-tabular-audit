"""Runner of the C02 main study: builds the work plan from the config and runs one item per process, resumable per (table, seed, item).

    python analysis/revamp/main/run_main.py --out runs/C02-main --dry-run                 # print the plan, run nothing, open no table
    python analysis/revamp/main/run_main.py --out runs/C02-main --after-freeze --one-item  # CPU items (default device), one unit, exit 4
    python analysis/revamp/main/run_main.py --out runs/C02-main --after-freeze --device cuda --one-item   # GPU items: only with the flag

Safety (plan s9, s10.4, s10.6): no held-out table is opened without --after-freeze AND the freeze file; GPU items never run unless
--device cuda is passed explicitly (CUDA_VISIBLE_DEVICES is blanked otherwise); a memory-cap breach is recorded as MEMCAP and never retried;
a free-RAM breach exits 3 and a relaunch resumes. Exit codes: 0 plan complete, 4 one unit done (relaunch), 3 RAM guard, 2 errors,
5 unported items skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import roster as RO  # noqa: E402


class OneItemDone(Exception):
    pass


GUARDED_PACKAGES = ("tabpfn", "tabicl", "torch", "lightgbm", "xgboost", "catboost", "interpret", "numpy", "pandas", "scikit-learn")
_DIST_ALIASES = {"interpret": ("interpret", "interpret-core")}


def _norm(name):
    return name.lower().replace("_", "-").replace(".", "-")


def parse_lock(path):
    """name -> version of the `name==version` lines of a pip freeze file (comments, editable and URL lines ignored)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-e", "-")) or "==" not in line or " @ " in line:
            continue
        n, v = line.split("==", 1)
        out[_norm(n)] = v.strip()
    return out


def check_environment(lock_path=None, packages=GUARDED_PACKAGES, installed=None):
    """Run-start guard of a confirmatory run (task S15-B1): importlib.metadata versions of the packages that decide the numbers must equal the
    pins of requirements.lock. Returns the list of mismatches ('pkg: installed X, lock Y'); empty = environment as frozen. `installed` is a
    test hook: callable name -> version or None."""
    from importlib import metadata
    lock = parse_lock(lock_path or HERE / "requirements.lock")

    def ver(n):
        try:
            return metadata.version(n)
        except metadata.PackageNotFoundError:
            return None
    ver = installed or ver
    bad = []
    for pkg in packages:
        got, dist = None, pkg
        for cand in _DIST_ALIASES.get(pkg, (pkg,)):
            got = ver(cand)
            if got is not None:
                dist = cand
                break
        want = lock.get(_norm(dist))
        if got is None:
            bad.append(f"{pkg}: not installed, lock {want}")
        elif want is None:
            bad.append(f"{pkg}: installed {got}, absent from the lock")
        elif got != want:
            bad.append(f"{pkg}: installed {got}, lock {want}")
    return bad


def installed_versions():
    from importlib import metadata
    out = {}
    for pkg in GUARDED_PACKAGES:
        for cand in _DIST_ALIASES.get(pkg, (pkg,)):
            try:
                out[pkg] = metadata.version(cand)
                break
            except metadata.PackageNotFoundError:
                out[pkg] = None
    return out


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def unit_json(out, unit):
    return Path(out) / "results" / f"{unit.key}.json"


def unit_error(out, unit):
    return Path(out) / "results" / f"{unit.key}.ERROR.txt"


def is_done(out, unit):
    return unit_json(out, unit).exists()


def blocked_by(out, unit):
    """Units whose 'needs' items are not done yet (same table and seed)."""
    miss = []
    for need in RO.ITEMS[unit.item].get("needs", []):
        n = RO.Unit(unit.table, unit.tier, unit.source_class, unit.seed, need)
        if not is_done(out, n):
            miss.append(need)
    return miss


def launch_check(lim, free_gb=None):
    """AM-04: refuse to START a unit below lim['launch_free_gb'] of free RAM (plan s10.4); raises models.MemGuard (kind 'free',
    clean exit 3, the --drive loop waits and relaunches). The floor during the unit is lim['min_free_gb'] (models.guard)."""
    if free_gb is None:
        import psutil
        free_gb = psutil.virtual_memory().available / 2 ** 30
    if free_gb < lim["launch_free_gb"]:
        from models import MemGuard
        raise MemGuard(f"launch: free={free_gb:.2f} GB < {lim['launch_free_gb']} GB")


def sim_limits(device):
    """AM-09 (PRP4-S20, 2026-11-24): memory class of the E7 simulation, which fits TabPFN (arm A1) but is not a table item, so
    memory_limits('e7_sim', ...) returns the CPU class. On the GPU it takes the GPU class of plan s10.4 (as every TFM item on the GPU,
    P3-02 / AM-04); on the CPU it keeps the CPU class (s10.13). Before AM-09 the --sim branch set neither variable, so models.guard
    used its 2.5 GB default on the GPU too."""
    if device in ("cuda", "gpu"):
        return dict(cap_gb=RO.GPU_HOST_CAP_GB, launch_free_gb=RO.GPU_TEACHER_MIN_FREE_GB, min_free_gb=RO.GPU_RUN_MIN_FREE_GB)
    return RO.memory_limits("e7_sim", "cpu")


def save_unit(out, unit, rec):
    p = unit_json(out, unit)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(rec, unit=unit.key, table=unit.table, tier=unit.tier, source_class=unit.source_class, seed=unit.seed, item=unit.item)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    tmp.replace(p)


def run_plan(plan, execute, out, one_item=False, only_ported=False, retry_errors=False, log=print, ported=RO.EXECUTORS_PORTED):
    """Execute pending units in order. execute(unit) -> record dict (with 'rows'); may raise an exception carrying .kind == 'cap' (MEMCAP,
    recorded, never retried) or 'free' (clean exit 3). Returns a dict(status, done, skipped, errors, unported, blocked)."""
    res = dict(status="complete", done=[], skipped=[], errors=[], unported=[], blocked=[], memcap=[])
    unported = [u for u in plan if u.item not in ported]
    if unported and not only_ported:
        raise SystemExit("unported items in the plan (use --only-ported to skip them): " + ", ".join(sorted({u.item for u in unported})))
    for u in plan:
        if u.item not in ported:
            res["unported"].append(u.key)
            continue
        if is_done(out, u):
            res["skipped"].append(u.key)
            log("skip (done)", u.key)
            continue
        if unit_error(out, u).exists() and not retry_errors:
            res["skipped"].append(u.key)
            log("skip (earlier error, --retry-errors to rerun)", u.key)
            continue
        miss = blocked_by(out, u)
        if miss:
            res["blocked"].append(u.key)
            log("blocked by", miss, u.key)
            continue
        t0 = time.time()
        log("start", u.key)
        try:
            rec = execute(u)
            rec["wall_s"] = time.time() - t0
            save_unit(out, u, rec)
            res["done"].append(u.key)
            log("done", u.key, f"{rec['wall_s']:.0f}s")
        except Exception as e:  # noqa: BLE001
            kind = getattr(e, "kind", None)
            if kind == "cap":
                save_unit(out, u, dict(memcap_exceeded=str(e), rows=[], wall_s=time.time() - t0))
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
    elif res["unported"]:
        res["status"] = "unported_skipped"
    return res


def env_metadata(tfm_device, pins=None):
    """Run metadata fixed with the device lock (red-team F4): torch, CUDA, driver, package versions, checkpoint sha256, precision,
    n_estimators. Best effort: a missing library records null, never raises."""
    md = dict(tfm_device=tfm_device, python=sys.version, pins=pins or {}, precision=None, n_estimators=dict(A1=2, A13=8))
    try:
        import torch
        md.update(torch=torch.__version__, cuda=torch.version.cuda, cuda_available=bool(torch.cuda.is_available()))
    except Exception:  # noqa: BLE001
        md.update(torch=None, cuda=None, cuda_available=None)
    try:
        import importlib.metadata as im
        md["packages"] = {p: im.version(p) for p in ("tabpfn", "tabicl", "lightgbm", "xgboost", "catboost", "numpy", "scipy", "scikit-learn")
                          if _has(im, p)}
    except Exception:  # noqa: BLE001
        md["packages"] = {}
    try:
        md["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True,
                                      timeout=20).stdout.strip() or None
    except Exception:  # noqa: BLE001
        md["driver"] = None
    return md


def _has(im, p):
    try:
        im.version(p)
        return True
    except Exception:  # noqa: BLE001
        return False


class DeviceLockError(RuntimeError):
    pass


def check_device_lock(out, tfm_device, meta_fn=None):
    """One device per TFM arm for the whole study (red-team F4). The first TFM launch writes device_lock.json (device + environment
    metadata); any later launch on another device raises. No mixed-device table-seed can be created by the runner."""
    p = Path(out) / "device_lock.json"
    if p.exists():
        lock = json.loads(p.read_text(encoding="utf-8"))
        if lock["tfm_device"] != tfm_device:
            raise DeviceLockError(f"TFM device is locked to {lock['tfm_device']!r}; refusing {tfm_device!r} (F4). Interrupted units rerun "
                                  f"from their start on the locked device.")
        return lock
    p.parent.mkdir(parents=True, exist_ok=True)
    lock = (meta_fn or env_metadata)(tfm_device)
    p.write_text(json.dumps(lock, indent=1, default=str), encoding="utf-8")
    return lock


def mixed_device_table_seeds(out):
    """(table, seed) pairs whose TFM-item records carry more than one device (must be empty; the analysis drops them from every test)."""
    seen = {}
    for p in (Path(out) / "results").glob("*.json"):
        js = json.loads(p.read_text(encoding="utf-8"))
        if js.get("item") in RO.TFM_ITEMS and js.get("device"):
            seen.setdefault((js["table"], js["seed"]), set()).add(js["device"])
    return sorted(k for k, v in seen.items() if len(v) > 1)


def format_plan(plan, out=None, tfm_device="cuda"):
    lines = []
    for i, u in enumerate(plan):
        st = ""
        if out is not None:
            st = " [done]" if is_done(out, u) else ""
        mem = RO.memory_limits(u.item, RO.item_device(u.item, tfm_device))
        flag = "" if u.item in RO.EXECUTORS_PORTED else " [NOT PORTED]"
        lines.append(f"{i:04d} {u.tier} {u.table:>8} s{u.seed} {u.item:<16} dev={RO.item_device(u.item)} cap={mem['cap_gb']}GB{flag}{st}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "main_config.json"))
    ap.add_argument("--out", default="runs/C02-main")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="GPU items run only with an explicit --device cuda")
    ap.add_argument("--after-freeze", action="store_true", help="required to open any held-out table (and the freeze file must exist)")
    ap.add_argument("--one-item", action="store_true", help="run one pending unit, then exit 4 (fresh process per unit)")
    ap.add_argument("--drive", action="store_true", help="relaunch this script per unit until the plan is complete")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-ported", action="store_true")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--tfm-device", default="cuda", choices=["cpu", "cuda"], help="device of ALL TFM arms for the whole study (F4); locked at first TFM launch")
    ap.add_argument("--include-pending", action="store_true", help="G1-G5: only after the owner approved that job")
    ap.add_argument("--no-exploratory", action="store_true")
    ap.add_argument("--sim", action="store_true", help="run the E7 simulation (no table) and write results/SIM__s0__e7_sim.json")
    ap.add_argument("--tables", default="")
    ap.add_argument("--items", default="")
    ap.add_argument("--probe", type=int, default=200)
    a = ap.parse_args(argv)
    cfg = RO.load_config(a.config)
    try:
        from data_loader import read_table_meta
        meta = read_table_meta(cfg)   # sizes of the tier-A tables (data-steward, post-freeze) for the A15 stability item
    except Exception:  # noqa: BLE001  (absent before the freeze: the stability item is then simply not scheduled)
        meta = None
    plan = RO.work_plan(cfg, a.device, meta=meta, include_pending=a.include_pending, items=[x for x in a.items.split(",") if x] or None,
                        tables=[x for x in a.tables.split(",") if x] or None, exploratory=not a.no_exploratory, tfm_device=a.tfm_device)
    out = Path(a.out)
    if a.dry_run:
        print(format_plan(plan, out, a.tfm_device))
        print(f"{len(plan)} units, device={a.device}")
        return 0
    if a.device != "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""   # a CPU launch can never touch the GPU
    if a.sim:   # E7 needs no table, so no freeze guard applies; it still refuses to start a GPU model without an explicit --device cuda
        from executors import execute_sim
        (out / "results").mkdir(parents=True, exist_ok=True)
        check_device_lock(out, a.device)   # the simulation fits TabPFN: same single-device rule as every TFM arm (F4)
        lim = sim_limits(a.device)   # AM-09: memory class and launch check, as execute() does for table items
        launch_check(lim)
        os.environ["C02_USS_CAP_GB"] = str(lim["cap_gb"])
        os.environ["C02_FREE_MIN_GB"] = str(lim["min_free_gb"])
        rec = execute_sim(device=a.device)
        rec["memory_limits"] = lim
        u = RO.Unit("SIM", "A", "", 0, "e7_sim")
        save_unit(out, u, rec)
        print("sim done", len(rec["rows"]), "rows")
        return 0
    if a.drive:
        cmd = [sys.executable, __file__] + [x for x in (argv or sys.argv[1:]) if x != "--drive"] + ["--one-item"]
        waits = 0
        while True:
            rc = subprocess.call(cmd)
            if rc == 4:
                continue
            if rc == 3 and waits < 60:
                waits += 1
                time.sleep(60)
                continue
            return rc
    if not a.after_freeze:
        raise SystemExit("refusing to run: no held-out table may be opened before the freeze (pass --after-freeze; plan s9)")
    bad = check_environment()
    if bad:
        raise SystemExit("refusing a confirmatory run: environment differs from analysis/revamp/main/requirements.lock: " + "; ".join(bad))
    if any(u.item in RO.TFM_ITEMS for u in plan):
        check_device_lock(out, a.tfm_device)
    from data_loader import check_table_meta, load_table
    check_table_meta(cfg, {u.table for u in plan})   # refuse before any unit if the post-freeze metadata is absent or incomplete
    import csv
    sign_rows = list(csv.DictReader(open(cfg["sign_file"] if os.path.isabs(cfg["sign_file"]) else HERE.parents[2] / cfg["sign_file"], encoding="utf-8")))
    (out / "results").mkdir(parents=True, exist_ok=True)
    meta = dict(argv=sys.argv, device=a.device, config_md5=md5(a.config), constants_md5=md5(HERE / "constants.py"),
                python=sys.version, packages=installed_versions(), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / f"run_meta_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    from executors import execute_unit
    cache = {}

    def execute(u):
        launch_check(RO.memory_limits(u.item, RO.item_device(u.item, a.tfm_device)))   # AM-04: before any table load
        key = (u.table, u.seed)
        if key not in cache:
            cache.clear()
            cache[key] = load_table(cfg, u.table, u.seed, after_freeze=True)
        lim = RO.memory_limits(u.item, RO.item_device(u.item, a.tfm_device))
        os.environ["C02_USS_CAP_GB"] = str(lim["cap_gb"])
        os.environ["C02_FREE_MIN_GB"] = str(lim["min_free_gb"])
        rec, _ = execute_unit(u, cache[key], sign_rows, a.device, probe=a.probe, out_dir=out)
        rec["memory_limits"] = lim
        return rec

    res = run_plan(plan, execute, out, one_item=a.one_item, only_ported=a.only_ported, retry_errors=a.retry_errors)
    (out / "STATUS.json").write_text(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in res.items()}), encoding="utf-8")
    print(res["status"], {k: len(v) for k, v in res.items() if isinstance(v, list)})
    return {"one_item": 4, "free_ram": 3, "errors": 2, "unported_skipped": 5, "complete": 0}[res["status"]]


if __name__ == "__main__":
    sys.exit(main())

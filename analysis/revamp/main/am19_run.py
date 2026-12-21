"""AM-19 run driver (STAGED, not applied, not frozen): second confirmatory foundation model LimiX-2, arm A25, hypothesis H1x. Plan: research/revamp/design/AM19_SECOND_MODEL_PROPOSAL.md
s1-s7 and the binding amendments s7 and s8 (8.1 self-checks, 8.5 cost and table order, 8.6 attempts, 8.8 floors, 8.9 pairing, 8.11 sidecars, 8.12 pins, 8.13 run conditions).

    python -I am19_run.py --dry-run [--tables 982,196] [--seeds 0,1,2] [--selfcheck] [--out runs/C02-am19]
    <prp4-p07 python, NO -I, PYTHONPATH=C:/Users/Shlok/envs/prp4-am19-extra;<repo>/third_party/LimiX> am19_run.py --out runs/C02-am19 --after-freeze --device cuda --lock-held-by <session> --selfcheck --drive
    <same> am19_run.py --out runs/C02-am19 --after-freeze --device cuda --lock-held-by <session> --hard-stop 19:30 --drive

One unit = (table, seed), arm A25 only (base arm, grid k = 50, 200 probe rows, tolerance 1e-3, A1 flat-row floors, no repair arm, dominance=False, stop_rule=False, as
executors.ex_e1_marg_tfm). 13 tier-A tables of main_config.json without UCI-304 x seeds 0-2 = 39 units, in the FIXED table order of plan s8.5 (982, 196, 1510, 1480, 1068, 44972, 1050,
42192, 46950, 46932, 46919, 1590, 46929), whole tables, with 982 seed 1 first as the timing unit. Per unit, in this order: <key>.curves.npz, <key>.json (rows), <key>.status.json LAST (done
marker; loss rows, exec_s, peak memory, the three self-check numbers and flags only). One fresh process per unit (--one-item exits 4; --drive relaunches). Nothing frozen is edited.

Self-checks (plan s8.1), on EVERY unit, binding for the timing unit: (i) loss of A25 below the constant arm A20 (frozen runs/C02-main rows); (ii) determinism: the same fitted model and grid input
called twice differ by at most 10 x floor_abs_p99; (iii) chunk invariance: d0 over chunk 128, 512 and 512 shifted by 37 rows at most 0.01 of the prediction range. Failure on the timing unit is abort
rule A1 (exit 6, no further unit). No function of this driver computes, prints or returns a violation rate; the result json and curves are the only files that hold one.

Refusals: --out inside any study directory (runs/C02-* other than C02-am19*); the real model on cpu (no CPU smoke of the 400M checkpoint; --stub-predictor is the wiring check, refused for
runs/C02-am19); cuda without --lock-held-by, locks not held, free VRAM below 8 GB, any foreign GPU process or utilisation above 30 %; the DRR-S23 release conditions not met at the first unit;
pin mismatch (checkpoint size/sha256, configs, limix_source.md5); a missing floor; hard stop passed; projection above 8 GPU h (exit 5, stop and ask); free RAM below 3 GB.
Exit codes: 0 complete, 1 refusal, 2 a table dropped by rule A4 / errors, 3 free-RAM guard, 4 one unit done (relaunch), 5 projection above the cap (ask the owner), 6 self-check failed (abort rule
A1), 7 hard stop or the next table does not fit.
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
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file()), HERE.parents[2])
MAIN = HERE if (HERE / "data_loader.py").is_file() else ROOT / "analysis" / "revamp" / "main"
for _p in (HERE, MAIN):                      # MAIN ends up first: the frozen modules are never shadowed by anything in this folder
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import am18_pg4_run as D18  # noqa: E402  (frozen, applied: GPU/lock/VRAM guards, floors copy, atomic writers)
import am19_limix as L  # noqa: E402

STATUS = "AM-19 run driver (STAGED, unfrozen until the apply step of the staging report)"
ARM = "A25"
ITEM = "a25_limix"
K_PRIMARY = 50
SEEDS = (0, 1, 2)
NOT_RUN_TABLES = ("UCI-304",)
TIMING_TABLE, TIMING_SEED = "982", 1
TABLE_ORDER = ("982", "196", "1510", "1480", "1068", "44972", "1050", "42192", "46950", "46932", "46919", "1590", "46929")   # plan s8.5, by size after de-duplication
PROBE = 200
IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_HARD_STOP = "2026-12-19 19:30"
HARD_STOP_CAP = "2026-12-21 12:00"            # AM-19e (was 2026-12-21 00:00 in AM-19d; 2026-12-19 19:30 before): owner delegation 2026-12-20, finish all 13 tables. AM-19d: owner extension of 2026-12-19 (Shlok, chat): finish all GPU work first; DRR Night 1 waits. Outer limit for --hard-stop.
MAX_GPU_H = 8.0
MARGIN = 1.25                                # plan s8.5
MAX_ATTEMPTS = 2                             # plan s8.6
FREE_MIN_GB = 3.0
A25_USS_CAP_GB = 14.0                        # plan s9.3 (unmeasured either way; TabPFN class is 4 GB); the 3 GB free-RAM floor and MemGuard (exit 3, wait) are the binding guards. Override --uss-cap-gb
A25_LAUNCH_PEAK_GB = 5.0                     # NOT measured: ckpt 1.6 GB + model 1.6 GB on the host at build time plus 1.8 GB. Override --launch-peak-gb
MIN_FREE_VRAM_GB = 8.0                       # plan s8.13
FLOORS_SRC = D18.FLOORS_SRC
A1_REF_DIR = "runs/C02-am18-pg4"             # exec_s of the 39 A1 units (plan s8.5 reference), two grids k = 20 and 100
A1_REF_KS = (20, 100)
PAIRING_DIR = "runs/C02-am11-overlay/results"
A20_DIR = "runs/C02-main/results"
JOBS_PY = "C:/Users/Shlok/Downloads/NRDI review paper/tools/jobs.py"
LOCK_MD = D18.LOCK_MD
LOCK_DIR = D18.LOCK_DIR
INTERPRETER = D18.INTERPRETER
EXIT = {"complete": 0, "errors": 2, "free_ram": 3, "one_item": 4, "projection": 5, "selfcheck": 6, "hard_stop": 7, "no_fit": 7}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------------------------ units and files
@dataclass(frozen=True)
class Am19Unit:
    """Duck-types roster.Unit for executors.build_ctx (table, tier, seed, item) and for the file name (key) and for the record fields."""
    table: str
    seed: int

    tier = "A"
    item = ITEM
    arm = "limix"
    k = K_PRIMARY
    arm_label = ARM

    @property
    def key(self):
        return f"{self.table}__s{self.seed}__{ITEM}"


TIMING_UNIT = Am19Unit(TIMING_TABLE, TIMING_SEED)
JITTER_ITEM = "a25_jitter"


@dataclass(frozen=True)
class Am19JitterUnit:
    """Plan s9.2: own-model numeric jitter of A25 on one table (exploratory, seed 0, after all main units). Writes ONLY <out>/floors_own/<table>.json; never floors/, never results/."""
    table: str

    seed = 0
    tier = "A"
    item = JITTER_ITEM
    arm = "limix"
    k = K_PRIMARY
    arm_label = ARM

    @property
    def key(self):
        return f"{self.table}__s0__{JITTER_ITEM}"


def is_jitter(u):
    return isinstance(u, Am19JitterUnit)


def table_sort_key(t):
    return D18.table_sort_key(t)


def study_tables(cfg=None):
    """The 13 tier-A tables of main_config.json without UCI-304 (read, not typed), in the fixed order of plan s8.5; refuses when the two lists differ."""
    got = D18.study_tables(cfg)
    if sorted(got) != sorted(TABLE_ORDER):
        raise SystemExit(f"refused: main_config tier A without UCI-304 {sorted(got)} differs from the registered table order {list(TABLE_ORDER)}")
    return list(TABLE_ORDER)


def plan_units(tables, seeds=SEEDS):
    """Whole tables in the fixed order (tables not in TABLE_ORDER sort after it), seeds ascending inside a table; the timing unit (982 seed 1) is moved to the front when planned."""
    order = {t: i for i, t in enumerate(TABLE_ORDER)}
    ts = sorted(tables, key=lambda t: (order.get(t, 99), table_sort_key(t)))
    units = [Am19Unit(t, s) for t in ts for s in sorted(seeds)]
    if TIMING_UNIT in units:
        units.remove(TIMING_UNIT)
        units.insert(0, TIMING_UNIT)
    return units


def plan_jitter_units(tables):
    """The own-model jitter units (plan s9.2): seed 0, one per table, in the order of s8.5."""
    order = {t: i for i, t in enumerate(TABLE_ORDER)}
    return [Am19JitterUnit(t) for t in sorted(tables, key=lambda t: (order.get(t, 99), table_sort_key(t)))]


def results_dir(out):
    return Path(out) / "results"


def unit_json(out, u):
    return results_dir(out) / f"{u.key}.json"


def unit_status(out, u):
    return results_dir(out) / f"{u.key}.status.json"


def attempt_dir(out, u):
    return Path(out) / "floors_own" if is_jitter(u) else results_dir(out)


def attempt_files(out, u):
    d = attempt_dir(out, u)
    return sorted(d.glob(f"{u.key}.attempt*.ERROR.txt")) if d.is_dir() else []


def memcap_marker(out, u):
    return attempt_dir(out, u) / f"{u.key}.memcap1.txt"


def floors_own_file(out, u):
    return Path(out) / "floors_own" / f"{u.table}.json"


def is_done(out, u):
    if is_jitter(u):
        return floors_own_file(out, u).exists()
    return unit_status(out, u).exists()          # plan s8.11: the sidecar is written last and is the done marker


def read_status(out, u):
    p = unit_status(out, u)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def check_out_dir(out, stub=False):
    """Refuse every study run directory: any path part `C02-*` that does not start with `C02-am19` (resolved path or the path as given); a stub run is refused for C02-am19*."""
    p = Path(out)
    parts = set(p.parts) | set(p.resolve().parts)
    bad = [x for x in parts if re.match(r"^C02-", x) and not x.startswith("C02-am19")]
    if bad:
        raise SystemExit(f"refused: --out {out} is inside a study run directory ({sorted(bad)[0]}); AM-19 writes only to runs/C02-am19")
    if stub and any(x.startswith("C02-am19") for x in parts):
        raise SystemExit("refused: --stub-predictor results never go to runs/C02-am19")
    return p


def md5_of(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def atomic_write_json(p, rec):
    D18.atomic_write_json(p, rec)


def read_constant(name):
    """A literal number or tuple of the frozen constants.py (ast.literal_eval)."""
    m = re.search(rf"^{name}\s*=\s*(.+?)\s*(#.*)?$", (MAIN / "constants.py").read_text(encoding="utf-8"), re.M)
    import ast
    return ast.literal_eval(m.group(1)) if m else None


# ------------------------------------------------------------------------------------------------------------------ time, cost, hard stop (plan s8.5)
def now_ist():
    return datetime.now(IST)


def parse_hard_stop(text):
    """'HH:MM' (on the date of DEFAULT_HARD_STOP) or 'YYYY-MM-DD HH:MM', India Standard Time."""
    text = text.strip()
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        text = DEFAULT_HARD_STOP.split()[0] + " " + text
    return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=IST)


def reference_costs(units, ref_dir=None, ks=A1_REF_KS):
    """exec_s of the A1 unit of AM-18 for every planned unit (mean of the two grids k = 20 and 100): the reference of plan s8.5. Reads the key `exec_s` of each file only.
    Raises SystemExit when a file is missing."""
    d = Path(ref_dir) if ref_dir else ROOT / A1_REF_DIR
    ref = {}
    for u in units:
        v = []
        for k in ks:
            p = d / "results" / f"{u.table}__s{u.seed}__e1_nn{k}_tfm.json"
            if not p.is_file():
                raise SystemExit(f"refused: cost reference {p} missing (plan s8.5)")
            v.append(float(json.loads(p.read_text(encoding="utf-8"))["exec_s"]))
        ref[u.key] = sum(v) / len(v)
    return ref


def projection_from_ratio(ratio, ref, margin=MARGIN):
    per = {k: float(ratio) * v * margin for k, v in ref.items()}
    tot = sum(per.values())
    return dict(ratio=float(ratio), per_unit_s=per, total_s=tot, total_h=tot / 3600.0)


def running_ratio(out, units, ref):
    """Plan s10.2: the running ratio = sum of the cost of the completed A25 main units over the sum of the matching A1 exec_s. The cost of a unit is its sidecar `exec_s` (the timing
    unit's `wall_s`, as the formula of s8.5 reads it, because it is the only measurement the projection had before); a unit without a sidecar or with a MEMCAP does not count.
    None when no unit completed."""
    num = den = 0.0
    for x in units:
        if is_jitter(x) or x.key not in ref or not is_done(out, x):
            continue
        st = read_status(out, x)
        if not st or st.get("memcap"):
            continue
        c = st.get("wall_s") if x.key == TIMING_UNIT.key else st.get("exec_s")
        if c is None:
            continue
        num += float(c)
        den += ref[x.key]
    return num / den if den > 0 else None


def unit_projection(timing_wall_s, ref, timing_key=TIMING_UNIT.key, margin=MARGIN):
    """Plan s8.5: projected total = (wall of the timing unit / exec_s of A1 on the same unit) x (sum of exec_s of the A1 units) x 1.25. Returns dict(ratio, per_unit_s, total_s, total_h)."""
    ratio = float(timing_wall_s) / ref[timing_key]
    per = {k: ratio * v * margin for k, v in ref.items()}
    tot = sum(per.values())
    return dict(ratio=ratio, per_unit_s=per, total_s=tot, total_h=tot / 3600.0)


def plan_fit(units, per_unit_s, done_keys, now, hard_stop, budget_h=None):
    """Tables run whole in plan order; a table starts only if the cumulative projection stays within the budget H (when given) and its projected end is not after the hard stop; the first
    table that does not fit stops the run and every later table is 'not run (cost)'. Returns dict(run_tables, not_run_tables, projected_end (all pending), total_h)."""
    tables = []
    for u in units:
        if u.table not in tables:
            tables.append(u.table)
    run, not_run, cum_all, cum_pending, stopped = [], [], 0.0, 0.0, False
    for t in tables:
        us = [u for u in units if u.table == t]
        allc = sum(per_unit_s[u.key] for u in us)
        pend = sum(per_unit_s[u.key] for u in us if u.key not in done_keys)
        fits = (budget_h is None or (cum_all + allc) <= budget_h * 3600.0 + 1e-9) and (now + timedelta(seconds=cum_pending + pend) <= hard_stop)
        if stopped or not fits:
            stopped = True
            not_run.append(t)
            continue
        run.append(t)
        cum_all += allc
        cum_pending += pend
    pend_all = sum(per_unit_s[u.key] for u in units if u.key not in done_keys)
    return dict(run_tables=run, not_run_tables=not_run, projected_end=(now + timedelta(seconds=pend_all)).isoformat(), total_h=sum(per_unit_s[u.key] for u in units) / 3600.0)


# ------------------------------------------------------------------------------------------------------------------ run conditions (plan s8.13, DRR-S23)
def release_conditions(jobs=None, lock_md_text=None, smi_procs=None, holder=None, drr_free=None):
    """DRR-S23's three release conditions: (1) job drr-night1 present with status ok and not alive (absent is not a release), (2) GPU_LOCK.md holder none (or this run's own holder: the controller writes the lock before the launch), (3) no
    compute process in nvidia-smi. Each argument is injectable. Returns dict(ok, conditions=[dict(n, text, ok, detail)]); SystemExit via require_release() prints the failing ones."""
    if jobs is None:
        p = subprocess.run([sys.executable, JOBS_PY, "list", "--all"], capture_output=True, text=True, timeout=60)
        jobs = json.loads(p.stdout)
    if lock_md_text is None:
        lock_md_text = Path(LOCK_MD).read_text(encoding="utf-8")
    if smi_procs is None:
        smi_procs = D18.nvsmi()["procs"]
    night = [j for j in jobs if j.get("name") == "drr-night1"]
    alive = any(j.get("alive") is True for j in night)
    m = re.search(r"^holder:[ \t]*(\S*)", lock_md_text, flags=re.M)
    h = m.group(1) if m else None
    strict = bool(night) and not alive and all(j.get("status") == "ok" for j in night)
    # AM-19b (guard only, 2026-12-18 ~23:40 IST, DRR-S23 message): Night 1 never ran; the release is "the newest drr-night1* job has ended, any status, and is not alive, and DRR-S23 confirmed the GPU free" (text given with --drr-free-confirmed).
    fam = sorted((j for j in jobs if str(j.get("name", "")).startswith("drr-night1")), key=lambda j: str(j.get("started", "")))
    newest = fam[-1] if fam else None
    relaxed = bool(newest) and newest.get("alive") is not True and newest.get("status") in ("ok", "failed", "stopped") and bool(drr_free and str(drr_free).strip())
    c = [dict(n=1, text="drr-night1 status ok and not alive (jobs.py list --all), or (AM-19b) the newest drr-night1* job ended and DRR-S23 confirmed the GPU free (--drr-free-confirmed)", ok=(strict or relaxed),
              detail=("absent" if not night and not newest else f"newest={newest.get('name') if newest else None} alive={newest.get('alive') if newest else None} status={newest.get('status') if newest else None} drr_free={'given' if drr_free else 'absent'}")),
         dict(n=2, text="GPU_LOCK.md holder none", ok=(h == "none" or (holder is not None and h == holder)), detail=f"holder={h!r}"),
         dict(n=3, text="no compute process in nvidia-smi", ok=not smi_procs, detail=f"{len(smi_procs)} process(es)")]
    return dict(ok=all(x["ok"] for x in c), conditions=c)


def require_release(**kw):
    r = release_conditions(**kw)
    bad = [x for x in r["conditions"] if not x["ok"]]
    if bad:
        raise SystemExit("refused: DRR-S23 release condition(s) not met: " + "; ".join(f"({x['n']}) {x['text']} FAILS [{x['detail']}]" for x in bad))
    return r


# ------------------------------------------------------------------------------------------------------------------ per-unit checks (floors, pairing, A20)
def copy_floors_checked(src, out, tables):
    """Plan s8.8: floors/<t>.json byte for byte from the AM-11 overlay, md5 equality checked; a missing source floor or a destination that differs from the source refuses."""
    copied, kept, missing = D18.copy_floors(src, out, tables)
    if missing:
        raise SystemExit(f"refused: floors missing for {missing} in {src} (executors.read_floor would return None and switch the flat-row rule off)")
    bad = [t for t in tables if md5_of(Path(src) / f"{t}.json") != md5_of(Path(out) / "floors" / f"{t}.json")]
    if bad:
        raise SystemExit(f"refused: floors of {bad} in {out}/floors differ from {src}")
    return copied, kept


def check_x_pairing(sink, ref_npz, base_arm="A1"):
    """Plan s8.9: the stored x grids of the unit equal bit for bit those of the A1 unit tfm_grid (x arrays only). sink: {(arm, feature, fold): (x_grid, curve)}. Raises RuntimeError
    on any difference or when the reference file is missing. Returns the number of grids compared."""
    import numpy as np
    p = Path(ref_npz)
    if not p.is_file():
        raise RuntimeError(f"x-grid reference {p} missing")
    z = np.load(p)
    n = 0
    for (arm, name, fold), (xg, _f) in sink.items():
        key = f"{base_arm}__{name}__f{fold}__x"
        if key not in z.files:
            raise RuntimeError(f"x-grid pairing: {key} not in {p.name}")
        if not np.array_equal(np.asarray(xg), z[key], equal_nan=True):          # NaN grid entries (a NaN-heavy feature) compare equal at the same positions
            raise RuntimeError(f"x-grid pairing: {arm}/{name}/fold {fold} differs from {p.name}")
        n += 1
    if not n:
        raise RuntimeError("x-grid pairing: no grid to compare")
    return n


def frozen_a20_loss(table, seed, a20_dir=None):
    """Loss of the constant arm A20 on (table, seed) from the frozen runs/C02-main rows (plan s8.1 i); reads the arm A20 loss row only."""
    p = Path(a20_dir) if a20_dir else ROOT / A20_DIR
    p = p / f"{table}__s{seed}__baselines.json"
    if not p.is_file():
        return None
    for r in json.loads(p.read_text(encoding="utf-8")).get("rows", []):
        if r.get("arm") == "A20" and r.get("metric") == "loss":
            return float(r["value"])
    return None


# ------------------------------------------------------------------------------------------------------------------ the unit body (heavy modules injected for tests)
def make_mods():
    import executors as EX
    import models as M
    import engine as ENG
    return type("Mods", (), dict(EX=EX, M=M, ENG=ENG))


def run_selfchecks(ctx, predictor, mods, a25_loss, a20_loss, n_probe=60):
    """Plan s8.1 on the unit's own data: grid input = the first feature's 21-point k = 50 grids of the first `n_probe` probe rows of fold 0 (about 1,320 rows (22 points per row), so chunks 128, 512 and the
    37-row shift all differ). (ii) the same fitted model, same input, twice; (iii) chunk 128, 512, 512 shifted by 37. Loss, differences and flags only."""
    M, ENG = mods.M, mods.ENG
    tr, te = ctx.folds[0]
    Xtr, ytr = ctx.X[tr], ctx.y[tr]
    pi = ENG.probe_rows(ctx.seed * 100 + 0, len(te), ctx.probe)[:n_probe]
    Xp = ctx.X[te][pi]
    col = ctx.feats[0][1]
    xg = ENG.knn_grid(Xtr, Xp, col, ctx.cat, ngrid=21, lo=0.05, hi=0.95)
    Xe = ENG.expand(Xp.copy(), col, xg)

    def fitted(chunk, shift=0):
        return L.LimiXTFM(predictor, ctx.task, chunk, M.guard, shift).fit(Xtr, ytr)
    m512 = fitted(L.CHUNK)
    p1 = L.limix_predict(m512, Xe, ctx.task, M.guard)
    p2 = L.limix_predict(m512, Xe, ctx.task, M.guard)
    p128 = L.limix_predict(fitted(L.CHUNK_ALT), Xe, ctx.task, M.guard)
    pshift = L.limix_predict(fitted(L.CHUNK, L.SHIFT), Xe, ctx.task, M.guard)
    out = L.selfcheck_summary(L.check_loss_against_a20(a25_loss, a20_loss), L.check_determinism(p1, p2, ctx.floor), L.check_chunk_invariance(p128, p1, pshift))
    out["input_rows"] = int(len(Xe))
    return out


def execute_a25(unit, table, sign_rows, device, out_dir, probe=PROBE, mods=None, predictor_factory=None, pairing_dir=None, a20_dir=None):
    """One unit on an already loaded table. mods: namespace with EX (executors), M (models), ENG (engine); predictor_factory(task, seed, device) -> (predictor, meta)."""
    mods = mods or make_mods()
    EX, M = mods.EX, mods.M
    ctx = EX.build_ctx(unit, table, sign_rows, device, probe, None, out_dir)
    if ctx.floor is None:
        raise RuntimeError(f"no A1 flat-row floor for table {unit.table} in {out_dir}/floors (plan s8.8): refused")
    L.set_unit_seed(unit.seed)
    t0 = time.time()
    predictor, meta = predictor_factory(ctx.task, unit.seed, device)
    sink, state = {}, {}
    fit = L.limix_fit(predictor, ctx.task, state, L.CHUNK, M.guard)
    rows = EX._suite(ctx, fit, ARM, {}, dominance=False, stop_rule=False, curve_sink=sink)
    pairs = check_x_pairing(sink, Path(pairing_dir or ROOT / PAIRING_DIR) / f"{unit.table}__s{unit.seed}__tfm_grid.curves.npz")
    lr = [r for r in rows if r.get("metric") == "loss" and r.get("arm") == ARM]
    a25_loss = float(lr[0]["value"]) if len(lr) == 1 else None
    sc = run_selfchecks(ctx, predictor, mods, a25_loss, frozen_a20_loss(unit.table, unit.seed, a20_dir))
    rec = dict(rows=rows, features=[f[0] for f in ctx.feats], device=device, curves_file=D18.save_curves(out_dir, unit, sink), k=K_PRIMARY, arm_label=ARM,
               n_train=int(len(ctx.folds[0][0])), K=ctx.K, flat_floor_used=ctx.floor, limix=meta, x_pairing_grids=pairs, selfcheck=sc, **state)
    rec["exec_s"] = time.time() - t0
    rec["peak_uss_gb"] = M.S.peak_uss / 2 ** 30
    return rec


def execute_jitter(unit, table, sign_rows, device, out_dir, probe=PROBE, mods=None, predictor_factory=None):
    """Plan s9.2, modelled on executors.ex_jitter (never called) with the LimiX adapter: identical seed, the same fitted model, repeated and with a permuted batch order, fold 0, probe rows, the grid of
    every constrained feature. Returns the record that the loop writes to <out>/floors_own/<table>.json (floor_abs_p99, floor_rel_p99, tol_10x, per-feature relative floors, the A1 floor beside it as
    context). Reads floors/ (for the A1 floor) only; writes nothing itself; never reads results/."""
    import numpy as np
    mods = mods or make_mods()
    EX, M, ENG = mods.EX, mods.M, mods.ENG
    ctx = EX.build_ctx(unit, table, sign_rows, device, probe, None, out_dir)
    L.set_unit_seed(0)
    t0 = time.time()
    predictor, meta = predictor_factory(ctx.task, 0, device)
    state = {}
    pred = L.limix_fit(predictor, ctx.task, state, L.CHUNK, M.guard)
    tr, te = ctx.folds[0]
    Xtr, ytr = ctx.X[tr], ctx.y[tr]
    Xp = ctx.X[te][ENG.probe_rows(ctx.seed * 100, len(te), ctx.probe)]
    pr = pred(Xtr, ytr)
    rel, ab, per_feature = [], [], {}
    for name, c, s_ in ctx.feats:
        xg = ENG.knn_grid(Xtr, Xp, c, ctx.cat)
        big = ENG.expand(Xp.copy(), c, xg)
        perm = np.random.RandomState(3).permutation(len(big))
        base = np.asarray(pr(big), float)
        rep = np.asarray(pr(big), float)
        o = np.asarray(pr(big[perm]), float)
        pm = np.empty_like(o)
        pm[perm] = o
        rg = base.reshape(xg.shape).max(1) - base.reshape(xg.shape).min(1)
        ok = rg > 0
        frel = []
        for v in (rep, pm):
            d = np.abs(v - base).reshape(xg.shape)
            if ok.any():
                frel.append((d[ok] / rg[ok][:, None]).ravel())
            ab.append(d.ravel())
        if frel:
            rel += frel
            per_feature[name] = float(np.percentile(np.concatenate(frel), 99))
    floor_rel = float(np.percentile(np.concatenate(rel), 99)) if rel else 0.0
    floor_abs = float(np.percentile(np.concatenate(ab), 99)) if ab else 0.0
    return dict(table=unit.table, seed=0, arm=ARM, item=JITTER_ITEM, device=device, chunk=L.CHUNK, floor_abs_p99=floor_abs, floor_rel_p99=floor_rel, above_1e4=bool(floor_rel > read_constant("JITTER_FLOOR_FLAG")),
                tol_10x=max(read_constant("E1_TOLERANCE"), 10 * floor_rel), per_feature_rel_p99=per_feature, a1_floor_abs_p99=ctx.floor, limix=meta, exploratory=True,
                context_only="tolerance context; never replaces the A1 floors in any primary or in H1x (plan s9.2)", exec_s=time.time() - t0, **state)


def status_record(unit, rec, attempt):
    """The sidecar of plan s8.11: loss rows, exec_s, peak memory, the three self-check numbers and flags. Nothing else of the result is copied."""
    sc = rec.get("selfcheck")
    return dict(unit=unit.key, table=unit.table, seed=unit.seed, attempt=attempt, memcap=bool(rec.get("memcap_exceeded")), wall_s=rec.get("wall_s"), exec_s=rec.get("exec_s"),
                peak_uss_gb=rec.get("peak_uss_gb"), device=rec.get("device"), curves_file=rec.get("curves_file"), x_pairing_grids=rec.get("x_pairing_grids"),
                loss_rows=[dict(arm=r["arm"], metric="loss", value=r["value"]) for r in rec.get("rows", []) if r.get("metric") == "loss"], selfcheck=sc,
                limix={k: (rec.get("limix") or {}).get(k) for k in ("seed", "arch_version", "model_sha256", "config_md5", "chunk", "deterministic", "triton_shim", "rmsnorm_impl", "rmsnorm_keys_changed", "mix_precision")})


# ------------------------------------------------------------------------------------------------------------------ the loop (resume, one-item, attempts, gate)
def run_loop(units, execute, out, one_item=False, gate=None, log=log):
    """Execute pending units in order (main units first, then the exploratory own-model jitter units). is_done = sidecar present (jitter: floors_own file). execute(unit) -> record.
    Exception kinds: .kind == 'free' -> clean stop (no result); .kind == 'cap' (MEMCAP, plan s9.3) -> recorded by a marker file and retried once, a REPEATED cap is a failed attempt (plan s8.6); anything
    else is a FAILED ATTEMPT: <key>.attempt<N>.ERROR.txt. After two failed attempts of a main unit the table is dropped (its other units, jitter included, are skipped); a failed jitter unit
    never affects a table or the exit code. gate(unit) -> None or (status, message) stops the loop before the unit (self-check, projection, fit, hard stop)."""
    res = dict(status="complete", done=[], skipped=[], errors=[], memcap=[], dropped_tables=[], jitter_failed=[])
    failed = {u.table for u in units if not is_jitter(u) and len(attempt_files(out, u)) >= MAX_ATTEMPTS and not is_done(out, u)}
    res["dropped_tables"] = sorted(failed)
    for u in units:
        if is_done(out, u):
            res["skipped"].append(u.key)
            continue
        if u.table in failed or (is_jitter(u) and len(attempt_files(out, u)) >= MAX_ATTEMPTS):
            res["skipped"].append(u.key)
            if is_jitter(u) and u.table not in failed:
                res["jitter_failed"].append(u.key)
            continue
        g = gate(u) if gate else None
        if g:
            res["status"] = g[0]
            log(g[1])
            return res
        n_att = len(attempt_files(out, u))
        t0 = time.time()
        log("start", u.key, f"(attempt {n_att + 1})")
        failed_attempt = False
        try:
            rec = execute(u)
            rec["wall_s"] = time.time() - t0
            rec = dict(rec, unit=u.key, table=u.table, tier=u.tier, seed=u.seed, item=u.item, arm=u.arm, k=u.k, arm_label=u.arm_label)
            if is_jitter(u):
                atomic_write_json(floors_own_file(out, u), rec)               # the ONLY file a jitter unit writes (plus its error files), in floors_own/
            else:
                atomic_write_json(unit_json(out, u), rec)                      # curves were written inside execute; the sidecar goes LAST
                atomic_write_json(unit_status(out, u), status_record(u, rec, n_att + 1))
            res["done"].append(u.key)
            log("done", u.key, f"{rec['wall_s']:.0f}s")
        except Exception as e:  # noqa: BLE001
            kind = getattr(e, "kind", None)
            if kind == "free":
                res["status"] = "free_ram"
                log("free-RAM guard: exit cleanly, relaunch resumes:", u.key, e)
                return res
            if kind == "cap" and not memcap_marker(out, u).exists():
                memcap_marker(out, u).parent.mkdir(parents=True, exist_ok=True)
                memcap_marker(out, u).write_text(str(e), encoding="utf-8")
                res["memcap"].append(u.key)
                log("MEMCAP (first): marker written, the unit is retried once; a repeated MEMCAP is a failed attempt:", u.key, e)
            else:
                failed_attempt = True
                p = attempt_dir(out, u) / f"{u.key}.attempt{n_att + 1}.ERROR.txt"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(("MEMCAP repeated\n" if kind == "cap" else "") + traceback.format_exc(), encoding="utf-8")
                res["errors"].append(u.key)
                log("FAILED ATTEMPT", n_att + 1, u.key, traceback.format_exc()[-300:])
        if failed_attempt and not is_jitter(u) and n_att + 1 >= MAX_ATTEMPTS:
            failed.add(u.table)
            res["dropped_tables"] = sorted(failed)
            log("table dropped by the missing-arm rule (A4, two failed attempts):", u.table)
        if one_item:
            res["status"] = "one_item"
            return res
    if res["dropped_tables"]:
        res["status"] = "errors"
    return res


def make_gate(out, units, ref, hard_stop, budget_h, max_gpu_h, now_fn=now_ist):
    """The checks before every unit (plan s8.1, s8.5, s8.13)."""
    def gate(u):
        now = now_fn()
        if now > hard_stop:
            return ("hard_stop", f"HARD STOP {hard_stop.isoformat()} passed ({now.isoformat()}): no unit is started")
        if u.key == TIMING_UNIT.key:
            return None
        st = read_status(out, TIMING_UNIT)
        if st is None or st.get("memcap") or not st.get("selfcheck"):
            return ("projection", "the timing unit (982 seed 1) has no usable result: stop and ask (abort rule A1 or A4)")
        sc = st["selfcheck"]
        if not sc.get("passed"):
            return ("selfcheck", "ABORT RULE A1: self-check of the timing unit failed (loss vs constant, determinism or chunk d0). Switch to Mitra-v2 once, logged before any result is opened; owner decides")
        rr = running_ratio(out, units, ref)                     # plan s10.2: recomputed at every gate call, hence before every table
        pr = projection_from_ratio(rr, ref) if rr is not None else unit_projection(st["wall_s"], ref)
        if not is_jitter(u) and now + timedelta(seconds=pr["per_unit_s"].get(u.key, 0.0)) > hard_stop:
            return ("no_fit", f"unit {u.key} (projected {pr['per_unit_s'].get(u.key, 0.0):.0f} s) does not end before the hard stop {hard_stop.isoformat()}; not started")
        done = {x.key for x in units if is_done(out, x)}
        if is_jitter(u):    # plan s9.2: exploratory, after the main units, skipped (not replaced) when time ends the run first; cost guess = a quarter of the table's seed-0 unit
            est = 0.25 * pr["per_unit_s"].get(f"{u.table}__s0__{ITEM}", 0.0)
            if now + timedelta(seconds=est) > hard_stop:
                return ("no_fit", f"own-model jitter of table {u.table} does not fit before the hard stop; skipped (exploratory)")
            return None
        fit = plan_fit([x for x in units if not is_jitter(x)], pr["per_unit_s"], done, now, hard_stop, budget_h)
        if pr["total_h"] > max_gpu_h and budget_h is None:
            return ("projection", f"PROJECTION {pr['total_h']:.2f} GPU h above the {max_gpu_h} h cap (rule A2): stop and ask the owner (--budget-gpu-h H runs whole tables within H)")
        if u.table not in fit["run_tables"] and not any(x.table == u.table and x.key in done for x in units):
            return ("no_fit", f"table {u.table} does not fit (budget {budget_h}, hard stop {hard_stop.isoformat()}); not run (cost): {fit['not_run_tables']}")
        return None
    return gate


def timing_report(out, ref, hard_stop, units, now_fn=now_ist, say=log):
    """Printed after the timing unit: elapsed, projection of total GPU h and the end, the three self-check numbers. Returns dict or None."""
    st = read_status(out, TIMING_UNIT)
    if not st or st.get("memcap"):
        return None
    pr = unit_projection(st["wall_s"], ref)
    done = {x.key for x in units if is_done(out, x)}
    fit = plan_fit(units, pr["per_unit_s"], done, now_fn(), hard_stop)
    sc = st["selfcheck"]
    say(f"timing unit {TIMING_UNIT.key}: elapsed {st['wall_s']:.0f} s (exec {st['exec_s']:.0f} s); ratio to A1 {pr['ratio']:.2f}; projected total {pr['total_h']:.2f} GPU h (cap {MAX_GPU_H}); projected end {fit['projected_end']} (hard stop {hard_stop.isoformat()})")
    say(f"self-check: loss A25 {sc['loss']['loss_a25']} vs A20 {sc['loss']['loss_a20']} pass={sc['loss']['passed']}; determinism max|d| {sc['determinism']['max_abs_diff']} tol {sc['determinism']['tol_abs']} pass={sc['determinism']['passed']}; "
        f"chunk d0 {sc['chunk']['d0']} (share of range {sc['chunk'].get('d0_share')}) abort tol {sc['chunk']['tol_abs']} pass={sc['chunk']['passed']}; diagnostic 0.01 tol {sc['chunk'].get('diag_tol_abs')} pass={sc['chunk'].get('diag_passed')}; abort rule A1: {sc['abort_rule_a1']}")
    return dict(projection={k: v for k, v in pr.items() if k != "per_unit_s"}, fit=fit, selfcheck=sc)


# ------------------------------------------------------------------------------------------------------------------ launch limits
def launch_limits(device, free_min=FREE_MIN_GB, uss_cap_gb=None, peak_gb=None):
    return dict(cap_gb=float(uss_cap_gb) if uss_cap_gb else A25_USS_CAP_GB, min_free_gb=free_min, launch_free_gb=free_min + (A25_LAUNCH_PEAK_GB if peak_gb is None else float(peak_gb)))


# ------------------------------------------------------------------------------------------------------------------ dry run
def planned_commands(a):
    py = f'$env:PYTHONPATH="{L.EXTRA_SITE};{L.LIMIX_ROOT.as_posix()}"; $env:CUDA_LAUNCH_BLOCKING=$null; '
    base = f'{py}& {INTERPRETER} "{ROOT.as_posix()}/analysis/revamp/main/am19_run.py" --out {a.out} --after-freeze --device cuda --lock-held-by {a.lock_held_by or "<session>"} --hard-stop {a.hard_stop}'
    return [f"{base} --selfcheck --drive          # first GPU job: the timing unit 982 seed 1 with the three self-checks (nothing else runs)", f"{base} --drive          # only after the self-check passed and the owner approved the projection"]


def dry_run(a, units, tables, out):
    print(STATUS)
    print("mode: dry run (imports no numpy, torch or lightgbm; writes nothing)")
    assert read_constant("N_NEIGHBOURS") == K_PRIMARY, "constants.N_NEIGHBOURS is not 50"
    print(f"registered k = {K_PRIMARY} (constants.N_NEIGHBOURS = {read_constant('N_NEIGHBOURS')}); probe rows {read_constant('PROBE_ROWS')}; tolerance {read_constant('E1_TOLERANCE')}; d0 diagnostic share {read_constant('STOP_RULE_D0_MAX_REL')} (abort share {L.D0_ABORT_REL}, plan s9.1); shifts {read_constant('STOP_RULE_SHIFTS')}")
    print(f"tables ({len(tables)}): {','.join(tables)}; seeds {list(a.seeds_list)}; selfcheck units only: {a.selfcheck}")
    nj = sum(1 for u in units if is_jitter(u))
    print(f"units: {len(units) - nj} (arm {ARM} only) + {nj} exploratory own-model jitter units (seed 0, after the main units, written only to <out>/floors_own/<table>.json); first (timing unit): {units[0].key if units else None}; file names <table>__s<seed>__{ITEM}.json / .curves.npz / .status.json; order whole tables: {' '.join(dict.fromkeys(u.table for u in units if not is_jitter(u)))}")
    src = ROOT / FLOORS_SRC
    have = [t for t in tables if (src / f"{t}.json").is_file()]
    print(f"floors: {len(have)} of {len(tables)} present in {FLOORS_SRC} (copied byte for byte to <out>/floors, md5 checked; a missing floor refuses)")
    main = [u for u in units if not is_jitter(u)]
    ref_ok = [u for u in main if all((ROOT / A1_REF_DIR / "results" / f"{u.table}__s{u.seed}__e1_nn{k}_tfm.json").is_file() for k in A1_REF_KS)]
    print(f"cost reference (A1 exec_s, {A1_REF_DIR}): {len(ref_ok)} of {len(main)} units; cap {MAX_GPU_H} GPU h, margin {MARGIN}; hard stop {parse_hard_stop(a.hard_stop).isoformat()}")
    pairing = [u for u in main if (ROOT / PAIRING_DIR / f"{u.table}__s{u.seed}__tfm_grid.curves.npz").is_file()]
    a20 = [u for u in main if frozen_a20_loss(u.table, u.seed) is not None]
    print(f"x-grid pairing references (tfm_grid.curves.npz): {len(pairing)} of {len(main)}; frozen A20 loss rows: {len(a20)} of {len(main)}")
    ck = Path(L.CKPT_PATH)
    print(f"pins: checkpoint {'present' if ck.is_file() else 'ABSENT'}, bytes {ck.stat().st_size if ck.is_file() else None} (pinned {L.CKPT_BYTES}), sha256 pinned {L.CKPT_SHA256[:16]}... (hashed once at the first launch, cached in <out>/ckpt_verified.json); "
          f"repo {L.HF_REPO} commit {L.HF_COMMIT[:12]}; licence md5 {L.LICENCE_MD5}; configs {L.CONFIG_FILES}; pin file {'present' if L.PIN_FILE.is_file() else 'ABSENT'}; limix_source.md5 {'present' if L.SOURCE_MD5_FILE.is_file() else 'ABSENT'}")
    if a.resume_state:
        done = [u for u in units if is_done(out, u)]
        print(f"resume state of {a.out}: " + ("absent (nothing done)" if not out.is_dir() else f"{len(done)} of {len(units)} sidecars exist (skipped); {len(units) - len(done)} pending"))
    else:
        print("resume state: not probed (staging does not look at runs/C02-am19; pass --resume-state at run time)")
    print(f"memory rule: C02_FREE_MIN_GB = {FREE_MIN_GB} in the unit process; launch needs {FREE_MIN_GB} + {A25_LAUNCH_PEAK_GB} GB (unmeasured); host USS cap {A25_USS_CAP_GB} GB (unmeasured, plan s9.3); a MEMCAP is retried once, a repeated one is a failed attempt; MemGuard -> exit 3, --drive waits 60 s up to 60 times")
    print("device rule: cuda only for the real model; locks only CHECKED (GPU_LOCK.md holder = --lock-held-by, a lock file naming it); free VRAM >= 8 GB; no foreign GPU process; DRR-S23 release conditions at the first unit; nothing here starts a GPU job")
    print("commands (planned; the controller runs them one at a time, after the independent gate and the freeze):")
    for c in planned_commands(a):
        print("  " + c)
    pend = [u.key for u in units if not (a.resume_state and is_done(out, u))]
    print("first pending: " + (", ".join(pend[:3]) if pend else "none"))
    return 0


# ------------------------------------------------------------------------------------------------------------------ main
def parse(argv=None):
    ap = argparse.ArgumentParser(description=STATUS)
    ap.add_argument("--out", default="runs/C02-am19")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="the real model runs on cuda only; cpu is for --stub-predictor")
    ap.add_argument("--tables", default="")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--lock-held-by", default=None)
    ap.add_argument("--drr-free-confirmed", default=None, help="AM-19b: the text of DRR-S23's confirmation that the GPU is free (needed when drr-night1 did not end with status ok)")
    ap.add_argument("--drive", action="store_true")
    ap.add_argument("--one-item", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume-state", action="store_true", help="dry run: also stat the out directory (not used while staging)")
    ap.add_argument("--after-freeze", action="store_true")
    ap.add_argument("--selfcheck", action="store_true", help="run only the timing unit (982 seed 1) with its self-checks")
    ap.add_argument("--stub-predictor", action="store_true", help="wiring check with a kNN stand-in on cpu; refused for runs/C02-am19")
    ap.add_argument("--hard-stop", default=DEFAULT_HARD_STOP.split()[1], help="HH:MM IST on 2026-12-19 (or 'YYYY-MM-DD HH:MM'); every launch refuses after it")
    ap.add_argument("--max-gpu-h", type=float, default=MAX_GPU_H, help="projection cap (rule A2); only the owner raises it")
    ap.add_argument("--budget-gpu-h", type=float, default=None, help="owner budget H: whole tables in the fixed order while the cumulative projection stays within H")
    ap.add_argument("--no-jitter", action="store_true", help="omit the 13 exploratory own-model jitter units (plan s9.2)")
    ap.add_argument("--limix-deterministic", action="store_true", help="pass deterministic=True to LimiXPredictor (torch.use_deterministic_algorithms); only if the determinism self-check fails")
    ap.add_argument("--limix-fp32", action="store_true", help="mix_precision=False (fp32 forward): only after a non-finite fp16 output, never as a tuning knob")
    ap.add_argument("--floors-src", default=FLOORS_SRC)
    ap.add_argument("--free-min-gb", type=float, default=FREE_MIN_GB)
    ap.add_argument("--uss-cap-gb", type=float, default=None)
    ap.add_argument("--launch-peak-gb", type=float, default=None)
    ap.add_argument("--min-free-vram-gb", type=float, default=MIN_FREE_VRAM_GB)
    ap.add_argument("--max-foreign-vram-gb", type=float, default=2.0)
    ap.add_argument("--probe", type=int, default=PROBE)
    a = ap.parse_args(argv)
    a.seeds_list = [int(x) for x in a.seeds.split(",") if x]
    return a


def build_plan(a):
    cfg = D18.read_config()
    allowed = study_tables(cfg)
    tabs = [x for x in a.tables.split(",") if x] or allowed
    unknown = [t for t in tabs if t not in allowed]
    if unknown:
        raise SystemExit(f"refused: table(s) {unknown} are not among the {len(allowed)} tables of AM-19 ({','.join(allowed)}; UCI-304 is dropped by the primary)")
    units = plan_units(tabs, a.seeds_list)
    if a.selfcheck:
        units = [u for u in units if u == TIMING_UNIT] or [TIMING_UNIT]
    elif not a.no_jitter:
        units = units + plan_jitter_units(tabs)                  # plan s9.2: after all main units, order of s8.5
    return cfg, tabs, units


def main(argv=None):
    a = parse(argv)
    if a.free_min_gb < FREE_MIN_GB:
        raise SystemExit(f"refused: --free-min-gb {a.free_min_gb} is below the owner floor of {FREE_MIN_GB} GB")
    if a.min_free_vram_gb < MIN_FREE_VRAM_GB:
        raise SystemExit(f"refused: --min-free-vram-gb {a.min_free_vram_gb} is below the registered {MIN_FREE_VRAM_GB} GB")
    out = check_out_dir(a.out, stub=a.stub_predictor)
    out = out if out.is_absolute() else ROOT / out
    hard_stop = parse_hard_stop(a.hard_stop)
    if hard_stop > parse_hard_stop(HARD_STOP_CAP):
        raise SystemExit("refused: --hard-stop is later than the registered 2026-12-21 12:00 IST (owner extension, AM-19d/AM-19e; was 2026-12-19 19:30, DRR-S23)")
    cfg, tabs, units = build_plan(a)
    if a.dry_run:
        return dry_run(a, units, tabs, out)
    if a.device == "cpu" and not a.stub_predictor:
        raise SystemExit("refused: the real LimiX-2 runs on cuda only (no CPU smoke of the 400M checkpoint, DRR-S23); --stub-predictor is the wiring check")
    if a.stub_predictor and a.device != "cpu":
        raise SystemExit("refused: --stub-predictor runs on cpu")
    if now_ist() > hard_stop:
        raise SystemExit(f"refused: hard stop {hard_stop.isoformat()} passed")
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.drive:
        cmd = [sys.executable, __file__] + [x for x in (argv if argv is not None else sys.argv[1:]) if x != "--drive"] + ["--one-item"]
        waits = 0
        while True:
            if now_ist() > hard_stop:
                log(f"HARD STOP {hard_stop.isoformat()}: no new unit is started")
                return EXIT["hard_stop"]
            rc = subprocess.call(cmd)
            if rc == EXIT["one_item"]:
                waits = 0
                continue
            if rc == EXIT["free_ram"] and waits < 60:
                waits += 1
                time.sleep(60)
                continue
            return rc
    if not a.after_freeze:
        raise SystemExit("refusing to run: no held-out table may be opened before the freeze (pass --after-freeze)")
    import run_main as RM
    bad = RM.check_environment()
    if bad:
        raise SystemExit("refusing a confirmatory run: environment differs from requirements.lock: " + "; ".join(bad))
    if read_constant("N_NEIGHBOURS") != K_PRIMARY or read_constant("STOP_RULE_SHIFTS")[0] != L.SHIFT or read_constant("STOP_RULE_D0_MAX_REL") != L.D0_DIAG_REL:
        raise SystemExit("refused: constants.N_NEIGHBOURS / STOP_RULE_SHIFTS / STOP_RULE_D0_MAX_REL differ from the AM-19 registration")
    if not a.stub_predictor:
        try:
            RM.check_device_lock(out, a.device)
        except RM.DeviceLockError as e:
            raise SystemExit(f"refused: {e}")
    pending = [u for u in units if not is_done(out, u)]
    all_units = plan_units(tabs, a.seeds_list)
    ref = reference_costs(all_units)
    if not pending:
        env_after = RM.check_environment()
        print("complete", dict(done=0, skipped=len(units)), "environment after the last unit:", "unchanged" if not env_after else env_after)
        timing_report(out, ref, hard_stop, all_units)
        return 0 if not env_after else 1
    first_launch = not any(is_done(out, u) for u in units)
    pin = None
    if not a.stub_predictor:
        pin = L.check_pins(stamp=out / "ckpt_verified.json")
        if first_launch:
            require_release(holder=a.lock_held_by, drr_free=a.drr_free_confirmed)
    from data_loader import check_table_meta, load_table
    check_table_meta(cfg, {u.table for u in pending})
    copied, kept = copy_floors_checked(ROOT / a.floors_src, out, tabs)
    import csv
    sp = Path(cfg["sign_file"])
    sign_rows = list(csv.DictReader(open(sp if sp.is_absolute() else ROOT / sp, encoding="utf-8")))
    (out / "results").mkdir(parents=True, exist_ok=True)
    meta = dict(command=" ".join([sys.executable] + sys.argv), argv=sys.argv, arm=ARM, device=a.device, tables=tabs, seeds=a.seeds_list, selfcheck=a.selfcheck, stub=a.stub_predictor,
                config_md5=md5_of(MAIN / "main_config.json"), constants_md5=md5_of(MAIN / "constants.py"), driver_md5=md5_of(__file__), limix_md5=md5_of(L.__file__ if hasattr(L, "__file__") else HERE / "am19_limix.py"),
                python=sys.version, packages=RM.installed_versions(), floors=dict(copied=copied, kept=kept, source=a.floors_src), pins=pin, hard_stop=hard_stop.isoformat(),
                max_gpu_h=a.max_gpu_h, budget_gpu_h=a.budget_gpu_h, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        meta["git_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20, cwd=ROOT).stdout.strip() or None
    except Exception:  # noqa: BLE001
        meta["git_sha"] = None
    atomic_write_json(out / f"run_meta_{time.strftime('%Y%m%d_%H%M%S')}.json", meta)
    lim = launch_limits(a.device, a.free_min_gb, a.uss_cap_gb, a.launch_peak_gb)

    def factory(task, seed, device):
        if a.stub_predictor:
            return L.StubPredictor(seed), dict(seed=int(seed), device=device, stub=True)
        return L.build_predictor(task, seed, device, deterministic=a.limix_deterministic, mix_precision=not a.limix_fp32)

    def execute(u):
        import psutil
        free = psutil.virtual_memory().available / 2 ** 30
        if free < lim["launch_free_gb"]:
            from models import MemGuard
            raise MemGuard(f"launch: free={free:.2f} GB < {lim['launch_free_gb']:.2f} GB")
        guard = D18.check_cuda(a.lock_held_by, a.min_free_vram_gb, a.max_foreign_vram_gb) if a.device == "cuda" else None
        os.environ["C02_USS_CAP_GB"] = str(lim["cap_gb"])
        os.environ["C02_FREE_MIN_GB"] = str(lim["min_free_gb"])
        table = load_table(cfg, u.table, u.seed, after_freeze=True)
        if is_jitter(u):
            rec = execute_jitter(u, table, sign_rows, a.device, out, probe=a.probe, predictor_factory=factory)
        else:
            rec = execute_a25(u, table, sign_rows, a.device, out, probe=a.probe, predictor_factory=factory)
        rec["memory_limits"] = lim
        if guard:
            rec["cuda_guard"] = guard
        return rec

    gate = make_gate(out, all_units, ref, hard_stop, a.budget_gpu_h, a.max_gpu_h)
    res = run_loop(units, execute, out, one_item=a.one_item, gate=gate)
    if res["status"] in ("complete", "errors", "no_fit", "hard_stop"):
        env_end = RM.check_environment()
        print("environment after this launch:", env_end or "unchanged")
    atomic_write_json(out / "STATUS_limix.json", {k: (v if not isinstance(v, list) else len(v)) for k, v in res.items()})
    print(res["status"], {k: len(v) for k, v in res.items() if isinstance(v, list)}, "dropped tables:", res["dropped_tables"])
    if is_done(out, TIMING_UNIT):
        timing_report(out, ref, hard_stop, all_units)
        st = read_status(out, TIMING_UNIT)
        if st.get("selfcheck") and not st["selfcheck"]["passed"] and res["status"] in ("one_item", "complete"):
            print("ABORT RULE A1: the timing unit failed a self-check; no further unit will start (exit 6)")
            return EXIT["selfcheck"]
    return EXIT[res["status"]]


if __name__ == "__main__":
    sys.exit(main())

"""AM-18 / PG4 (PROPOSAL STUB, UNFROZEN, NOT under hash control): dry-run plan printer for the neighbour-count sensitivity (iii) of plan s3 line 135.

    python -I analysis/revamp/main/am18_pg4_plan.py --dry-run [--device cuda|cpu|mixed] [--k 20,100] [--tables 982,196] [--out runs/C02-am18-pg4]

What it does: prints the unit plan (tables x seeds x arms x k), the device split, the cost estimate (CPU hours, GPU hours), the memory rule, the resume
state of --out (read-only: it lists which result files already exist) and the reading bands of research/revamp/design/AM18_PG4_PROPOSAL.md s7.
What it does NOT do: fit or load anything, import numpy/torch/tabpfn/lightgbm, touch the GPU, write any file, create --out, or run a unit. Any
other mode (--run, --execute, no --dry-run) exits with status 2. It reads (never writes) analysis/revamp/main/constants.py, main_config.json, and
if present runs/C02-am11/results/*e1_marg_*.json and the --out results directory. Pure standard library, so `python -I` works.

The run driver (am18_pg4_run.py) and the report (am18_pg4_report.py) were staged after the owner approved the plan and after the gate-auditor and the statistician passed
the proposal (AM18_PG4_PROPOSAL.md s9); they are frozen with this stub as AM-18.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

STATUS = "UNFROZEN STUB (proposal AM-18 / PG4); executes nothing"
K_PRIMARY = 50                    # constants.N_NEIGHBOURS, read back and checked below
K_SENS = (20, 100)                # plan s3 line 135 (iii)
ARMS = (("tfm", "A1"), ("lgb", "A3"))
NOT_RUN_TABLES = ("UCI-304",)     # the primary drops it (A1 seeds 0 and 1 MEMCAP): m = 13 of the 14 tier-A tables
FORBIDDEN_OUT = ("C02-main", "C02-am11", "C02-am11-overlay", "C02-am11-dens", "C02-am11-e1sens")

# MEASURED, read from stored files, never typed by hand where a file exists (see AM18_PG4_PROPOSAL.md s4):
#   n_train and k_constrained: runs/C02-am13-e4/results/<t>__s0__f0.json; plain_s: plain A1 median (TabPFN CPU, one batch), same files.
TABLE = {  # table: (task, n_train, k_constrained, plain_A1_cpu_s_or_None)
    "982": ("clf", 241, 2, 0.90), "196": ("reg", 318, 3, 1.01), "1480": ("clf", 456, 4, 1.48), "1510": ("clf", 455, 1, 2.14),
    "1068": ("clf", 763, 1, 2.86), "44972": ("reg", 1087, 2, 3.29), "1050": ("clf", 1151, 1, 4.52),
    "1590": ("clf", 2400, 2, None), "42192": ("clf", 2400, 4, None), "46919": ("clf", 2400, 1, None),
    "46929": ("clf", 2400, 4, None), "46932": ("clf", 2400, 4, None), "46950": ("clf", 2400, 4, None),
}
CPU_TFM_MAX_TRAIN = 1200          # AM-13: above this a CPU TabPFN context pass does not fit the free RAM of this laptop
CPU_CAL = 1.31                    # MEASURED 2026-12-17: one unit (982, seed 0, k = 20, 5 folds, TabPFN CPU) 129.4 s = 1.31 x (chunks x plain A1 call)
SEEDS = (0, 1, 2)
FOLDS = 5
PROBE = 200
NGRID_PTS = 22                    # 21 quantiles plus the row's own value
CHUNK = 128                       # models.BS


def read_constants():
    txt = (HERE / "constants.py").read_text(encoding="utf-8")
    out = {}
    for name in ("N_NEIGHBOURS", "NGRID", "PROBE_ROWS", "OUTER_FOLDS", "E1_TOLERANCE", "VPR_ANCHOR"):
        m = re.search(rf"^{name}\s*=\s*([0-9.eE+-]+)", txt, re.M)
        out[name] = float(m.group(1)) if m else None
    m = re.search(r"^TIER_A_SEEDS\s*=\s*\(([^)]*)\)", txt, re.M)
    out["TIER_A_SEEDS"] = tuple(int(x) for x in m.group(1).replace(" ", "").split(",") if x) if m else None
    return out


def tier_a_tables():
    cfg = json.loads((HERE / "main_config.json").read_text(encoding="utf-8"))
    ids = [t for ts in cfg["tier_a"].values() for t in ts]
    return sorted(ids, key=lambda t: (0, int(t)) if t.isdigit() else (1, 0))


def measured_unit_seconds(item):
    """{table: seconds for the 3 seeds} of the AM-11 sensitivity (i) units (same shape of work as a PG4 unit: base arm, one grid, 5 folds, 200 probe rows).
    A unit above 10 x the median of its table's seeds is a sleeping-laptop artefact (46932 seed 2 LightGBM: 24,972 s) and is replaced by that median."""
    d = ROOT / "runs" / "C02-am11" / "results"
    per = {}
    if not d.is_dir():
        return per
    for p in d.glob(f"*__s?__{item}.json"):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if j.get("exec_s", -1) > 0:
            per.setdefault(str(j["table"]), []).append(float(j["exec_s"]))
    out = {}
    for t, v in per.items():
        med = statistics.median(v)
        out[t] = sum(x if x < 10 * med else med for x in v)
    return out


def cpu_tfm_seconds(t, probe=PROBE):
    task, ntr, kc, plain = TABLE[t]
    if plain is None or ntr > CPU_TFM_MAX_TRAIN:
        return None
    n_test = ntr // 4                                   # fold 0 test size is n / 5 = n_train / 4
    rows = min(probe, n_test) * NGRID_PTS
    chunks = FOLDS * kc * math.ceil(rows / CHUNK)       # chunks of one seed and one k
    return len(SEEDS) * chunks * plain * CPU_CAL


def result_name(t, s, arm, k):
    return f"{t}__s{s}__e1_nn{k}_{arm}.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=STATUS)
    ap.add_argument("--dry-run", action="store_true", help="the only implemented mode")
    ap.add_argument("--run", "--execute", dest="run", action="store_true", help="NOT IMPLEMENTED (exit 2)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mixed"],
                    help="TFM arm device: cuda (13 tables), cpu (the 7 tables with n_train <= 1200), mixed (cpu for those 7, cuda for the other 6; NOT recommended: it breaks the one-device-per-study rule F4 of run_main.check_device_lock, printed for completeness)")
    ap.add_argument("--k", default=",".join(str(k) for k in K_SENS))
    ap.add_argument("--tables", default="")
    ap.add_argument("--out", default="runs/C02-am18-pg4")
    ap.add_argument("--with-reference", action="store_true", help="add the same-device k = 50 reference of the TFM arm on the cpu tables (the registered k = 50 values are cuda values)")
    a = ap.parse_args(argv)
    if a.run or not a.dry_run:
        print("am18_pg4_plan.py is a dry-run stub: pass --dry-run. The run driver is am18_pg4_run.py (AM18_PG4_PROPOSAL.md s9).", file=sys.stderr)
        return 2
    if any(f in Path(a.out).parts for f in FORBIDDEN_OUT):
        print(f"refuse: --out {a.out} is a study run directory", file=sys.stderr)
        return 2
    c = read_constants()
    assert c["N_NEIGHBOURS"] == K_PRIMARY, f"constants.N_NEIGHBOURS = {c['N_NEIGHBOURS']}, expected {K_PRIMARY}"
    ks = [int(x) for x in a.k.split(",") if x]
    a14 = [t for t in tier_a_tables() if t not in NOT_RUN_TABLES]
    want = [x for x in a.tables.split(",") if x] or a14
    tabs = [t for t in want if t in a14]
    print(f"AM-18 / PG4 plan [{STATUS}]")
    print(f"constants read: N_NEIGHBOURS={c['N_NEIGHBOURS']:.0f} (registered k), NGRID={c['NGRID']:.0f}, PROBE_ROWS={c['PROBE_ROWS']:.0f}, OUTER_FOLDS={c['OUTER_FOLDS']:.0f}, "
          f"seeds={c['TIER_A_SEEDS']}, E1 tolerance={c['E1_TOLERANCE']}, H1 anchor={c['VPR_ANCHOR']}")
    print(f"sensitivity k = {ks} against registered k = {K_PRIMARY}; label: EXPLORATORY post-freeze check, no Holm slot, no verdict word chosen for the paper")
    print(f"tables ({len(tabs)} of the {len(a14)} that enter H1 and H1c; UCI-304 is dropped by the primary): {','.join(tabs)}")
    print(f"arms: TFM = A1 (TabPFN-3.5, n_estimators 2), LightGBM = A3 (K = 16 tuned); base arm only, no repair, no dominance pairs, no stop rule; seeds {list(SEEDS)}; "
          f"{FOLDS} folds x {PROBE} probe rows x {NGRID_PTS} grid points x k_constrained features")
    print("where k enters: engine.knn_grid(..., k) -> knn_neighbors(..., k) (engine.py l.58-64, l.31-55); registered default k = constants.N_NEIGHBOURS = 50; "
          "run via run_repair_suite(grid_fn=...) (engine.py l.458)")
    print("refit needed: yes for both arms (no fitted model is stored); LightGBM refit is bit-identical to the stored k = 50 curves (measured 2026-12-17, table 982 seed 0); "
          "TabPFN refit is a context fit (0.1 s), the cost is the forward passes on the new grid")
    dev = a.device
    tfm_cpu = [t for t in tabs if cpu_tfm_seconds(t) is not None]
    tfm_gpu = [t for t in tabs if (dev == "cuda") or (dev == "mixed" and t not in tfm_cpu)]
    if dev == "cpu":
        tfm_gpu = []
    tfm_cpu_run = tfm_cpu if dev in ("cpu", "mixed") else []
    units = []
    for t in tabs:
        for s in SEEDS:
            for arm, _ in ARMS:
                if arm == "tfm" and t not in tfm_cpu_run and t not in tfm_gpu:
                    continue
                for k in ks:
                    units.append((t, s, arm, k))
                # same-device k = 50 reference of the TFM arm: only where the TFM runs on cpu (the registered k = 50 values are cuda values);
                # LightGBM needs none (the stored A3 k = 50 curves are bit-identical to a refit)
                if arm == "tfm" and t in tfm_cpu_run and a.with_reference:
                    units.append((t, s, arm, K_PRIMARY))
    selfcheck = [("982", 0, "tfm", K_PRIMARY)] if ("982" in tabs and tfm_gpu and "982" in tfm_gpu) else []
    units += selfcheck   # cuda self-check: the registered k = 50 A1 curves of table 982 seed 0 must be reproduced on cuda (about 20 s of GPU)
    g_meas, l_meas = measured_unit_seconds("e1_marg_tfm"), measured_unit_seconds("e1_marg_lgb")
    gpu_s = sum(g_meas.get(t, 0.0) for t in tfm_gpu) * len(ks) + (g_meas.get("982", 0.0) / len(SEEDS) if selfcheck else 0.0)
    cpu_tfm_s = sum(cpu_tfm_seconds(t) for t in tfm_cpu_run) * (len(ks) + (1 if a.with_reference else 0))
    cpu_lgb_s = sum(l_meas.get(t, 0.0) for t in tabs) * len(ks)
    print(f"device = {dev}; units: {len(units)} ({sum(1 for u in units if u[2] == 'tfm')} TFM, {sum(1 for u in units if u[2] == 'lgb')} LightGBM); TFM tables on cuda: "
          f"{len(tfm_gpu)}, on cpu: {len(tfm_cpu_run)}; TFM tables without a device under this option: {len(tabs) - len(tfm_gpu) - len(tfm_cpu_run)}")
    print(f"{'table':>7} {'task':>4} {'n_train':>7} {'kc':>2} {'cpu TFM min/k':>13} {'gpu TFM min/k':>13} {'lgb cpu min/k':>13}")
    for t in tabs:
        task, ntr, kc, _ = TABLE[t]
        cs = cpu_tfm_seconds(t)
        print(f"{t:>7} {task:>4} {ntr:>7} {kc:>2} {('%.1f' % (cs / 60)) if cs else 'no (RAM)':>13} {('%.1f' % (g_meas[t] / 60)) if t in g_meas else 'n/a':>13} "
              f"{('%.1f' % (l_meas[t] / 60)) if t in l_meas else 'n/a':>13}")
    print(f"ESTIMATE (not a result): GPU {gpu_s / 3600:.2f} h (TFM, measured basis: AM-11 e1_marg_tfm units, one grid each); CPU TFM {cpu_tfm_s / 3600:.2f} h "
          f"(chunk model x {CPU_CAL}, calibrated on one measured unit); CPU LightGBM {cpu_lgb_s / 3600:.2f} h (measured basis, AM-11 e1_marg_lgb units); "
          f"CPU and GPU parts can overlap in wall time (LightGBM units need 0.2 GB RAM)")
    print("memory rule: before every unit free RAM >= 3.0 GB AFTER the unit's expected peak (C02_FREE_MIN_GB = 3.0 is set in the process, models.guard raises MemGuard "
          "and the unit stops, nothing is retried); TFM unit peak USS measured 2.2 GB on CPU (n_train 241) and 2.5-2.6 GB on cuda (AM-11 units); LightGBM 0.15-0.3 GB")
    print("device rule: cuda only after the owner approves, GPU lock in BOTH places, nvidia-smi shows no other compute process, one GPU job at a time; this script never touches the GPU")
    outp = ROOT / a.out
    done = 0
    if outp.is_dir():
        done = sum(1 for u in units if (outp / "results" / result_name(u[0], u[1], u[2], u[3])).is_file())
    print(f"resume state of {a.out}: {'absent (nothing done)' if not outp.is_dir() else f'{done} of {len(units)} result files exist (they are skipped)'}")
    print("reading bands (final text: AM18_PG4_PROPOSAL.md s7.3, md5 recorded before the first unit): cell status ROBUST (H1 SUPPORT; H1c DIFFERS with median > 0) / DEPENDENT (any other word with attribution 'grid') / "
          "TABLE-SET (class differs, attribution table set or not attributable) / NOT READABLE (ESTIMATE_* word, m < 6 for H1 or < 7 for H1c); hypothesis reading by precedence: any DEPENDENT -> neighbour-dependent; "
          "else any TABLE-SET or NOT READABLE -> not attributable / not readable; else both ROBUST -> robust")
    print("statistics printed per k: H1 and H1c Hodges-Lehmann median, exact 95% interval, m, count above 0.05 (H1), class word; matched-set primary class beside them")
    print("example commands (interpreter C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe WITHOUT -I; cuda needs --lock-held-by <session>):")
    for d in ("cuda", "cpu"):
        print(f"  python am18_pg4_run.py --out {a.out} --after-freeze --arm tfm --device {d} --lock-held-by <session> --k {','.join(str(k) for k in ks)} --one-item --drive   # TFM units")
    print(f"  python am18_pg4_run.py --out {a.out} --after-freeze --arm lgb --device cpu --k {','.join(str(k) for k in ks)} --drive          # LightGBM units")
    return 0


if __name__ == "__main__":
    sys.exit(main())

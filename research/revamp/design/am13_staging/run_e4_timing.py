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
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                      # docs/cli-cheatsheet.md: "" does not hide the GPU from torch on Windows; -1 does
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("C02_USS_CAP_GB", "3.5")                 # CPU TabPFN on a 4200-row probe batch; breach = MEMCAP for the cell, never retried
os.environ.setdefault("C02_FREE_MIN_GB", "0.5")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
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


def median_time(fn, X, reps, counter=None, warm_rows=8):
    """(times list, base rows per call, base calls per call) of `fn(X)`. `counter` = the Counting wrapper of the BASE model the call evaluates (None: fn itself is one).
    One tiny warm-up call on the first `warm_rows` rows (lazy initialisation), then `reps` timed calls."""
    base = counter if counter is not None else (fn if isinstance(fn, Counting) else None)
    if warm_rows:
        fn(X[:warm_rows])
    ts, rows, calls = [], None, None
    for _ in range(reps):
        if base is not None:
            base.reset()
        t = time.perf_counter()
        fn(X)
        ts.append(time.perf_counter() - t)
        if base is not None:
            rows, calls = base.rows, base.calls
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


def hardware():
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
    return d


def preflight(out, min_free_gb, min_disk_gb, hw):
    import psutil
    if hw.get("torch_cuda_available") is not False:
        raise SystemExit("refused: torch sees a CUDA device, or its CUDA state could not be read; this run is CPU only")
    free = psutil.virtual_memory().available / 2 ** 30
    if free < min_free_gb:
        raise SystemExit(f"refused: free RAM {free:.2f} GB < {min_free_gb} GB")
    Path(out).mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(out).free / 2 ** 30
    if disk < min_disk_gb:
        raise SystemExit(f"refused: free disk {disk:.1f} GB < {min_disk_gb} GB")
    return dict(free_ram_gb=round(free, 2), free_disk_gb=round(disk, 1), cpu_percent_at_start=psutil.cpu_percent(interval=1.0))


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


def time_table(table_id, cfg, sign_rows, a, hw):
    """All timings of one table (seed a.seed, fold a.fold). Returns the unit record."""
    import executors as EX
    import models as M
    import roster as RO
    from data_loader import load_table
    from engine import probe_rows
    t00 = time.time()
    tier = "A"
    tb = load_table(cfg, table_id, a.seed, after_freeze=True, root=a.root)
    unit = RO.Unit(table_id, tier, "", a.seed, "e4_timing")
    stage = Path(a.out) / "labels_in" / table_id
    ctx = EX.build_ctx(unit, tb, sign_rows, "cpu", probe=a.batch, opts=dict(K=K.K_CONFIGS, max_folds=a.fold + 1), out_dir=stage)
    M.configure(seed=a.seed, device="cpu", fast=False)
    tr, te = ctx.folds[a.fold]
    Xtr, ytr, Xte = ctx.X[tr], ctx.y[tr], ctx.X[te]
    pi = probe_rows(a.seed * 100 + a.fold, len(te), a.batch)
    Xp = Xte[pi]
    feats = ctx.feats[:K.MAX_CONSTRAINED_FEATURES]
    use = feats if a.features == "all" else feats[:1]
    print(f"table {table_id}: task={ctx.task} n_train={len(tr)} batch B={len(Xp)} (requested {a.batch}; headline {HEADLINE_B}{'' if len(Xp) >= HEADLINE_B else '; B < headline: separate stratum'}) timed features={[f[0] for f in use]}", flush=True)
    rec = dict(table=table_id, seed=a.seed, fold=a.fold, task=ctx.task, n_train=int(len(tr)), batch=int(len(Xp)), batch_requested=int(a.batch), n_features=int(ctx.X.shape[1]), k_constrained=len(feats),
               features=[f[0] for f in feats], timed_features=[f[0] for f in use], reps=a.reps, reps_fast=a.reps_fast, reps_plain=a.reps_plain, tfm_max_train=a.tfm_max_train, cells=[], setup_s={}, errors={})

    def guarded(label, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if getattr(e, "kind", None) in ("cap", "free"):
                rec["errors"][label] = f"MEMCAP {e}"
            else:
                rec["errors"][label] = repr(e)[:300]
            return None

    def cell(arm, feature, fn, X, reps, denom_key, extra=None, counter=None):
        out = guarded(f"{arm}:{feature}", lambda: median_time(fn, X, reps, counter=counter))
        if out is None:
            return
        ts, rows, calls = out
        rec["cells"].append(dict(arm=arm, feature=feature, times_s=ts, t_median_s=float(np.median(ts)), base_rows_per_call=rows, base_calls_per_call=calls, denominator=denom_key, **(extra or {})))

    plains = {}
    # --- TFM family -------------------------------------------------------------------------------------------------
    need_tfm = any(x in a.arms for x in TFM_ARMS) and len(tr) <= a.tfm_max_train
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
            o = guarded("plain_A1", lambda: median_time(tfm_pred, Xp, a.reps_plain))
            if o is None:
                tfm_pred = None
            else:
                plains["A1"] = dict(times_s=o[0], base_rows_per_call=o[1])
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
            o = guarded(f"plain_{key}_post", lambda: median_time(pred, Xp, reps))
            if o is not None:
                plains[key]["times_post_s"] = o[0]
    rec["plain"] = {k: dict(v, t_median_s=float(np.median(v["times_s"] + v.get("times_post_s", [])))) for k, v in plains.items()}
    for cl in rec["cells"]:
        pl = rec["plain"].get(cl["denominator"])
        cl["multiple"] = float(cl["t_median_s"] / pl["t_median_s"]) if pl else float("nan")
        if cl.get("also_vs") and cl["also_vs"] in rec["plain"]:
            cl["multiple_vs_" + cl["also_vs"]] = float(cl["t_median_s"] / rec["plain"][cl["also_vs"]]["t_median_s"])
        cl.update(cell_diagnostics(cl, pl, rec["batch"]))
    rec["wall_s"] = time.time() - t00
    return rec


def _stats(v):
    v = [x for x in v if x == x]
    if not v:
        return None
    return dict(n=len(v), median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))


def summarise(out):
    out = Path(out)
    units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "results").glob("*.json"))]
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(MAIN / "main_config.json"))
    ap.add_argument("--root", default=".")
    ap.add_argument("--tables", default="", help="comma list; default every tier-A table")
    ap.add_argument("--features", default="first", choices=["first", "all"])
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128, help="= models.BS (one TFM chunk); see the docstring")
    ap.add_argument("--tfm-max-train", type=int, default=1200, help="TFM-family arms are timed only on tables with at most this many training rows (CPU TabPFN needs > 4 GB USS above it: dry run 46950, 2400 x 64 -> 4.3 GB; the study ran TFMs on the GPU; UCI-304 MEMCAP 9.1 GB)")
    ap.add_argument("--reps", type=int, default=3, help="timed calls of every TFM-family predictor (median)")
    ap.add_argument("--reps-fast", type=int, default=11, help="timed calls of every LightGBM-family predictor (median)")
    ap.add_argument("--reps-plain", type=int, default=7, help="timed calls of the plain TFM predictor, before AND after the repairs (one chunk each, cheap; dry run: plain A1 varied 1.5 to 2.6 s between calls on the shared machine)")
    ap.add_argument("--labels-dirs", default="runs/C02-am11,runs/C02-main", help="where the A22 teacher labels live (first hit wins; AM-11 replaced units win)")
    ap.add_argument("--min-free-gb", type=float, default=4.5)
    ap.add_argument("--min-disk-gb", type=float, default=20.0)
    ap.add_argument("--dry-run", action="store_true", help="print the scope and the preflight, run nothing")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    out = check_out(a.out)
    a.out = str(out)
    if a.summarise:
        summarise(out)
        print((out / "E4_TIMING.md").read_text(encoding="utf-8"))
        return 0
    a.arms = [x for x in a.arms.split(",") if x]
    a.labels_dirs = [x for x in a.labels_dirs.split(",") if x]
    import roster as RO
    cfg = RO.load_config(a.config)
    tabs = [t for t, _ in RO.tier_a_tables(cfg)]
    sel = [x for x in a.tables.split(",") if x] or tabs
    bad = [t for t in sel if t not in tabs]
    if bad:
        raise SystemExit(f"not tier-A tables: {bad}")
    import models  # noqa: F401  (sets OMP/MKL/OPENBLAS threads from C02_THREADS, default 8, as the frozen CPU items do) BEFORE torch is imported by hardware()
    hw = hardware()
    pf = preflight(out, a.min_free_gb, a.min_disk_gb, hw)
    print("hardware: " + json.dumps(hw, default=float))
    print(json.dumps(dict(scope=dict(tables=sel, features=a.features, arms=a.arms, batch=a.batch, tfm_max_train=a.tfm_max_train, reps=a.reps, reps_fast=a.reps_fast, seed=a.seed, fold=a.fold), preflight=pf), default=float))
    if a.dry_run:
        return 0
    sp = Path(cfg["sign_file"])
    sign_rows = list(csv.DictReader(open(sp if sp.is_absolute() else Path(a.root) / sp, encoding="utf-8")))
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "run_meta.json").write_text(json.dumps(dict(argv=sys.argv, started=time.strftime("%Y-%m-%d %H:%M:%S"), hardware=hw, preflight=pf), indent=1, default=float), encoding="utf-8")
    for t in sel:
        p = out / "results" / f"{t}__s{a.seed}__f{a.fold}.json"
        if p.is_file():
            print("skip (exists)", t)
            continue
        rec = time_table(t, cfg, sign_rows, a, hw)
        rec["hardware"] = hw
        rec["free_ram_gb_after"] = round(__import__("psutil").virtual_memory().available / 2 ** 30, 2)
        p.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
        print(f"done {t} B={rec['batch']} n_train={rec['n_train']} wall_s={rec['wall_s']:.1f} cells={len(rec['cells'])} errors={list(rec['errors'])}", flush=True)
    summarise(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

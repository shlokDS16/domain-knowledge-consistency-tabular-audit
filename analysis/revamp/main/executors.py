"""Item executors of the C02 main study: one executor = one ITEM of roster.ITEMS (one process = one (table, seed, item)).

Every item of the roster has an executor here. One is a stub by design: 'gpu_pending' (G1-G5) raises OwnerApprovalRequired (OI-023: owner
approval per job). Arm A11b (calibrated lattice) inside 'mono_nets' runs through lattice_bridge in the py3.12 venv (AM-03, OI-035); on a table with
more than 20 non-constant features it raises NamedLimitation (2**d kernel). A11e (CalibratedLinear, exploratory) runs beside it on every table. Fitting code lives in models.py (copied from the P07 pilot, so the frozen
file set is closed); the measurement engine is engine.py. Heavy libraries are imported inside models.py functions only.

Result record of an executor: dict(rows=[tidy rows], ...extras). Tidy rows: table, seed, arm, feature, metric, value (+fold).
Arm names consumed by analyze_main: A1, A3, A4, A6, A17, A2 (+ A1_ne_default, A1_rs1, A1_rs2, A1_41, A4_K64, A6_K64, A17_K64).
Other arm names written here: A13, A13r_{pava,sort,a15,a16}, A1_ne1, A13_ne1, A1_n<k>/A13_n<k>/A3_n<k> (E5), T0n/T1n (E9).
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import lattice_bridge as LB
import models as M
import repairs as RP
from constants import (E1B_DIAG_POINTS, E1B_DIAG_ROWS, E1B_GRID_ROWS, E1B_GRID_SIDE, E1_TOLERANCE, E5_N_TRAIN, E6_NE_TABICL,
                       E6_NE_TABPFN, E6_RANDOM_STATES, E7_REPEATS, GRID41, JITTER_FLOOR_FLAG, K_CONFIGS, K_CONFIGS_BUDGET,
                       MAX_CONSTRAINED_FEATURES, NGRID, OUTER_FOLDS, PROBE_ROWS, K1_ZERO_ARMS, A15_STABILITY_TAGS)
from endpoints import curve_vpr
from engine import (a15_predictor, compare_additive_nested, compose_additive_repair, curves, knn_grid, probe_rows, row, run_repair_suite)
from am11_sens import marginal_grid   # AM-11 (sensitivity i): new file under hash control


class OwnerApprovalRequired(RuntimeError):
    """G1-G5 (plan s2 line 87; OI-023): GPU arms run only after the owner approves that job."""


class NamedLimitation(RuntimeError):
    """An arm the plan names as a limitation unless the owner approves a download (A11b)."""


class NeedsInput(RuntimeError):
    """An item that needs the output of another item (e.g. factorial labels) found it missing."""


# ------------------------------------------------------------------------------------------------------------------ context
def resolve_feature(text, names, feature_map=None):
    """AM-01 item 1: sign-file text -> (column index, rule) or None. Rule a: the column of the same name; b: the text before the first ' (' if
    that is a column; c: feature_map[text] (table_meta, written from schema/OpenML/UCI description only), if that is a column."""
    text = str(text)
    if text in names:
        return names.index(text), "a"
    if " (" in text:
        head = text.split(" (", 1)[0].strip()
        if head in names:
            return names.index(head), "b"
    mapped = (feature_map or {}).get(text)
    if mapped is not None and mapped in names:
        return names.index(mapped), "c"
    return None


def signed_features(sign_rows, table_id, names, verified_only=True, feature_map=None, report=None):
    """[(column name, column index, sign)] for one table in sign-file order, VERIFIED only in tier A (plan s10.2 line 259; tier B also uses
    CONFLICT and UNVERIFIED rows). Resolution (AM-01 item 1) happens BEFORE the cap of MAX_CONSTRAINED_FEATURES (plan s2 line 100), in
    sign-file order. A sign-file item that resolves to no column raises KeyError in tier A (verified_only) and is skipped and counted in
    tier B. `report` (a dict, optional) receives resolved=[(text, column, rule)] and unresolved=[text]."""
    out, resolved, unresolved = [], [], []
    for r in sign_rows:
        if str(r["table_id"]) != str(table_id):
            continue
        if verified_only and r["verdict"] != "VERIFIED":
            continue
        hit = resolve_feature(r["feature"], names, feature_map)
        if hit is None:
            if verified_only:
                raise KeyError(f"sign-file feature {r['feature']!r} of table {table_id} not among the table columns (tier A, VERIFIED)")
            unresolved.append(r["feature"])
            continue
        idx, rule = hit
        resolved.append((r["feature"], names[idx], rule))
        out.append((names[idx], idx, 1 if str(r["sign"]).strip() in ("+", "1", "+1") else -1))
    if report is not None:
        report.update(resolved=resolved, unresolved=unresolved)
    return out[:MAX_CONSTRAINED_FEATURES]


def make_folds(task, y, X, seed):
    from sklearn.model_selection import KFold, StratifiedKFold
    kf = (StratifiedKFold if task == "clf" else KFold)(OUTER_FOLDS, shuffle=True, random_state=seed)
    return list(kf.split(X, y if task == "clf" else None))


@dataclass
class Ctx:
    table: str
    tier: str
    seed: int
    task: str
    X: np.ndarray
    y: np.ndarray
    cat: np.ndarray
    feats: list
    folds: list
    probe: int
    K: int
    device: str
    out_dir: Path | None = None
    floor: float | None = None
    cache: dict = field(default_factory=dict)

    @property
    def d(self):
        return self.X.shape[1]

    @property
    def cols(self):
        return [c for _, c, _ in self.feats]

    @property
    def signs(self):
        return [s for _, _, s in self.feats]

    @property
    def mono(self):
        v = [0] * self.d
        for _, c, s in self.feats:
            v[c] = s
        return v


def read_floor(out_dir, table):
    """Absolute jitter floor of a table written by the 'jitter' item (plan s10.12); None when not measured yet."""
    if out_dir is None:
        return None
    p = Path(out_dir) / "floors" / f"{table}.json"
    return float(json.loads(p.read_text(encoding="utf-8"))["floor_abs_p99"]) if p.is_file() else None


def build_ctx(unit, table, sign_rows, device, probe=PROBE_ROWS, opts=None, out_dir=None):
    opts = opts or {}
    rep = {}
    feats = signed_features(sign_rows, unit.table, table["names"], verified_only=(unit.tier == "A"),
                            feature_map=(table.get("meta") or {}).get("feature_map"), report=rep)
    if not feats and unit.item not in ("e7_sim",):
        raise RuntimeError(f"table {unit.table} has no usable sign (tier {unit.tier}, plan s10.2)")
    X, y = table["X"], table["y"]
    folds = make_folds(table["task"], y, X, unit.seed)
    if opts.get("max_folds"):
        folds = folds[:opts["max_folds"]]
    M.configure(seed=unit.seed, device=device, fast=opts.get("fast", False))
    ctx = Ctx(unit.table, unit.tier, unit.seed, table["task"], X, y, table["cat"], feats, folds, probe, int(opts.get("K", K_CONFIGS)), device,
              Path(out_dir) if out_dir else None, read_floor(out_dir, unit.table))
    ctx.cache["sign_resolution"] = rep   # AM-01: resolved features with rule; unresolved group items (tier B, descriptive)
    return ctx


def _suite(ctx, fit, base, reps=None, fit_cal=None, **kw):
    kw.setdefault("flat_floor", ctx.floor)
    return run_repair_suite(ctx.table, ctx.task, ctx.seed, ctx.folds, ctx.X, ctx.y, ctx.cat, ctx.feats, fit, base, reps or {}, probe=ctx.probe,
                            fit_cal_fn=fit_cal, **kw)


def _save_curves(ctx, unit, sink):
    """Raw grid curves of the base arm (so VPR can be recomputed at another tolerance or with the flat-row set of the A1 floor)."""
    if not sink or ctx.out_dir is None:
        return None
    p = ctx.out_dir / "results" / f"{unit.key}.curves.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{f"{a}__{n}__f{f}__{k}": v for (a, n, f), (xg, F) in sink.items() for k, v in (("x", xg), ("f", F))})
    return p.name


def _arm_errors(ctx, jobs):
    """Run [(arm_label, thunk)] ; an arm that fails (not a memory-guard exception) is recorded, the others still run (missing-arm rule F8 later)."""
    rows, errs = [], {}
    for name, thunk in jobs:
        try:
            rows += thunk()
        except Exception as e:  # noqa: BLE001
            if getattr(e, "kind", None) in ("cap", "free"):
                raise
            errs[name] = repr(e)[:300]
    return rows, errs


# ------------------------------------------------------------------------------------------------------------------ fit builders (one per arm)
def tfm_fit(kind, task, ne, rs, state=None):
    """fit_fn for TabPFN-3.5 ('tabpfn') or TabICLv2 ('tabicl'); state receives the resolved n_estimators."""
    def fit(Xtr, ytr):
        m = (M.make_tabpfn if kind == "tabpfn" else M.make_tabicl)(task, ne, rs)
        m.fit(Xtr, ytr)
        if state is not None:
            state["n_estimators_resolved"] = int(getattr(m, "n_estimators_", -1) or -1)
        return lambda X: M.tfm_predict(m, np.asarray(X, float), task)
    return fit


def student_labels(ctx, teacher, fold, tr, Xtr, ytr, aug=True):
    """Teacher labels of one outer fold for the distillation students (plan s2.2): nested labels on the 80 % side (used for selection) and
    full labels on all outer-training rows (used for the refit). teacher 'tabpfn' reads the file written by fact_labels_tfm; 'cat' (A17u)
    labels here on CPU."""
    key = (teacher, fold, aug)
    if key in ctx.cache:
        return ctx.cache[key]
    ia, ib = M.inner_split(ctx.task, ytr)
    if teacher == "tabpfn":
        p = (ctx.out_dir / "labels" / f"{ctx.table}__s{ctx.seed}__f{fold}.npz") if ctx.out_dir else None
        if p is None or not p.is_file():
            raise NeedsInput(f"TabPFN teacher labels missing for {ctx.table} seed {ctx.seed} fold {fold}: run fact_labels_tfm first")
        z = np.load(p)
        if not np.array_equal(z["tr"], tr):
            raise RuntimeError("label file belongs to different training rows")
        out = dict(nested=(z["oof_n"], z["aug_n"], z["al_n"]), full=(z["oof_f"], z["aug_f"], z["al_f"]))
        if not aug:
            out = {k: (v[0], v[1][:0], v[2][:0]) for k, v in out.items()}
    else:
        sel = M.search_cv("cat", ctx.task, Xtr, ytr, None, ctx.K)
        tfit = lambda Xa, ya: M.fit_gbdt("cat", ctx.task, sel["cfg"], None, Xa, ya, n_est=(sel["best_iter"] if sel["best_k"] > 0 else None))[0]  # noqa: E731
        idxs = ctx.cols
        on, an, aln, _ = M.make_labels(tfit, ctx.task, Xtr[ia], ytr[ia], idxs, ctx.cat, aug=aug)
        of, af, alf, _ = M.make_labels(tfit, ctx.task, Xtr, ytr, idxs, ctx.cat, aug=aug)
        out = dict(nested=(on, an, aln), full=(of, af, alf))
    ctx.cache[key] = out
    return out


def student_fit(ctx, cell, aug=True):
    """fit_fn (fold-aware) of one factorial cell. cell in R0, R1 (raw labels), A21/A22 (TabPFN teacher, off/on), A23/A24 (A17u teacher).
    Plan s10.3: students and R0/R1 use the real-row 80/20 hold-out for selection (loss on the hold-out's RAW labels); the final refit
    recomputes labels on all outer-training rows. R0 and R1 are NOT the CV-tuned A3 and A4 (s10.8)."""
    task, K = ctx.task, ctx.K
    mono = ctx.mono if cell in ("R1", "A22", "A24") else None
    teacher = {"A21": "tabpfn", "A22": "tabpfn", "A23": "cat", "A24": "cat"}.get(cell)
    soft = task == "clf"

    def fit(Xtr, ytr, fold=0, tr=None):
        ia, ib = M.inner_split(task, ytr)
        Xa, ya, Xv, yv = Xtr[ia], ytr[ia], Xtr[ib], ytr[ib]
        if teacher is None:
            sel = M.search("lgb", task, Xa, ya, Xv, yv, mono, K)
            return M.refit("lgb", task, sel, mono, Xtr, ytr)
        lab = student_labels(ctx, teacher, fold, tr, Xtr, ytr, aug=aug)
        on, an, aln = lab["nested"]
        of, af, alf = lab["full"]
        Xn, yn = np.vstack([Xa, an]), np.concatenate([on, aln])
        Xf, yf = np.vstack([Xtr, af]), np.concatenate([of, alf])
        sel = M.search("lgb", task, Xn, yn, Xv, yv, mono, K, soft=soft)
        return M.refit("lgb", task, sel, mono, Xf, yf, soft)
    fit.wants_fold = True
    return fit


def build_fit(ctx, arm):
    """fit_fn(Xtr, ytr) -> predict for a non-TFM arm (used by the item executors and by E10)."""
    task, K, mono = ctx.task, ctx.K, ctx.mono
    fam = {"A3": ("lgb", None), "A4": ("lgb", mono), "A6u": ("xgb", None), "A6": ("xgb", mono), "A17u": ("cat", None), "A17": ("cat", mono)}
    if arm in fam:
        f, mv = fam[arm]
        return M.gbdt_fit_fns(f, task, mv, K)[0]
    if arm in ("A9u", "A9", "A9m"):
        def fit(Xtr, ytr):
            fc = {"A9u": lambda c, X, y: M.fit_ebm(task, c, None, X, y), "A9": lambda c, X, y: M.fit_ebm(task, c, mono, X, y),
                  "A9m": lambda c, X, y: M.fit_ebm(task, c, None, X, y, monotonize_after=mono)}[arm]
            return M.holdout_search(fc, M.ebm_space(K), task, Xtr, ytr)[0]
        return fit
    if arm == "A10":
        return lambda Xtr, ytr: M.fit_linear_signed(task, Xtr, ytr, mono)
    if arm == "A19":
        return lambda Xtr, ytr: M.holdout_search(lambda c, X, y: M.fit_knn(task, X, y, c), M.knn_space(K, len(Xtr)), task, Xtr, ytr)[0]
    if arm == "A20":
        return lambda Xtr, ytr: M.fit_constant(task, ytr)
    if arm == "A18":
        return lambda Xtr, ytr: M.holdout_search(lambda c, X, y: M.fit_realmlp(task, c, X, y), M.realmlp_space(K), task, Xtr, ytr)[0]
    if arm == "A11a":
        return lambda Xtr, ytr: M.holdout_search(lambda c, X, y: M.fit_lipschitz(task, X, y, mono, c), M.nets_space(K), task, Xtr, ytr)[0]
    if arm == "A11c":
        return lambda Xtr, ytr: M.holdout_search(lambda c, X, y: M.fit_monodense(task, X, y, mono, c), M.nets_space(K), task, Xtr, ytr)[0]
    if arm == "A11d":
        return lambda Xtr, ytr: M.holdout_search(lambda c, X, y: M.fit_gam(task, c, mono, ctx.cat, X, y), M.gam_space(K), task, Xtr, ytr)[0]
    if arm == "A11b":   # AM-03 (OI-035): calibrated lattice in the py3.12 venv through lattice_bridge; a single lattice has 2**d parameters
        d_eff = LB.effective_features(ctx.X)
        if d_eff > LB.MAX_FEATURES:
            raise NamedLimitation(f"A11b calibrated lattice (pytorch-lattice 0.2.0): {d_eff} non-constant features > {LB.MAX_FEATURES} (2**d kernel); no ensemble variant in the plan")
        return lambda Xtr, ytr: M.holdout_search(lambda c, X, y: LB.fit_lattice(task, X, y, mono, c, ctx.cat), LB.lattice_space(K), task, Xtr, ytr)[0]
    if arm == "A11e":   # AM-03: exploratory, descriptive; pytorch-lattice 0.2.0 CalibratedLinear, no feature cap, same protocol as A11b; never pooled with A11b
        return lambda Xtr, ytr: M.holdout_search(lambda c, X, y: LB.fit_calibrated_linear(task, X, y, mono, c, ctx.cat), LB.linear_space(K), task, Xtr, ytr)[0]
    if arm == "A22":
        return student_fit(ctx, "A22")
    raise KeyError(arm)


# ------------------------------------------------------------------------------------------------------------------ CPU executors
def k1_stop_rule(rows, ctx, arms=K1_ZERO_ARMS):
    """OLD row-based stop rule of plan s10.19 (RULING P3-07), no longer called by any executor: plan s10.20 item 2 replaces it for confirmatory
    units by engine._stop_check (unshared re-evaluation on the first 5 probe rows of each fold at seed 0). Kept for its unit test only.
    At k = 1 the deployed E1 VPR of A2 and A5 at k = 1 the deployed E1 VPR of A2 and A5 must be exactly 0 (the node read-off is monotone
    by construction). Any other value is a bug in the repair or the grid, not a result: the unit raises and nothing is saved."""
    if len(ctx.feats[:MAX_CONSTRAINED_FEATURES]) != 1:
        return
    bad = [(r["arm"], r["feature"], r["value"]) for r in rows if r["arm"] in arms and r["metric"] == "vpr" and np.isfinite(r["value"]) and r["value"] != 0.0]
    if bad:
        raise RuntimeError(f"STOP RULE (plan s10.19): deployed E1 VPR of {bad} is not exactly 0 at k = 1 on table {ctx.table}")


def _gbdt_pair(ctx, unit, fam, base, native, with_repairs=None):
    sink = {}
    rows = []
    fit, fit_cal, _ = M.gbdt_fit_fns(fam, ctx.task, None, ctx.K)
    rows += _suite(ctx, fit, base, with_repairs or {}, fit_cal=fit_cal if with_repairs else None, curve_sink=sink)
    fit4, _, _ = M.gbdt_fit_fns(fam, ctx.task, ctx.mono, ctx.K)
    rows += _suite(ctx, fit4, native, {}, curve_sink=sink)   # AM-11: the native arm's grid curves are saved too (same file; load_curves filters by arm)
    return dict(rows=rows, features=[f[0] for f in ctx.feats], curves_file=_save_curves(ctx, unit, sink))


def ex_gbdt_lgb(unit, ctx):
    # plan s10.20 item 5: on tier B only A5 (with A8b, free by-product) runs; A15 and A16 are not run
    reps = dict(pava="A5", sort="A8b") if unit.tier == "B" else dict(pava="A5", sort="A8b", a15="A15b", a16="A16b")
    return _gbdt_pair(ctx, unit, "lgb", "A3", "A4", reps)


def ex_gbdt_xgb(unit, ctx):
    return _gbdt_pair(ctx, unit, "xgb", "A6u", "A6")


def ex_gbdt_cat(unit, ctx):
    return _gbdt_pair(ctx, unit, "cat", "A17u", "A17")


def ex_ebm(unit, ctx):
    rows, errs = _arm_errors(ctx, [(a, lambda a=a: _suite(ctx, build_fit(ctx, a), a, {})) for a in ("A9u", "A9", "A9m")])
    return dict(rows=rows, arm_errors=errs)


def ex_baselines(unit, ctx):
    sink = {}   # AM-11: curves saved (A10 is one of the arms the plan's zero test names)
    rows, errs = _arm_errors(ctx, [(a, lambda a=a: _suite(ctx, build_fit(ctx, a), a, {}, curve_sink=sink)) for a in ("A10", "A19", "A20")])
    return dict(rows=rows, arm_errors=errs, curves_file=_save_curves(ctx, unit, sink))


def ex_deep(unit, ctx):
    rows, errs = _arm_errors(ctx, [("A18", lambda: _suite(ctx, build_fit(ctx, "A18"), "A18", {}))])
    return dict(rows=rows, arm_errors=errs)


def ex_mono_nets(unit, ctx):
    jobs = []
    limits = {}
    for a in ("A11a", "A11b", "A11c", "A11d", "A11e"):
        if a == "A11b":
            try:
                build_fit(ctx, a)
            except NamedLimitation as e:
                limits[a] = str(e)
                continue
        jobs.append((a, lambda a=a: _suite(ctx, build_fit(ctx, a), a, {})))
    rows, errs = _arm_errors(ctx, jobs)
    return dict(rows=rows, arm_errors=errs, named_limitations=limits)


def ex_fact_students(unit, ctx):
    sink = {}   # AM-11: curves of every student cell saved (A22 must show E1 VPR 0, plan s4 HDI line)
    jobs = [(c, lambda c=c: _suite(ctx, student_fit(ctx, c), c, {}, curve_sink=sink)) for c in ("R0", "R1", "A21", "A22", "A23", "A24")]
    rows, errs = _arm_errors(ctx, jobs)
    return dict(rows=rows, arm_errors=errs, curves_file=_save_curves(ctx, unit, sink))


def ex_e5_gbdt(unit, ctx):
    return dict(rows=_e5(ctx, "A3", build_fit(ctx, "A3")))


def ex_gbdt_k64(unit, ctx):
    """Plan s10.16: K = 64 for the three native GBDTs at tier A seed 0 (the K = 64 configurations contain the K = 16 ones: same Sobol seed)."""
    rows, errs = _arm_errors(ctx, [(a, lambda f=f, a=a, m=m: _suite(ctx, M.gbdt_fit_fns(f, ctx.task, ctx.mono, K_CONFIGS_BUDGET)[0], f"{a}_K64", {}))
                                   for a, f, m in (("A4", "lgb", 0), ("A6", "xgb", 0), ("A17", "cat", 0))])
    return dict(rows=rows, arm_errors=errs, k=K_CONFIGS_BUDGET)


def ex_e9_ablation(unit, ctx):
    """E9 no-augmentation ablation (plan s2.2/E9): T0n and T1n = A21 and A22 students trained on the real rows' OOF TabPFN labels only.
    The other E9 ablations (leaky labels, EBM-monotone and Lipschitz students, TabICL teacher) are not in the roster and are not ported."""
    jobs = [("T0n", lambda: _suite(ctx, _noaug(ctx, "A21"), "T0n", {})), ("T1n", lambda: _suite(ctx, _noaug(ctx, "A22"), "T1n", {}))]
    rows, errs = _arm_errors(ctx, jobs)
    return dict(rows=rows, arm_errors=errs)


def _noaug(ctx, cell):
    return student_fit(ctx, cell, aug=False)


def _e10_curve_rows(ctx, arm, fit):
    """E10 (plan E10): VPR on the kNN-conditional in-support path and on the pure counterfactual path (the feature moved over the 21
    marginal quantiles of the training rows with all other features fixed), pooled over folds."""
    acc = {}
    for f, (tr, te) in enumerate(ctx.folds):
        Xtr, ytr = ctx.X[tr], ctx.y[tr]
        Xp = ctx.X[te][probe_rows(ctx.seed * 100 + f, len(te), ctx.probe)]
        pred = fit(Xtr, ytr, fold=f, tr=tr) if getattr(fit, "wants_fold", False) else fit(Xtr, ytr)
        for name, c, s in ctx.feats:
            xg_in = knn_grid(Xtr, Xp, c, ctx.cat)
            q = np.quantile(Xtr[:, c], np.linspace(0.05, 0.95, NGRID))
            xg_cf = np.tile(q, (len(Xp), 1))
            for kind, xg in (("insupport", xg_in), ("counterfactual", xg_cf)):
                m = curve_vpr(xg, curves(pred, Xp, c, xg), s, E1_TOLERANCE, flat_abs_floor=ctx.floor)
                a = acc.setdefault((name, kind), [0, 0, 0.0])
                a[0] += m["pairs"]; a[1] += m["viol_pairs"]; a[2] += m["mass_sum"]
    out = []
    for (name, kind), (pairs, viol, mass) in acc.items():
        out.append(row(ctx.table, ctx.seed, arm, f"e10_vpr_{kind}", viol / pairs if pairs else np.nan, feature=name))
        out.append(row(ctx.table, ctx.seed, arm, f"e10_mass_{kind}", mass / pairs if pairs else np.nan, feature=name))
    return out


def ex_e10_cp(unit, ctx):
    arms = ("A4", "A6", "A17", "A9", "A9m", "A11a", "A11b", "A11c", "A11d", "A22")   # AM-03 fix F1: plan l.145 lists A11a-A11d; A11e not in E10
    jobs = [(a, lambda a=a: _e10_curve_rows(ctx, a, build_fit(ctx, a))) for a in arms]
    rows, errs = _arm_errors(ctx, jobs)
    return dict(rows=rows, arm_errors=errs, arms=list(arms))


# ------------------------------------------------------------------------------------------------------------------ TFM executors
def ex_tfm_grid(unit, ctx):
    state, sink = {}, {}
    fit = tfm_fit("tabpfn", ctx.task, 2, ctx.seed, state)
    if unit.tier == "B":   # plan s10.20 item 5: tier B runs A2 (with A8a, free) only; A15 and A16 are not run
        rows = _suite(ctx, fit, "A1", dict(pava="A2", sort="A8a"), curve_sink=sink)
    else:
        rows = _suite(ctx, fit, "A1", dict(pava="A2", sort="A8a", a15="A15a"), curve_sink=sink)
        gc.collect()
        rows += _suite(ctx, fit, "A1", dict(a16="A16a"), a16_only=True)   # separate pass: never two TabPFN instances alive at once
    return dict(rows=rows, features=[f[0] for f in ctx.feats], device=ctx.device, curves_file=_save_curves(ctx, unit, sink), **state)


def ex_e1_marg_tfm(unit, ctx):
    """AM-11 sensitivity (i), plan s3 line 135: A1 (same fit as the main A1, n_estimators 2) on the unclipped marginal-quantile grid. Base arm only."""
    state, sink = {}, {}
    fit = tfm_fit("tabpfn", ctx.task, 2, ctx.seed, state)
    rows = _suite(ctx, fit, "A1_marg", {}, grid_fn=marginal_grid, dominance=False, stop_rule=False, curve_sink=sink)
    return dict(rows=rows, features=[f[0] for f in ctx.feats], device=ctx.device, curves_file=_save_curves(ctx, unit, sink), **state)


def ex_e1_marg_lgb(unit, ctx):
    """AM-11 sensitivity (i), plan s3 line 135: A3 (same fit as the main A3) on the unclipped marginal-quantile grid. Base arm only."""
    sink = {}
    fit, _, _ = M.gbdt_fit_fns("lgb", ctx.task, None, ctx.K)
    rows = _suite(ctx, fit, "A3_marg", {}, grid_fn=marginal_grid, dominance=False, stop_rule=False, curve_sink=sink)
    return dict(rows=rows, features=[f[0] for f in ctx.feats], curves_file=_save_curves(ctx, unit, sink))


def ex_a13(unit, ctx):
    state = {}
    fit = tfm_fit("tabicl", ctx.task, 8, ctx.seed, state)
    # plan s10.20 item 4: A13r-A15a deployed E1 and E1b(a) at k >= 2 are not read (its loss stays on all rows and seeds)
    rows = _suite(ctx, fit, "A13", dict(pava="A13r_pava", sort="A13r_sort", a15="A13r_a15"), skip_e1_k2=("A13r_a15",))
    gc.collect()
    rows += _suite(ctx, fit, "A13", dict(a16="A13r_a16"), a16_only=True)
    return dict(rows=rows, device=ctx.device, **state)


def ex_a15_refseed(unit, ctx):
    """Exploratory stability of the A15 reference draw (plan s10.20 item 3): A15a with the alternative reference draws A15_STABILITY_TAGS on the 5
    smallest tier-A tables, seed 0. Arms A15a_ref<tag>; the base is refitted under the label A1_ref (not analysed). Compare with the main draw A15a."""
    state = {}
    fit = tfm_fit("tabpfn", ctx.task, 2, ctx.seed, state)
    rows = []
    for tag in A15_STABILITY_TAGS:
        for r in _suite(ctx, fit, f"A1_ref{tag}", dict(a15=f"A15a_ref{tag}"), a15_tag=tag, dominance=False):
            if r["arm"].startswith("A15a_ref"):
                rows.append(r)
        gc.collect()
    return dict(rows=rows, device=ctx.device, a15_tags=list(A15_STABILITY_TAGS), **state)


def ex_e1_grid41(unit, ctx):
    n, lo, hi = GRID41
    state = {}
    rows = _suite(ctx, tfm_fit("tabpfn", ctx.task, 2, ctx.seed, state), "A1_41", {}, ngrid=n, grid_lo=lo, grid_hi=hi, dominance=False)
    return dict(rows=rows, device=ctx.device, grid=dict(n=n, lo=lo, hi=hi), **state)


def _tfm_label_fit(ctx, state):
    return tfm_fit("tabpfn", ctx.task, 2, ctx.seed, state)


def ex_fact_labels_tfm(unit, ctx):
    """TabPFN teacher OOF labels + augmentation labels (plan s2.2, s10.4): per outer fold, nested (80 % side) and full, saved to
    <out>/labels/<table>__s<seed>__f<fold>.npz for the CPU students. Runs under the 4 GB host cap (memory_limits)."""
    if ctx.out_dir is None:
        raise RuntimeError("fact_labels_tfm needs an output directory")
    d = ctx.out_dir / "labels"
    d.mkdir(parents=True, exist_ok=True)
    state, files, secs = {}, [], []
    for f, (tr, te) in enumerate(ctx.folds):
        Xtr, ytr = ctx.X[tr], ctx.y[tr]
        ia, _ = M.inner_split(ctx.task, ytr)
        fit = _tfm_label_fit(ctx, state)
        on, an, aln, tn = M.make_labels(fit, ctx.task, Xtr[ia], ytr[ia], ctx.cols, ctx.cat)
        of, af, alf, tf = M.make_labels(fit, ctx.task, Xtr, ytr, ctx.cols, ctx.cat)
        p = d / f"{ctx.table}__s{ctx.seed}__f{f}.npz"
        np.savez_compressed(p, tr=tr, oof_n=on, aug_n=an, al_n=aln, oof_f=of, aug_f=af, al_f=alf)
        files.append(p.name)
        secs.append(tn + tf)
    return dict(rows=[], labels=files, label_seconds=secs, device=ctx.device, **state)


def ex_e5_tfm(unit, ctx):
    rows, errs = _arm_errors(ctx, [("A1", lambda: _e5(ctx, "A1", tfm_fit("tabpfn", ctx.task, 2, ctx.seed))),
                                   ("A13", lambda: _e5(ctx, "A13", tfm_fit("tabicl", ctx.task, 8, ctx.seed)))])
    return dict(rows=rows, arm_errors=errs, device=ctx.device)


def _e5(ctx, base, fit):
    """E5 context size (plan s3): refit with n_train in {100, 300, 1000} nested random subsets of each fold's training rows (the full size is
    the base arm itself), same probe rows as the base arm."""
    rows = []
    for n in E5_N_TRAIN:
        folds = []
        for f, (tr, te) in enumerate(ctx.folds):
            if n >= len(tr):
                continue
            perm = np.random.RandomState(ctx.seed * 100 + f + 31).permutation(tr)   # nested: the first n of one permutation
            folds.append((np.sort(perm[:n]), te))
        if len(folds) == len(ctx.folds):
            rows += run_repair_suite(ctx.table, ctx.task, ctx.seed, folds, ctx.X, ctx.y, ctx.cat, ctx.feats, fit, f"{base}_n{n}", {}, probe=ctx.probe,
                                     flat_floor=ctx.floor, dominance=False)
    return rows


def ex_e6_ne(unit, ctx):
    """E6 (plan s2.1, s10.10): A1 at n_estimators in {1, default} and at two further random_state values at n_estimators=2; A13 at 1.
    Row arms: A1_ne1, A1_ne_default, A1_rs1, A1_rs2, A13_ne1 (A1 at ne=2, random_state=seed is the primary run). The resolved default
    n_estimators is recorded."""
    state = {}
    jobs = []
    for ne in E6_NE_TABPFN:
        if ne == 2:
            continue
        label = "A1_ne_default" if ne is None else f"A1_ne{ne}"
        jobs.append((label, lambda ne=ne, label=label: _suite(ctx, tfm_fit("tabpfn", ctx.task, ne, ctx.seed, state if ne is None else None), label, {}, dominance=False)))
    for rs in E6_RANDOM_STATES:
        jobs.append((f"A1_rs{rs}", lambda rs=rs: _suite(ctx, tfm_fit("tabpfn", ctx.task, 2, rs), f"A1_rs{rs}", {}, dominance=False)))
    for ne in E6_NE_TABICL:
        if ne != 8:
            jobs.append((f"A13_ne{ne}", lambda ne=ne: _suite(ctx, tfm_fit("tabicl", ctx.task, ne, ctx.seed), f"A13_ne{ne}", {}, dominance=False)))
    rows, errs = _arm_errors(ctx, jobs)
    return dict(rows=rows, arm_errors=errs, device=ctx.device, default_n_estimators_resolved=state.get("n_estimators_resolved"))


def ex_jitter(unit, ctx):
    """Numeric jitter floor of A1 on this table at the frozen device (plan s10.12, stat-C02H-3b binding reading: identical random_state, same
    fitted model, repeated and with permuted batch order; between-random_state spread is context and is E6's job). Fold 0, probe rows, the grid
    of every constrained feature. Writes <out>/floors/<table>.json (absolute p99 floor in output units, relative p99 as a share of range) that
    the other executors read for the flat-row rule; also rows with the relative floor per feature and a flag when it exceeds 1e-4."""
    tr, te = ctx.folds[0]
    Xtr, ytr = ctx.X[tr], ctx.y[tr]
    Xp = ctx.X[te][probe_rows(ctx.seed * 100, len(te), ctx.probe)]
    pred = tfm_fit("tabpfn", ctx.task, 2, ctx.seed)(Xtr, ytr)
    rel, ab, rows = [], [], []
    for name, c, s in ctx.feats:
        xg = knn_grid(Xtr, Xp, c, ctx.cat)
        big = np.repeat(Xp, xg.shape[1], axis=0)
        big[:, c] = xg.reshape(-1)
        perm = np.random.RandomState(3).permutation(len(big))
        base = np.asarray(pred(big), float)
        rep = np.asarray(pred(big), float)
        o = np.asarray(pred(big[perm]), float)
        pm = np.empty_like(o)
        pm[perm] = o
        rg = base.reshape(xg.shape).max(1) - base.reshape(xg.shape).min(1)
        ok = rg > 0
        for v in (rep, pm):
            d = np.abs(v - base).reshape(xg.shape)
            if ok.any():
                rel.append((d[ok] / rg[ok][:, None]).ravel())
            ab.append(d.ravel())
        if rel:
            rows.append(row(ctx.table, ctx.seed, "A1", "jitter_floor_rel_p99", float(np.percentile(np.concatenate(rel), 99)), feature=name))
    floor_rel = float(np.percentile(np.concatenate(rel), 99)) if rel else 0.0
    floor_abs = float(np.percentile(np.concatenate(ab), 99)) if ab else 0.0
    rows.append(row(ctx.table, ctx.seed, "A1", "jitter_floor_rel_p99", floor_rel))
    rows.append(row(ctx.table, ctx.seed, "A1", "jitter_floor_abs_p99", floor_abs))
    rows.append(row(ctx.table, ctx.seed, "A1", "jitter_floor_above_1e-4", float(floor_rel > JITTER_FLOOR_FLAG)))
    if ctx.out_dir is not None:
        p = ctx.out_dir / "floors" / f"{ctx.table}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(table=ctx.table, device=ctx.device, floor_abs_p99=floor_abs, floor_rel_p99=floor_rel,
                                     above_1e4=bool(floor_rel > JITTER_FLOOR_FLAG), tol_10x=max(E1_TOLERANCE, 10 * floor_rel))), encoding="utf-8")
    return dict(rows=rows, floor_abs_p99=floor_abs, floor_rel_p99=floor_rel, device=ctx.device)


def joint_checks(preds, Xtr, Xp, cols, signs, seed, tol=E1_TOLERANCE):
    """E1b (b) and (c) (plan s3): for each predictor in preds {arm: g}.
    (b) diagonal path: E1B_DIAG_ROWS probe rows, E1B_DIAG_POINTS points along all constrained features moved together in their directions
        (training-marginal quantiles 5%..95%, reversed for a '-' feature); violation = a consecutive decrease beyond tol x row range.
    (c) pairwise grid: E1B_GRID_ROWS rows, an E1B_GRID_SIDE x E1B_GRID_SIDE grid on the first two constrained features; violation = any dominated
        pair of grid points (both coordinates at least as large in the constrained direction, one strictly) whose output is lower by more than tol x range.
    Returns rows-ready dict arm -> dict(diag_pairs, diag_viol, grid_pairs, grid_viol)."""
    rng = np.random.RandomState(seed)
    nd = min(E1B_DIAG_ROWS, len(Xp))
    ng = min(E1B_GRID_ROWS, len(Xp))
    rd, rg_ = rng.choice(len(Xp), nd, replace=False), rng.choice(len(Xp), ng, replace=False)
    qd = np.linspace(0.05, 0.95, E1B_DIAG_POINTS)
    qg = np.linspace(0.1, 0.9, E1B_GRID_SIDE)
    Xd = np.repeat(Xp[rd], E1B_DIAG_POINTS, axis=0)
    for c, s in zip(cols, signs):
        Xd[:, c] = np.tile(np.quantile(Xtr[:, c], qd if s > 0 else qd[::-1]), nd)
    S = E1B_GRID_SIDE
    pts = [(i, j) for i in range(S) for j in range(S)]
    Xg = np.repeat(Xp[rg_], len(pts), axis=0)
    c1, c2, s1, s2 = cols[0], cols[1], signs[0], signs[1]
    v1 = np.quantile(Xtr[:, c1], qg if s1 > 0 else qg[::-1])
    v2 = np.quantile(Xtr[:, c2], qg if s2 > 0 else qg[::-1])
    Xg[:, c1] = np.tile([v1[i] for i, _ in pts], ng)
    Xg[:, c2] = np.tile([v2[j] for _, j in pts], ng)
    dom = [(a, b) for a, (i, j) in enumerate(pts) for b, (k, l) in enumerate(pts) if k >= i and l >= j and (k > i or l > j)]
    out = {}
    for arm, g in preds.items():
        F = np.asarray(g(Xd), float).reshape(nd, E1B_DIAG_POINTS)
        rgn = F.max(1) - F.min(1)
        dv = int(((np.diff(F, axis=1) < -tol * rgn[:, None]) & (rgn[:, None] > 0)).sum())
        G = np.asarray(g(Xg), float).reshape(ng, len(pts))
        rgn2 = G.max(1) - G.min(1)
        a_idx, b_idx = np.array([a for a, _ in dom]), np.array([b for _, b in dom])
        gv = int(((G[:, b_idx] < G[:, a_idx] - tol * rgn2[:, None]) & (rgn2[:, None] > 0)).sum())
        out[arm] = dict(diag_pairs=nd * (E1B_DIAG_POINTS - 1), diag_viol=dv, grid_pairs=ng * len(dom), grid_viol=gv)
    return out


def ex_e1b_joint(unit, ctx):
    if len(ctx.feats) < 2:
        return dict(rows=[], note="E1b is not defined for a table with one documented feature (plan s3)", device=ctx.device)
    tr, te = ctx.folds[0]
    Xtr, ytr = ctx.X[tr], ctx.y[tr]
    Xp = ctx.X[te][probe_rows(ctx.seed * 100, len(te), ctx.probe)]
    base = tfm_fit("tabpfn", ctx.task, 2, ctx.seed)(Xtr, ytr)
    g2 = compose_additive_repair(base, Xtr, ctx.cat, ctx.cols, ctx.signs, "pava", clip=ctx.task == "clf")
    preds = {"A1": base, "A2": g2, "A15a": a15_predictor(base, Xtr, ctx.cols, ctx.signs, ctx.seed * 100)}
    res = joint_checks(preds, Xtr, Xp, ctx.cols, ctx.signs, ctx.seed)
    rows = []
    for arm, r in res.items():
        rows.append(row(ctx.table, ctx.seed, arm, "e1b_diag_vpr", r["diag_viol"] / max(r["diag_pairs"], 1), fold=0))
        rows.append(row(ctx.table, ctx.seed, arm, "e1b_grid_rate", r["grid_viol"] / max(r["grid_pairs"], 1), fold=0))
    return dict(rows=rows, counts=res, device=ctx.device)


def ex_a2_nest(unit, ctx):
    """S2 (plan s10.18, exploratory, first item cut if over budget): nested A2 (A2-nest) against additive A2 on the k = 2 tier-A tables, seed 0,
    20 probe rows per fold, TabPFN on the study's TFM device. Loss and prediction difference only; no E1."""
    if len(ctx.feats) != 2:
        return dict(rows=[], note="A2-nest is defined for tables with exactly k = 2 constrained features (S2)", device=ctx.device)
    state = {}
    r = compare_additive_nested(ctx.task, ctx.seed, ctx.folds, ctx.X, ctx.y, ctx.cat, ctx.feats, tfm_fit("tabpfn", ctx.task, 2, ctx.seed, state),
                                probe=20)
    rows = [row(ctx.table, ctx.seed, "A2", "loss_s2", r["loss_additive"]), row(ctx.table, ctx.seed, "A2-nest", "loss_s2", r["loss_nested"]),
            row(ctx.table, ctx.seed, "A2-nest", "median_abs_diff_share", r["median_abs_diff_share"]),
            row(ctx.table, ctx.seed, "A2-nest", "rel_loss_diff", r["rel_loss_diff"])]
    return dict(rows=rows, s2=r, device=ctx.device, **state)


def ex_gpu_pending(unit, ctx):
    raise OwnerApprovalRequired("G1-G5 (TabM, ModernNCA, Mitra-v2, LimiX-2, Kumo-Tabular-Small) need owner approval per GPU job (plan s2 line 87, "
                                "OI-023); if not run they are a named limitation. Not implemented.")


def ex_e7_sim(unit, ctx):
    raise RuntimeError("e7_sim has no table: call execute_sim()")


# ------------------------------------------------------------------------------------------------------------------ E7 simulation
def execute_sim(device="cpu", seed=0, n_train=E5_N_TRAIN, repeats=E7_REPEATS, probe=PROBE_ROWS, fit_models=None, out_dir=None, fast=False):
    """E7 (plan s3): y = a monotone function of x1 plus noise with 3 nuisance features; VPR of a TabPFN (A1) and an untuned LightGBM (A3) fit on
    n_train rows, `repeats` repeats; the VPR is the floor for a truly monotone truth. One constrained feature (x1, '+'). [NV: tanh(2 x1) with
    noise sd 0.3; library-default LightGBM and package-default TabPFN at ne=2, no tuning]. fit_models: {arm: fit_fn(Xtr, ytr)} override for tests."""
    M.configure(seed=seed, device=device, fast=fast)
    if fit_models is None:
        fit_models = {"A1": tfm_fit("tabpfn", "reg", 2, seed), "A3": (lambda Xtr, ytr: M.fit_gbdt("lgb", "reg", {}, None, Xtr, ytr)[0])}
    rows = []
    cat = np.zeros(4, bool)
    for n in n_train:
        for r in range(repeats):
            rng = np.random.RandomState(1000 * seed + 10 * n + r)
            N = n + probe
            X = rng.randn(N, 4)
            y = np.tanh(2 * X[:, 0]) + 0.3 * rng.randn(N)
            folds = [(np.arange(n), np.arange(n, N))]
            for arm, fit in fit_models.items():
                for rw in run_repair_suite("SIM", "reg", seed, folds, X, y, cat, [("x1", 0, 1)], fit, f"{arm}_n{n}", {}, probe=probe, dominance=False):
                    rw["repeat"] = r
                    rows.append(rw)
    return dict(rows=rows, device=device, n_train=list(n_train), repeats=repeats)


# ------------------------------------------------------------------------------------------------------------------ dispatch
EXECUTORS = {
    "gbdt_lgb": ex_gbdt_lgb, "gbdt_xgb": ex_gbdt_xgb, "gbdt_cat": ex_gbdt_cat, "ebm": ex_ebm, "baselines": ex_baselines, "deep": ex_deep,
    "mono_nets": ex_mono_nets, "tfm_grid": ex_tfm_grid, "a13": ex_a13, "a15_refseed": ex_a15_refseed, "fact_labels_tfm": ex_fact_labels_tfm, "fact_students": ex_fact_students,
    "e1_grid41": ex_e1_grid41, "e1b_joint": ex_e1b_joint, "a2_nest": ex_a2_nest, "e5_tfm": ex_e5_tfm, "e5_gbdt": ex_e5_gbdt, "e6_ne": ex_e6_ne, "e7_sim": ex_e7_sim,
    "e9_ablation": ex_e9_ablation, "e10_cp": ex_e10_cp, "jitter": ex_jitter, "gbdt_k64": ex_gbdt_k64, "gpu_pending": ex_gpu_pending,
    "e1_marg_tfm": ex_e1_marg_tfm, "e1_marg_lgb": ex_e1_marg_lgb,
}


def execute_unit(unit, table, sign_rows, device, probe=PROBE_ROWS, opts=None, out_dir=None):
    """Run one Unit on an already loaded table (data_loader.load_table). Returns (record, None). opts: smoke settings (max_folds, K, fast)."""
    ctx = build_ctx(unit, table, sign_rows, device, probe, opts, out_dir)
    t0 = time.time()
    rec = EXECUTORS[unit.item](unit, ctx)
    rec.setdefault("features", [f[0] for f in ctx.feats])
    rec.setdefault("device", device)
    rec["K"] = ctx.K
    rec["flat_floor_used"] = ctx.floor
    rec["exec_s"] = time.time() - t0
    rec["peak_uss_gb"] = M.S.peak_uss / 2 ** 30
    return rec, None

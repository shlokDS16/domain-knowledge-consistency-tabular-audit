"""Staging driver for AM-15 Part B; all model, split, repair and metric code is frozen C02 code."""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
FROZEN = ROOT / "analysis" / "revamp" / "main"
if str(FROZEN) not in sys.path:
    sys.path.insert(0, str(FROZEN))

import constants as C  # noqa: E402
import data_loader as DL  # noqa: E402
import engine as E  # noqa: E402
import executors as EX  # noqa: E402
import models as M  # noqa: E402
import roster as RO  # noqa: E402

TABLES = ("982", "1050", "1068", "1480", "1510", "1590", "42192", "44972", "46919", "46929", "46932")
SEEDS = (0, 1, 2)
TREE_ARMS = {"A4": ("lgb", "A4"), "A6": ("xgb", "A6"), "A17": ("cat", "A17")}
ITEMS = {"A4": "gbdt_lgb", "A6": "gbdt_xgb", "A17": "gbdt_cat"}


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def completed(path: Path) -> bool:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d.get("status") == "complete" and len(d.get("folds", [])) == C.OUTER_FOLDS and all(f.get("rule") for f in d.get("folds", []))
    except (OSError, ValueError):
        return False


def split_outer_train(task, y, indices, seed):
    """Frozen sklearn stratified/random split semantics; returned ids are original table row ids."""
    from sklearn.model_selection import train_test_split
    local_fit, local_val = train_test_split(np.arange(len(indices)), test_size=0.2,
        random_state=int(seed), stratify=y[indices] if task == "clf" else None)
    fit, val = np.asarray(indices)[local_fit], np.asarray(indices)[local_val]
    assert_disjoint(fit, val)
    return fit, val


def assert_disjoint(*groups):
    arrays = [set(np.asarray(x, dtype=int).tolist()) for x in groups]
    for i, a in enumerate(arrays):
        for b in arrays[i + 1:]:
            if a & b:
                raise AssertionError(f"row-id overlap: {sorted(a & b)[:5]}")


def seed_model(seed, device):
    M.configure(seed=int(seed), device=device, fast=False)


def _tfm_predictions(task, Xfit, yfit, cat, feats, Xeval, seed, device):
    seed_model(seed, device)
    state = {}
    fit = EX.tfm_fit("tabpfn", task, 2, seed, state)
    pred = fit(Xfit, yfit)
    repaired = E.compose_additive_repair(pred, Xfit, cat, [f[1] for f in feats], [f[2] for f in feats], "pava", clip=task == "clf")
    return np.asarray(pred(Xeval), float), np.asarray(repaired(Xeval), float), state


def _tree_prediction(arm, task, Xfit, yfit, mono, Xeval, seed):
    fam, _ = TREE_ARMS[arm]
    seed_model(seed, "cpu")
    fit, _, state = M.gbdt_fit_fns(fam, task, mono, C.K_CONFIGS)
    predict = fit(Xfit, yfit)
    return np.asarray(predict(Xeval), float), state


def _same_rows(a, b):
    """Exact equality of the guard's arrays; missing values (float NaN) count as equal (AM-15 fix 3).

    Same shape and dtype are required. Numeric arrays: np.array_equal with equal_nan for float kinds.
    Object arrays: element by element, same Python type and equal value, or both float NaN; never coercive.
    """
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in "biuf":
        return bool(np.array_equal(a, b, equal_nan=(a.dtype.kind == "f")))
    for x, y in zip(a.ravel().tolist(), b.ravel().tolist()):
        if x is y:
            continue
        if type(x) is not type(y):
            return False
        if isinstance(x, float) and x != x and y != y:
            continue
        try:
            if not bool(x == y):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _inner_tree_prediction(arm, task, Xfit, yfit, mono, Xeval, seed):
    """Instrument the frozen search entry point to prove it receives inner-fit only."""
    original = M.search_cv
    def checked(family, search_task, X, y, monotonic, K, nfold=C.INNER_CV_FOLDS):
        assert _same_rows(X, Xfit)
        assert _same_rows(y, yfit)
        return original(family, search_task, X, y, monotonic, K, nfold)
    M.search_cv = checked
    try:
        return _tree_prediction(arm, task, Xfit, yfit, mono, Xeval, seed)
    finally:
        M.search_cv = original


def _price(task, y, pred):
    return float(E.loss(task, y, pred))


def _repool(fold_records, arm):
    task = fold_records[0]["task"]
    n = np.asarray([f["outer_n"] for f in fold_records], float)
    losses = np.asarray([f["outer_losses"][arm] for f in fold_records], float)
    return float(np.sqrt(np.average(losses ** 2, weights=n))) if task == "reg" else float(np.average(losses, weights=n))


def _run_frozen_fold_probe(seed, fold_id, fn):
    """Run a frozen executor on a one-fold context with the original fold's probe draw."""
    original = E.probe_rows
    E.probe_rows = lambda _rng, n, k: original(int(seed) * 100 + int(fold_id), n, k)
    try:
        return fn()
    finally:
        E.probe_rows = original


def make_context(table_id, seed, device, root):
    cfg_path = FROZEN / "main_config.json"
    cfg = RO.load_config(cfg_path)
    # Loader enforces the frozen post-freeze gate and original preprocessing.
    table = DL.load_table(cfg, table_id, seed, after_freeze=True, root=root)
    with open(root / cfg["sign_file"], newline="", encoding="utf-8") as f:
        signs = list(csv.DictReader(f))
    unit = RO.Unit(str(table_id), "A", "D", int(seed), "tfm_grid")
    ctx = EX.build_ctx(unit, table, signs, device, opts={"K": C.K_CONFIGS}, out_dir=None)
    return cfg, table, ctx


def _outer_arm_predictions(table, ctx, device, table_id, seed, fold_id):
    tr, te = ctx.folds[fold_id]
    local = copy.copy(ctx)
    local.folds = [(tr, te)]
    # run_repair_suite enumerates this one-fold context from zero. Translate its
    # seed back to the original fold's frozen seed while preserving integer seeds.
    losses, states = {}, {}
    if "A2" in device:
        # The frozen suite owns fold extraction, probe selection, A1 fitting and A2 repair scoring.
        state = {}
        seed_model(seed, device["A2"])
        rows = _run_frozen_fold_probe(seed, fold_id, lambda: EX._suite(
            local, EX.tfm_fit("tabpfn", ctx.task, 2, seed, state), "A1", {"pava": "A2"},
            dominance=False, stop_rule=False))
        losses.update({r["arm"]: float(r["value"]) for r in rows if r.get("metric") == "loss" and r.get("arm") in ("A1", "A2")})
        states["TFM"] = state
    unit = RO.Unit(str(table_id), "A", "D", int(seed), "gbdt_lgb")
    if "A4" in device:
        res = _run_frozen_fold_probe(seed, fold_id, lambda: EX.ex_gbdt_lgb(unit, local))
        losses["A4"] = next(float(r["value"]) for r in res["rows"] if r.get("arm") == "A4" and r.get("metric") == "loss")
    if "A6" in device:
        res = _run_frozen_fold_probe(seed, fold_id, lambda: EX.ex_gbdt_xgb(unit, local))
        losses["A6"] = next(float(r["value"]) for r in res["rows"] if r.get("arm") == "A6" and r.get("metric") == "loss")
    if "A17" in device:
        res = _run_frozen_fold_probe(seed, fold_id, lambda: EX.ex_gbdt_cat(unit, local))
        losses["A17"] = next(float(r["value"]) for r in res["rows"] if r.get("arm") == "A17" and r.get("metric") == "loss")
    states["tree_executor_paths"] = [a for a in TREE_ARMS if a in device]
    return losses, states, min(ctx.probe, len(te)), np.asarray(te)


def _inner_losses_for_arms(table, ctx, seed, fold, arms, device, unsupported):
    """Compute only requested inner fits so CPU tree results can be resumed with a later TFM pass."""
    X, y = table["X"], table["y"]
    outer_fit, outer_test = ctx.folds[fold]
    split_seed = int(np.random.SeedSequence([int(ctx.table), int(seed), int(fold), 15015]).generate_state(1)[0])
    inner_fit, inner_val = split_outer_train(ctx.task, y, outer_fit, split_seed)
    assert_disjoint(inner_fit, inner_val, outer_test)
    losses, states = {}, {}
    if "A2" in arms:
        _, p2, states["A2"] = _tfm_predictions(ctx.task, X[inner_fit], y[inner_fit], ctx.cat, ctx.feats,
                                                X[inner_val], seed, device)
        losses["A2"] = _price(ctx.task, y[inner_val], p2)
    for arm in TREE_ARMS:
        if arm not in arms or (arm == "A17" and str(ctx.table) in unsupported):
            continue
        pred, states[arm] = _inner_tree_prediction(arm, ctx.task, X[inner_fit], y[inner_fit], ctx.mono, X[inner_val], seed)
        losses[arm] = _price(ctx.task, y[inner_val], pred)
    return dict(losses=losses, states=states, inner_fit_ids=inner_fit.tolist(), inner_val_ids=inner_val.tolist())


def _choose(inner_losses):
    trees = [a for a in TREE_ARMS if a in inner_losses]
    if "A2" not in inner_losses or not trees:
        return None
    g = min(trees, key=lambda a: (inner_losses[a], a))
    return dict(G=g, R="A2" if inner_losses["A2"] <= inner_losses[g] else g)


def run_unit(table_id, seed, arms, device, run_root, data_root):
    result_path = run_root / "results" / f"{table_id}__s{seed}.json"
    if completed(result_path):
        return "skipped"
    enabled = set(arms)
    # Rule selection requires T and at least one native candidate; stage tree-only runs as partial checkpoints.
    actual_device = {}
    for arm in TREE_ARMS:
        if arm in enabled:
            actual_device[arm] = "cpu"
    if "A2" in enabled and device == "cpu":
        actual_device["A2"] = "cpu"
    elif "A2" in enabled:
        actual_device["A2"] = "cuda"
    cfg, table, ctx = make_context(table_id, seed, device, data_root)
    unsupported = set(cfg.get("a17_unsupported_tables", []))
    if str(table_id) in unsupported:
        actual_device.pop("A17", None)
    prior = {}
    if result_path.is_file():
        try: prior = json.loads(result_path.read_text(encoding="utf-8"))
        except ValueError: pass
    folds = list(prior.get("folds", []))
    by_fold = {int(f["fold"]): f for f in folds if f.get("status") == "complete"}
    for fi in range(len(ctx.folds)):
        old = by_fold.get(fi, {})
        required = [a for a in enabled if a not in ("A1",) and not (a == "A17" and str(table_id) in unsupported)]
        if fi in by_fold and all(a in old.get("outer_losses", {}) and a in (old.get("inner_losses") or {}) for a in required) and old.get("rule"):
            continue
        t0 = time.perf_counter()
        outer_losses, states, outer_n, test_ids = _outer_arm_predictions(table, ctx, actual_device, str(table_id), seed, fi)
        merged_losses = dict(old.get("outer_losses", {})); merged_losses.update(outer_losses)
        merged_inner = dict(old.get("inner_losses", {}))
        fresh = [a for a in enabled if a not in merged_inner]
        inner = _inner_losses_for_arms(table, ctx, seed, fi, fresh, actual_device.get("A2", "cpu"), unsupported) if fresh else {}
        merged_inner.update(inner.get("losses", {}))
        chosen = _choose(merged_inner)
        rule = None
        if chosen:
            assert_disjoint(inner.get("inner_fit_ids", old.get("inner_fit_ids", [])),
                            inner.get("inner_val_ids", old.get("inner_val_ids", [])), ctx.folds[fi][1])
            rule = dict(**chosen, inner_losses=merged_inner, inner_fit_ids=inner.get("inner_fit_ids", old.get("inner_fit_ids")),
                        inner_val_ids=inner.get("inner_val_ids", old.get("inner_val_ids")), outer_test_ids=np.asarray(ctx.folds[fi][1]).tolist(),
                        outer_losses=merged_losses)
        rec = dict(fold=fi, status="complete", task=ctx.task, outer_test_ids=np.asarray(ctx.folds[fi][1]).tolist(),
                   outer_n=old.get("outer_n", outer_n), outer_losses=merged_losses, inner_losses=merged_inner,
                   inner_fit_ids=inner.get("inner_fit_ids", old.get("inner_fit_ids")), inner_val_ids=inner.get("inner_val_ids", old.get("inner_val_ids")),
                   search={**old.get("search", {}), **states, **inner.get("states", {})}, rule=rule,
                   elapsed_s=old.get("elapsed_s", 0) + time.perf_counter() - t0)
        by_fold[fi] = rec
        folds = [by_fold[k] for k in sorted(by_fold)]
        atomic_json(result_path, dict(schema=1, table=str(table_id), seed=int(seed), status="running", folds=folds))
    folds = [by_fold[k] for k in sorted(by_fold)]
    pooled = {a: _repool(folds, a) for a in set.intersection(*(set(f["outer_losses"]) for f in folds))}
    complete = all(f.get("rule") for f in folds) and all(all(a in f.get("outer_losses", {}) for a in ("A2", "A4", "A6", "A17") if a != "A17" or str(table_id) not in unsupported) for f in folds)
    unit = dict(schema=1, table=str(table_id), seed=int(seed), status="complete" if complete else "partial", folds=folds, rerun_pooled=pooled,
                n_rows=int(len(table["y"])), unsupported=sorted(unsupported), arms=sorted(enabled))
    atomic_json(result_path, unit)
    return "complete"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default=",".join(TABLES))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--arms", default="A4,A6,A17", help="comma-separated A2,A4,A6,A17; TFM A2 is separate from CPU tree pass")
    p.add_argument("--pilot", action="store_true", help="disabled; would write a real resumable unit")
    p.add_argument("--data-root", type=Path, default=ROOT)
    p.add_argument("--run-root", type=Path, default=ROOT / "runs" / "C02-am15-rule")
    a = p.parse_args(argv)
    if a.pilot:
        raise SystemExit("--pilot is disabled: run_unit writes resumable analysis units; no timing-only pilot exists")
    arms = [v.strip() for v in a.arms.split(",") if v.strip()]
    tfm_arms = {"A1", "A2"}
    tree_arms = set(TREE_ARMS)
    if set(arms) & tfm_arms and set(arms) & tree_arms:
        raise SystemExit("TFM arms (A1, A2) and tree arms (A4, A6, A17) must run in separate passes; run trees on CPU first, then TFM on CUDA")
    if "A2" in arms and a.device != "cuda":
        raise SystemExit("A2 requires --device cuda")
    tables = [v.strip() for v in a.tables.split(",") if v.strip()]
    seeds = [int(v) for v in a.seeds.split(",") if v.strip()]
    for t in tables:
        for s in seeds:
            print(f"{t} seed={s}: {run_unit(t, s, arms, a.device, a.run_root, a.data_root)}", flush=True)


if __name__ == "__main__":
    main()

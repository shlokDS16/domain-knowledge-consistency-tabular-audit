"""AM-15 Part A: exploratory thresholded flips from stored C02 curves.

No model is fitted.  Frozen loaders, folds, curve VPR, and exact intervals are
imported from analysis/revamp/main; this file contains only AM-15 aggregation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FROZEN = ROOT / "analysis" / "revamp" / "main"
if str(FROZEN) not in sys.path:
    sys.path.insert(0, str(FROZEN))

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
import executors as EX  # noqa: E402
import roster as RO  # noqa: E402
import stats_exact as ST  # noqa: E402
from data_loader import load_table  # noqa: E402
from endpoints import curve_vpr  # noqa: E402
from engine import probe_rows  # noqa: E402
import am11_sens as SENS  # noqa: E402

_CFG = RO.load_config(FROZEN / "main_config.json")
TABLES = tuple(t for t, _ in RO.tier_a_tables(_CFG) if t != "UCI-304")
SEEDS = (0, 1, 2)
ARMS = ("A1", "A3")
TOLS = (1e-3, 1e-6, 1e-2)
MIN_PAIRS = K.MIN_ADMISSIBLE_PAIRS


def threshold_pair(task, y_train):
    """Primary and beside thresholds, computed only from this fold's training labels."""
    y = np.asarray(y_train, float)
    if task == "clf":
        vals = np.unique(y[np.isfinite(y)])
        if len(vals) != 2:
            raise ValueError("classification threshold requires binary labels")
        pos = vals[-1]
        return float(np.mean(y == pos)), 0.5
    return float(np.median(y)), float(np.mean(y))


def flip_counts(x, f, sign, threshold, tol=1e-3, flat_abs_floor=None, min_pairs=MIN_PAIRS):
    """Counts on the exact VPR pair/row denominator. Equality at threshold is positive."""
    base = curve_vpr(np.asarray(x), np.asarray(f), sign, tol, min_pairs, flat_abs_floor)
    rows_inc = pairs = flip_pairs = flip_rows = 0
    # Use the frozen endpoint's deduplication so ties and admissibility match VPR.
    from endpoints import dedup_rows
    for xs, fs in dedup_rows(np.asarray(x), np.asarray(f)):
        n_pairs = len(xs) - 1
        if n_pairs < max(min_pairs, 1):
            continue
        rg = float(np.max(fs) - np.min(fs))
        if flat_abs_floor is not None and rg < 100.0 * flat_abs_floor:
            continue
        d = np.diff(fs) * sign
        bad = d < -tol * rg
        prev_pos, next_pos = fs[:-1] >= threshold, fs[1:] >= threshold
        wrong = (prev_pos & ~next_pos) if sign == 1 else (~prev_pos & next_pos)
        flips = bad & wrong
        rows_inc += 1
        pairs += n_pairs
        flip_pairs += int(flips.sum())
        flip_rows += int(flips.any())
    # Defend the shared denominator invariant rather than silently drifting from VPR.
    if pairs != base["pairs"] or rows_inc != base["n_incl"]:
        raise AssertionError("flip denominator differs from frozen VPR denominator")
    return {"rows": rows_inc, "pairs": pairs, "flip_rows": flip_rows, "flip_pairs": flip_pairs,
            "dfr": flip_rows / rows_inc if rows_inc else float("nan"),
            "pfr": flip_pairs / pairs if pairs else float("nan"),
            "vpr": base["vpr"], "viol_pairs": base["viol_pairs"],
            "excluded_min_pairs": base["n_excl"], "excluded_flat": base["n_flat"]}


def pfr_vpr_conversion(pfr, vpr):
    return float(pfr / vpr) if np.isfinite(vpr) and vpr != 0 else float("nan")


def frozen_missing_seeds(feature_rows, seeds=SEEDS):
    """Seeds with no finite feature value, matching table_vpr's _has_all_seeds check."""
    available = {seed: False for seed in seeds}
    for row in feature_rows:
        if row["seed"] in available and row["denominator"] and np.isfinite(row["numerator"] / row["denominator"]):
            available[row["seed"]] = True
    return [seed for seed in seeds if not available[seed]]


def frozen_exclusion(table, arm, feature_rows, seeds=SEEDS):
    missing = frozen_missing_seeds(feature_rows, seeds)
    return ({"table": table, "arm": arm, "seeds": missing,
             "reason": "no auditable feature for every seed (frozen table_vpr rule)"} if missing else None)


def aggregate_table(feature_rows, value_key, seeds=SEEDS):
    """Match frozen table_vpr: require each seed, skip NaN values within features, drop all-NaN features."""
    by_fs = {}
    for r in feature_rows:
        by_fs.setdefault((r["feature"], r["seed"]), [0, 0])
        # Rates are reconstructed from pooled counts within each seed/feature.
        by_fs[(r["feature"], r["seed"])][0] += r["numerator"]
        by_fs[(r["feature"], r["seed"])][1] += r["denominator"]
    by_feature = {}
    seed_has_value = {seed: False for seed in seeds}
    for (feature, seed), (num, den) in by_fs.items():
        rate = num / den if den else np.nan
        by_feature.setdefault(feature, {})[seed] = rate
        if seed in seed_has_value and np.isfinite(rate):
            seed_has_value[seed] = True
    if not all(seed_has_value.values()):
        return float("nan"), {}
    per_feature = {}
    for feature, rates in by_feature.items():
        finite = [rates[s] for s in seeds if s in rates and np.isfinite(rates[s])]
        if finite:
            per_feature[feature] = float(np.mean(finite))
    return float(np.median(list(per_feature.values()))) if per_feature else float("nan"), per_feature


def estimate(vals):
    return ST.hl_interval(np.asarray(list(vals.values()), float), level=0.95)


def density_mask_on_base_grid(Xtr, Xp, col, base_grid, cat, threshold):
    """Apply the density rule to the frozen base E1 grid, as AM-11 does."""
    return SENS.density_mask(Xtr, Xp, col, base_grid, cat, thr=threshold)


def aggregate_sensitivity_table(rows, table, arm, grid, threshold, tolerance, seeds=SEEDS):
    selected = [r for r in rows if r["table"] == table and r["arm"] == arm
                and r.get("grid", "base") == grid and r["threshold"] == threshold and r["tolerance"] == tolerance]
    by_feature_seed = {}
    for r in selected:
        by_feature_seed.setdefault((r["feature"], r["seed"]), []).append(r)
    by_feature, by_feature_conv = {}, {}
    for (feature, seed), xs in by_feature_seed.items():
        pairs = sum(x["pairs"] for x in xs)
        flip_pairs = sum(x["flip_pairs"] for x in xs)
        flip_rows, row_count = sum(x["flip_rows"] for x in xs), sum(x["rows"] for x in xs)
        by_feature.setdefault(feature, []).append((flip_rows / row_count if row_count else np.nan,
                                                   flip_pairs / pairs if pairs else np.nan))
        violations = sum(x["viol_pairs"] for x in xs)
        by_feature_conv.setdefault(feature, []).append(flip_pairs / violations if violations else np.nan)
    seed_has_value = {seed: [False, False] for seed in seeds}
    for (feature, seed), xs in by_feature_seed.items():
        pairs, rows_count = sum(x["pairs"] for x in xs), sum(x["rows"] for x in xs)
        if rows_count and np.isfinite(sum(x["flip_rows"] for x in xs) / rows_count):
            seed_has_value[seed][0] = True
        if pairs and np.isfinite(sum(x["flip_pairs"] for x in xs) / pairs):
            seed_has_value[seed][1] = True
    if not by_feature or not all(all(values) for values in seed_has_value.values()):
        return None
    result = {}
    for i, name in enumerate(("dfr", "pfr")):
        feature_means = []
        for values in by_feature.values():
            finite = [z[i] for z in values if np.isfinite(z[i])]
            if finite:
                feature_means.append(float(np.mean(finite)))
        result[name] = float(np.median(feature_means)) if feature_means else float("nan")
    conv = [_mean_finite(by_feature_conv[f]) for f in by_feature_conv]
    result["A3_conversion_PFR_over_VPR"] = float(np.median([z for z in conv if np.isfinite(z)])) if any(np.isfinite(conv)) else float("nan")
    result["empty_conversion_features"] = sum(not np.isfinite(z) for z in conv)
    return result


def _mean_finite(values):
    finite = [float(x) for x in values if np.isfinite(x)]
    return float(np.mean(finite)) if finite else float("nan")


def selfcheck_unit(run, table, seed, arm, feats, folds, X, y, floor):
    curves = AM.load_curves(run, table, seed, arm)
    if curves is None:
        raise FileNotFoundError(f"stored curves missing: {table} s{seed} {arm}")
    saved_path = Path(run) / "results" / f"{table}__s{seed}__{AM.CURVE_ITEM[arm]}.json"
    if not saved_path.is_file():
        raise FileNotFoundError(f"stored VPR rows missing: {saved_path}")
    stored = {r["feature"]: float(r["value"]) for r in json.loads(saved_path.read_text(encoding="utf-8")).get("rows", [])
              if r.get("arm") == arm and r.get("metric") == "vpr"}
    bad = []
    for name, col, sign in feats:
        if name not in curves or name not in stored:
            bad.append({"feature": name, "reason": "curve or stored VPR absent"}); continue
        parts = curves[name]
        if len(parts) != len(folds):
            bad.append({"feature": name, "reason": "fold count mismatch"}); continue
        # Check each fold against its own outer-training target range (10% span for extrapolation).
        raw_scale_bad = False
        if arm in ("A1", "A3"):
            for (tr, _), (_, fold_pred) in zip(folds, parts):
                ytr = np.asarray(y, float)[tr]
                span = float(np.ptp(ytr)) if len(ytr) else 0.0
                pred = np.asarray(fold_pred, float).ravel()
                pred = pred[np.isfinite(pred)]
                if span > 0:
                    lo, hi = float(np.nanmin(ytr)) - 0.1 * span, float(np.nanmax(ytr)) + 0.1 * span
                    if not len(pred) or float(np.min(pred)) < lo or float(np.max(pred)) > hi:
                        raw_scale_bad = True
                        break
        if raw_scale_bad:
            bad.append({"feature": name, "reason": "possible standardized regression output"}); continue
        pp = [curve_vpr(xg, F, sign, K.E1_TOLERANCE, flat_abs_floor=floor) for xg, F in parts]
        p, v = sum(q["pairs"] for q in pp), sum(q["viol_pairs"] for q in pp)
        got = v / p if p else float("nan")
        if not np.isclose(got, stored[name], rtol=0, atol=1e-12, equal_nan=True):
            bad.append({"feature": name, "reason": "VPR mismatch", "stored": stored[name], "recomputed": got})
    return curves, bad


def _saved_vpr_rows(run, table, seed, arm):
    p = Path(run) / "results" / f"{table}__s{seed}__{AM.CURVE_ITEM[arm]}.json"
    return {r["feature"]: r["value"] for r in json.loads(p.read_text(encoding="utf-8")).get("rows", [])
            if r.get("arm") == arm and r.get("metric") == "vpr"}


def load_sensitivity_curves(run, table, seed, arm):
    """Load AM-11 marginal curves through the frozen AM loader using its stored item format."""
    item, curve_arm = (("e1_marg_tfm", "A1_marg") if arm == "A1" else ("e1_marg_lgb", "A3_marg"))
    p = Path(run) / "results" / f"{table}__s{seed}__{item}.curves.npz"
    if not p.is_file():
        raise FileNotFoundError(f"sensitivity curves missing: {p}")
    z = np.load(p)
    out = {}
    for key in z.files:
        bits = key.split("__")
        if bits[0] != curve_arm or bits[-1] != "x":
            continue
        feature, fold = "__".join(bits[1:-2]), int(bits[-2][1:])
        out.setdefault(feature, {})[fold] = (z[key], z["__".join(bits[:-1] + ["f"])])
    return {name: [parts[i] for i in sorted(parts)] for name, parts in out.items()}


def run(args):
    cfg = RO.load_config(args.config)
    root = Path(args.root)
    with (root / cfg["sign_file"]).open(encoding="utf-8", newline="") as f:
        sign_rows = list(csv.DictReader(f))
    results, failures, counts = [], [], {"units": 0, "features": 0, "selfcheck_failures": 0,
                                         "empty_conversion_features": 0}
    t0 = time.time()
    prepared = []
    excluded = []
    # Global preflight: every base curve is checked before the first flip is counted.
    for table in args.tables:
        for seed in args.seeds:
            tb = load_table(cfg, table, seed, after_freeze=True, root=root)
            if tb["task"] == "clf" and len(np.unique(tb["y"])) != 2:
                excluded.append({"table": table, "seed": seed, "reason": "non-binary classification"})
                continue
            feats = EX.signed_features(sign_rows, table, tb["names"], verified_only=True,
                                       feature_map=(tb.get("meta") or {}).get("feature_map"))
            folds = EX.make_folds(tb["task"], tb["y"], tb["X"], seed)
            fold_inputs = [(tb["X"][tr], tb["X"][te][probe_rows(seed * 100 + i, len(te), K.PROBE_ROWS)]) for i, (tr, te) in enumerate(folds)]
            floor_path = Path(args.runs) / "floors" / f"{table}.json"
            floor = float(json.loads(floor_path.read_text(encoding="utf-8"))["floor_abs_p99"])
            for arm in ARMS:
                curves, bad = selfcheck_unit(args.runs, table, seed, arm, feats, folds, tb["X"], tb["y"], floor)
                sens_curves = load_sensitivity_curves(args.runs, table, seed, arm)
                counts["units"] += 1
                if bad:
                    failures.append({"table": table, "seed": seed, "arm": arm, "errors": bad})
                    counts["selfcheck_failures"] += len(bad)
                else:
                    counts["features"] += len(feats)
                prepared.append((table, seed, arm, tb, feats, folds, fold_inputs, floor, curves, sens_curves, bad))
    if args.dry_run:
        print(f"selfcheck_units={counts['units']} features={counts['features']} failures={counts['selfcheck_failures']}")
        return 3 if failures else 0
    if failures:
        raise RuntimeError("self-check failed; no flips counted: " + json.dumps(failures))
    for table, seed, arm, tb, feats, folds, fold_inputs, floor, curves, sens_curves, _ in prepared:
                per_feat = {}
                density_thresholds = {}
                for name, col, sign in feats:
                    if name not in curves: continue
                    rows = []
                    for fi, ((tr, _), (xg, F)) in enumerate(zip(folds, curves[name])):
                        # probe identity assertion from the AM-11 rebuild, per fold.
                        Xp = fold_inputs[fi][1]
                        if len(Xp) != len(xg) or not np.isclose(xg, Xp[:, [col]], rtol=0, atol=1e-9, equal_nan=True).any(1).all():
                            raise RuntimeError(f"{table} s{seed} {arm} {name} fold {fi}: saved grid omits own probe value")
                        t_primary, t_beside = threshold_pair(tb["task"], tb["y"][tr])
                        for label, threshold in (("primary", t_primary), ("beside", t_beside)):
                            for tol in TOLS:
                                m = flip_counts(xg, F, sign, threshold, tol, floor)
                                rows.append({"table": table, "seed": seed, "arm": arm, "feature": name, "fold": fi, "threshold": label,
                                             "tolerance": tol, **m})
                    # Sensitivity (i): saved marginal-quantile grid, evaluated with the same fold threshold and floor.
                    if name not in sens_curves or len(sens_curves[name]) != len(folds):
                        raise RuntimeError(f"{table} s{seed} {arm} {name}: incomplete marginal sensitivity curves")
                    for fi, (xg, F) in enumerate(sens_curves[name]):
                        tr = folds[fi][0]
                        t_primary, t_beside = threshold_pair(tb["task"], tb["y"][tr])
                        for label, threshold in (("primary", t_primary), ("beside", t_beside)):
                            for tol in TOLS:
                                m = flip_counts(xg, F, sign, threshold, tol, floor)
                                rows.append({"table": table, "seed": seed, "arm": arm, "feature": name, "fold": fi,
                                             "grid": "marginal", "threshold": label, "tolerance": tol, **m})
                        # Sensitivity (ii): density mask shared across thresholds/tolerances.
                        Xtr, Xp = fold_inputs[fi]
                        if fi not in density_thresholds:
                            density_thresholds[fi] = SENS.density_threshold(Xtr, tb["cat"])
                        mask = density_mask_on_base_grid(Xtr, Xp, col, curves[name][fi][0], tb["cat"], density_thresholds[fi])
                        for label, threshold in (("primary", t_primary), ("beside", t_beside)):
                            for tol in TOLS:
                                xb, fb = curves[name][fi]
                                m = flip_counts(np.where(mask, xb, np.nan), fb, sign, threshold, tol, floor)
                                rows.append({"table": table, "seed": seed, "arm": arm, "feature": name, "fold": fi,
                                             "grid": "density", "threshold": label, "tolerance": tol, **m})
                    per_feat[name] = rows
                results.extend([r for rr in per_feat.values() for r in rr])
                counts["features"] += len(per_feat)
    # Exact table level and A-1..A-3 computed on the primary arm/threshold/tolerance.
    table_values = {a: {m: {} for m in ("dfr", "pfr")} for a in ARMS}
    conversion = {"A1": {}, "A3": {}}
    zero_vpr = {"A1": [], "A3": []}
    sensitivity_tables = {}
    for arm in ARMS:
        for table in args.tables:
            arm_rows = [r for r in results if r["table"] == table and r["arm"] == arm and r["threshold"] == "primary"
                        and r["tolerance"] == 1e-3 and r.get("grid", "base") == "base"]
            dfr_rows = [{"feature": r["feature"], "seed": r["seed"], "numerator": r["flip_rows"], "denominator": r["rows"]} for r in arm_rows]
            pfr_rows = [{"feature": r["feature"], "seed": r["seed"], "numerator": r["flip_pairs"], "denominator": r["pairs"]} for r in arm_rows]
            dfr, _ = aggregate_table(dfr_rows, "dfr", args.seeds)
            pfr, _ = aggregate_table(pfr_rows, "pfr", args.seeds)
            for feature_rows in (dfr_rows, pfr_rows):
                record = frozen_exclusion(table, arm, feature_rows, args.seeds)
                if record is not None and not any(e["table"] == table and e["arm"] == arm for e in excluded):
                    excluded.append(record)
            feature_seed_fold = {}
            for r in arm_rows: feature_seed_fold.setdefault((r["feature"], r["seed"]), []).append(r)
            feat_rates = {}
            for (feature, seed), rr in feature_seed_fold.items():
                fp, v = sum(x["flip_pairs"] for x in rr), sum(x["viol_pairs"] for x in rr)
                feat_rates.setdefault(feature, []).append(fp / v if v else np.nan)
            if np.isfinite(dfr) and np.isfinite(pfr):
                table_values[arm]["dfr"][table] = dfr
                table_values[arm]["pfr"][table] = pfr
                vv = [_mean_finite(v) for v in feat_rates.values()]
                counts["empty_conversion_features"] += sum(not np.isfinite(v) for v in vv)
                conversion[arm][table] = float(np.median([x for x in vv if np.isfinite(x)])) if any(np.isfinite(vv)) else float("nan")
                if not np.isfinite(conversion[arm][table]): zero_vpr[arm].append(table)
    # Supplementary table-level values for every grid/threshold/tolerance combination.
    for key in sorted({(r.get("grid", "base"), r["threshold"], r["tolerance"]) for r in results}):
        grid, threshold, tol = key
        sensitivity_tables[str(key)] = {}
        for arm in ARMS:
            per_table = {}
            for table in args.tables:
                summary = aggregate_sensitivity_table(results, table, arm, grid, threshold, tol)
                if summary is not None:
                    per_table[table] = summary
                    counts["empty_conversion_features"] += summary["empty_conversion_features"]
                else:
                    selected_rows = [r for r in results if r["table"] == table and r["arm"] == arm
                                     and r.get("grid", "base") == grid and r["threshold"] == threshold
                                     and r["tolerance"] == tol]
                    missing = [s for s in args.seeds if not any(r["seed"] == s and r["rows"] > 0 for r in selected_rows)
                               or not any(r["seed"] == s and r["pairs"] > 0 for r in selected_rows)]
                    if missing:
                        excluded.append({"table": table, "arm": arm, "grid": grid, "threshold": threshold,
                                         "tolerance": tol, "seeds": missing,
                                         "reason": "no auditable feature for every seed (frozen table_vpr rule)"})
            sensitivity_tables[str(key)][arm] = per_table
    estimates = {a: {m: estimate(v) for m, v in table_values[a].items()} for a in ARMS}
    deltas = {m: {t: table_values["A1"][m][t] - table_values["A3"][m][t]
                  for t in table_values["A1"][m].keys() & table_values["A3"][m].keys()} for m in ("dfr", "pfr")}
    output = {"status": "exploratory_post_freeze", "tables": args.tables, "seeds": args.seeds, "units": counts,
              "A1": table_values["A1"], "A3": table_values["A3"], "A1_intervals": estimates["A1"], "A3_intervals": estimates["A3"],
              "A2_difference": {m: {"values": deltas[m], "hl95": estimate(deltas[m])} for m in deltas},
              "A3_conversion_PFR_over_VPR": {"values": conversion, "hl95": {a: estimate(v) for a, v in conversion.items()}, "vpr_zero_tables": zero_vpr},
              "sensitivity_table_values": sensitivity_tables, "excluded": excluded,
              "raw_rows": results, "selfcheck_failures": failures}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "flips.json").write_text(json.dumps(output, indent=2, allow_nan=True), encoding="utf-8")
    md = ["# AM-15 decision flips", "", "Exploratory post-freeze analysis of stored curves. Counts are descriptive and do not alter H1/H1c.", "",
          "## A-1 and A-2", "", "Exact Hodges–Lehmann intervals are computed over tables. See `flips.json` for per-table values.", "",
          "## Self-check", "", f"Passed {counts['units']} arm units; failures: {len(failures)}.", ""]
    (out / "FLIPS.md").write_text("\n".join(md), encoding="utf-8")
    (out / "run.log").write_text(f"units={counts['units']} features={counts['features']} failures=0 wall_s={time.time()-t0:.1f}\n", encoding="utf-8")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/C02-am11-overlay")
    ap.add_argument("--out", default="runs/C02-am15-flips")
    ap.add_argument("--config", default=str(FROZEN / "main_config.json"))
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--tables", default=",".join(TABLES))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.tables = tuple(x for x in a.tables.split(",") if x)
    a.seeds = tuple(int(x) for x in a.seeds.split(",") if x)
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())

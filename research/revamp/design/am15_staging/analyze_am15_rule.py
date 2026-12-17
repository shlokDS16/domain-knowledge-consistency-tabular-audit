"""AM-15 Part B reproduction checks and prespecified estimands."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
FROZEN = ROOT / "analysis" / "revamp" / "main"
if str(FROZEN) not in sys.path:
    sys.path.insert(0, str(FROZEN))
import stats_exact as SE  # noqa: E402

PLAN_TABLES = ("982", "1050", "1068", "1480", "1510", "1590", "42192", "44972", "46919", "46929", "46932")
ARMS = ("A1", "A2", "A4", "A6", "A17")


def reproduction_delta(rerun, frozen):
    if rerun <= 0 or frozen <= 0:
        return float("inf")
    return abs(float(np.log(rerun / frozen)))


def reproduces(arm, delta):
    return delta <= (1e-3 if arm in ("A1", "A2") else 1e-6)


def best_action(action_losses, actions):
    """Lowest loss, stable input-order tie resolution."""
    return min(actions, key=lambda a: float(action_losses[a]))


def _logloss(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def table_seed_records(unit):
    folds = sorted(unit.get("folds", []), key=lambda f: f["fold"])
    if len(folds) != 5 or any(f.get("status") != "complete" or not f.get("rule") for f in folds):
        return None
    return folds


def unit_reproduction(unit, frozen_losses):
    """Return pass/fail and deviations before rule-derived quantities are admitted."""
    deltas = {}
    for arm in ARMS:
        if arm not in unit.get("rerun_pooled", {}) or arm not in frozen_losses:
            deltas[arm] = None
            continue
        deltas[arm] = reproduction_delta(unit["rerun_pooled"][arm], frozen_losses[arm])
    ok = all(deltas[a] is not None and reproduces(a, deltas[a]) for a in ARMS)
    return dict(pass_check=ok, delta=deltas)


def _series_for_unit(folds):
    seed_result = {}
    task = folds[0]["task"]
    for action in ("A2", "R", "G"):
        vals, counts = [], []
        for f in sorted(folds, key=lambda z: z["fold"]):
            chosen = f["rule"][action] if action in ("R", "G") else action
            vals.append(float(f["outer_losses"][chosen]))
            counts.append(int(f["outer_n"]))
        loss = float(np.sqrt(np.average(np.square(vals), weights=counts))) if task == "reg" else float(np.average(vals, weights=counts))
        seed_result[action] = loss
    tree_losses = {}
    for arm in ("A4", "A6", "A17"):
        if all(arm in f["outer_losses"] for f in folds):
            vals = [float(f["outer_losses"][arm]) for f in sorted(folds, key=lambda z: z["fold"])]
            counts = [int(f["outer_n"]) for f in sorted(folds, key=lambda z: z["fold"])]
            tree_losses[arm] = float(np.sqrt(np.average(np.square(vals), weights=counts))) if task == "reg" else float(np.average(vals, weights=counts))
    if tree_losses:
        seed_result["frozen_min_tree"] = min(tree_losses.values())
    return seed_result


def aggregate_units(units, frozen_by_table_seed=None, max_delta=None):
    """Fold -> seed -> table; excludes failed reproduction units at primary 1e-3/1e-6 thresholds."""
    frozen_by_table_seed = frozen_by_table_seed or {}
    passing, excluded = [], []
    for u in sorted(units, key=lambda x: (str(x["table"]), int(x["seed"]))):
        folds = table_seed_records(u)
        if folds is None:
            excluded.append(dict(table=u["table"], seed=u["seed"], reason="incomplete folds")); continue
        rp = unit_reproduction(u, frozen_by_table_seed.get((str(u["table"]), int(u["seed"])), {}))
        # Primary thresholds are fixed by arm. Sensitivity may admit a looser common threshold.
        checks = [rp["delta"].get(a) is not None and rp["delta"][a] <= (max_delta if max_delta is not None else (1e-3 if a in ("A1", "A2") else 1e-6)) for a in ARMS]
        if not all(checks):
            excluded.append(dict(table=u["table"], seed=u["seed"], reason="reproduction", deviations=rp["delta"])); continue
        # Re-pool separately by fold using the frozen price metric.
        for f in folds:
            if "A2" not in f["outer_losses"] or not f.get("rule"):
                raise ValueError(f"incomplete rule arms in {u['table']} seed {u['seed']} fold {f['fold']}")
            if f["rule"]["G"] not in f["outer_losses"]:
                raise ValueError(f"selected G arm missing in {u['table']} seed {u['seed']} fold {f['fold']}")
        values = _series_for_unit(folds)
        if any(not np.isfinite(values[a]) or values[a] <= 0 for a in ("A2", "R", "G")):
            excluded.append(dict(table=u["table"], seed=u["seed"], reason="non-positive or non-finite pooled loss")); continue
        acc = []
        for f in folds:
            g = f["rule"]["G"]
            best_outer = "A2" if f["outer_losses"]["A2"] <= f["outer_losses"][g] else g
            acc.append(f["rule"]["R"] == best_outer)
        values["accuracy"] = float(np.mean(acc))
        # Frozen fold pooling is prediction-row weighted; storing scalar per-fold losses cannot recreate it.
        passing.append(dict(table=str(u["table"]), seed=int(u["seed"]), losses=values, rows=sum(f["outer_n"] for f in folds),
                            n_rows=int(u.get("n_rows", 0)), delta=rp["delta"]))
    by_table = {}
    for t in PLAN_TABLES:
        seeds = [r for r in passing if r["table"] == t]
        if len(seeds) >= 3:
            by_table[t] = seeds
        elif seeds:
            excluded.append(dict(table=t, reason="fewer than 3 passing seeds", passing_seeds=len(seeds)))
        else:
            excluded.append(dict(table=t, reason="no passing seeds", passing_seeds=0))
    return by_table, excluded


def _hl(values, level):
    return SE.hl_interval(np.asarray(values, float), level=level)


def estimate(by_table, seed=20261208, bootstrap_n=10000):
    per_table = {}
    for table, rows in by_table.items():
        losses = {a: np.asarray([r["losses"][a] for r in rows], float) for a in ("R", "A2", "G")}
        oracle = "A2" if float(losses["A2"].mean()) <= float(losses["G"].mean()) + 1e-12 else "G"
        seed_folds = [f for row in rows for f in []]
        per_table[table] = dict(oracle=oracle, regret=float(np.mean(np.log(losses["R"] / losses[oracle]))),
                                always_T=float(np.mean(np.log(losses["A2"] / losses[oracle]))),
                                always_G=float(np.mean(np.log(losses["G"] / losses[oracle]))),
                                R_vs_T=float(np.mean(np.log(losses["R"] / losses["A2"]))),
                                R_vs_G=float(np.mean(np.log(losses["R"] / losses["G"]))),
                                accuracy=float(np.mean([r["losses"]["accuracy"] for r in rows])))
    if not per_table:
        return dict(m=0, per_table={}, primary=None)
    regret = np.array([v["regret"] for v in per_table.values()], float)
    primary = _hl(regret, 0.90)  # one-sided 95% upper end, exact interval level 0.90
    secondary = {}
    tests = {}
    for name in ("R_vs_T", "R_vs_G"):
        vals = np.asarray([v[name] for v in per_table.values()], float)
        result = _hl(vals, 0.95)
        test = SE.signed_rank_exact(vals, "two-sided")
        secondary[name] = dict(**result, p=test["p"], m_nonzero=test["m"])
        tests[name] = test["p"]
    holm = SE.holm(tests)
    rng = np.random.default_rng(seed)
    boot = np.empty(bootstrap_n, float)
    for i in range(bootstrap_n):
        boot[i] = SE.hodges_lehmann(regret[rng.integers(0, len(regret), len(regret))])
    sens = {name: _hl([v[name] for v in per_table.values()], 0.90) for name in ("regret", "always_T", "always_G")}
    frozen_oracle_regret = []
    for rows in by_table.values():
        if all("frozen_min_tree" in r["losses"] for r in rows):
            t_loss = np.asarray([r["losses"]["A2"] for r in rows], float)
            f_loss = np.asarray([r["losses"]["frozen_min_tree"] for r in rows], float)
            r_loss = np.asarray([r["losses"]["R"] for r in rows], float)
            oracle = "A2" if t_loss.mean() <= f_loss.mean() + 1e-12 else "frozen_min_tree"
            frozen_oracle_regret.append(float(np.mean(np.log(r_loss / (t_loss if oracle == "A2" else f_loss)))))
    small = {t: dict(regret=v["regret"], accuracy=v["accuracy"]) for t, v in per_table.items()
             if any(r.get("n_rows", 0) and r["n_rows"] < 1500 for r in by_table[t])}
    return dict(m=len(per_table), per_table=per_table, primary=primary,
                thresholds={"0.5_percent": float(np.log(1.005)), "1_percent": float(np.log(1.01)), "2_percent": float(np.log(1.02))},
                beside=sens, frozen_min_tree_oracle_regret=dict(m=len(frozen_oracle_regret), values=frozen_oracle_regret,
                    interval=_hl(frozen_oracle_regret, .90) if frozen_oracle_regret else None),
                secondary=secondary, holm=holm, small_n_under_1500=small,
                bootstrap=dict(seed=seed, n=bootstrap_n, percentile_2_5=float(np.quantile(boot, .025)), percentile_97_5=float(np.quantile(boot, .975))))


def write_outputs(result, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# AM-15 Part B cross-validated selection check", "", "Status: exploratory, post-freeze. The validation-based choice is evaluated on its own outer fold.", ""]
    p = result.get("primary")
    if p:
        threshold = result["thresholds"]["1_percent"]
        reading = "the validation-based choice costs less than the 1% harm threshold on these tables" if p["hi"] < threshold else "a cost below 1% is not shown"
        lines += [f"Primary per-table regret: exact HL {p['est']:.6g}, one-sided 95% upper bound {p['hi']:.6g}; {reading}.",
                  "Beside: regret bounds at 0.5% and 2%, always-T and always-G versus the fixed oracle, selection accuracy, and bootstrap interval are in analysis.json.",
                  "The primary is recomputed at the 1e-2 descriptive reproduction tolerance in analysis.json when supplied.", ""]
        lines += ["## Secondary comparisons", "", "R vs T and R vs G are secondary, Holm-adjusted over two, and add no new H2b finding.", ""]
    else:
        lines += ["No passing units were available.", ""]
    (out_dir / "ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=ROOT / "runs" / "C02-am15-rule")
    ap.add_argument("--frozen-run", type=Path, default=ROOT / "runs" / "C02-main")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "C02-am15-rule")
    a = ap.parse_args(argv)
    units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((a.run_root / "results").glob("*.json"))]
    frozen = {}
    # Frozen loss rows are read only for file-format-based reconciliation, as permitted by the task.
    for u in units:
        t, s = str(u["table"]), int(u["seed"])
        frozen[t, s] = {}
        for arm, item in (("A1", "tfm_grid"), ("A2", "tfm_grid"), ("A4", "gbdt_lgb"), ("A6", "gbdt_xgb"), ("A17", "gbdt_cat")):
            q = a.frozen_run / "results" / f"{t}__s{s}__{item}.json"
            if not q.is_file(): continue
            rows = json.loads(q.read_text(encoding="utf-8")).get("rows", [])
            vals = [r["value"] for r in rows if r.get("arm") == arm and r.get("metric") == "loss" and r.get("fold") == -1]
            if vals: frozen[t, s][arm] = float(vals[0])
    accepted, excluded = aggregate_units(units, frozen)
    result = estimate(accepted)
    # Descriptive tolerance sensitivity: re-admit units up to 1e-2 for every arm.
    loose, _ = aggregate_units(units, frozen, max_delta=1e-2)
    classes = {str(t): c for t, c in __import__("roster").tier_a_tables(__import__("roster").load_config(FROZEN / "main_config.json"))}
    accepted_units = [u for u in units if unit_reproduction(u, frozen.get((str(u["table"]), int(u["seed"])), {}))["pass_check"]]
    max_by_class = {}
    for c in sorted(set(classes.values())):
        rows = [u for u in accepted_units if classes.get(str(u["table"])) == c]
        max_by_class[c] = {a: max((unit_reproduction(u, frozen[(str(u["table"]), int(u["seed"]))])["delta"][a] for u in rows), default=None) for a in ARMS}
    loose_primary = estimate(loose, bootstrap_n=1).get("primary") if loose else None
    result["reproduction"] = dict(excluded=excluded, delta_1e_2_tables=len(loose), delta_1e_2_primary=loose_primary,
                                  max_delta_by_class=max_by_class,
                                  partial=(len(excluded) / max(len(units), 1) > 0.30))
    write_outputs(result, a.out)


if __name__ == "__main__":
    main()

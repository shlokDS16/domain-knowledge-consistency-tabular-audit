"""AM-01 dry-load: for each table of table_meta.json call load_table and signed_features; record shape, resolved features and rule, k, unresolved.

No model fit and no target statistic is computed or printed (no y mean, class balance or correlation). Not in the C02 freeze list.
Usage: C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe analysis/revamp/main/dryload_c02.py [--out runs/AM01-dryload/<stamp>]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data_loader as DL  # noqa: E402
import executors as EX  # noqa: E402
import roster as RO  # noqa: E402

ROOT = HERE.parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = RO.load_config(HERE / "main_config.json")
    sign_rows = list(csv.DictReader(open(ROOT / cfg["sign_file"], encoding="utf-8")))
    tier_a = {t for t, _ in RO.tier_a_tables(cfg)}
    plan = json.loads((ROOT / "runs/P3-compute-plan/compute_plan.json").read_text(encoding="utf-8"))["k_per_tier_a_table"]
    tms = DL.read_table_meta(cfg).get("table_meta", {})
    out = dict(tables={}, k_check={}, errors={})
    for tid in tms:
        tier = "A" if tid in tier_a else "B"
        try:
            tab = DL.load_table(cfg, tid, 0, after_freeze=True)
            rep = {}
            feats = EX.signed_features(sign_rows, tid, tab["names"], verified_only=(tier == "A"),
                                       feature_map=tab["meta"].get("feature_map"), report=rep)
            out["tables"][tid] = dict(tier=tier, n_rows=int(tab["X"].shape[0]), n_features=int(tab["X"].shape[1]), n_cat=int(tab["cat"].sum()),
                                      k=len(feats), resolved=[dict(text=t, column=c, rule=r) for t, c, r in rep["resolved"]],
                                      used=[dict(column=n, index=i, sign=s) for n, i, s in feats], unresolved=rep["unresolved"],
                                      n_unresolved=len(rep["unresolved"]))
        except Exception as e:  # recorded, not hidden
            out["errors"][tid] = f"{type(e).__name__}: {e}"
    for tid, k in plan.items():
        got = out["tables"].get(tid, {}).get("k")
        out["k_check"][tid] = dict(plan=k, dryload=got, equal=(got == k))
    out["k_check_all_equal"] = all(v["equal"] for v in out["k_check"].values())
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    od = Path(a.out) if a.out else ROOT / "runs" / "AM01-dryload" / stamp
    od.mkdir(parents=True, exist_ok=True)
    (od / "dryload.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = ["# AM-01 dry-load", "", f"Tables loaded: {len(out['tables'])} of {len(tms)}; errors: {len(out['errors'])}; "
         f"k check all equal to compute_plan: {out['k_check_all_equal']}", "",
         "| table | tier | n_rows | n_feat | n_cat | k | rules | unresolved |", "|---|---|---|---|---|---|---|---|"]
    for tid, r in out["tables"].items():
        L.append(f"| {tid} | {r['tier']} | {r['n_rows']} | {r['n_features']} | {r['n_cat']} | {r['k']} | "
                 f"{''.join(x['rule'] for x in r['resolved'])} | {r['n_unresolved']} |")
    for tid, e in out["errors"].items():
        L.append(f"\nERROR {tid}: {e}")
    L += ["", "| tier-A table | plan k | dry-load k | equal |", "|---|---|---|---|"]
    L += [f"| {t} | {v['plan']} | {v['dryload']} | {v['equal']} |" for t, v in out["k_check"].items()]
    (od / "dryload.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(od)
    print(f"loaded {len(out['tables'])}, errors {len(out['errors'])}, k_check_all_equal {out['k_check_all_equal']}")
    for tid, e in out["errors"].items():
        print("ERROR", tid, e)


if __name__ == "__main__":
    main()

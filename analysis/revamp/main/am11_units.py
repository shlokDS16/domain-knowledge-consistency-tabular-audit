"""AM-11 unit list in run order, with counts from roster.work_plan (the same planner run_main uses) and measured costs from a frozen run. NEW file; read only.

    python am11_units.py [--frozen runs/C02-main] [--json out.json]

Blocks (AM11_PROPOSAL.md s4 and s9). Run order = list order: C1 (jitter floors of the affected tables, rerun: the frozen floor was measured on the degenerate
grid; controller decision S22) comes before every block that reads floors/<table>.json (C2-C4, S1, S2, and the density pass); the floors of the ten
unaffected tier-A tables are copied by am11_copy_floors.py before S1/S2.
Cost = sum of `wall_s` (fallback `exec_s`) of runs/C02-main/results/<table>__s<seed>__<item>.json over the same units (MEASURED). Blocks S1/S2 have no frozen
counterpart: PROXY upper bound = tfm_grid / gbdt_lgb wall of the same tables, with the S1 seed-0 unit costed at the seed-1 wall (seed 0 of tfm_grid also runs the
repaired arms and the stop rule; S2 uses the actual seeds), as in AM11_PROPOSAL.md s2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = Path(os.environ.get("AM11_FROZEN_DIR", HERE if (HERE / "data_loader.py").is_file() else HERE.parents[3] / "analysis" / "revamp" / "main"))   # staged: frozen dir; applied: HERE itself
for _p in (MAIN, HERE):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import roster as RO  # noqa: E402

AFFECTED_A = ("196", "46929", "46950", "982")
AFFECTED_B = ("38", "46920", "46940")
AFFECTED = AFFECTED_A + AFFECTED_B
NATIVE_CHECK = ("196", "46950")          # N3-N6 (controller addition, VERIFY_S20_CONCERNS_S21 concern 3)
FACT_EXT = ("46929", "982")              # OI-037: A21-A24 extension

# (block, items, tables or None = every tier-A table, device, note)
BLOCKS = [
    ("C1", ("jitter",), AFFECTED, "cuda", "jitter floor of the 7 affected tables (RERUN, before everything that reads floors/)"),
    ("C2", ("tfm_grid",), AFFECTED, "cuda", "A1, A2, A8a, A15a, A16a (tier B: A1, A2, A8a)"),
    ("C3", ("gbdt_lgb",), AFFECTED, "cpu", "A3, A4, A5, A8b, A15b, A16b"),
    ("C4", ("baselines",), AFFECTED, "cpu", "A10, A19, A20"),
    ("N3", ("gbdt_xgb",), NATIVE_CHECK, "cpu", "A6u, A6"),
    ("N4", ("gbdt_cat",), NATIVE_CHECK, "cpu", "A17u, A17"),
    ("N5", ("fact_labels_tfm",), NATIVE_CHECK, "cuda", "A21, A22 labels, 196 and 46950"),
    ("N6", ("fact_students",), NATIVE_CHECK, "cpu", "R0, R1, A21-A24 students, 196 and 46950 (needs N5 in the same --out)"),
    ("N5x", ("fact_labels_tfm",), FACT_EXT, "cuda", "OI-037 extension: A21, A22 labels, 46929 and 982"),
    ("N6x", ("fact_students",), FACT_EXT, "cpu", "OI-037 extension: students, 46929 and 982 (needs N5x)"),
    ("S1", ("e1_marg_tfm",), None, "cuda", "sensitivity (i): A1_marg, 14 tier-A tables x 3 seeds"),
    ("S2", ("e1_marg_lgb",), None, "cpu", "sensitivity (i): A3_marg, 14 tier-A tables x 3 seeds"),
]


def plan_for(cfg, items, tables, device):
    dev = "cuda" if device in ("cuda", "gpu") else "cpu"
    return RO.work_plan(cfg, dev, items=list(items), tables=list(tables) if tables else None, tfm_device="cuda")


def wall(frozen, u, item=None):
    p = Path(frozen) / "results" / f"{u.table}__s{u.seed}__{item or u.item}.json"
    if not p.is_file():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    return float(j["wall_s"] if "wall_s" in j else j["exec_s"])


def proxy_s(frozen, units, src_item, seed0_as_seed1=False):
    """Upper bound: the unit of seed s costs the frozen `src_item` wall of the same table at seed s; with seed0_as_seed1 the seed-0 unit costs the seed-1 wall
    (tfm_grid seed 0 also runs the repaired arms and the stop rule)."""
    tot = 0.0
    for u in units:
        w = wall(frozen, RO.Unit(u.table, u.tier, u.source_class, 1 if (u.seed == 0 and seed0_as_seed1) else u.seed, src_item), src_item)
        if w is None:
            return None
        tot += w
    return tot


def build(frozen, cfg_path=None):
    cfg = RO.load_config(cfg_path or MAIN / "main_config.json")
    out = []
    for blk, items, tabs, dev, note in BLOCKS:
        units = plan_for(cfg, items, tabs, dev)
        proxy = blk in ("S1", "S2")
        if proxy:
            s = proxy_s(frozen, units, "tfm_grid" if blk == "S1" else "gbdt_lgb", seed0_as_seed1=(blk == "S1"))
        else:
            ws = [wall(frozen, u) for u in units]
            s = None if any(w is None for w in ws) else float(sum(ws))
        out.append(dict(block=blk, items=list(items), device=dev, units=len(units), unit_keys=[u.key for u in units], seconds=s, hours=(None if s is None else s / 3600),
                        kind=("PROXY upper bound" if proxy else "MEASURED"), note=note))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default="runs/C02-main")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    rows = build(a.frozen)
    gpu = sum(r["hours"] or 0 for r in rows if r["device"] == "cuda")
    cpu = sum(r["hours"] or 0 for r in rows if r["device"] == "cpu")
    print(f"{'blk':4} {'dev':5} {'units':>5} {'hours':>8}  kind              note")
    for r in rows:
        h = "n/a" if r["hours"] is None else f"{r['hours']:.3f}"
        print(f"{r['block']:4} {r['device']:5} {r['units']:5d} {h:>8}  {r['kind']:17} {r['note']}")
    print(f"TOTAL units={sum(r['units'] for r in rows)} gpu_units={sum(r['units'] for r in rows if r['device'] == 'cuda')} "
          f"cpu_units={sum(r['units'] for r in rows if r['device'] == 'cpu')} gpu_h={gpu:.2f} cpu_h={cpu:.2f} (density pass S3 not included)")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

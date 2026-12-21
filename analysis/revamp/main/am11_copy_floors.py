"""AM-11 prerequisite of sensitivity (i): the flat-row rule reads <out>/floors/<table>.json (executors.read_floor). The jitter floor of the tier-A tables whose
neighbour grid is NOT affected by the NaN defect is still valid, so its frozen file is copied; the floor of an affected table is NOT copied (it was measured on
the degenerate grid; controller decision, rerun block C1 of AM11_PROPOSAL.md s9). NEW file, staged, not executed into runs/ by the lab-engineer.

    python am11_copy_floors.py --frozen runs/C02-main --out runs/C02-am11 [--apply]

Without --apply it only prints what it would copy. Never overwrites an existing file; never writes under --frozen.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

AFFECTED_TIER_A = ("196", "46929", "46950", "982")      # VERIFY_KNN_NAN_S21: one shared first-50-rows neighbour set
AFFECTED_TIER_B = ("38", "46920", "46940")


def plan(frozen, out, tier_a_ids, affected=AFFECTED_TIER_A):
    """[(src, dst)] for every tier-A table that is not affected and has a frozen floor file; also returns the tables with no frozen floor."""
    pairs, missing = [], []
    for t in tier_a_ids:
        if t in affected:
            continue
        src = Path(frozen) / "floors" / f"{t}.json"
        if src.is_file():
            pairs.append((src, Path(out) / "floors" / f"{t}.json"))
        else:
            missing.append(t)
    return pairs, missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default="runs/C02-main")
    ap.add_argument("--out", default="runs/C02-am11")
    ap.add_argument("--config", default="analysis/revamp/main/main_config.json")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ids = [t for c in cfg["tier_a"].values() for t in c]
    pairs, missing = plan(a.frozen, a.out, ids)
    for s, d in pairs:
        kept = d.exists()
        if a.apply and not kept:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
        print(("kept (exists) " if kept else "copied " if a.apply else "would copy ") + f"{s} -> {d}")
    print(f"{len(pairs)} floors, {len(missing)} tier-A tables without a frozen floor {missing}; affected (not copied): {list(AFFECTED_TIER_A)}")
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())

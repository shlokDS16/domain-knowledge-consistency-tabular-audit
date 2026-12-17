"""AM-11 (proposal): build a read-only overlay run directory so analyze_main.py and analyze_secondary.py can be pointed at corrected results
without touching runs/C02-main. NEW file, outside the frozen set.

    python am11_overlay.py --frozen runs/C02-main --am11 runs/C02-am11 --out runs/C02-am11-overlay

overlay/results = every file of frozen/results, except that a unit present in am11/results replaces ALL files of that unit (<table>__s<seed>__<item>.json,
.curves.npz, .ERROR.txt); overlay/floors likewise (am11 floors win); overlay/MANIFEST.json lists replaced units. The analyzers write analysis.json,
ANALYSIS.md, secondary.json, SECONDARY.md into the overlay only. Nothing is written under `frozen` or `am11`.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def unit_of(name):
    """'196__s0__tfm_grid.curves.npz' -> '196__s0__tfm_grid'; 'x.ERROR.txt' likewise."""
    return name.split(".", 1)[0]


def build(frozen, am11, out):
    frozen, am11, out = Path(frozen), Path(am11), Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} is not empty")
    (out / "results").mkdir(parents=True, exist_ok=True)
    new_units = {unit_of(p.name) for p in (am11 / "results").glob("*") if p.is_file()}
    replaced = []
    for p in sorted((frozen / "results").glob("*")):
        if not p.is_file():
            continue
        if unit_of(p.name) in new_units:
            if p.name.endswith(".json"):
                replaced.append(unit_of(p.name))
            continue
        shutil.copy2(p, out / "results" / p.name)
    for p in sorted((am11 / "results").glob("*")):
        if p.is_file():
            shutil.copy2(p, out / "results" / p.name)
    (out / "floors").mkdir(exist_ok=True)
    for d in (frozen / "floors", am11 / "floors"):
        for p in sorted(d.glob("*")) if d.is_dir() else []:
            shutil.copy2(p, out / "floors" / p.name)
    man = dict(frozen=str(frozen), am11=str(am11), replaced_units=sorted(replaced),
               added_units=sorted(new_units - set(replaced)), n_results_files=len(list((out / "results").glob("*"))))
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default="runs/C02-main")
    ap.add_argument("--am11", default="runs/C02-am11")
    ap.add_argument("--out", default="runs/C02-am11-overlay")
    a = ap.parse_args()
    m = build(a.frozen, a.am11, a.out)
    print(len(m["replaced_units"]), "units replaced,", len(m["added_units"]), "added")

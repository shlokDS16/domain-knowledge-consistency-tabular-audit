"""One unit of run_c3 on a NON-C-3 main-study table, for byte-reproducibility checks only (runs/C3-smoke/ only; refuses C-3 pool tables).
Usage: python -I analysis/revamp/c3/c3_unit_once.py --table 1480 --unit w3a_k0 --run-dir runs/C3-smoke/rep_a --tfm-device cpu
       [--probe 200 --ngrid N --max-folds 1 --K 16]
Prints the SHA-256 of every file the unit sealed and its wall time; writes <run-dir>/unit_once.json."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c3_launcher as L  # noqa: E402
import c3_seal as SL  # noqa: E402
import run_c3 as R  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tfm-device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--probe", type=int, default=200)
    ap.add_argument("--ngrid", type=int, default=None)
    ap.add_argument("--max-folds", type=int, default=1)
    ap.add_argument("--K", type=int, default=16)
    a = ap.parse_args(argv)
    if a.table in L._pool_ids() or not a.run_dir.replace("\\", "/").startswith("runs/C3-smoke/"):
        print("REFUSE exit=2: C-3 pool table or run directory outside runs/C3-smoke/", file=sys.stderr)
        return 2
    S = R.Settings(probe=a.probe, ngrid=a.ngrid, max_folds=a.max_folds, K=a.K, tfm_device=a.tfm_device)
    t, signs = R.load_study_table(a.table)
    rec = R.features_record(a.table, t["task"], R.evaluable_features(signs, a.table, t))
    tr = R.TableRun(a.table, t, R.feats_from_record(rec), a.run_dir, S)
    L.resource_guard(a.unit, tr.device_of(a.unit, S.tfm_device))
    t0 = time.time()
    tr.run_unit(a.unit)
    wall = time.time() - t0
    rd = a.run_dir.replace("\\", "/").rstrip("/")
    live, _ = SL._listing(SL.run_dir_of(rd + "/x"))
    live = {k: v for k, v in live.items() if k.startswith(rd + "/")}
    out = dict(table=a.table, unit=a.unit, settings=vars(a), wall_s=round(wall, 3), sealed=dict(sorted(live.items())))
    (SL.ROOT / a.run_dir / "unit_once.json").write_bytes(R.canon(out))
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

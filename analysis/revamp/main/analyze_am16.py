"""Exploratory AM-16 description of the frozen TabICLv2 rows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import site
for _site_path in (site.getusersitepackages(), *site.getsitepackages()):
    if _site_path not in sys.path:
        sys.path.append(_site_path)
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import analyze_main as AM  # noqa: E402
from endpoints import price  # noqa: E402
from stats_exact import hodges_lehmann, hl_interval  # noqa: E402

TABLES = ("1050", "1068", "1480", "1510", "44972", "1590", "42192", "46919", "46932", "UCI-304")
SEEDS = (0, 1, 2)
ARMS = ("A13", "A13r_pava", "A13r_sort", "A13r_a15")
ANCHOR = .05
SIGNED_H1_ALLOWLIST = {"UCI-304": "no signed H1 value; A1 seeds 0 and 1 missing"}
SIGNED_H1_TOLERANCE = 5e-7


def input_files(run_dir):
    return [Path(run_dir) / "results" / f"{t}__s{s}__a13.json" for t in TABLES for s in SEEDS]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def self_checks(df, reference):
    a1, _ = AM.table_vpr(df, "A1", TABLES)
    mismatches = {t: {"computed": a1.get(t), "signed": reference.get(t)} for t in TABLES
                  if t not in SIGNED_H1_ALLOWLIST and
                  ((t not in a1) or (t not in reference) or
                   not np.isclose(a1[t], reference[t], atol=SIGNED_H1_TOLERANCE, rtol=0))}
    diffs = [abs(a1[t] - reference[t]) for t in TABLES if t in a1 and t in reference]
    b = {}
    for t in TABLES:
        counts = {}
        for arm in ("A1",):
            sub = df[(df.table == t) & (df.arm == arm) & (df.metric == "vpr")]
            counts[arm] = sorted(sub.feature.dropna().unique().tolist())
        for arm in ("A13",):
            sub = df[(df.table == t) & (df.arm == arm) & (df.metric == "vpr")]
            got = {f: set(sub[sub.feature == f].seed.tolist()) for f in sub.feature.dropna().unique()}
            want = set(counts["A1"])
            if set(got) != want or any(set(SEEDS) - seeds for seeds in got.values()):
                b[t] = {"expected_features": sorted(want), "actual_features": sorted(got)}
    return {"a": {"passed": not mismatches, "mismatches": mismatches,
                   "max_abs_diff": max(diffs) if diffs else 0.0},
            "b": {"passed": not b, "mismatches": b}}


def signed_h1_reference(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return {row["table"]: float(row["rate"]) for row in csv.DictReader(f)
                if row["model"] == "TabPFN-3.5" and row["table"] in TABLES}


def table_values(df, arm):
    """Use the H1 rule: table_vpr alone determines evaluability for this arm."""
    return AM.table_vpr(df, arm, TABLES)


def sign_counts(diffs):
    d = list(diffs.values()) if isinstance(diffs, dict) else list(diffs)
    return {"above": sum(x > 1e-12 for x in d), "below": sum(x < -1e-12 for x in d),
            "ties": sum(abs(x) <= 1e-12 for x in d), "n": len(d)}


def readings(k, n):
    r = k / n if n else float("nan")
    if r >= .8:
        return f"Exploratory: a second foundation model, TabICLv2, also exceeds the 0.05 anchor on {k} of {n} tables, so the violation is not specific to TabPFN-3.5."
    if r >= .5:
        return f"Exploratory: TabICLv2 exceeds the anchor on {k} of {n} tables; the level of violation varies by model."
    return f"Exploratory: TabICLv2 exceeds the anchor on only {k} of {n} tables; the level of violation is model-dependent and the confirmatory finding stays limited to TabPFN-3.5."


def analyze(df, input_hashes, reference):
    checks = self_checks(df, reference)
    if not all(x["passed"] for x in checks.values()):
        raise ValueError(f"AM-16 self-check failed: {checks}")
    all_values, dropped = {}, []
    for arm in ARMS:
        vals, miss = table_values(df, arm)
        all_values[arm] = vals
        if arm == "A13":
            dropped = [t for t in TABLES if t not in vals]
    base = all_values["A13"]
    g1 = [v for v in base.values()]
    n, k = len(g1), sum(v > ANCHOR for v in g1)
    diffs = {t: base[t] - reference[t] for t in base if t in reference}
    dd = list(diffs.values())
    signs = sign_counts(diffs)
    g = {"G1": {"k": k, "n": n, "rate": k / n if n else None,
                  "hl": hodges_lehmann(g1), "interval": hl_interval(g1)},
         "G2": {**signs, "n2": signs["n"], "median": float(np.median(dd)) if dd else None,
                  "per_table": diffs}, "G3": {}, "G4": {}}
    for arm in ARMS[1:]:
        vals = all_values[arm]
        g["G3"][arm] = {"median": float(np.median(list(vals.values()))) if vals else None,
                         "at_or_below_0_05": sum(v <= ANCHOR for v in vals.values()), "n": len(vals), "per_table": vals}
        prices, excluded = {}, []
        for t in sorted(set(vals) & set(base)):
            row = df[(df.table == t) & (df.arm.isin([arm, "A13"])) & (df.metric == "loss")]
            by_arm = {a: row[row.arm == a].value.tolist() for a in (arm, "A13")}
            if any(not x or not np.isfinite(x).all() for x in by_arm.values()):
                excluded.append(t)
                continue
            prices[t] = price(float(np.mean(by_arm[arm])), float(np.mean(by_arm["A13"])))
        g["G4"][arm] = {"median": float(np.median(list(prices.values()))) if prices else None, "n": len(prices),
                         "per_table": prices, "excluded_nan_loss": excluded}
    return {"table_set": list(TABLES), "not_evaluable": dropped, "self_checks": checks,
            "input_md5": input_hashes, "per_table": {a: all_values[a] for a in ARMS}, "estimands": g,
            "reading": readings(k, n)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/C02-am16")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    run = ROOT / "runs" / "C02-main"
    files = input_files(run)
    missing = [p for p in files if not p.is_file()]
    if missing:
        print("Missing input files: " + ", ".join(str(p) for p in missing), file=sys.stderr)
        return 2
    hashes = {str(p.relative_to(ROOT)): md5(p) for p in files}
    df = AM.load_rows(run)
    reference = signed_h1_reference(ROOT / "runs" / "C02-fig-h1-per-table" / "per_table.csv")
    checks = self_checks(df, reference)
    if not checks["a"]["passed"] or not checks["b"]["passed"]:
        print(json.dumps(checks, indent=2), file=sys.stderr)
        return 2
    if a.dry_run:
        for p in files:
            print(f"{p.relative_to(ROOT)}  {hashes[str(p.relative_to(ROOT))]}")
        print(f"Self-checks (a), (b): PASS; max |diff|={checks['a']['max_abs_diff']:.12g}")
        return 0
    result = analyze(df, hashes, reference)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "am16.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    (out / "AM16.md").write_text("# AM-16 exploratory analysis\n\n" + result["reading"] + "\n", encoding="utf-8")
    import csv
    with (out / "am16_figure.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["table", "tabpfn35_vpr", "tabicl_v2_vpr"])
        for t in TABLES:
            w.writerow([t, reference.get(t), result["per_table"]["A13"].get(t)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

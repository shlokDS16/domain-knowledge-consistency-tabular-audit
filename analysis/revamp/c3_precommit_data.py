"""C-3 pre-commitment data quantities (CONF_PLAN_v4 6.9 item 4, 6.10 items 5 and 6): label counts of the binary tables
(target column only, column projection), minority label, minority share, feasibility, eligible-column count from OpenML feature
records, row counts. No feature value is read, no model fitted, nothing under runs/ opened.
Run with a venv python that has pyarrow:  .venv/Scripts/python.exe -I analysis/revamp/c3_precommit_data.py
Output: research/revamp/design/c3_precommit_data.csv ; data/c3/label_counts.json
"""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
ELIG = ROOT / "research/revamp/design/c3_eligibility_final.csv"
META = ROOT / "data/c3/meta"; RAW = ROOT / "data/c3/raw/openml"
MAN = {json.loads(l)["openml_id"]: json.loads(l) for l in (ROOT / "data/c3/manifest_c3.jsonl").read_text(encoding="utf8").splitlines()
       if l.strip() and json.loads(l)["kind"] == "data"}
OUT = ROOT / "research/revamp/design/c3_precommit_data.csv"; JS = ROOT / "data/c3/label_counts.json"
CAP = 3000


def jl(p): return json.loads(p.read_bytes())


def arff_target(path, target):
    """Target column of a dense ARFF file (only used where the OpenML parquet file is unusable). Returns (values, n_rows).
    Assumes the target is the first attribute (asserted), so a plain split on the first comma is exact."""
    import re
    names, vals, ti = [], [], None
    with open(path, encoding="utf8", errors="replace") as fh:
        for line in fh:
            if ti is None:
                if line.lower().startswith("@attribute"):
                    names.append(re.match(r"@attribute\s+('([^']*)'|\"([^\"]*)\"|(\S+))", line, re.I).group(2) or "")
                    m = re.match(r"@attribute\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))", line, re.I); names[-1] = next(g for g in m.groups() if g is not None)
                elif line.lower().startswith("@data"):
                    ti = names.index(target); assert ti == 0, ti
                continue
            if not line.strip() or line[0] == "%": continue
            v = line.split(",", 1)[0].strip().strip("'")
            vals.append(None if v == "?" else v)
    return vals, len(vals)


rows, counts_all = [], {}
for r in csv.DictReader(open(ELIG, encoding="utf8")):
    if r["removal_reason"]: continue
    did = r["id"]; task = r["task"]
    d = jl(META / f"{did}_desc.json")["data_set_description"]
    feats = jl(META / f"{did}_features.json")["data_features"]["feature"]
    q = {x["name"]: x.get("value") for x in jl(META / f"{did}_qualities.json")["data_qualities"]["quality"]}
    target = d.get("default_target_attribute")
    arff = MAN[did].get("format") == "arff"
    if arff: col, n_rows = arff_target(ROOT / MAN[did]["path"], target)
    else:
        f = RAW / f"dataset_{did}.pq"; n_rows = pq.ParquetFile(f).metadata.num_rows
    elig = [x["name"] for x in feats if x["data_type"] == "numeric" and x["is_target"] == "false" and x["is_ignore"] == "false"
            and x["is_row_identifier"] == "false" and x["name"] != target]
    row = dict(id=did, name=r["name"], task=task, openml_version=d.get("version"), target=target,
               n_rows_parquet=n_rows, n_instances_openml=q.get("NumberOfInstances"), n_features_openml=len(feats),
               n_eligible_cols=len(elig), has_eligible_col=int(len(elig) > 0), file_format=MAN[did].get("format", "parquet"), sha256=MAN[did]["sha256"], bytes=MAN[did]["bytes"],
               pos_label="", neg_label="", n_pos="", n_neg="", n_target_missing="", minority_share="", minority_after_cap="",
               feasible="", openml_minority_class_size=q.get("MinorityClassSize"), tie="")
    if task == "clf":
        order = [str(v) for v in next(x for x in feats if x["name"] == target).get("nominal_value", [])]
        if not arff: col = pq.read_table(f, columns=[target]).column(0).to_pylist()   # target column only
        miss = sum(v is None or (isinstance(v, float) and v != v) for v in col)
        c = Counter(str(v) for v in col if not (v is None or (isinstance(v, float) and v != v)))
        counts_all[did] = dict(c)
        assert len(c) == 2, (did, c)
        lo = min(c.values()); mins = [k for k in c if c[k] == lo]
        tie = len(mins) > 1
        if tie: mins = sorted(mins, key=lambda k: order.index(k) if k in order else 10**9)
        pos = mins[0]; neg = next(k for k in c if k != pos); n = sum(c.values())
        row.update(pos_label=pos, neg_label=neg, n_pos=c[pos], n_neg=c[neg], n_target_missing=miss, tie=int(tie),
                   minority_share=round(c[pos] / n, 6), minority_after_cap=round(c[pos] / n * min(n_rows, CAP), 2),
                   feasible=int(c[pos] / n * min(n_rows, CAP) >= 25))
    rows.append(row)

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
JS.write_text(json.dumps(counts_all, indent=1), encoding="utf8")
b = [x for x in rows if x["task"] == "clf"]
print("tables", len(rows), "binary", len(b), "feasible", sum(x["feasible"] for x in b),
      "with eligible col", sum(x["has_eligible_col"] for x in rows),
      "feasible and eligible", sum(1 for x in rows if x["has_eligible_col"] and (x["task"] != "clf" or x["feasible"])))

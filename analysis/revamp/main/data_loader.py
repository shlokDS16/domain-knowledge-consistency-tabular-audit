"""Table loader of the C02 main study with the pre-freeze guard (plan s9: nothing held-out before the freeze).

load_table() raises FreezeError BEFORE it touches the file system or the network unless the caller passes after_freeze=True AND the
freeze file named in the config exists. The guard is the first statement; no path of a held-out table is built, stat-ed or opened
before it passes. Cleaning follows p07_run.load_table (drop duplicates, constant and unique-id integer columns; categoricals to codes).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from constants import ROW_CAP

ROOT = Path(__file__).resolve().parents[3]


class FreezeError(RuntimeError):
    pass


def freeze_ok(cfg, after_freeze, root=ROOT):
    """True only if the explicit flag is set and the freeze file exists (plan s9)."""
    if not after_freeze:
        return False
    return (Path(root) / cfg["freeze_file"]).is_file()


def read_table_meta(cfg, root=ROOT):
    """Post-freeze table metadata (analysis/revamp/main/table_meta.json, written by the data-steward after the freeze; NOT in the freeze list).
    Raises FreezeError if the file is absent. Returns the parsed dict with keys table_meta and capped_tables."""
    import json
    p = Path(root) / cfg["table_meta_file"]
    if not p.is_file():
        raise FreezeError(f"{cfg['table_meta_file']} is absent: the data-steward writes it after the freeze (DATA_AUDIT)")
    return json.loads(p.read_text(encoding="utf-8"))


def check_table_meta(cfg, tables, root=ROOT):
    """Refuse to start when any table id of the plan has no table_meta row. Reads only the metadata file (no data)."""
    tm = read_table_meta(cfg, root).get("table_meta", {})
    missing = sorted(str(t) for t in set(tables) if str(t) not in tm)
    if missing:
        raise FreezeError(f"table_meta.json has no row for table id(s) {missing}")


class SourceHashError(FreezeError):
    pass


def _prepare_features(X, meta):
    """AM-01 item 2. drop_cols (identifiers) are dropped; date_cols become numeric days since the earliest date in the table; any remaining
    object/string column becomes a categorical (codes, cat = True), as OpenML nominal columns already are."""
    import pandas as pd
    X = X.drop(columns=[c for c in meta.get("drop_cols", []) if c in X.columns])
    for c in meta.get("date_cols", []):
        if c in X.columns:
            t = pd.to_datetime(X[c])
            X[c] = (t - t.min()).dt.total_seconds() / 86400.0
    for c in X.columns:
        dt = X[c].dtype
        if str(dt) != "category" and (dt.kind in "OUS" or str(dt) in ("string", "str")):
            X[c] = X[c].astype("category")
    return X


def _read_uci(table_id, meta, root):
    """AM-01 item 3: UCI-304 (BlogFeedback). Verify the zip sha256 against table_meta['source_sha256'], then read blogData_train.csv only
    (header=None, columns A1..A281). The 60 test files are not read. The zip is data and is never executed."""
    import hashlib
    import io
    import zipfile
    import pandas as pd
    src, want = meta.get("source_file"), meta.get("source_sha256")
    if not src or not want:
        raise SourceHashError(f"table_meta[{table_id}] needs source_file and source_sha256 (AM-01 item 3)")
    p = Path(root) / src
    if not p.is_file():
        raise SourceHashError(f"{src} is absent")
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != want:
        raise SourceHashError(f"sha256 of {src} is {got}, table_meta says {want}: refusing to read it")
    with zipfile.ZipFile(p) as z, z.open("blogData_train.csv") as f:
        d = pd.read_csv(io.BytesIO(f.read()), header=None)
    d.columns = [f"A{i + 1}" for i in range(d.shape[1])]
    return d


def load_table(cfg, table_id, seed, after_freeze=False, root=ROOT):
    """Return dict(key, task, X, y, names, cat, meta). Guard first (no I/O before it)."""
    if not freeze_ok(cfg, after_freeze, root):
        raise FreezeError(f"held-out table {table_id!r} requested before the freeze: pass --after-freeze and create {cfg['freeze_file']} "
                          f"(plan s9)")
    meta = read_table_meta(cfg, root).get("table_meta", {}).get(str(table_id))
    if meta is None:
        raise FreezeError(f"table_meta.json has no row for table id {table_id}")
    meta = dict(meta)
    for k in (("task", "target") if meta.get("on_openml") is False else ("oid", "task", "target")):   # AM-01: UCI-304 has no OpenML id
        if meta.get(k) is None:
            raise FreezeError(f"table_meta[{table_id}] has no {k}: the data-steward fills it after the freeze (DATA_AUDIT)")
    import pandas as pd
    if meta.get("on_openml") is False:
        d = _read_uci(table_id, meta, root)                  # AM-01 item 3
    else:
        d = pd.read_parquet(Path(root) / cfg["data_dir"] / f"dataset_{meta['oid']}.pq")
    d = d.drop_duplicates().reset_index(drop=True)
    y = d[meta["target"]]
    X = _prepare_features(d.drop(columns=[meta["target"]]), meta)   # AM-01 item 2
    drop = [c for c in X.columns if X[c].nunique() <= 1 or (str(X[c].dtype) != "category" and X[c].dtype.kind in "iu" and X[c].nunique() == len(X))]
    X = X.drop(columns=drop)
    cat = []
    for c in X.columns:
        if str(X[c].dtype) == "category":
            cat.append(True)
            X[c] = X[c].cat.codes.astype(float)
        else:
            cat.append(False)
            X[c] = X[c].astype(float)
    yv = (y == meta["pos"]).astype(int).values if meta["task"] == "clf" else y.astype(float).values
    cap = meta.get("cap", ROW_CAP)
    if cap and len(X) > cap:   # fixed-seed row subsample (plan s5 line 181)
        idx = np.sort(np.random.RandomState(seed).choice(len(X), cap, replace=False))
        X, yv = X.iloc[idx].reset_index(drop=True), yv[idx]
    return dict(key=str(table_id), task=meta["task"], X=X.values.astype(float), y=yv, names=list(X.columns), cat=np.array(cat), meta=meta)

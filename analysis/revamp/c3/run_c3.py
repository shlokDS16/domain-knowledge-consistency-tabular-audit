"""C-3 runner: W1 to W4 on one table, resumable per unit, every outcome byte through c3_seal (CONF_PLAN_FINAL.md 5.2, 6.3, 6.9 items 2
and 6, 10.5, 10.0 rows D9 and E4, Section 12).

All model, split, probe, grid, repair, loss and selection code is the frozen C02 / AM-15B code, imported and never copied or edited:
  data_loader.load_table (cleaning, 3,000-row cap), executors.build_ctx / make_folds / tfm_fit / _suite (= engine.run_repair_suite) /
  ex_jitter, models.gbdt_fit_fns (K = 16 configurations), engine.probe_rows / own_index / node_multi_predict / loss,
  run_am15_rule._run_frozen_fold_probe / _inner_losses_for_arms / _choose (the frozen rule R of AM-15B).

Units of a table (seed 0; k = outer fold; resumable: a unit whose checkpoint is listed in SEALED.sha256 is skipped)
  floor     A1 jitter floor on fold 0 (frozen ex_jitter, its own write disabled)         -> floors/<id>.json            TFM device
  w1_k<k>   A1 TabPFN-3.5 (n_estimators 2) curves of every signed feature              -> ckpt/<id>/w1_k<k>.npz        TFM device
  a3_k<k>   A3 LightGBM unconstrained curves (S4)                                        -> ckpt/<id>/a3_k<k>.npz        CPU
  w4_k<k>   A13 TabICLv2 (n_estimators 2) curves                                         -> ckpt/<id>/w4_k<k>.npz        TFM device
  w3t_k<k>  W3 trees: outer A4, A6, A17 (native monotone on the signed features) and the inner tree pass of the rule
                                                                                         -> ckpt/<id>/w3t_k<k>.json      CPU
  w3a_k<k>  W3 TFM: outer A1 and A2 (grid PAVA, joint on the signed features), their outer probe predictions, inner A2 pass
                                                                                         -> ckpt/<id>/w3a_k<k>.json/.npz TFM device
  seal      sealed/<id>/w1_curves.npz, w4_curves.npz, w3.json (rule R, G and oracle per fold), w3_outer_preds.npz; the negative control
            (native arms VPR exactly 0 on every signed feature, 5.2) returns a pass flag only.
Checkpoints are read back only through c3_seal.open_sealed(purpose="resume"). Nothing is written under data/c3/ (D9); C-3 regression tables
are read from data/c3_run/ (post-ordering downloads), binary tables from data/c3/ (read-only).

Run modes
  --load-only            features/<id>.json (+ .sha256) for every table before any model class is constructed (6.9 item 6, T-R2)
  (default)              all units of the listed tables through the launcher (c3_launcher.run); --smoke-table runs a NON-C-3 study
                         table with the main study's sign file under runs/C3-smoke/ (tiny settings allowed only there)
  --stub-dryrun          the StubTFM W3 dry run on two synthetic tables -> runs/C3-dryrun/stub_w3/ (stage-A reference for R-C2 (iv))
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import dataclasses
import hashlib
import io
import json
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FROZEN = ROOT / "analysis" / "revamp" / "main"
STAGING = ROOT / "research" / "revamp" / "design" / "am15_staging"
for _p in (str(HERE), str(FROZEN), str(STAGING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c3_constants as C  # noqa: E402
import c3_seal as SL  # noqa: E402

PROJECT_DIRS = (HERE, FROZEN, STAGING)
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
TREE_ARMS = {"A4": "lgb", "A6": "xgb", "A17": "cat"}
SEED = 0


class Crash(Exception):
    """Simulated interruption (tests): the process ends without an arm error."""


@dataclasses.dataclass(frozen=True)
class Settings:
    """Frozen study settings by default (5.2): 200 probe rows, the 21-point grid, 5 outer folds, K = 16. Anything else is a smoke or test
    setting and is refused under runs/C3-main/."""
    probe: int = 200
    ngrid: int | None = None          # None = frozen NGRID
    max_folds: int | None = None      # None = all 5 outer folds
    K: int = 16
    tfm_device: str = "cuda"
    stub_tfm: bool = False

    def is_study(self) -> bool:
        return self.probe == 200 and self.ngrid is None and self.max_folds is None and self.K == 16 and not self.stub_tfm


def canon(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True) + "\n").encode("utf-8")


# ------------------------------------------------------------------------------------------------ features (6.9 item 6)
def evaluable_features(sign_rows, did, table) -> list[dict]:
    """sign_rows: C3_SIGNS.csv rows (id, feature_index, feature, sign, class_v1, cut). table: dict(names, X)."""
    rows = sorted((r for r in sign_rows if str(r["id"]) == str(did)), key=lambda r: int(r["feature_index"]))
    names = list(table["names"])
    out = []
    for r in rows:
        if r["feature"] not in names:
            continue
        col = names.index(r["feature"])
        v = np.asarray(table["X"][:, col], float)
        if len(np.unique(v[np.isfinite(v)])) < C.MIN_DISTINCT:
            continue
        out.append(dict(name=r["feature"], column=col, index=int(r["feature_index"]), sign=1 if r["sign"] == "+" else -1,
                        cls=r.get("class_v1", ""), cut=r.get("cut", "") or None))
        if len(out) == C.MAX_SIGNED_FEATURES:
            break
    return out


def c3_sign_rows(did, feats) -> list[dict]:
    """Frozen sign-row format read by executors.signed_features (table_id, feature, verdict, sign)."""
    return [dict(table_id=str(did), feature=f["name"], verdict="VERIFIED", sign="+" if f["sign"] == 1 else "-") for f in feats]


def tree_monotone(feats, d) -> list[int]:
    v = [0] * int(d)
    for f in feats:
        v[f["column"]] = int(f["sign"])
    return v


def features_record(did, task, feats, minority_share=None) -> dict:
    return dict(id=int(did) if str(did).isdigit() else str(did), task=task, minority_share=minority_share,
                features=[dict(name=f["name"], column=f["column"], index=f["index"], sign=f["sign"], **{"class": f["cls"]}, cut=f["cut"])
                          for f in feats])


def load_only(did, table, sign_rows, run_dir) -> dict:
    """Writes features/<id>.json and features/<id>.json.sha256; no model is touched. Returns the record."""
    feats = evaluable_features(sign_rows, did, table)
    rec = features_record(did, table["task"], feats, table.get("minority_share"))
    d = Path(run_dir) / "features"
    d.mkdir(parents=True, exist_ok=True)
    data = canon(rec)
    (d / f"{did}.json").write_bytes(data)
    (d / f"{did}.json.sha256").write_text(hashlib.sha256(data).hexdigest() + "\n", encoding="utf-8")
    return rec


def feats_from_record(rec) -> list[dict]:
    return [dict(name=f["name"], column=f["column"], index=f["index"], sign=f["sign"], cls=f["class"], cut=f["cut"]) for f in rec["features"]]


# ------------------------------------------------------------------------------------------------ exceptions (6.9 item 2)
def _in_project(filename: str) -> bool:
    p = Path(filename).resolve()
    if "site-packages" in p.parts:
        return False
    return any(p.is_relative_to(d.resolve()) for d in PROJECT_DIRS)


def innermost_project_frame(exc: BaseException):
    tb = traceback.extract_tb(exc.__traceback__)
    return tb[-1] if tb and _in_project(tb[-1].filename) else None


def classify_exception(exc: BaseException, previous: str | None = None) -> str:
    """'breach' for a memory-cap error (MemGuard kind cap, MemoryError) or for the same library exception on two consecutive attempts
    (previous = the signature of the last attempt's exception); 'free' for the free-RAM floor (environment: wait and resume, never a drop);
    'defect' when the innermost traceback frame is project code (halt); else 'library' (retry once)."""
    if type(exc).__name__ == "MemGuard":
        return "free" if getattr(exc, "kind", "cap") == "free" else "breach"
    if isinstance(exc, MemoryError):
        return "breach"
    if innermost_project_frame(exc) is not None:
        return "defect"
    return "breach" if previous is not None and previous == exc_signature(exc) else "library"


def exc_signature(exc: BaseException) -> str:
    tb = traceback.extract_tb(exc.__traceback__)
    where = f"{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else ""
    return hashlib.sha256(f"{type(exc).__name__}|{where}|{str(exc)[:200]}".encode("utf-8")).hexdigest()   # hashed: no message text kept


# ------------------------------------------------------------------------------------------------ deterministic sealed bytes
def npz_bytes(arrays: dict) -> bytes:
    """Byte-deterministic .npz: keys sorted, ZIP_STORED, fixed time stamps."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for k in sorted(arrays):
            a = io.BytesIO()
            np.lib.format.write_array(a, np.ascontiguousarray(arrays[k]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{k}.npy", date_time=ZIP_TIME)
            info.external_attr = 0o600 << 16
            z.writestr(info, a.getvalue())
    return buf.getvalue()


def write_npz(path: Path, arrays: dict) -> str:
    """Kept for fixtures and tests outside a sealed run (writes a plain file). Returns the SHA-256."""
    data = npz_bytes(arrays)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _load_npz(rel: str) -> dict:
    z = np.load(io.BytesIO(SL.open_sealed(rel, "run_c3", "resume")), allow_pickle=False)
    return {k: z[k] for k in z.files}


def _load_json(rel: str) -> dict:
    return json.loads(SL.open_sealed(rel, "run_c3", "resume"))


# ------------------------------------------------------------------------------------------------ table loading
def fixture_table(did, task: str, n: int = 150, d: int = 5, seed: int = 0) -> dict:
    """Synthetic table (tests, StubTFM dry run): column 4 has 4 distinct values (not evaluable). Binary labels 0/1 with 1 = positive."""
    r = np.random.RandomState(1000 + int(did) + seed)
    X = r.randn(n, d)
    X[:, 4] = r.randint(0, 4, n)
    lin = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.3 * r.randn(n)
    y = (lin > np.quantile(lin, 0.6)).astype(float) if task == "clf" else lin
    return dict(key=str(did), task=task, X=X, y=y, names=[f"x{i}" for i in range(d)], cat=np.zeros(d, bool),
                minority_share=(float(min(y.mean(), 1 - y.mean())) if task == "clf" else None), meta={})


def c3_table_meta(frames_csv: Path, root: Path = ROOT) -> dict:
    """Loader metadata for C-3 tables from C3_FRAMES.csv (target, task, positive label by the frame rule). The data file is
    data/c3/raw/openml/dataset_<id>.pq (binary, pre-commitment) or data/c3_run/openml/dataset_<id>.pq (downloaded after the ordering)."""
    with open(frames_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        did = str(r["id"])
        pre = Path(C.DATA_PRE) / "raw" / "openml"
        post = Path(C.DATA_RUN) / "openml"
        ddir = pre if (root / pre / f"dataset_{did}.pq").is_file() else post
        meta = dict(oid=int(did), task=r["task"], target=r["target"], data_dir=ddir.as_posix())
        arff = quarantined_parquet_arff(did, root)
        if arff:                                                  # card 16.2: the parquet is quarantined; the listed ARFF is read
            meta["arff"] = arff
        if r["task"] == "clf":
            meta["pos"] = r["pos_label"]
        out[did] = meta
    return out


def quarantined_parquet_arff(did, root: Path = ROOT) -> str | None:
    """Card 16.2/16.3: if the latest data-manifest row of data/c3/raw/openml/dataset_<id>.pq marks it quarantined or superseded, the
    manifest-listed ARFF data/c3/raw/openml_arff/dataset_<id>.arff (POSIX path relative to root), else None."""
    import c3_draw as D
    latest = D.data_manifest_latest(root=root)
    pq = f"{C.DATA_PRE}raw/openml/dataset_{did}.pq"
    arff = f"{C.DATA_PRE}raw/openml_arff/dataset_{did}.arff"
    if latest.get(pq, {}).get("status") not in D.RETIRED_STATUS:
        return None
    if arff not in latest or latest[arff].get("status") in D.RETIRED_STATUS:
        raise RuntimeError(f"table {did}: parquet quarantined and no listed ARFF")
    return arff


def arff_to_parquet(arff: Path, out: Path) -> Path:
    """Card 16.2: a dense ARFF file as the parquet the frozen loader reads (written under the run directory, never under data/). Header
    types from c3_label_frame.arff_header_features (numeric -> float64, nominal -> categorical in declaration order, string/date ->
    text); '?' is missing. The ARFF must re-hash to its manifest row (c3_label_frame.local_arff)."""
    import pandas as pd
    import c3_label_frame as LF
    side = out.with_name(out.name + ".sha256")                   # red-team N22: the cached conversion is re-checked on resume
    if out.is_file() and not side.is_file():                     # red-team N25: a crash before the sidecar: rebuild from the hashed ARFF
        out.unlink()
    if out.is_file():
        if side.read_text(encoding="utf-8").split()[0] != hashlib.sha256(out.read_bytes()).hexdigest():
            raise RuntimeError(f"{out.name}: cached ARFF conversion does not match its SHA-256")
        return out
    feats = LF.arff_header_features(arff, {})
    names = [f["name"] for f in feats]
    with open(arff, encoding="utf-8") as fh:
        n_head = 0
        for line in fh:
            n_head += 1
            if line.strip().lower().startswith("@data"):
                break
        probe = "".join(next(fh, "") for _ in range(2000))
    if probe.lstrip().startswith("{"):
        raise RuntimeError(f"{arff.name}: sparse ARFF rows are not supported")
    q = '"' if "'" not in probe else ("'" if '"' not in probe else None)
    if q is not None:
        df = pd.read_csv(arff, skiprows=n_head, header=None, names=names, dtype=str, na_values=["?"], keep_default_na=False,
                         quotechar=q, escapechar="\\", skipinitialspace=True, engine="c")
    else:                                                        # both quote characters in the data: the ARFF value splitter
        rows = []
        with open(arff, encoding="utf-8") as fh:
            for _ in range(n_head):
                next(fh)
            for line in fh:
                t = line.strip()
                if t and not t.startswith("%"):
                    rows.append([None if v == "?" else v for v in LF._split_nominal(t)])
        df = pd.DataFrame(rows, columns=names, dtype=object)
    for f in feats:
        c = f["name"]
        if f["data_type"] == "numeric":
            df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
        elif f["data_type"] == "nominal":
            bad = set(df[c].dropna().unique()) - set(f["nominal_value"])
            if bad:
                raise RuntimeError(f"{arff.name}: column {c!r} has values outside its nominal set")
            df[c] = pd.Categorical(df[c], categories=f["nominal_value"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".pq.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    side.write_text(hashlib.sha256(out.read_bytes()).hexdigest() + "\n", encoding="utf-8")
    return out


def _typed_pos(path: Path, target: str, pos: str):
    """The frame's positive label in the dtype of the parquet target column (the label column alone is read)."""
    import pandas as pd
    col = pd.read_parquet(path, columns=[target])[target]
    if col.dtype.kind in "iub":
        return int(pos)
    if col.dtype.kind == "f":
        return float(pos)
    return pos


def load_c3_table(did, meta: dict, run_dir: Path, seed: int = SEED, root: Path = ROOT) -> dict:
    """Frozen data_loader.load_table with a C-3 metadata file written under the run directory (never under data/). The freeze guard is
    the stage-B manifest (no C-3 table is loaded before stage B)."""
    import data_loader as DL
    m = dict(meta)
    ddir = m.pop("data_dir")
    arff = m.pop("arff", None)
    if arff:                                                      # card 16.2
        import c3_label_frame as LF
        src = LF.local_arff(did, root)
        if src is None or src.resolve() != (Path(root) / arff).resolve():
            raise RuntimeError(f"table {did}: {arff} is not listed in the data manifest with a matching SHA-256")
        out = Path(run_dir) / "arff_pq"
        arff_to_parquet(src, out / f"dataset_{did}.pq")
        ddir = out.relative_to(root).as_posix() if out.is_relative_to(root) else str(out)
    if m["task"] == "clf":
        m["pos"] = _typed_pos(root / ddir / f"dataset_{did}.pq", m["target"], m["pos"])
    mf = Path(run_dir) / "loader_meta" / f"{did}.json"
    mf.parent.mkdir(parents=True, exist_ok=True)
    mf.write_bytes(canon(dict(table_meta={str(did): m}, capped_tables=[])))
    cfg = dict(freeze_file=C.MANIFEST_B, table_meta_file=mf.relative_to(root).as_posix() if mf.is_relative_to(root) else str(mf),
               data_dir=ddir)
    t = DL.load_table(cfg, str(did), seed, after_freeze=True, root=root)
    if t["task"] == "clf":
        t["minority_share"] = float(min(np.mean(t["y"]), 1 - np.mean(t["y"])))
        if not 0 < np.mean(t["y"]) < 1:
            raise RuntimeError(f"table {did}: positive label absent or universal after loading")
    return t


def load_study_table(tid, seed: int = SEED, root: Path = ROOT) -> tuple[dict, list[dict]]:
    """A main-study table (smoke only; never a C-3 table): the frozen loader under the main config and its sign rows converted to the C-3
    sign-row format (feature_index = column position of the loaded table)."""
    import data_loader as DL
    import executors as EX
    import roster as RO
    cfg = RO.load_config(FROZEN / "main_config.json")
    t = DL.load_table(cfg, str(tid), seed, after_freeze=True, root=root)
    with open(root / cfg["sign_file"], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    feats = EX.signed_features(rows, str(tid), t["names"], verified_only=True, feature_map=(t.get("meta") or {}).get("feature_map"))
    signs = [dict(id=str(tid), feature_index=c, feature=n, sign="+" if s == 1 else "-", class_v1="", cut="") for n, c, s in feats]
    if t["task"] == "clf":
        t["minority_share"] = float(min(np.mean(t["y"]), 1 - np.mean(t["y"])))
    return t, signs


# ------------------------------------------------------------------------------------------------ one table, one unit at a time
@contextlib.contextmanager
def _k_configs(K: int):
    """The inner tree pass of run_am15_rule reads constants.K_CONFIGS; a smoke K is set in-process only and restored."""
    import constants as FC
    old = FC.K_CONFIGS
    FC.K_CONFIGS = int(K)
    try:
        yield
    finally:
        FC.K_CONFIGS = old


class TableRun:
    """All units of one table. `rel` = POSIX run directory relative to the project root (runs/C3-main, runs/C3-smoke/..., ...)."""

    def __init__(self, did, table, feats, rel: str, settings: Settings = Settings()):
        import executors as EX
        import models as M
        import roster as RO
        if rel.rstrip("/") == C.RUN_MAIN and not settings.is_study():
            raise RuntimeError("non-study settings are refused under runs/C3-main/")
        if settings.stub_tfm:
            M.use_stub_tfm()
        self.did, self.table, self.feats, self.rel, self.S = str(did), table, feats, rel.rstrip("/"), settings
        unit = RO.Unit(self.did, "A", "D", SEED, "tfm_grid")
        opts = {"K": settings.K, **({"max_folds": settings.max_folds} if settings.max_folds else {})}
        self.ctx = EX.build_ctx(unit, table, c3_sign_rows(did, feats), "cpu", probe=settings.probe, opts=opts, out_dir=None)
        self.kw = {} if settings.ngrid is None else {"ngrid": int(settings.ngrid)}

    # ---- helpers
    def path(self, *parts) -> str:
        return "/".join((self.rel,) + parts)

    def ck(self, name) -> str:
        return self.path("ckpt", self.did, name)

    def folds(self):
        return range(len(self.ctx.folds))

    def units(self) -> list[str]:
        u = ["floor"]
        for k in self.folds():
            u += [f"w1_k{k}", f"a3_k{k}", f"w4_k{k}", f"w3t_k{k}", f"w3a_k{k}"]
        return u + ["seal"]

    def unit_done(self, u) -> bool:
        if u == "floor":
            return SL.exists_sealed(self.path("floors", f"{self.did}.json"))
        if u == "seal":
            return SL.exists_sealed(self.path("sealed", self.did, "w3.json"))
        if u.startswith("w3a_"):
            return SL.exists_sealed(self.ck(f"{u}.json")) and SL.exists_sealed(self.ck(f"{u}.npz"))
        return SL.exists_sealed(self.ck(f"{u}.json" if u.startswith("w3t_") else f"{u}.npz"))

    @staticmethod
    def device_of(u, tfm_device) -> str:
        return "cpu" if u.startswith(("a3_", "w3t_", "seal")) else tfm_device

    def _local(self, k):
        local = copy.copy(self.ctx)
        local.folds = [self.ctx.folds[k]]
        return local

    def _configure(self, device):
        import models as M
        M.configure(seed=SEED, device=device, fast=False)

    def _probe(self, k):
        import engine as E
        tr, te = self.ctx.folds[k]
        pi = E.probe_rows(SEED * 100 + k, len(te), self.S.probe)
        return tr, te, pi

    def _curves(self, k, fit, arm, prefix=""):
        """Grid curves of `arm` on fold k through the frozen suite (base arm only, no repairs), with the original fold's probe draw."""
        import engine as E
        import executors as EX
        import run_am15_rule as AR
        sink = {}
        AR._run_frozen_fold_probe(SEED, k, lambda: EX._suite(self._local(k), fit, arm, {}, curve_sink=sink, dominance=False, stop_rule=False,
                                                              **self.kw))
        tr, te, pi = self._probe(k)
        Xp, yp = self.ctx.X[te][pi], self.ctx.y[te][pi]
        out = {} if prefix else {f"k{k}_ytrain": np.asarray(self.ctx.y[tr], float)}
        for j, (name, c, _s) in enumerate(self.ctx.feats):
            xg, F = sink[(arm, name, 0)]
            nr = len(xg)
            own = np.asarray(E.own_index(xg, Xp[:nr, c]), np.int64)
            ok = (own < xg.shape[1])
            ok[ok] = xg[np.nonzero(ok)[0], own[ok]] == Xp[:nr, c][ok]
            own = np.where(ok, own, -1).astype(np.int64)
            out[f"{prefix}f{j}_k{k}_x"] = np.asarray(xg, float)
            out[f"{prefix}f{j}_k{k}_F"] = np.asarray(F, float)
            if not prefix:
                out[f"f{j}_k{k}_own"] = own
                out[f"f{j}_k{k}_y"] = np.asarray(yp[:nr], float)
        return out

    # ---- units
    def run_unit(self, u):
        import executors as EX
        import models as M
        dev = self.device_of(u, self.S.tfm_device)
        self._configure(dev)
        if u == "floor":
            local = copy.copy(self.ctx)
            local.out_dir = None                       # the frozen executor's own file write is disabled; the floor is sealed here
            local.device = dev
            rec = EX.ex_jitter(None, local)
            SL.write_sealed(self.path("floors", f"{self.did}.json"),
                            canon(dict(table=self.did, device=dev, floor_abs_p99=rec["floor_abs_p99"], floor_rel_p99=rec["floor_rel_p99"])))
            return
        kind, k = u.rsplit("_k", 1)
        k = int(k)
        if kind == "w1":
            SL.write_sealed(self.ck(f"{u}.npz"), npz_bytes(self._curves(k, EX.tfm_fit("tabpfn", self.ctx.task, 2, SEED, {}), "A1")))
        elif kind == "w4":
            SL.write_sealed(self.ck(f"{u}.npz"), npz_bytes(self._curves(k, EX.tfm_fit("tabicl", self.ctx.task, 2, SEED, {}), "A13")))
        elif kind == "a3":
            fit = M.gbdt_fit_fns("lgb", self.ctx.task, None, self.S.K)[0]
            SL.write_sealed(self.ck(f"{u}.npz"), npz_bytes(self._curves(k, fit, "A3", prefix="A3_")))
        elif kind == "w3t":
            SL.write_sealed(self.ck(f"{u}.json"), canon(self._w3_trees(k)))
        elif kind == "w3a":
            rec, preds = self._w3_tfm(k)
            SL.write_sealed(self.ck(f"{u}.npz"), npz_bytes(preds))
            SL.write_sealed(self.ck(f"{u}.json"), canon(rec))
        else:
            raise KeyError(u)

    def _w3_trees(self, k) -> dict:
        """Outer A4, A6, A17 on fold k (frozen suite, native monotone constraints on the signed features, K configurations) and the inner
        tree losses of the frozen rule (run_am15_rule._inner_losses_for_arms)."""
        import executors as EX
        import models as M
        import run_am15_rule as AR
        outer, native_vpr = {}, {}
        for arm, fam in TREE_ARMS.items():
            fit = M.gbdt_fit_fns(fam, self.ctx.task, self.ctx.mono, self.S.K)[0]
            rows = AR._run_frozen_fold_probe(SEED, k, lambda fit=fit, arm=arm: EX._suite(self._local(k), fit, arm, {}, dominance=False,
                                                                                         stop_rule=False, **self.kw))
            outer[arm] = next(float(r["value"]) for r in rows if r["arm"] == arm and r["metric"] == "loss")
            native_vpr[arm] = {r["feature"]: float(r["value"]) for r in rows if r["arm"] == arm and r["metric"] == "vpr"}
        with _k_configs(self.S.K):
            inner = AR._inner_losses_for_arms(self.table, self.ctx, SEED, k, list(TREE_ARMS), "cpu", set())
        return dict(fold=k, outer_losses=outer, native_vpr=native_vpr, inner_losses=inner["losses"],
                    inner_fit_ids=inner["inner_fit_ids"], inner_val_ids=inner["inner_val_ids"])

    def _w3_tfm(self, k) -> tuple[dict, dict]:
        """Outer A1 and A2 on fold k exactly as AM-15B (frozen suite, base A1, repair {'pava': 'A2'}), plus the outer probe predictions of
        A1 and A2 (S6j) from the same fitted A1 through the suite's node read-off, and the inner A2 loss of the frozen rule."""
        import engine as E
        import executors as EX
        import run_am15_rule as AR
        cap = {}
        base = EX.tfm_fit("tabpfn", self.ctx.task, 2, SEED, {})

        def fit(Xtr, ytr):
            p = base(Xtr, ytr)
            cap.update(predict=p, Xtr=Xtr)
            return p
        rows = AR._run_frozen_fold_probe(SEED, k, lambda: EX._suite(self._local(k), fit, "A1", {"pava": "A2"}, dominance=False,
                                                                    stop_rule=False))
        outer = {r["arm"]: float(r["value"]) for r in rows if r.get("metric") == "loss" and r.get("arm") in ("A1", "A2")}
        tr, te, pi = self._probe(k)
        Xp, yp = self.ctx.X[te][pi], self.ctx.y[te][pi]
        a1 = np.asarray(cap["predict"](Xp), float)
        byk, _ = E.node_multi_predict(cap["predict"], cap["Xtr"], self.ctx.cat, self.ctx.cols, self.ctx.signs, ["pava"], Xp,
                                      clip=self.ctx.task == "clf", f0=a1)
        preds = {f"k{k}_A1": a1, f"k{k}_A2": np.asarray(byk["pava"], float), f"k{k}_y": np.asarray(yp, float),
                 f"k{k}_ytrain": np.asarray(self.ctx.y[tr], float)}
        inner = AR._inner_losses_for_arms(self.table, self.ctx, SEED, k, ["A2"], self.S.tfm_device, set())
        rec = dict(fold=k, outer_losses=outer, outer_n=int(min(self.ctx.probe, len(te))), inner_losses=inner["losses"],
                   inner_fit_ids=inner["inner_fit_ids"], inner_val_ids=inner["inner_val_ids"])
        return rec, preds

    def w3_record(self, folds=None) -> dict:
        import run_am15_rule as AR
        out = []
        for k in (self.folds() if folds is None else folds):
            t, a = _load_json(self.ck(f"w3t_k{k}.json")), _load_json(self.ck(f"w3a_k{k}.json"))
            outer = {**a["outer_losses"], **t["outer_losses"]}
            inner = {**t["inner_losses"], **a["inner_losses"]}
            ch = AR._choose(inner)
            oracle = None if ch is None else ("A2" if outer["A2"] <= outer[ch["G"]] else ch["G"])
            out.append(dict(fold=k, status="complete", task=self.ctx.task, outer_n=a["outer_n"], outer_losses=outer, inner_losses=inner,
                            native_vpr=t["native_vpr"], rule=None if ch is None else dict(R=ch["R"], G=ch["G"]), oracle=oracle))
        return dict(schema=1, table=self.did, seed=SEED, folds=out)

    def seal(self) -> bool:
        """Assembles the four sealed files. Returns the negative-control pass flag (native arms VPR exactly 0 wherever defined)."""
        w1, w4, preds = {}, {}, {}
        for k in self.folds():
            w1.update(_load_npz(self.ck(f"w1_k{k}.npz")))
            w1.update(_load_npz(self.ck(f"a3_k{k}.npz")))
            w4.update({kk: v for kk, v in _load_npz(self.ck(f"w4_k{k}.npz")).items() if not kk.startswith(f"k{k}_")})
            preds.update(_load_npz(self.ck(f"w3a_k{k}.npz")))
        w3 = self.w3_record()
        SL.write_sealed(self.path("sealed", self.did, "w1_curves.npz"), npz_bytes(w1))
        SL.write_sealed(self.path("sealed", self.did, "w4_curves.npz"), npz_bytes(w4))
        SL.write_sealed(self.path("sealed", self.did, "w3_outer_preds.npz"), npz_bytes(preds))
        SL.write_sealed(self.path("sealed", self.did, "w3.json"), canon(w3))
        return all(v == 0.0 for f in w3["folds"] for arm in f["native_vpr"].values() for v in arm.values() if np.isfinite(v))

    def run(self, before_unit=None, after_unit=None, stop_after=None) -> str:
        """Runs every missing unit in order; returns 'complete' or 'dropped_negative_control'. before_unit(u, device) and after_unit(u, wall_s)
        are the launcher's hooks (memory checks, blind progress). stop_after: raise Crash after that many new units (tests)."""
        new = 0
        for u in self.units():
            if u != "seal" and self.unit_done(u):
                continue
            if u == "seal" and self.unit_done(u):
                break
            if stop_after is not None and new >= stop_after:
                raise Crash("simulated interruption")
            if before_unit:
                before_unit(u, self.device_of(u, self.S.tfm_device))
            t0 = time.time()
            if u == "seal":
                ok = self.seal()
                SL.write_sealed(self.path("sealed", self.did, "negative_control.json"), canon(dict(table=self.did, passed=bool(ok))))
            else:
                self.run_unit(u)
            new += 1
            if after_unit:
                after_unit(u, time.time() - t0)
        nc = json.loads(SL.open_sealed(self.path("sealed", self.did, "negative_control.json"), "run_c3", "resume"))
        return "complete" if nc["passed"] else "dropped_negative_control"


# ------------------------------------------------------------------------------------------------ R-C2 (iv) identity-check hooks
STUB_TABLES = ((9101, "reg"), (9102, "clf"))
STUB_SETTINGS = Settings(probe=12, ngrid=7, max_folds=2, K=2, tfm_device="cpu", stub_tfm=True)


def stub_w3_rule_fields(out_rel: str) -> dict:
    """The StubTFM W3 dry run: two synthetic tables, W3 units only, written under out_rel/<id>/ (through write_sealed). Returns
    {id: rule-field bytes}. runs/C3-dryrun/stub_w3/ holds the stage-A reference made by `--stub-dryrun`."""
    out = {}
    for did, task in STUB_TABLES:
        t = fixture_table(did, task)
        signs = [dict(id=str(did), feature_index=0, feature="x0", sign="+"), dict(id=str(did), feature_index=1, feature="x1", sign="-")]
        tr = TableRun(did, t, evaluable_features(signs, did, t), out_rel, STUB_SETTINGS)
        for k in tr.folds():
            for u in (f"w3t_k{k}", f"w3a_k{k}"):
                if not tr.unit_done(u):
                    tr.run_unit(u)
        w3 = tr.w3_record()
        rel = f"{out_rel}/{did}/w3.json"
        if not SL.exists_sealed(rel):
            SL.write_sealed(rel, canon(w3))
        out[str(did)] = SL.rule_fields(w3)
    return out


def w3_fold0_rule_fields(did: int, out_rel: str) -> tuple[bytes, float]:
    """Reruns the W3 unit of outer fold 0 of a completed C-3 table under out_rel (amended code) and returns its rule-field bytes and the
    wall time. Never called on the crashed table (12.1)."""
    rec = json.loads((ROOT / C.RUN_MAIN / "features" / f"{did}.json").read_text(encoding="utf-8"))
    meta = c3_table_meta(ROOT / C.C3_DIR / "C3_FRAMES.csv")[str(did)]
    t = load_c3_table(did, meta, ROOT / out_rel)
    tr = TableRun(did, t, feats_from_record(rec), out_rel, Settings())
    t0 = time.time()
    for u in ("w3t_k0", "w3a_k0"):
        tr.run_unit(u)
    return SL.rule_fields(tr.w3_record(folds=[0])), time.time() - t0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=C.RUN_MAIN)
    ap.add_argument("--signs", default=f"{C.C3_DIR}/C3_SIGNS.csv")
    ap.add_argument("--frames", default=f"{C.C3_DIR}/C3_FRAMES.csv")
    ap.add_argument("--ids", default="", help="comma-separated table ids in rank order (C3_DRAW_LOG.json run set)")
    ap.add_argument("--load-only", action="store_true")
    ap.add_argument("--tfm-device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--stub-dryrun", action="store_true")
    ap.add_argument("--smoke-table", default="", help="a NON-C-3 main-study table (runs/C3-smoke only)")
    ap.add_argument("--probe", type=int, default=200)
    ap.add_argument("--ngrid", type=int, default=None)
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--smoke-tfm-cap-gb", type=float, default=None, help="smoke only: USS cap of TFM units on the CPU")
    a = ap.parse_args(argv)
    if a.stub_dryrun:
        res = stub_w3_rule_fields("runs/C3-dryrun/stub_w3")
        print(json.dumps({k: hashlib.sha256(v).hexdigest() for k, v in res.items()}, sort_keys=True))
        return 0
    import c3_launcher as L
    S = Settings(probe=a.probe, ngrid=a.ngrid, max_folds=a.max_folds, K=a.K, tfm_device=a.tfm_device)
    if a.smoke_table:
        return L.smoke(a.smoke_table, a.run_dir, S, tfm_cpu_cap_gb=a.smoke_tfm_cap_gb)
    return L.main_run(a.ids, a.run_dir, a.signs, a.frames, S, load_only=a.load_only)


if __name__ == "__main__":
    sys.exit(main())

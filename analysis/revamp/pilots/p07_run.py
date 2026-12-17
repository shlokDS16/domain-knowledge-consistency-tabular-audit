"""P07 timing-and-kill pilot harness (C02, development tables only, CPU only, 6 threads, <= 2.5 GB RSS).
Plan: research/revamp/decisions/R-D08_topic.md (P07 section, incl. stat-C02H-3 amendments); items (1)-(8) of
research/revamp/topic/C02_HELDOUT_PLAN.md s6. This file only MEASURES and writes raw outputs; the K0-K4 decisions are in p07_kchecks.py.

Tables (development, odd ids only): 44977 (n capped 3000), 31, 37, and 44977p (44977 + N(0,1) noise to 280 features, timing only).
Items (one JSON + optional NPZ per (table, item, fold) in <out>/raw/, skipped if the JSON exists):
  tfm_grid  fold 0       A1 + A2 (21-pt kNN grid PAVA) + A15a (51 references): items (1), K1 curves
  jitter    fold 0       item (4): repeat identical A1 grids (permuted batch order, 2 random_state values)
  a13       fold 0       item (5): TabICLv2 s/G and n_estimators 1 vs 8
  native3   fold 0       K0 arms A4, A6, A17, A10 (3 constrained features) + K-search wall time; item (6) CatBoost
  nest      fold 0       item (2): A1 at n_estimators=2 vs pinned default ('auto', resolved integer recorded)
  deep      fold 0       item (6): one RealMLP, Lipschitz net, EBM, pyGAM fit (lattice A11b not timed)
  gbdt_k3   folds 0-4    K3: A3/A3d, A6u/A6d, A17u/A17d tuned (K search) vs library defaults, outer-test predictions
  fact      folds 0-4    K2 + item (7)/(8): factorial R0,R1,T0,T1,G0,G1 on documented features (A21-A24), labelling cost
  wide      fold 0       item (3): 44977p, one feature, A1 s/G
  k1rerun   folds 1-4    only with --rerun-k1: A1 documented-feature curves for the 5-fold K1 rerun
"""
import os
import sys
import json
import time
import gc
import hashlib
import argparse
import traceback
import warnings
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "6"
DEVICE = "cuda" if ("--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "cuda") else "cpu"  # GT1 (OI-029, owner approved 2026-11-18)
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
NT = 6
RSS_CAP = float(os.environ.get("P07_USS_CAP_GB", "2.5")) * 1024 ** 3  # PRP4-S12 2026-11-18: env override for the GPU job GT1 only (CUDA host context ~2.6 GB); CPU runs keep 2.5
FREE_MIN = float(os.environ.get("P07_FREE_MIN_GB", "0.5")) * 1024 ** 3  # PRP4-S12 19:25 IST: 1.5 -> 1.0 GB; 20:10 IST -> 0.5 GB (commit free 13.8 GB of 90 GB, idle sessions paged out) (operational; machine-wide RAM shortage stalled 53 launches; no effect on any measured quantity)
BS = 128  # prediction batch (rows)
NGRID = 21
NREF = 50
FOLDS = 5
SEED = 0

PINS = {
    "tabpfn": ("C:/Users/Shlok/AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors",
               "ECE4D67EADFEA42EB0E610DF5189BEA60CB7F31073D81E9C7A019B76EACF0BE3"),
    "tabicl_clf": ("C:/Users/Shlok/.cache/huggingface/hub/models--jingang--TabICL/snapshots/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-classifier-v2-20260212.ckpt",
                   "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"),
    "tabicl_reg": ("C:/Users/Shlok/.cache/huggingface/hub/models--jingang--TabICL/snapshots/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt",
                   "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"),
}

TABLES = {
    "44977": dict(oid=44977, task="reg", target="medianHouseValue", pos=None, cap=3000, doc=[("medianIncome", 1)], pseudo=["totalRooms"]),
    "31": dict(oid=31, task="clf", target="class", pos="bad", cap=None, doc=[("duration", 1)], pseudo=["checking_status"]),
    "37": dict(oid=37, task="clf", target="class", pos="tested_positive", cap=None, doc=[("plas", 1), ("mass", 1)], pseudo=["age"]),
    "44977p": dict(oid=44977, task="reg", target="medianHouseValue", pos=None, cap=3000, doc=[("medianIncome", 1)], pseudo=[], pad_to=280),
}


class MemGuard(Exception):
    kind = "free"


class Cfg:
    smoke = False
    probe = 200
    K = 16
    out = None
    epochs = 100
    mem_metric = "rss"


C = Cfg()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def guard():
    import psutil
    p = psutil.Process()
    rss = p.memory_info().rss
    use = p.memory_full_info().uss if C.mem_metric == "uss" else rss
    free = psutil.virtual_memory().available
    G.peak = max(G.peak, rss)
    G.peak_uss = max(G.peak_uss, use) if C.mem_metric == "uss" else G.peak_uss
    if use > RSS_CAP or free < FREE_MIN:
        e = MemGuard(f"{C.mem_metric}={use/2**30:.2f} GB (rss={rss/2**30:.2f}) free={free/2**30:.2f} GB")
        e.kind = "cap" if use > RSS_CAP else "free"
        raise e


class G:
    peak = 0
    peak_uss = 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest().upper()


def verify_pins():
    res = {}
    for k, (p, want) in PINS.items():
        got = sha256(p)
        res[k] = got
        if got != want.upper():
            raise SystemExit(f"PIN MISMATCH {k}: {got} != {want}; abort")
    return res


# ------------------------------------------------------------------ data
def load_table(key):
    spec = TABLES[key]
    d = pd.read_parquet(ROOT / f"data/raw/openml/dataset_{spec['oid']}.pq")
    d = d.drop_duplicates().reset_index(drop=True)
    y = d[spec["target"]]
    X = d.drop(columns=[spec["target"]])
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
    yv = (y == spec["pos"]).astype(int).values if spec["task"] == "clf" else y.astype(float).values
    cap = spec["cap"]
    if C.smoke and spec["task"] == "reg":
        cap = 300
    if cap and len(X) > cap:
        idx = np.sort(np.random.RandomState(SEED).choice(len(X), cap, replace=False))
        X, yv = X.iloc[idx].reset_index(drop=True), yv[idx]
    names = list(X.columns)
    A = X.values.astype(float)
    if spec.get("pad_to"):
        npad = spec["pad_to"] - A.shape[1]
        A = np.hstack([A, np.random.RandomState(1).randn(len(A), npad)])
        names += [f"noise_{i}" for i in range(npad)]
        cat += [False] * npad
    return dict(key=key, task=spec["task"], X=A, y=yv, names=names, cat=np.array(cat), spec=spec)


def outer_folds(tb):
    from sklearn.model_selection import KFold, StratifiedKFold
    kf = (StratifiedKFold if tb["task"] == "clf" else KFold)(FOLDS, shuffle=True, random_state=SEED)
    return list(kf.split(tb["X"], tb["y"] if tb["task"] == "clf" else None))


def make_ctx(tb, fold):
    tr, te = outer_folds(tb)[fold]
    X, y = tb["X"], tb["y"]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    rng = np.random.RandomState(SEED * 100 + fold)
    pi = np.sort(rng.choice(len(te), min(C.probe, len(te)), replace=False))
    from scipy.stats import spearmanr
    names = tb["names"]
    doc = [dict(name=n, idx=names.index(n), sign=s, source="documented") for n, s in tb["spec"]["doc"]]
    pse = []
    for n in tb["spec"]["pseudo"]:
        r = spearmanr(Xtr[:, names.index(n)], ytr)[0]
        pse.append(dict(name=n, idx=names.index(n), sign=1 if (np.isnan(r) or r >= 0) else -1, source="pseudo"))
    return dict(tb=tb, task=tb["task"], fold=fold, tr=tr, te=te, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, pi=pi,
                Xp=Xte[pi], yp=yte[pi], doc=doc, timing=doc + pse, cat=tb["cat"], names=names)


# ------------------------------------------------------------------ metrics
def lossf(task, y, p):
    if task == "clf":
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        y = np.asarray(y)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def dedup(x, f):
    """per row: sort by x, keep first of each distinct x."""
    out = []
    for r in range(len(x)):
        o = np.argsort(x[r], kind="stable")
        xs, fs = x[r][o], f[r][o]
        keep = np.concatenate([[True], np.diff(xs) > 0])
        out.append((xs[keep], fs[keep]))
    return out


def curve_metrics(x, f, sign, tol, min_pairs=5):
    """E1 on in-support curves. x, f: (n, m). Pairs = adjacent distinct grid points (P01 definition).
    tol is relative to the row's output range (max-min over the row's grid). Rows with fewer than min_pairs
    admissible pairs are excluded from the rate. Returns counts so that callers can pool folds."""
    rows = dedup(x, f)
    n_incl = n_excl = pairs = viol = rows_any = 0
    mass = 0.0
    for xs, fs in rows:
        npair = len(xs) - 1
        if npair < max(min_pairs, 1) and min_pairs > 0:
            n_excl += 1
            continue
        if npair < 1:
            n_excl += 1
            continue
        rg = fs.max() - fs.min()
        d = np.diff(fs) * sign
        ta = tol * rg
        v = d < -ta if rg > 0 else np.zeros(len(d), bool)
        n_incl += 1
        pairs += npair
        viol += int(v.sum())
        rows_any += int(v.any())
        if rg > 0:
            mass += float(np.maximum(0, -d - ta).sum() / rg)
    return dict(n_rows=len(rows), n_incl=n_incl, n_excl=n_excl, pairs=pairs, viol_pairs=viol, rows_any=rows_any, mass_sum=mass,
                vpr=(viol / pairs if pairs else float("nan")), excl_share=n_excl / max(len(rows), 1))


def e1b_violations(fx, fxp, rng_out, tol):
    fx, fxp = np.asarray(fx), np.asarray(fxp)
    if len(fx) == 0:
        return dict(n=0, viol=0)
    return dict(n=int(len(fx)), viol=int((fxp < fx - tol * rng_out).sum()))


def pava(y, inc=True):
    y = np.asarray(y, float)
    if not inc:
        return -pava(-y, True)
    vals, wts, cnt = [], [], []
    for v in y:
        vals.append(v); wts.append(1.0); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    out = np.empty(len(y))
    k = 0
    for v, c in zip(vals, cnt):
        out[k:k + c] = v
        k += c
    return out


def pava_readoff(x, f, own, sign):
    rows = dedup(x, f)
    out = np.empty(len(rows))
    for r, (xs, fs) in enumerate(rows):
        pr = pava(fs, inc=(sign > 0))
        j = int(np.argmin(np.abs(xs - own[r])))
        out[r] = pr[j]
    return out


# ------------------------------------------------------------------ in-support grids
def knn_neighbors(Xtr, Xq, col, catmask, k=50, chunk=25):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A, B = (Xtr - mu) / sd, (Xq - mu) / sd
    keep = np.ones(Xtr.shape[1], bool)
    keep[col] = False
    nm = keep & ~catmask
    An, Bn = A[:, nm], B[:, nm]
    a2 = (An ** 2).sum(1)
    cat_cols = np.where(keep & catmask)[0]
    k = min(k, len(Xtr))
    out = np.empty((len(Xq), k), int)
    for s in range(0, len(Xq), chunk):
        b = Bn[s:s + chunk]
        d2 = (b ** 2).sum(1)[:, None] + a2[None, :] - 2 * b @ An.T
        for c in cat_cols:
            d2 = d2 + (Xq[s:s + chunk, c][:, None] != Xtr[:, c][None, :])
        out[s:s + chunk] = np.argpartition(d2, k - 1, axis=1)[:, :k]
    return out


def knn_grid(Xtr, Xq, col, catmask, k=50):
    nb = knn_neighbors(Xtr, Xq, col, catmask, k)
    vals = Xtr[nb, col]
    q = np.quantile(vals, np.linspace(0.05, 0.95, NGRID), axis=1).T
    xg = np.sort(np.concatenate([q, Xq[:, [col]]], axis=1), axis=1)
    return xg


def big_matrix(Xq, col, xg):
    m = xg.shape[1]
    big = np.repeat(Xq, m, axis=0)
    big[:, col] = xg.reshape(-1)
    return big


def curves_for(pred, Xq, col, xg):
    big = big_matrix(Xq, col, xg)
    return pred(big).reshape(xg.shape)


def dominance_pairs(Xp, idx, signs, seed, maxpairs=1000):
    if len(idx) < 2:
        return None
    S = Xp[:, idx] * np.asarray(signs)[None, :]
    ge = (S[None, :, :] >= S[:, None, :]).all(2)
    gt = (S[None, :, :] > S[:, None, :]).any(2)
    dom = ge & gt
    ii, jj = np.nonzero(dom)
    if len(ii) == 0:
        return None
    if len(ii) > maxpairs:
        sel = np.random.RandomState(seed).choice(len(ii), maxpairs, replace=False)
        ii, jj = ii[sel], jj[sel]
    Xa = Xp[ii]
    Xb = Xa.copy()
    Xb[:, idx] = Xp[jj][:, idx]
    return Xa, Xb


# ------------------------------------------------------------------ models
def tfm_predict(model, X, task):
    out = []
    for i in range(0, len(X), BS):
        guard()
        xb = X[i:i + BS]
        out.append(model.predict_proba(xb)[:, 1] if task == "clf" else np.asarray(model.predict(xb)))
    return np.concatenate(out).astype(float)


def make_tabpfn(task, ne=2, rs=0):
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    kw = dict(model_path=PINS["tabpfn"][0], device=DEVICE, random_state=rs, n_estimators=ne, n_preprocessing_jobs=1)
    return (TabPFNClassifier if task == "clf" else TabPFNRegressor)(**kw)


def make_tabicl(task, ne=8, rs=0):
    from tabicl import TabICLClassifier, TabICLRegressor
    kw = dict(n_estimators=ne, model_path=PINS["tabicl_clf" if task == "clf" else "tabicl_reg"][0], allow_auto_download=False,
              device=DEVICE, random_state=rs, n_jobs=NT, verbose=False)
    return (TabICLClassifier if task == "clf" else TabICLRegressor)(**kw)


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t


# --- GBDT families (hand-written search spaces [NV]: the tabarena package is not installed) -------------------
def _lu(u, lo, hi):
    return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))


def space(family, constrained, K, seed=0):
    from scipy.stats import qmc
    dims = {"lgb": 7, "xgb": 7, "cat": 4}[family] + (2 if (constrained and family == "lgb") else 0)
    cfgs = [{}]
    if K > 1:
        U = qmc.Sobol(dims, scramble=True, seed=seed).random(K - 1)
        for u in U:
            if family == "lgb":
                c = dict(learning_rate=_lu(u[0], 0.01, 0.15), num_leaves=int(8 + u[1] * 120), min_child_samples=int(2 + u[2] * 58),
                         colsample_bytree=0.4 + 0.6 * u[3], subsample=0.7 + 0.3 * u[4], subsample_freq=1,
                         reg_alpha=_lu(u[5], 1e-5, 10), reg_lambda=_lu(u[6], 1e-5, 10))
                if constrained:
                    c["monotone_constraints_method"] = ["basic", "intermediate", "advanced"][min(2, int(u[7] * 3))]
                    c["monotone_penalty"] = [0.0, 0.5, 1.0, 2.0][min(3, int(u[8] * 4))]
            elif family == "xgb":
                c = dict(learning_rate=_lu(u[0], 0.01, 0.15), max_depth=int(3 + u[1] * 7), min_child_weight=_lu(u[2], 0.5, 5),
                         subsample=0.6 + 0.4 * u[3], colsample_bytree=0.5 + 0.5 * u[4], reg_alpha=_lu(u[5], 1e-5, 10), reg_lambda=_lu(u[6], 1e-3, 10))
            else:
                c = dict(learning_rate=_lu(u[0], 0.02, 0.2), depth=int(4 + u[1] * 5), l2_leaf_reg=_lu(u[2], 1, 10), bagging_temperature=float(u[3]))
            cfgs.append(c)
    return cfgs


def fit_gbdt(family, task, cfg, mono, Xa, ya, Xv=None, yv=None, n_est=None, es=False, soft=False, info=None):
    """returns (predict_fn, best_iteration or None). info (dict, CatBoost only): receives the resolved learning_rate."""
    mono = None if (mono is None or not any(mono)) else [int(m) for m in mono]
    if family == "lgb":
        import lightgbm as lgb
        p = dict(cfg)
        if mono:
            p["monotone_constraints"] = mono
        p.update(n_jobs=NT, verbose=-1, random_state=SEED)
        if n_est:
            p["n_estimators"] = n_est
        if soft:
            p["objective"] = "cross_entropy"
            m = lgb.LGBMRegressor(**p)
        else:
            m = (lgb.LGBMClassifier if task == "clf" else lgb.LGBMRegressor)(**p)
        if es:
            m.fit(Xa, ya, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            m.fit(Xa, ya)
        bi = int(m.best_iteration_) if es and m.best_iteration_ else None
        if task == "clf" and not soft:
            return (lambda X: m.predict_proba(X)[:, 1]), bi
        return (lambda X: m.predict(X)), bi
    if family == "xgb":
        import xgboost as xgb
        p = dict(cfg)
        p.update(tree_method="hist", n_jobs=NT, random_state=SEED)
        if mono:
            p["monotone_constraints"] = tuple(mono)
        if n_est:
            p["n_estimators"] = n_est
        if es:
            p["early_stopping_rounds"] = 50
        m = (xgb.XGBClassifier if task == "clf" else xgb.XGBRegressor)(**p)
        if es:
            m.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
        else:
            m.fit(Xa, ya, verbose=False)
        bi = int(m.best_iteration) + 1 if es else None
        if task == "clf":
            return (lambda X: m.predict_proba(X)[:, 1]), bi
        return (lambda X: m.predict(X)), bi
    from catboost import CatBoostClassifier, CatBoostRegressor
    p = dict(cfg)
    p.update(thread_count=NT, verbose=0, random_seed=SEED, allow_writing_files=False)
    if mono:
        p["monotone_constraints"] = mono
    if n_est:
        p["iterations"] = n_est
    m = (CatBoostClassifier if task == "clf" else CatBoostRegressor)(**p)
    if es:
        m.fit(Xa, ya, eval_set=(Xv, yv), early_stopping_rounds=50, verbose=False)
    else:
        m.fit(Xa, ya, verbose=False)
    bi = int(m.get_best_iteration()) + 1 if es else None
    if info is not None:  # CatBoost's automatic learning rate depends on the iteration count: carry it to the refit
        info["learning_rate"] = float(m.get_all_params()["learning_rate"])
    if task == "clf":
        return (lambda X: m.predict_proba(X)[:, 1]), bi
    return (lambda X: m.predict(X)), bi


def search(family, task, Xf, yf, Xv, yv, mono, K, soft=False):
    """K configs, fixed hold-out (Xv, yv raw), ES 50. Returns selection record.
    Slot 0: library defaults, fixed library n_estimators, no ES. Slot 1 (R-D08 P07 amendment K3-C2, 2026-11-17): the same
    default configuration under the search protocol (ES 50 on Xv, up to 1000 trees), so the default competes on equal terms
    with the early-stopped draws. Slots 2..K-1: the first K-2 Sobol draws (n_configs stays K)."""
    t0 = time.perf_counter()
    cfgs = space(family, bool(mono is not None and any(mono)), K)
    if len(cfgs) and mono is not None and any(mono) and family == "lgb":
        cfgs[0] = dict(monotone_constraints_method="basic", monotone_penalty=0.0)
    if len(cfgs) > 1:
        cfgs = [cfgs[0], dict(cfgs[0])] + cfgs[1:-1]
    ntree = 1000
    hl, fts, bis = [], [], []
    for i, c in enumerate(cfgs):
        guard()
        t = time.perf_counter()
        if i == 0:
            pf, bi = fit_gbdt(family, task, c, mono, Xf, yf, soft=soft)  # library defaults, fixed library n_estimators, no ES
        else:
            info = {} if (i == 1 and family == "cat" and "learning_rate" not in c) else None
            pf, bi = fit_gbdt(family, task, c, mono, Xf, yf, Xv, yv, n_est=ntree, es=True, soft=soft, info=info)
            if info:
                cfgs[i] = {**c, **info}
        hl.append(lossf(task, yv, pf(Xv)))
        fts.append(time.perf_counter() - t)
        bis.append(bi)
    k = int(np.argmin(hl))
    return dict(best_k=k, cfg=cfgs[k], best_iter=bis[k], hold_losses=hl, fit_s=fts, search_s=time.perf_counter() - t0, n_configs=len(cfgs))


def search_cv(family, task, X, y, mono, K, nfold=5):
    """R-D08 Amendment K3-C3 (cycle 2): rank the K slots by inner 5-fold CV on the outer-training rows. In each fold every slot
    is fitted on 90 % of the fold's training part; ES slots stop on the other 10 % (never scored); all slots are scored on the
    fold's held-out part. Refit: mean best iteration over folds (slots 1..K-1), library defaults for slot 0."""
    from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
    t0 = time.perf_counter()
    cfgs = space(family, bool(mono is not None and any(mono)), K)
    if len(cfgs) and mono is not None and any(mono) and family == "lgb":
        cfgs[0] = dict(monotone_constraints_method="basic", monotone_penalty=0.0)
    if len(cfgs) > 1:
        cfgs = [cfgs[0], dict(cfgs[0])] + cfgs[1:-1]
    kf = (StratifiedKFold if task == "clf" else KFold)(nfold, shuffle=True, random_state=SEED)
    splits = []
    for a, b in kf.split(X, y if task == "clf" else None):
        a1, a2 = train_test_split(a, test_size=0.1, random_state=SEED, stratify=y[a] if task == "clf" else None)
        splits.append((a1, a2, b))
    cvl, its, fts, lrs = [], [], [], {}
    for i, c in enumerate(cfgs):
        guard()
        t = time.perf_counter()
        L, B, R = [], [], []
        for a1, a2, b in splits:
            if i == 0:
                pf, bi = fit_gbdt(family, task, c, mono, X[a1], y[a1])
            else:
                info = {} if (i == 1 and family == "cat" and "learning_rate" not in c) else None
                pf, bi = fit_gbdt(family, task, c, mono, X[a1], y[a1], X[a2], y[a2], n_est=1000, es=True, info=info)
                if info:
                    R.append(info["learning_rate"])
            L.append(lossf(task, y[b], pf(X[b])))
            B.append(bi)
        cvl.append(float(np.mean(L)))
        its.append(int(round(np.mean(B))) if i > 0 else None)
        if R:
            lrs[i] = float(np.mean(R))
        fts.append(time.perf_counter() - t)
    k = int(np.argmin(cvl))
    cfg = {**cfgs[k], "learning_rate": lrs[k]} if k in lrs else cfgs[k]
    return dict(best_k=k, cfg=cfg, best_iter=its[k], hold_losses=cvl, cv=True, fit_s=fts, search_s=time.perf_counter() - t0, n_configs=len(cfgs))


def refit(family, task, sel, mono, Xa, ya, soft=False):
    n = sel["best_iter"] if sel["best_k"] > 0 else None
    return fit_gbdt(family, task, sel["cfg"], mono, Xa, ya, n_est=max(1, n) if n else None, soft=soft)[0]


def inner_split(task, y, seed=SEED):
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y if task == "clf" else None)


def mono_vec(d, cons):
    v = [0] * d
    for c in cons:
        v[c["idx"]] = int(c["sign"])
    return v


def fit_linear_signed(task, Xtr, ytr, mono, alpha=1e-3):
    """A10: ridge / L2 logistic with sign-constrained coefficients (bounds on standardized coefficients)."""
    from scipy.optimize import lsq_linear, minimize
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    Z = (Xtr - mu) / sd
    d = Z.shape[1]
    lb = np.full(d, -np.inf)
    ub = np.full(d, np.inf)
    for j, s in enumerate(mono):
        if s > 0:
            lb[j] = 0
        elif s < 0:
            ub[j] = 0
    if task == "reg":
        ym = ytr.mean()
        A = np.vstack([Z, np.sqrt(alpha * len(Z)) * np.eye(d)])
        b = np.concatenate([ytr - ym, np.zeros(d)])
        w = lsq_linear(A, b, bounds=(lb, ub)).x
        return lambda X: ((X - mu) / sd) @ w + ym

    def obj(th):
        w, b0 = th[:d], th[d]
        z = Z @ w + b0
        l = np.mean(np.logaddexp(0, z) - ytr * z) + 0.5 * alpha * np.sum(w ** 2)
        g = 1 / (1 + np.exp(-z)) - ytr
        return l, np.concatenate([Z.T @ g / len(Z) + alpha * w, [g.mean()]])
    r = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=list(zip(np.append(lb, -np.inf), np.append(ub, np.inf))))
    w, b0 = r.x[:d], r.x[d]
    return lambda X: 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b0)))


# ------------------------------------------------------------------ io
def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def safe(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def raw_path(tkey, item, fold, ext):
    return Path(C.out) / "raw" / f"{tkey}_{item}_f{fold}.{ext}"


def done(tkey, item, fold):
    return raw_path(tkey, item, fold, "json").exists()


def save(tkey, item, fold, js, arrays=None):
    if arrays:
        np.savez_compressed(raw_path(tkey, item, fold, "npz"), **arrays)
    js = dict(js, table=tkey, item=item, fold=fold, peak_rss_gb=G.peak / 2 ** 30, peak_uss_gb=G.peak_uss / 2 ** 30, smoke=C.smoke)
    tmp = raw_path(tkey, item, fold, "json").with_suffix(".tmp")
    tmp.write_text(json.dumps(js, default=_js, indent=1))
    tmp.replace(raw_path(tkey, item, fold, "json"))


def trow(ctx, item, arm, what, wall, n_rows=None, **extra):
    return dict(table=ctx["tb"]["key"], fold=ctx["fold"], item=item, arm=arm, what=what, wall_s=round(float(wall), 4),
                n_rows=n_rows, n_features=ctx["Xtr"].shape[1], **extra)


def s_per_G(t, n_rows):
    return t * 4200.0 / max(n_rows, 1)


# ------------------------------------------------------------------ items
def grid_pass(pred, ctx, c, nref=None):
    """forward passes for one feature; returns xg, f, seconds, n_rows"""
    xg = knn_grid(ctx["Xtr"], ctx["Xp"], c["idx"], ctx["cat"])
    big = big_matrix(ctx["Xp"], c["idx"], xg)
    f, t = timed(lambda: pred(big))
    return xg, f.reshape(xg.shape), t, len(big)


def item_tfm_grid(ctx):
    task = ctx["task"]
    tm, arrays, feats = [], {}, []
    tp = make_tabpfn(task, 2, 0)
    _, tfit = timed(tp.fit, ctx["Xtr"], ctx["ytr"])
    ne_res = int(getattr(tp, "n_estimators_", -1))
    pred = lambda X: tfm_predict(tp, X, task)
    pte, tbase = timed(pred, ctx["Xte"])
    loss_a1 = lossf(task, ctx["yte"], pte)
    tm.append(trow(ctx, "tfm_grid", "A1", "fit", tfit, len(ctx["Xtr"]), n_estimators=ne_res))
    tm.append(trow(ctx, "tfm_grid", "A1", "predict_outer_test", tbase, len(ctx["Xte"])))
    rs = np.random.RandomState(7)
    for c in ctx["timing"]:
        guard()
        xg, f, tg, nrows = grid_pass(pred, ctx, c)
        own = ctx["Xp"][:, [c["idx"]]]
        tp2 = time.perf_counter()
        proj = pava_readoff(xg, f, own[:, 0], c["sign"])
        tpv = time.perf_counter() - tp2
        # A15a: 50 random training values + own value
        refs = rs.choice(ctx["Xtr"][:, c["idx"]], NREF, replace=True)
        xr = np.sort(np.concatenate([np.tile(refs, (len(ctx["Xp"]), 1)), own], axis=1), axis=1)
        bigr = big_matrix(ctx["Xp"], c["idx"], xr)
        fr, tr_ = timed(lambda: pred(bigr))
        fr = fr.reshape(xr.shape)
        tp3 = time.perf_counter()
        projr = pava_readoff(xr, fr, own[:, 0], c["sign"])
        tpv2 = time.perf_counter() - tp3
        k = safe(c["name"])
        arrays.update({f"A1__{k}__x": xg, f"A1__{k}__f": f, f"A15a__{k}__x": xr, f"A15a__{k}__f": fr,
                       f"A2__{k}__proj": proj, f"A15a__{k}__proj": projr})
        feats.append(dict(c, loss_A2_probe=lossf(task, ctx["yp"], proj), loss_A15a_probe=lossf(task, ctx["yp"], projr),
                          loss_A1_probe=lossf(task, ctx["yp"], pte[ctx["pi"]]), t_grid_s=tg, t_a15_s=tr_, t_pava_A2_s=tpv, t_pava_A15_s=tpv2,
                          s_per_G=s_per_G(tg, nrows), ratio_A15a_over_A2=(tr_ + tpv2) / (tg + tpv), grid_rows=nrows, a15_rows=len(bigr)))
        tm.append(trow(ctx, "tfm_grid", "A1+A2", f"grid_forward:{c['name']}", tg, nrows, s_per_G=s_per_G(tg, nrows)))
        tm.append(trow(ctx, "tfm_grid", "A15a", f"ref_forward:{c['name']}", tr_, len(bigr), s_per_G=s_per_G(tr_, nrows),
                       ratio_vs_A2=(tr_ + tpv2) / (tg + tpv)))
    return dict(features=feats, loss_A1_outer_test=loss_a1, n_estimators_resolved=ne_res, timing=tm, probe_n=len(ctx["Xp"])), arrays


def item_k1rerun(ctx):
    task = ctx["task"]
    tp = make_tabpfn(task, 2, 0)
    tp.fit(ctx["Xtr"], ctx["ytr"])
    pred = lambda X: tfm_predict(tp, X, task)
    arrays, feats = {}, []
    for c in ctx["doc"]:
        xg, f, tg, nrows = grid_pass(pred, ctx, c)
        k = safe(c["name"])
        arrays[f"A1__{k}__x"], arrays[f"A1__{k}__f"] = xg, f
        feats.append(dict(c, t_grid_s=tg))
    return dict(features=feats, timing=[]), arrays


def item_jitter(ctx):
    task = ctx["task"]
    c = ctx["doc"][0]
    tm = []
    tp0 = make_tabpfn(task, 2, 0)
    tp0.fit(ctx["Xtr"], ctx["ytr"])
    xg = knn_grid(ctx["Xtr"], ctx["Xp"], c["idx"], ctx["cat"])
    big = big_matrix(ctx["Xp"], c["idx"], xg)
    perm = np.random.RandomState(3).permutation(len(big))

    def run(model, permuted):
        if not permuted:
            return tfm_predict(model, big, task)
        o = tfm_predict(model, big[perm], task)
        r = np.empty_like(o)
        r[perm] = o
        return r
    base, t0 = timed(run, tp0, False)
    base = base.reshape(xg.shape)
    reps = {}
    reps["same"], t = timed(run, tp0, False)
    tm.append(trow(ctx, "jitter", "A1", "repeat_same", t, len(big)))
    reps["perm"], t = timed(run, tp0, True)
    tm.append(trow(ctx, "jitter", "A1", "repeat_permuted_batch", t, len(big)))
    del tp0
    gc.collect()
    tp1 = make_tabpfn(task, 2, 1)
    tp1.fit(ctx["Xtr"], ctx["ytr"])
    reps["rs1"], t = timed(run, tp1, False)
    reps["rs1_perm"], _ = timed(run, tp1, True)
    rg = base.max(1) - base.min(1)
    ok = rg > 0
    rows, arrays = [], {}
    allrel = []
    for k, v in reps.items():
        rel = (np.abs(v.reshape(xg.shape) - base)[ok] / rg[ok][:, None]).ravel()
        arrays[f"rel_{k}"] = rel
        allrel.append(rel)
        rows.append(dict(source=k, n=len(rel), p99=float(np.percentile(rel, 99)), p95=float(np.percentile(rel, 95)), max=float(rel.max())))
    pooled = np.concatenate(allrel)
    arrays["rel_pooled"] = pooled
    rows.append(dict(source="pooled", n=len(pooled), p99=float(np.percentile(pooled, 99)), p95=float(np.percentile(pooled, 95)), max=float(pooled.max())))
    return dict(feature=c["name"], rows=rows, floor_p99=float(np.percentile(pooled, 99)), n_rows_zero_range=int((~ok).sum()), timing=tm), arrays


def item_a13(ctx):
    task = ctx["task"]
    tm, arrays, feats = [], {}, []
    m8 = make_tabicl(task, 8, 0)
    _, tfit = timed(m8.fit, ctx["Xtr"], ctx["ytr"])
    pr = (lambda X: tfm_predict_icl(m8, X, task))
    pte, tb = timed(pr, ctx["Xte"])
    tm.append(trow(ctx, "a13", "A13", "fit_ne8", tfit, len(ctx["Xtr"])))
    tm.append(trow(ctx, "a13", "A13", "predict_outer_test_ne8", tb, len(ctx["Xte"])))
    for c in ctx["timing"]:
        guard()
        xg, f, tg, nrows = grid_pass(pr, ctx, c)
        k = safe(c["name"])
        arrays[f"A13__{k}__x"], arrays[f"A13__{k}__f"] = xg, f
        feats.append(dict(c, t_grid_s_ne8=tg, s_per_G_ne8=s_per_G(tg, nrows)))
        tm.append(trow(ctx, "a13", "A13", f"grid_forward_ne8:{c['name']}", tg, nrows, s_per_G=s_per_G(tg, nrows)))
    del m8, pr
    gc.collect()
    m1 = make_tabicl(task, 1, 0)
    _, tfit1 = timed(m1.fit, ctx["Xtr"], ctx["ytr"])
    c = ctx["timing"][0]
    pr1 = (lambda X: tfm_predict_icl(m1, X, task))
    xg, f, tg1, nrows = grid_pass(pr1, ctx, c)
    tm.append(trow(ctx, "a13", "A13", "fit_ne1", tfit1, len(ctx["Xtr"])))
    tm.append(trow(ctx, "a13", "A13", f"grid_forward_ne1:{c['name']}", tg1, nrows, s_per_G=s_per_G(tg1, nrows)))
    return dict(features=feats, loss_A13_outer_test=lossf(task, ctx["yte"], pte), t_ne1_over_ne8=tg1 / max(feats[0]["t_grid_s_ne8"], 1e-9), timing=tm), arrays


def tfm_predict_icl(model, X, task):
    out = []
    for i in range(0, len(X), BS):
        guard()
        xb = X[i:i + BS]
        out.append(model.predict_proba(xb)[:, 1] if task == "clf" else np.asarray(model.predict(xb)))
    return np.concatenate(out).astype(float)


def item_nest(ctx):
    task = ctx["task"]
    c = ctx["timing"][0]
    tm, rows, arrays = [], [], {}
    for lab, ne in (("ne2", 2), ("auto", "auto")):
        tp = make_tabpfn(task, ne, 0)
        _, tfit = timed(tp.fit, ctx["Xtr"], ctx["ytr"])
        pred = lambda X: tfm_predict(tp, X, task)
        xg, f, tg, nrows = grid_pass(pred, ctx, c)
        _, tb = timed(pred, ctx["Xte"])
        res = int(getattr(tp, "n_estimators_", -1))
        rows.append(dict(label=lab, n_estimators_resolved=res, fit_s=tfit, grid_s=tg, s_per_G=s_per_G(tg, nrows), base_predict_s=tb))
        tm.append(trow(ctx, "nest", "A1", f"grid_forward:{lab}:{c['name']}", tg, nrows, s_per_G=s_per_G(tg, nrows), n_estimators=res))
        arrays[f"A1_{lab}__x"], arrays[f"A1_{lab}__f"] = xg, f
        del tp
        gc.collect()
    return dict(rows=rows, feature=c["name"], scaling_auto_over_ne2=rows[1]["grid_s"] / max(rows[0]["grid_s"], 1e-9), timing=tm), arrays


def item_wide(ctx):
    task = ctx["task"]
    c = ctx["doc"][0]
    tp = make_tabpfn(task, 2, 0)
    _, tfit = timed(tp.fit, ctx["Xtr"], ctx["ytr"])
    pred = lambda X: tfm_predict(tp, X, task)
    xg, f, tg, nrows = grid_pass(pred, ctx, c)
    _, tb = timed(pred, ctx["Xte"])
    tm = [trow(ctx, "wide", "A1", "fit", tfit, len(ctx["Xtr"]), n_estimators=int(getattr(tp, "n_estimators_", -1))),
          trow(ctx, "wide", "A1", f"grid_forward:{c['name']}", tg, nrows, s_per_G=s_per_G(tg, nrows)),
          trow(ctx, "wide", "A1", "predict_outer_test", tb, len(ctx["Xte"]))]
    return dict(feature=c["name"], s_per_G=s_per_G(tg, nrows), n_estimators_resolved=int(getattr(tp, "n_estimators_", -1)), timing=tm), {"A1__x": xg, "A1__f": f}


def arm_outputs(name, pred, ctx, cons, arrays, rec):
    """test predictions, E1 curves on the constrained features, E1b(a) dominance pairs for a model."""
    pte = pred(ctx["Xte"])
    rec[f"loss_{name}"] = lossf(ctx["task"], ctx["yte"], pte)
    for c in cons:
        xg = knn_grid(ctx["Xtr"], ctx["Xp"], c["idx"], ctx["cat"])
        arrays[f"{name}__{safe(c['name'])}__x"] = xg
        arrays[f"{name}__{safe(c['name'])}__f"] = curves_for(pred, ctx["Xp"], c["idx"], xg)
    if len(cons) >= 2:
        pr = dominance_pairs(ctx["Xp"], [c["idx"] for c in cons], [c["sign"] for c in cons], 11)
        if pr is not None:
            Xa, Xb = pr
            arrays[f"{name}__e1b__fx"], arrays[f"{name}__e1b__fxp"] = pred(Xa), pred(Xb)
            pp = pred(ctx["Xp"])
            arrays[f"{name}__e1b__range"] = np.array([pp.max() - pp.min()])
    return pte


def item_native3(ctx):
    task, K = ctx["task"], C.K
    cons = ctx["timing"]
    d = ctx["Xtr"].shape[1]
    mono = mono_vec(d, cons)
    tm, arrays, rec = [], {}, dict(features=cons)
    ia, ib = inner_split(task, ctx["ytr"])
    Xa, ya, Xv, yv = ctx["Xtr"][ia], ctx["ytr"][ia], ctx["Xtr"][ib], ctx["ytr"][ib]
    for name, fam in (("A4", "lgb"), ("A6", "xgb"), ("A17", "cat")):
        guard()
        sel = search_cv(fam, task, ctx["Xtr"], ctx["ytr"], mono, K)  # K3-C3
        pf, t = timed(refit, fam, task, sel, mono, ctx["Xtr"], ctx["ytr"])
        rec[f"{name}_sel"] = sel
        tm.append(trow(ctx, "native3", name, f"K{K}_search", sel["search_s"], len(Xa), n_configs=sel["n_configs"]))
        tm.append(trow(ctx, "native3", name, "refit", t, len(ctx["Xtr"])))
        arm_outputs(name, pf, ctx, cons, arrays, rec)
        gc.collect()
    pf, t = timed(fit_linear_signed, task, ctx["Xtr"], ctx["ytr"], mono)
    tm.append(trow(ctx, "native3", "A10", "fit", t, len(ctx["Xtr"])))
    arm_outputs("A10", pf, ctx, cons, arrays, rec)
    # item (6): one CatBoost fit at K-search settings (default config, ES) and its default fit
    _, t = timed(fit_gbdt, "cat", task, {}, None, Xa, ya, Xv, yv, 1000, True)
    tm.append(trow(ctx, "native3", "A17u", "single_fit_ksearch_setting", t, len(Xa)))
    rec["timing"] = tm
    return rec, arrays


def item_deep(ctx):
    task = ctx["task"]
    cons = ctx["timing"]
    d = ctx["Xtr"].shape[1]
    mono = mono_vec(d, cons)
    tm, rec = [], dict(notes="A11b lattice not timed (no py3.14 wheel)")
    Xtr, ytr = ctx["Xtr"], ctx["ytr"]
    # RealMLP
    try:
        from pytabkit.models.sklearn.sklearn_interfaces import RealMLP_TD_Classifier, RealMLP_TD_Regressor
        m = (RealMLP_TD_Classifier if task == "clf" else RealMLP_TD_Regressor)(device="cpu", random_state=0, n_threads=NT, verbosity=0, n_cv=1, n_refit=0,
                                                                              **({"n_epochs": 3} if C.smoke else {}))
        df = pd.DataFrame(Xtr, columns=[f"f{i}" for i in range(d)])
        _, t = timed(m.fit, df, ytr)
        p, tp = timed(lambda: m.predict_proba(pd.DataFrame(ctx["Xte"], columns=df.columns))[:, 1] if task == "clf" else m.predict(pd.DataFrame(ctx["Xte"], columns=df.columns)))
        tm.append(trow(ctx, "deep", "A18", "single_fit", t, len(Xtr)))
        rec["loss_A18"] = lossf(task, ctx["yte"], p)
    except Exception as e:
        rec["A18_error"] = repr(e)
    guard()
    try:
        t0 = time.perf_counter()
        pf = fit_lipschitz(task, Xtr, ytr, mono, epochs=3 if C.smoke else C.epochs)
        t = time.perf_counter() - t0
        tm.append(trow(ctx, "deep", "A11a", "single_fit", t, len(Xtr), epochs=3 if C.smoke else C.epochs))
        rec["loss_A11a"] = lossf(task, ctx["yte"], pf(ctx["Xte"]))
    except Exception as e:
        rec["A11a_error"] = repr(e) + traceback.format_exc()[-400:]
    guard()
    try:
        from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
        m = (ExplainableBoostingClassifier if task == "clf" else ExplainableBoostingRegressor)(monotone_constraints=mono, interactions=0, n_jobs=NT, **({"max_rounds": 20} if C.smoke else {}))
        _, t = timed(m.fit, Xtr, ytr)
        tm.append(trow(ctx, "deep", "A9", "single_fit", t, len(Xtr)))
    except Exception as e:
        rec["A9_error"] = repr(e)
    guard()
    try:
        from pygam import LinearGAM, LogisticGAM, s
        terms = None
        for j in range(min(d, 30)):
            cj = "monotonic_inc" if mono[j] > 0 else ("monotonic_dec" if mono[j] < 0 else "none")
            tj = s(j, constraints=cj)
            terms = tj if terms is None else terms + tj
        g = (LogisticGAM if task == "clf" else LinearGAM)(terms)
        _, t = timed(g.fit, Xtr[:, :min(d, 30)], ytr)
        tm.append(trow(ctx, "deep", "A11d", "single_fit", t, len(Xtr)))
    except Exception as e:
        rec["A11d_error"] = repr(e)
    rec["timing"] = tm
    return rec, {}


def fit_lipschitz(task, Xtr, ytr, mono, epochs=100, bs=256, sigma=1.0):
    import torch
    import torch.nn as nn
    import monotonenorm as mn
    torch.manual_seed(SEED)
    torch.set_num_threads(NT)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    ym, ys = (0.0, 1.0) if task == "clf" else (float(ytr.mean()), float(ytr.std()))
    Z = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Y = torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    d = Z.shape[1]
    net = nn.Sequential(mn.direct_norm(nn.Linear(d, 32), kind="one-inf"), mn.GroupSort(16),
                        mn.direct_norm(nn.Linear(32, 32), kind="inf"), mn.GroupSort(16),
                        mn.direct_norm(nn.Linear(32, 1), kind="inf"))
    model = mn.SigmaNet(net, sigma=sigma, monotone_constraints=list(mono))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lf = nn.BCEWithLogitsLoss() if task == "clf" else nn.MSELoss()
    for ep in range(epochs):
        perm = torch.randperm(len(Z))
        for i in range(0, len(Z), bs):
            ix = perm[i:i + bs]
            opt.zero_grad()
            l = lf(model(Z[ix]).squeeze(-1), Y[ix])
            l.backward()
            opt.step()
    model.eval()

    def pred(X):
        with torch.no_grad():
            o = model(torch.tensor((X - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy().astype(float)
        return 1 / (1 + np.exp(-o)) if task == "clf" else o * ys + ym
    return pred


def item_gbdt_k3(ctx):
    task, K = ctx["task"], C.K
    ia, ib = inner_split(task, ctx["ytr"])
    Xa, ya, Xv, yv = ctx["Xtr"][ia], ctx["ytr"][ia], ctx["Xtr"][ib], ctx["ytr"][ib]
    tm, rec, arrays = [], {}, {"y_test": ctx["yte"], "probe_idx": ctx["pi"]}
    for tuned, deflt, fam in (("A3", "A3d", "lgb"), ("A6u", "A6d", "xgb"), ("A17u", "A17d", "cat")):
        guard()
        sel = search_cv(fam, task, ctx["Xtr"], ctx["ytr"], None, K)  # K3-C3
        pf, t = timed(refit, fam, task, sel, None, ctx["Xtr"], ctx["ytr"])
        pd_, td = timed(fit_gbdt, fam, task, {}, None, ctx["Xtr"], ctx["ytr"])
        arrays[f"pred_{tuned}"], arrays[f"pred_{deflt}"] = pf(ctx["Xte"]), pd_[0](ctx["Xte"])
        rec[f"{tuned}_sel"] = sel
        rec[f"loss_{tuned}"] = lossf(task, ctx["yte"], arrays[f"pred_{tuned}"])
        rec[f"loss_{deflt}"] = lossf(task, ctx["yte"], arrays[f"pred_{deflt}"])
        tm.append(trow(ctx, "gbdt_k3", tuned, f"K{K}_search", sel["search_s"], len(Xa), n_configs=sel["n_configs"]))
        tm.append(trow(ctx, "gbdt_k3", tuned, "refit", t, len(ctx["Xtr"])))
        tm.append(trow(ctx, "gbdt_k3", deflt, "default_fit", td, len(ctx["Xtr"])))
        gc.collect()
    rec["timing"] = tm
    return rec, arrays


# --- distillation factorial ------------------------------------------------------------------------------------
def gen_aug(Xs, idxs, M, catmask, seed):
    """kNN-conditional in-support generator: base row, one constrained feature replaced by a value of its 50 nearest neighbours."""
    rng = np.random.RandomState(seed)
    base = rng.randint(0, len(Xs), M)
    which = rng.randint(0, len(idxs), M)
    out = Xs[base].copy()
    for j, col in enumerate(idxs):
        rows = np.where(which == j)[0]
        if len(rows) == 0:
            continue
        nb = knn_neighbors(Xs, Xs[base[rows]], col, catmask, 50)
        pick = nb[np.arange(len(rows)), rng.randint(0, nb.shape[1], len(rows))]
        out[rows, col] = Xs[pick, col]
    return out


def make_labels(teacher, task, Xs, ys, idxs, catmask, cat_sel):
    """OOF soft labels on real rows + mean of five fold-teachers on M = N augmentation rows."""
    from sklearn.model_selection import KFold, StratifiedKFold
    t0 = time.perf_counter()
    aug = gen_aug(Xs, idxs, len(Xs), catmask, 5)
    kf = (StratifiedKFold if task == "clf" else KFold)(5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(Xs))
    asum = np.zeros(len(aug))
    for a, b in kf.split(Xs, ys if task == "clf" else None):
        guard()
        pf = m = None
        gc.collect()
        if teacher == "tabpfn":
            m = make_tabpfn(task, 2, 0)
            m.fit(Xs[a], ys[a])
            pf = lambda X, m=m: tfm_predict(m, X, task)
        else:
            pf, _ = fit_gbdt("cat", task, cat_sel["cfg"], None, Xs[a], ys[a], n_est=(cat_sel["best_iter"] if cat_sel["best_k"] > 0 else None))
        oof[b] = pf(Xs[b])
        asum += pf(aug)
        gc.collect()
    return oof, aug, asum / 5.0, time.perf_counter() - t0


def item_fact(ctx, k3rec):
    task, K = ctx["task"], C.K
    cons = ctx["doc"]
    d = ctx["Xtr"].shape[1]
    mono = mono_vec(d, cons)
    idxs = [c["idx"] for c in cons]
    ia, ib = inner_split(task, ctx["ytr"])
    Xa, ya, Xv, yv = ctx["Xtr"][ia], ctx["ytr"][ia], ctx["Xtr"][ib], ctx["ytr"][ib]
    tm, rec, arrays = [], {"features": cons}, {}
    arrays["y_test"], arrays["probe_idx"] = ctx["yte"], ctx["pi"]
    arrays["pred_R0_k3cv"] = k3rec["arrays"]["pred_A3"]  # reference only (CV-tuned A3 from gbdt_k3)
    cat_sel = k3rec["rec"]["A17u_sel"]
    # K3-C3: R0 = A3 under the students' real-row hold-out protocol, so all factorial cells share one tuning protocol
    sel0 = search("lgb", task, Xa, ya, Xv, yv, None, K)
    pf0, _ = timed(refit, "lgb", task, sel0, None, ctx["Xtr"], ctx["ytr"])
    arrays["pred_R0"] = pf0(ctx["Xte"])
    rec["R0_sel"] = sel0
    # R1 = A4 on documented features
    sel = search("lgb", task, Xa, ya, Xv, yv, mono, K)
    pf, t = timed(refit, "lgb", task, sel, mono, ctx["Xtr"], ctx["ytr"])
    arrays["pred_R1"] = pf(ctx["Xte"])
    tm.append(trow(ctx, "fact", "A4_doc", f"K{K}_search", sel["search_s"], len(Xa), n_configs=sel["n_configs"]))
    rec["R1_sel"] = sel
    soft = task == "clf"
    for teacher, c0, c1 in (("tabpfn", "T0", "T1"), ("cat", "G0", "G1")):
        guard()
        # nested labels inside the 80% side, used for selection; labels from all outer-training rows used for the refit
        oof_n, aug_n, al_n, t_n = make_labels(teacher, task, Xa, ya, idxs, ctx["cat"], cat_sel)
        oof_f, aug_f, al_f, t_f = make_labels(teacher, task, ctx["Xtr"], ctx["ytr"], idxs, ctx["cat"], cat_sel)
        tm.append(trow(ctx, "fact", f"{teacher}_label", "nested_80pct_labelling", t_n, len(Xa) * 2))
        tm.append(trow(ctx, "fact", f"{teacher}_label", "full_labelling", t_f, len(ctx["Xtr"]) * 2))
        Xn, yn = np.vstack([Xa, aug_n]), np.concatenate([oof_n, al_n])
        Xf, yf = np.vstack([ctx["Xtr"], aug_f]), np.concatenate([oof_f, al_f])
        for cell, mv in ((c0, None), (c1, mono)):
            guard()
            sel = search("lgb", task, Xn, yn, Xv, yv, mv, K, soft=soft)
            pf, t = timed(refit, "lgb", task, sel, mv, Xf, yf, soft)
            arrays[f"pred_{cell}"] = pf(ctx["Xte"])
            rec[f"{cell}_sel"] = sel
            tm.append(trow(ctx, "fact", cell, f"K{K}_search", sel["search_s"], len(Xn), n_configs=sel["n_configs"]))
            tm.append(trow(ctx, "fact", cell, "refit", t, len(Xf)))
            if cell == "T1":
                arm_outputs("T1", pf, ctx, cons, arrays, rec)
        if teacher == "tabpfn" and ctx["fold"] == 0 and soft:
            rec["softlabel_check"] = softlabel_check(Xf, yf, mono, d)
    for cell in ("R0", "R1", "T0", "T1", "G0", "G1"):
        rec[f"loss_{cell}_outer_test"] = lossf(task, ctx["yte"], arrays[f"pred_{cell}"])
        rec[f"loss_{cell}_probe"] = lossf(task, ctx["yp"], arrays[f"pred_{cell}"][ctx["pi"]])
    rec["timing"] = tm
    return rec, arrays


def softlabel_check(X, ysoft, mono, d):
    """item (8): LightGBM cross_entropy accepts soft labels, outputs are probabilities, equals the binary objective on hard labels,
    and keeps monotone constraints."""
    import lightgbm as lgb
    out = {}
    try:
        m = lgb.LGBMRegressor(objective="cross_entropy", n_estimators=50, n_jobs=NT, verbose=-1, monotone_constraints=mono).fit(X, ysoft)
        p = m.predict(X)
        out["soft_accepts"] = True
        out["pred_min"], out["pred_max"] = float(p.min()), float(p.max())
        out["probabilities_in_01"] = bool(p.min() >= 0 and p.max() <= 1)
        yh = (ysoft > 0.5).astype(int)
        a = lgb.LGBMRegressor(objective="cross_entropy", n_estimators=50, n_jobs=NT, verbose=-1, random_state=0).fit(X, yh).predict(X)
        b = lgb.LGBMClassifier(n_estimators=50, n_jobs=NT, verbose=-1, random_state=0).fit(X, yh).predict_proba(X)[:, 1]
        out["hard_label_xent_vs_binary_max_abs_diff"] = float(np.abs(a - b).max())
        # monotone check on feature with a mono entry
        j = [i for i, v in enumerate(mono) if v][0]
        Xs = X[:50].copy()
        lo, hi = Xs.copy(), Xs.copy()
        lo[:, j] = X[:, j].min() + (X[:, j].max() - X[:, j].min()) * 0.25
        hi[:, j] = X[:, j].min() + (X[:, j].max() - X[:, j].min()) * 0.75
        out["monotone_violations_of_50"] = int((m.predict(hi) * mono[j] < m.predict(lo) * mono[j] - 1e-12).sum())
    except Exception as e:
        out["error"] = repr(e)
    return out


# ------------------------------------------------------------------ driver
def run_item(tkey, item, fold, fn, tb_cache, extra=None):
    if done(tkey, item, fold):
        log("skip", tkey, item, fold)
        return None
    t0 = time.time()
    log("start", tkey, item, fold)
    tb = tb_cache.setdefault(tkey, load_table(tkey))
    try:
        ctx = make_ctx(tb, fold)
        rec, arrays = fn(ctx) if extra is None else fn(ctx, extra)
        rec["wall_item_s"] = time.time() - t0
        save(tkey, item, fold, rec, arrays)
        log("done", tkey, item, fold, f"{time.time()-t0:.0f}s peak_rss={G.peak/2**30:.2f}GB")
        return dict(rec=rec, arrays=arrays)
    except MemGuard as e:
        if e.kind == "cap":  # this item cannot be measured inside the cap: record it (never retried) and continue
            save(tkey, item, fold, dict(memcap_exceeded=str(e), timing=[]))
            log("MEMCAP: item recorded as not measurable inside the cap:", tkey, item, fold, e)
            return None
        raise
    except Exception:
        raw_path(tkey, item, fold, "ERROR.txt").write_text(traceback.format_exc())
        log("ERROR", tkey, item, fold, traceback.format_exc()[-600:])
        G.errors += 1
        if DEVICE == "cuda":  # GT1: stop at the first error on the GPU
            log("GPU mode: stopping at first error")
            sys.exit(2)
        return None
    finally:
        gc.collect()
        if getattr(C, "one_item", False) and sys.exc_info()[0] not in (MemGuard, SystemExit):  # PRP4-S12 fix: one item per fresh process (memory accumulated across items); a free-RAM guard still exits 3
            raise OneItemDone()


class OneItemDone(Exception):
    pass


G.errors = 0


def load_k3(tkey, fold):
    p = raw_path(tkey, "gbdt_k3", fold, "json")
    if not p.exists():
        return None
    q = raw_path(tkey, "gbdt_k3", fold, "npz")
    if not q.exists():  # MEMCAP or error record: no arrays, the factorial for this fold cannot run
        return None
    return dict(rec=json.loads(p.read_text()), arrays=dict(np.load(q)))


def write_tables():
    rows, jit = [], []
    for p in sorted((Path(C.out) / "raw").glob("*.json")):
        js = json.loads(p.read_text())
        rows += js.get("timing", [])
        for r in js.get("rows", []) if js.get("item") == "jitter" else []:
            jit.append(dict(table=js["table"], feature=js["feature"], **r))
    pd.DataFrame(rows).to_csv(Path(C.out) / "timing.csv", index=False)
    pd.DataFrame(jit).to_csv(Path(C.out) / "jitter.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/P2-pilot-C02-P07")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tables", default="44977,31,37,44977p")
    ap.add_argument("--mem-metric", default="rss", choices=["rss", "uss"],
                    help="rss = working set (literal 2.5 GB cap; a single TabPFN-3.5 instance already shows 2.34 GB RSS, 1.4 GB USS); uss = private bytes")
    ap.add_argument("--rerun-k1", action="store_true", help="A1 documented-feature curves on folds 1-4 (K1 5-fold rerun)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cuda: GT1 GPU timing (parsed at import)")
    ap.add_argument("--items", default="", help="comma list: run only these fold-0 items (no gbdt_k3/fact/wide)")
    ap.add_argument("--one-item", action="store_true", help="run one pending item, then exit 4 (fresh process per item; PRP4-S12 fix)")
    a = ap.parse_args()
    C.one_item = a.one_item
    if a.smoke:
        C.smoke, C.probe, C.K = True, 20, 2
        if a.out == "runs/P2-pilot-C02-P07":
            a.out = "runs/P2-pilot-C02-P07-smoke"
    C.out = str(ROOT / a.out)
    C.mem_metric = a.mem_metric
    os.chdir(ROOT)
    (Path(C.out) / "raw").mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(NT)
    shas = verify_pins()
    (Path(C.out) / "pins_verified.json").write_text(json.dumps(shas, indent=1))
    import importlib.metadata as im
    (Path(C.out) / "env.json").write_text(json.dumps({p: im.version(p) for p in ["tabpfn", "tabicl", "lightgbm", "xgboost", "catboost", "interpret-core", "pygam", "pytabkit", "monotonenorm", "torch", "scikit-learn", "numpy", "pandas", "scipy"]}, indent=1))
    log("pins OK; out", C.out, "smoke", C.smoke)
    tabs = a.tables.split(",")
    if C.smoke:
        tabs = [t for t in tabs if t in ("37", "44977", "44977p")]
    cache = {}
    t_start = time.time()
    try:
        if a.rerun_k1:
            for t in tabs:
                for f in range(1, FOLDS):
                    run_item(t, "k1rerun", f, item_k1rerun, cache)
        else:
            main_tabs = [t for t in tabs if t != "44977p"]
            only = [x for x in a.items.split(",") if x]
            for t in main_tabs:
                for item, fn in (("tfm_grid", item_tfm_grid), ("jitter", item_jitter), ("a13", item_a13), ("native3", item_native3), ("nest", item_nest), ("deep", item_deep)):
                    if only and item not in only:
                        continue
                    run_item(t, item, 0, fn, cache)
            if only:
                tabs = [t for t in tabs if t != "44977p"]
                main_tabs = []
            nf = 1 if C.smoke else FOLDS
            for t in main_tabs:
                for f in range(nf):
                    run_item(t, "gbdt_k3", f, item_gbdt_k3, cache)
                    k3 = load_k3(t, f)
                    if k3 is not None:
                        run_item(t, "fact", f, item_fact, cache, k3)
            if "44977p" in tabs:
                run_item("44977p", "wide", 0, item_wide, cache)
    except OneItemDone:
        write_tables()
        log("one item done; exit 4 for a fresh process")
        sys.exit(4)
    except MemGuard as e:
        log("MEMORY GUARD: checkpointed, exiting cleanly:", e)
        write_tables()
        (Path(C.out) / "STATUS.txt").write_text(f"memguard exit {e}")
        sys.exit(3)
    write_tables()
    (Path(C.out) / "STATUS.txt").write_text(f"finished wall={time.time()-t_start:.0f}s errors={G.errors} peak_rss_gb={G.peak/2**30:.2f} peak_uss_gb={G.peak_uss/2**30:.2f}")
    log("finished", f"wall={time.time()-t_start:.0f}s errors={G.errors} peak_rss={G.peak/2**30:.2f}GB peak_uss={G.peak_uss/2**30:.2f}GB")
    sys.exit(2 if G.errors else 0)


if __name__ == "__main__":
    main()

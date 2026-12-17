"""Model glue of the C02 main study (plan s2, s2.1, s2.2, s10.3, s10.8). Self-contained: the fitting and search code that the P07 pilot
(analysis/revamp/pilots/p07_run.py) used is COPIED here (same protocol, same search spaces, same Sobol seed), so the frozen file set is
closed and the pilot script is not imported. Heavy libraries are imported inside functions only; no unit test imports them unless the test
fits a real model.

Module state (like the pilot's SEED/DEVICE globals) is set once per process with configure(). Memory guard: C02_USS_CAP_GB and
C02_FREE_MIN_GB environment variables (set by run_main.py per item, plan s10.6); a breach raises an exception with .kind 'cap' (MEMCAP,
recorded, never retried) or 'free' (clean exit 3).
"""
from __future__ import annotations

import gc
import hashlib
import os
import time

import numpy as np

for _k, _v in (("TABPFN_ALLOW_CPU_LARGE_DATASET", "1"), ("TABPFN_DISABLE_TELEMETRY", "1")):
    os.environ.setdefault(_k, _v)   # TabPFN CPU limit lifted for the 3,000-row cap (plan s2.1 pin note)
NT = int(os.environ.get("C02_THREADS", "8"))   # plan s10.4: CPU items at 8 threads
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, str(NT))

from constants import CLF_CLIP, INNER_CV_FOLDS, K_CONFIGS  # noqa: E402
from endpoints import loss as lossf  # noqa: E402  (price metric: RMSE / clipped log loss, never accuracy)

BS = 128   # TFM prediction batch (rows)

PINS = {   # pilot pins (plan s2 A1/A13; sha256 slots are filled in the freeze file)
    "tabpfn": ("C:/Users/Shlok/AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors",
               "ECE4D67EADFEA42EB0E610DF5189BEA60CB7F31073D81E9C7A019B76EACF0BE3"),
    "tabicl_clf": ("C:/Users/Shlok/.cache/huggingface/hub/models--jingang--TabICL/snapshots/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/"
                   "tabicl-classifier-v2-20260212.ckpt", "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"),
    "tabicl_reg": ("C:/Users/Shlok/.cache/huggingface/hub/models--jingang--TabICL/snapshots/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/"
                   "tabicl-regressor-v2-20260212.ckpt", "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"),
}


class S:
    seed = 0
    device = "cpu"
    fast = False   # smoke only: tiny epochs / rounds so every executor runs in seconds; never set in a confirmatory run
    peak_uss = 0


def configure(seed=None, device=None, fast=None):
    if seed is not None:
        S.seed = int(seed)
    if device is not None:
        S.device = device
    if fast is not None:
        S.fast = bool(fast)


class MemGuard(Exception):
    kind = "free"


def guard():
    """Plan s10.6: USS cap (CPU items 2.5 GB; teacher labelling 4 GB host cap) and free-RAM floor."""
    import psutil
    cap = float(os.environ.get("C02_USS_CAP_GB", "2.5")) * 1024 ** 3
    free_min = float(os.environ.get("C02_FREE_MIN_GB", "0.5")) * 1024 ** 3
    uss = psutil.Process().memory_full_info().uss
    free = psutil.virtual_memory().available
    S.peak_uss = max(S.peak_uss, uss)
    if uss > cap or free < free_min:
        e = MemGuard(f"uss={uss / 2 ** 30:.2f} GB free={free / 2 ** 30:.2f} GB")
        e.kind = "cap" if uss > cap else "free"
        raise e


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest().upper()


def verify_pins(keys=None):
    res = {}
    for k, (p, want) in PINS.items():
        if keys and k not in keys:
            continue
        got = sha256(p)
        res[k] = got
        if got != want.upper():
            raise RuntimeError(f"PIN MISMATCH {k}: {got} != {want}")
    return res


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t


# ------------------------------------------------------------------------------------------------------------------ TFMs
def tfm_predict(model, X, task):
    """Mean prediction (regression) or P(class 1) (classification), batched; works for TabPFN and TabICL."""
    out = []
    for i in range(0, len(X), BS):
        guard()
        xb = X[i:i + BS]
        out.append(model.predict_proba(xb)[:, 1] if task == "clf" else np.asarray(model.predict(xb)))
    return np.concatenate(out).astype(float)


def make_tabpfn(task, ne=2, rs=0):
    """TabPFN-3.5, pinned checkpoint. ne=None leaves the package default n_estimators (E6 'default'); the resolved value is read back from
    the fitted model attribute n_estimators_ by the caller."""
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    kw = dict(model_path=PINS["tabpfn"][0], device=S.device, random_state=rs, n_preprocessing_jobs=1)
    if ne is not None:
        kw["n_estimators"] = ne
    return (TabPFNClassifier if task == "clf" else TabPFNRegressor)(**kw)


def make_tabicl(task, ne=8, rs=0):
    from tabicl import TabICLClassifier, TabICLRegressor
    kw = dict(n_estimators=ne, model_path=PINS["tabicl_clf" if task == "clf" else "tabicl_reg"][0], allow_auto_download=False,
              device=S.device, random_state=rs, n_jobs=NT, verbose=False)
    return (TabICLClassifier if task == "clf" else TabICLRegressor)(**kw)


class StubTFM:
    """NOT a model of the study. A tiny in-context-style stand-in (kNN average plus a seeded wiggle) used by the unit tests and by the
    smoke driver's --stub-tfm switch to exercise the TFM executor code paths when no real TFM may be loaded (RAM). Results made with it
    are labelled STUB and never reported."""
    n_estimators_ = 1

    def __init__(self, task="reg", ne=2, rs=0):
        self.task, self.ne, self.rs = task, ne, rs

    def fit(self, X, y):
        from sklearn.neighbors import KNeighborsRegressor
        self.sc_ = (X.mean(0), np.where(X.std(0) == 0, 1, X.std(0)))
        self.m_ = KNeighborsRegressor(min(15, len(X))).fit((X - self.sc_[0]) / self.sc_[1], y)
        return self

    def _p(self, X):
        r = np.random.RandomState(self.rs)
        return self.m_.predict((X - self.sc_[0]) / self.sc_[1]) + 1e-3 * r.randn(len(X)) * 0

    def predict(self, X):
        return self._p(np.asarray(X, float))

    def predict_proba(self, X):
        p = np.clip(self._p(np.asarray(X, float)), 0.02, 0.98)
        return np.stack([1 - p, p], 1)


def use_stub_tfm():
    """Replace the TFM factories by StubTFM in this process (tests, smoke --stub-tfm)."""
    global make_tabpfn, make_tabicl
    make_tabpfn = lambda task, ne=2, rs=0: StubTFM(task, ne, rs)   # noqa: E731
    make_tabicl = lambda task, ne=8, rs=0: StubTFM(task, ne, rs)   # noqa: E731


# ------------------------------------------------------------------------------------------------------------------ GBDT (copied from p07_run)
def _lu(u, lo, hi):
    return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))


def space(family, constrained, K, seed=0):
    """Hand-written search spaces [NV] (TabArena spaces not installed; stated limitation, plan s10.3). Slot 0 = library defaults; the
    Sobol seed is 0 for every K, so the K = 64 configurations contain the K = 16 ones as a prefix (plan s10.16)."""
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
        p.update(n_jobs=NT, verbose=-1, random_state=S.seed)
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
        p.update(tree_method="hist", n_jobs=NT, random_state=S.seed)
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
    p.update(thread_count=NT, verbose=0, random_seed=S.seed, allow_writing_files=False)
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
    if info is not None:   # CatBoost's automatic learning rate depends on the iteration count: carry it to the refit
        info["learning_rate"] = float(m.get_all_params()["learning_rate"])
    if task == "clf":
        return (lambda X: m.predict_proba(X)[:, 1]), bi
    return (lambda X: m.predict(X)), bi


def _slots(family, mono, K):
    cfgs = space(family, bool(mono is not None and any(mono)), K)
    if len(cfgs) and mono is not None and any(mono) and family == "lgb":
        cfgs[0] = dict(monotone_constraints_method="basic", monotone_penalty=0.0)
    if len(cfgs) > 1:   # slot 1 = the same defaults under the search protocol (ES); the last Sobol draw is dropped so n_configs stays K
        cfgs = [cfgs[0], dict(cfgs[0])] + cfgs[1:-1]
    return cfgs


def search(family, task, Xf, yf, Xv, yv, mono, K, soft=False):
    """K configs, one fixed hold-out (Xv, yv raw), ES 50 (plan s10.3 students). Slot 0: defaults, no ES; slot 1: defaults under ES; rest Sobol."""
    t0 = time.perf_counter()
    cfgs = _slots(family, mono, K)
    ntree = 1000
    hl, fts, bis = [], [], []
    for i, c in enumerate(cfgs):
        guard()
        t = time.perf_counter()
        if i == 0:
            pf, bi = fit_gbdt(family, task, c, mono, Xf, yf, soft=soft)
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


def search_cv(family, task, X, y, mono, K, nfold=INNER_CV_FOLDS):
    """Plan s10.3 (K3-C3): rank the K slots by inner 5-fold CV on the outer-training rows; ES on an inner 10 % that is never scored; refit
    with the mean best iteration (slots 1..K-1), library defaults for slot 0."""
    from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
    t0 = time.perf_counter()
    cfgs = _slots(family, mono, K)
    kf = (StratifiedKFold if task == "clf" else KFold)(nfold, shuffle=True, random_state=S.seed)
    splits = []
    for a, b in kf.split(X, y if task == "clf" else None):
        a1, a2 = train_test_split(a, test_size=0.1, random_state=S.seed, stratify=y[a] if task == "clf" else None)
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


def inner_split(task, y, seed=None):
    """One fixed 80/20 inner hold-out of the outer-training rows (plan s2.1)."""
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=S.seed if seed is None else seed, stratify=y if task == "clf" else None)


def gbdt_fit_fns(family, task, mono, K=K_CONFIGS):
    """(fit_fn, fit_cal_fn, state): fit_fn = inner-CV search (K configs) on the training rows + refit; fit_cal_fn refits the SAME chosen
    configuration on other rows (A16 proper-train, plan s2 line 109). state['sel'] holds the last selection record."""
    state = {}

    def fit(Xtr, ytr):
        state["sel"] = search_cv(family, task, Xtr, ytr, mono, K)
        return refit(family, task, state["sel"], mono, Xtr, ytr)

    def fit_cal(Xp, yp):
        return refit(family, task, state["sel"], mono, Xp, yp)
    return fit, fit_cal, state


# ------------------------------------------------------------------------------------------------------------------ linear, kNN, constant
def fit_linear_signed(task, Xtr, ytr, mono, alpha=1e-3):
    """A10: ridge / L2 logistic with sign-constrained coefficients (bounds on standardized coefficients). Copied from p07_run."""
    from scipy.optimize import lsq_linear, minimize
    from engine import fill_nan, train_medians
    med = train_medians(Xtr)   # AM-11 (2026-11-24, OI-036; plan s5 line 185): training-fold median imputation; no-op on a NaN-free X
    Xtr = fill_nan(Xtr, med)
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
        return lambda X: ((fill_nan(np.asarray(X, float), med) - mu) / sd) @ w + ym

    def obj(th):
        w, b0 = th[:d], th[d]
        z = Z @ w + b0
        l = np.mean(np.logaddexp(0, z) - ytr * z) + 0.5 * alpha * np.sum(w ** 2)
        g = 1 / (1 + np.exp(-z)) - ytr
        return l, np.concatenate([Z.T @ g / len(Z) + alpha * w, [g.mean()]])
    r = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=list(zip(np.append(lb, -np.inf), np.append(ub, np.inf))))
    w, b0 = r.x[:d], r.x[d]
    return lambda X: 1 / (1 + np.exp(-(((fill_nan(np.asarray(X, float), med) - mu) / sd) @ w + b0)))


def fit_constant(task, ytr):
    """A20: training mean (regression) or training prior (classification)."""
    m = float(np.mean(ytr))
    return lambda X: np.full(len(X), m)


def fit_knn(task, Xtr, ytr, cfg):
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from engine import fill_nan, train_medians
    med = train_medians(Xtr)   # AM-11 (2026-11-24, OI-036; plan s5 line 185): training-fold median imputation; no-op on a NaN-free X
    Xtr = fill_nan(Xtr, med)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd == 0, 1, sd)
    k = int(max(1, min(cfg.get("k", 5), len(Xtr) - 1)))
    kw = dict(n_neighbors=k, weights=cfg.get("weights", "uniform"), p=cfg.get("p", 2), n_jobs=NT)
    m = (KNeighborsClassifier if task == "clf" else KNeighborsRegressor)(**kw).fit((Xtr - mu) / sd, ytr)
    if task == "clf":
        def pr(X):
            q = m.predict_proba((fill_nan(np.asarray(X, float), med) - mu) / sd)
            return q[:, list(m.classes_).index(1)] if 1 in m.classes_ else np.zeros(len(X))
        return pr
    return lambda X: m.predict((fill_nan(np.asarray(X, float), med) - mu) / sd)


def knn_space(K, n):
    from scipy.stats import qmc
    cfgs = [dict(k=5, weights="uniform", p=2)]
    if K > 1:
        for u in qmc.Sobol(3, scramble=True, seed=0).random(K - 1):
            cfgs.append(dict(k=int(round(np.exp(np.log(1) + u[0] * (np.log(max(2, min(100, n // 2))) - np.log(1))))) or 1,
                             weights=["uniform", "distance"][int(u[1] > 0.5)], p=[1, 2][int(u[2] > 0.5)]))
    return cfgs


# ------------------------------------------------------------------------------------------------------------------ generic hold-out search
def holdout_search(fit_cfg, cfgs, task, X, y):
    """K configs on one fixed 80/20 inner hold-out of the training rows (plan s2.1), selection by the price metric; refit on all rows.
    A config that fails scores +inf and is recorded. Returns (predict_fn, selection record)."""
    t0 = time.perf_counter()
    ia, ib = inner_split(task, y)
    hl, errs = [], {}
    for i, c in enumerate(cfgs):
        guard()
        try:
            pf = fit_cfg(c, X[ia], y[ia])
            hl.append(float(lossf(task, y[ib], pf(X[ib]))))
        except Exception as e:  # noqa: BLE001
            if getattr(e, "kind", None):
                raise
            hl.append(float("inf"))
            errs[i] = repr(e)[:200]
    if not np.isfinite(hl).any():
        raise RuntimeError(f"all {len(cfgs)} configs failed: {errs}")
    k = int(np.argmin(hl))
    pf = fit_cfg(cfgs[k], X, y)
    return pf, dict(best_k=k, cfg=cfgs[k], hold_losses=hl, n_configs=len(cfgs), errors=errs, search_s=time.perf_counter() - t0)


def sobol_cfgs(K, draw, dims):
    """Slot 0 = family defaults ({}), then K-1 Sobol draws mapped by draw(u)."""
    from scipy.stats import qmc
    cfgs = [{}]
    if K > 1:
        for u in qmc.Sobol(dims, scramble=True, seed=0).random(K - 1):
            cfgs.append(draw(u))
    return cfgs


# ------------------------------------------------------------------------------------------------------------------ EBM (A9u, A9, A9m)
def fit_ebm(task, cfg, mono, Xtr, ytr, monotonize_after=None):
    """interpret 0.7.8. mono: signs at fit (A9) or None (A9u). monotonize_after: signs applied with .monotonize(term, increasing) after
    fitting (A9m, isotonic per term; plan s2 table). No pairwise terms (interactions=0) on any arm [NV: the plan bars them on constrained
    features only; one setting for all arms keeps the A9 / A9u / A9m contrasts clean]."""
    from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
    kw = dict(cfg)
    kw.update(interactions=0, n_jobs=NT, random_state=S.seed)
    if S.fast:
        kw["max_rounds"] = 30
    if mono is not None and any(mono):
        kw["monotone_constraints"] = [int(v) for v in mono]
    m = (ExplainableBoostingClassifier if task == "clf" else ExplainableBoostingRegressor)(**kw)
    m.fit(Xtr, ytr)
    if monotonize_after is not None:
        for j, s in enumerate(monotonize_after):
            if s:
                m.monotonize(j, increasing=bool(s > 0))
    if task == "clf":
        return lambda X: m.predict_proba(np.asarray(X, float))[:, 1]
    return lambda X: m.predict(np.asarray(X, float))


def ebm_space(K):
    return sobol_cfgs(K, lambda u: dict(learning_rate=_lu(u[0], 0.005, 0.05), max_bins=int(2 ** (7 + int(u[1] * 3.99))),
                                       smoothing_rounds=int(u[2] * 200), min_samples_leaf=int(2 + u[3] * 18), outer_bags=[4, 8][int(u[4] > 0.5)]), 5)


# ------------------------------------------------------------------------------------------------------------------ pyGAM (A11d)
def gam_columns(d, mono, cap=30):
    """Columns used by the pyGAM arm: every constrained column plus the first others up to `cap` (pilot cap of 30 terms; for wider tables the
    constrained features are always kept, a stated limitation)."""
    cons = [j for j, s in enumerate(mono) if s]
    rest = [j for j in range(d) if j not in cons][:max(0, cap - len(cons))]
    return sorted(cons + rest)


def fit_gam(task, cfg, mono, cat, Xtr, ytr):
    from pygam import LinearGAM, LogisticGAM, f, s
    cols = gam_columns(Xtr.shape[1], mono)
    terms = None
    for j in cols:
        nu = len(np.unique(Xtr[:, j]))
        cj = "monotonic_inc" if mono[j] > 0 else ("monotonic_dec" if mono[j] < 0 else "none")
        if nu <= 5 and not mono[j]:
            tj = f(cols.index(j)) if nu > 2 else s(cols.index(j), n_splines=4, spline_order=1)
        else:
            tj = s(cols.index(j), n_splines=int(max(5, min(cfg.get("n_splines", 12), nu - 1))), lam=cfg.get("lam", 0.6), constraints=cj)
        terms = tj if terms is None else terms + tj
    g = (LogisticGAM if task == "clf" else LinearGAM)(terms, max_iter=30 if S.fast else 100).fit(Xtr[:, cols], ytr)
    if task == "clf":
        return lambda X: np.asarray(g.predict_proba(np.asarray(X, float)[:, cols]), float)
    return lambda X: np.asarray(g.predict(np.asarray(X, float)[:, cols]), float)


def gam_space(K):
    return sobol_cfgs(K, lambda u: dict(n_splines=int(6 + u[0] * 18), lam=_lu(u[1], 0.01, 100)), 2)


# ------------------------------------------------------------------------------------------------------------------ monotone nets (A11a, A11c)
def _net_cfg(cfg):
    return dict(lr=cfg.get("lr", 3e-3), width=int(cfg.get("width", 32)), depth=int(cfg.get("depth", 3)), wd=cfg.get("wd", 0.0))


def nets_space(K):
    """Author defaults plus K-1 draws over learning rate (log), width, depth and weight decay (log) (plan s2.1)."""
    return sobol_cfgs(K, lambda u: dict(lr=_lu(u[0], 1e-3, 1e-2), width=[16, 32, 64][min(2, int(u[1] * 3))], depth=[2, 3][int(u[2] > 0.5)],
                                        wd=_lu(u[3], 1e-6, 1e-2)), 4)


def _epochs(default):
    return 3 if S.fast else default


def fit_lipschitz(task, Xtr, ytr, mono, cfg=None, epochs=100, bs=256, sigma=1.0):
    """A11a: Lipschitz monotone network (monotonenorm 1.0.0). Architecture and training copied from p07_run (depth 3, width 32, GroupSort),
    with width, depth, learning rate and weight decay taken from cfg for the K-search."""
    import torch
    import torch.nn as nn
    import monotonenorm as mn
    c = _net_cfg(cfg or {})
    torch.manual_seed(S.seed)
    torch.set_num_threads(NT)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    ym, ys = (0.0, 1.0) if task == "clf" else (float(ytr.mean()), float(ytr.std()) or 1.0)
    Z = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Y = torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    d, w = Z.shape[1], c["width"]
    layers = [mn.direct_norm(nn.Linear(d, w), kind="one-inf"), mn.GroupSort(w // 2)]
    for _ in range(max(0, c["depth"] - 2)):
        layers += [mn.direct_norm(nn.Linear(w, w), kind="inf"), mn.GroupSort(w // 2)]
    layers += [mn.direct_norm(nn.Linear(w, 1), kind="inf")]
    model = mn.SigmaNet(nn.Sequential(*layers), sigma=sigma, monotone_constraints=list(mono))
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    lf = nn.BCEWithLogitsLoss() if task == "clf" else nn.MSELoss()
    for ep in range(_epochs(epochs)):
        perm = torch.randperm(len(Z))
        for i in range(0, len(Z), bs):
            ix = perm[i:i + bs]
            opt.zero_grad()
            lf(model(Z[ix]).squeeze(-1), Y[ix]).backward()
            opt.step()
        if ep % 10 == 0:
            guard()
    model.eval()

    def pred(X):
        with torch.no_grad():
            o = model(torch.tensor((np.asarray(X, float) - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy().astype(float)
        return 1 / (1 + np.exp(-o)) if task == "clf" else o * ys + ym
    return pred


def fit_monodense(task, Xtr, ytr, mono, cfg=None, epochs=100, bs=256):
    """A11c: monotone MLP, OWN REIMPLEMENTATION (plan s2 A11c: 'an own reimplementation of about 60 lines, stated deviation'; MonoDense,
    arXiv 2205.11775). First layer: weights of constrained inputs are sign_j * |W|, free inputs unconstrained; every later layer has
    non-negative weights (|W|); all activations are ReLU (non-decreasing). The output is then non-decreasing in every '+' feature and
    non-increasing in every '-' feature by construction. Not the published convex/concave/saturated activation mix."""
    import torch
    import torch.nn as nn
    c = _net_cfg(cfg or {})
    torch.manual_seed(S.seed)
    torch.set_num_threads(NT)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    ym, ys = (0.0, 1.0) if task == "clf" else (float(ytr.mean()), float(ytr.std()) or 1.0)
    Z = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Y = torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    d, w = Z.shape[1], c["width"]
    sg = torch.tensor([float(s) for s in mono], dtype=torch.float32)
    constrained = (sg != 0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(d, w)
            self.hidden = nn.ModuleList([nn.Linear(w, w) for _ in range(max(0, c["depth"] - 2))])
            self.out = nn.Linear(w, 1)

        def forward(self, x):
            W1 = torch.where(constrained[None, :], sg[None, :] * self.l1.weight.abs(), self.l1.weight)
            h = torch.relu(x @ W1.T + self.l1.bias)
            for L in self.hidden:
                h = torch.relu(h @ L.weight.abs().T + L.bias)
            return (h @ self.out.weight.abs().T + self.out.bias).squeeze(-1)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
    lf = nn.BCEWithLogitsLoss() if task == "clf" else nn.MSELoss()
    for ep in range(_epochs(epochs)):
        perm = torch.randperm(len(Z))
        for i in range(0, len(Z), bs):
            ix = perm[i:i + bs]
            opt.zero_grad()
            lf(net(Z[ix]), Y[ix]).backward()
            opt.step()
        if ep % 10 == 0:
            guard()
    net.eval()

    def pred(X):
        with torch.no_grad():
            o = net(torch.tensor((np.asarray(X, float) - mu) / sd, dtype=torch.float32)).numpy().astype(float)
        return 1 / (1 + np.exp(-o)) if task == "clf" else o * ys + ym
    return pred


# ------------------------------------------------------------------------------------------------------------------ RealMLP (A18)
def realmlp_space(K):
    return sobol_cfgs(K, lambda u: dict(lr=_lu(u[0], 0.01, 0.3), wd=float(u[1] * 0.05), p_drop=[0.0, 0.15, 0.3][min(2, int(u[2] * 3))],
                                        hidden_width=[128, 256, 512][min(2, int(u[3] * 3))], n_hidden_layers=[2, 3, 4][min(2, int(u[4] * 3))]), 5)


def fit_realmlp(task, cfg, Xtr, ytr):
    """A18: RealMLP-TD (pytabkit 1.8.0), CPU, one model (n_cv=1, n_refit=0), hyperparameters from cfg for the K-search."""
    import pandas as pd
    from pytabkit.models.sklearn.sklearn_interfaces import RealMLP_TD_Classifier, RealMLP_TD_Regressor
    kw = dict(cfg)
    if S.fast:
        kw["n_epochs"] = 3
    m = (RealMLP_TD_Classifier if task == "clf" else RealMLP_TD_Regressor)(device="cpu", random_state=S.seed, n_threads=NT, verbosity=0,
                                                                          n_cv=1, n_refit=0, **kw)
    cols = [f"f{i}" for i in range(Xtr.shape[1])]
    m.fit(pd.DataFrame(Xtr, columns=cols), ytr)

    def pr(X):
        df = pd.DataFrame(np.asarray(X, float), columns=cols)
        return np.asarray(m.predict_proba(df))[:, 1] if task == "clf" else np.asarray(m.predict(df)).reshape(-1)
    return pr


# ------------------------------------------------------------------------------------------------------------------ distillation helpers (copied from p07_run)
def gen_aug(Xs, idxs, M, catmask, seed):
    """kNN-conditional in-support generator: base row, one constrained feature replaced by a value of its 50 nearest neighbours."""
    from engine import knn_neighbors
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


def make_labels(teacher_fit, task, Xs, ys, idxs, catmask, aug_seed=5, aug=True):
    """Plan s2.2: real rows get out-of-fold teacher labels (5 inner folds, teacher context = 4/5 of the rows); the M = N augmentation rows are
    labelled by the mean of the five fold-teachers. teacher_fit(Xa, ya) -> predict(X). aug=False gives the no-augmentation ablation (E9).
    Returns (oof, aug_X, aug_labels, seconds); aug_X and aug_labels are empty arrays when aug is False."""
    from sklearn.model_selection import KFold, StratifiedKFold
    t0 = time.perf_counter()
    augX = gen_aug(Xs, idxs, len(Xs), catmask, aug_seed) if aug else np.zeros((0, Xs.shape[1]))
    kf = (StratifiedKFold if task == "clf" else KFold)(5, shuffle=True, random_state=S.seed)
    oof = np.zeros(len(Xs))
    asum = np.zeros(len(augX))
    for a, b in kf.split(Xs, ys if task == "clf" else None):
        guard()
        pf = teacher_fit(Xs[a], ys[a])
        oof[b] = pf(Xs[b])
        if aug:
            asum += pf(augX)
        gc.collect()
    return oof, augX, asum / 5.0, time.perf_counter() - t0


def softlabel_check(X, ysoft, mono):
    """Freeze check (ii) of plan s2.2: LightGBM cross_entropy accepts soft labels, outputs are probabilities, equals the binary objective
    on hard labels, and keeps monotone constraints."""
    import lightgbm as lgb
    out = {}
    try:
        m = lgb.LGBMRegressor(objective="cross_entropy", n_estimators=50, n_jobs=NT, verbose=-1, monotone_constraints=list(mono)).fit(X, ysoft)
        p = m.predict(X)
        out.update(soft_accepts=True, pred_min=float(p.min()), pred_max=float(p.max()), probabilities_in_01=bool(p.min() >= 0 and p.max() <= 1))
        yh = (ysoft > 0.5).astype(int)
        a = lgb.LGBMRegressor(objective="cross_entropy", n_estimators=50, n_jobs=NT, verbose=-1, random_state=0).fit(X, yh).predict(X)
        b = lgb.LGBMClassifier(n_estimators=50, n_jobs=NT, verbose=-1, random_state=0).fit(X, yh).predict_proba(X)[:, 1]
        out["hard_label_xent_vs_binary_max_abs_diff"] = float(np.abs(a - b).max())
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out

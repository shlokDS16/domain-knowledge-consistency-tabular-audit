"""C03 RuleCtx kill pilot (OI-020 plan, R-D08_topic.md). CPU only, 8 threads, development tables only.
One result file per (table, resample) in runs/P2-pilot-C03/<tag>/. Usage:
  .venv/Scripts/python.exe -I analysis/revamp/pilots/p06_c03_rulectx.py [--tables 31,37] [--resamples 10] [--tag main]
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
import argparse, json, time, warnings
import numpy as np, pandas as pd
import torch
torch.set_num_threads(8)
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss
import lightgbm as lgb
warnings.filterwarnings("ignore")

CKPT = "C:/Users/Shlok/AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors"
ALLOWED = [31, 37, 1067, 1487, 1489, 40983]
MS = [0, 10, 20, 40]
NTRAIN = 60
NTEST = 2000
EPS = 1e-6


def load(tid):
    d = pd.read_parquet(f"data/raw/openml/dataset_{tid}.pq")
    n0 = len(d)
    d = d.drop_duplicates().reset_index(drop=True)
    y = d.iloc[:, -1]
    X = d.iloc[:, :-1].copy()
    dropped = []
    for c in list(X.columns):
        if X[c].nunique() <= 1:
            dropped.append(c)
        elif str(X[c].dtype) != "category" and X[c].dtype.kind in "iu" and X[c].nunique() == len(X):
            dropped.append(c)
    X = X.drop(columns=dropped)
    for c in X.columns:
        X[c] = X[c].cat.codes.astype(float) if str(X[c].dtype) == "category" else X[c].astype(float)
    codes = y.cat.codes.values if str(y.dtype) == "category" else pd.factorize(y)[0]
    yv = codes.astype(int)
    # leakage sanity: a feature that determines the target exactly (each feature value maps to one class)
    leak = [c for c in X.columns if len(set(zip(X[c].values, yv))) == X[c].nunique()]
    return X.values, yv, dict(n_raw=n0, n_dup=n0 - len(d), dropped=dropped, n_class=int(len(np.unique(yv))),
                              n_feat=int(X.shape[1]), n=int(len(X)), leak_cols=leak,
                              minority=float(min(np.mean(yv == k) for k in np.unique(yv))))


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1]))


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def tabpfn_proba(Xtr, ytr, Xte, seed, bs=500):
    from tabpfn import TabPFNClassifier
    m = TabPFNClassifier(model_path=CKPT, device="cpu", random_state=seed, n_estimators=2, n_preprocessing_jobs=1)
    m.fit(Xtr, ytr)
    return np.concatenate([m.predict_proba(Xte[i:i + bs])[:, 1] for i in range(0, len(Xte), bs)])


def strat_sample(y, n, rng, minc=6):
    cls = np.unique(y)
    cnt = {k: max(minc, int(round(n * np.mean(y == k)))) for k in cls}
    big = max(cls, key=lambda k: cnt[k])
    cnt[big] = n - sum(v for k, v in cnt.items() if k != big)
    idx = []
    for k in cls:
        idx += list(rng.choice(np.where(y == k)[0], cnt[k], replace=False))
    return np.array(idx)


def leaf_counts(sizes, m):
    sizes = np.asarray(sizes, float)
    raw = m * sizes / sizes.sum()
    c = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - c))[: m - c.sum()]:
        c[j] += 1
    return c


def rule_rows(pool_X, pool_leaf, nleaf, m, rng):
    sizes = [int(np.sum(pool_leaf == l)) for l in range(nleaf)]
    cnt = leaf_counts(sizes, m)
    rows, leaves = [], []
    for l in range(nleaf):
        ids = np.where(pool_leaf == l)[0]
        if cnt[l] == 0 or len(ids) == 0:
            continue
        pick = rng.choice(ids, cnt[l], replace=len(ids) < cnt[l])
        rows.append(pool_X[pick]); leaves += [l] * int(cnt[l])
    return np.vstack(rows), np.array(leaves)


def gate_cv(Xr, yr, RX, RL, leaflab, seed):
    """5-fold CV log loss on the real rows for each m (fit on 4/5 real + m rule rows, score held-out fifth)."""
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xr, yr))
    res = {m: 0.0 for m in MS}
    oof0 = np.zeros(len(yr))
    for a, b in folds:
        for m in MS:
            if m == 0:
                Xa, ya = Xr[a], yr[a]
            else:
                Xa = np.vstack([RX[m], Xr[a]]); ya = np.concatenate([leaflab[RL[m]], yr[a]])
            p = tabpfn_proba(Xa, ya, Xr[b], seed)
            res[m] += ll(yr[b], p) * len(b)
            if m == 0:
                oof0[b] = p
    return {m: v / len(yr) for m, v in res.items()}, oof0, folds


def run_one(tid, r, X, y, out_path):
    t0 = time.time()
    seed = tid * 100 + r
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X)); half = len(idx) // 2
    E, W = idx[:half], idx[half:]
    msl = max(5, int(np.ceil(0.05 * len(E))))
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=msl, random_state=seed).fit(X[E], y[E])
    pool_X = X[E]
    raw_leaf = tree.apply(pool_X)
    leaf_ids = np.unique(raw_leaf); remap = {l: i for i, l in enumerate(leaf_ids)}
    pool_leaf = np.array([remap[l] for l in raw_leaf]); nleaf = len(leaf_ids)
    leaffreq = np.array([np.mean(y[E][pool_leaf == l]) for l in range(nleaf)])
    leaflab = (leaffreq >= 0.5).astype(int)  # majority class (ties to class 1)
    leafsize = [int(np.sum(pool_leaf == l)) for l in range(nleaf)]
    apply_leaf = lambda Z: np.array([remap[l] for l in tree.apply(Z)])
    ctx = W[strat_sample(y[W], NTRAIN, rng)]
    rest = np.setdiff1d(W, ctx)
    te = rng.choice(rest, min(NTEST, len(rest)), replace=False)
    Xr, yr, Xt, yt = X[ctx], y[ctx], X[te], y[te]
    RX, RL = {}, {}
    for m in MS[1:]:
        RX[m], RL[m] = rule_rows(pool_X, pool_leaf, nleaf, m, np.random.RandomState(seed + m))
    nflip = max(1, nleaf // 2)
    flip = np.random.RandomState(seed + 7).choice(nleaf, nflip, replace=False)
    leaflab_c = leaflab.copy(); leaflab_c[flip] = 1 - leaflab_c[flip]
    rec = dict(table=tid, r=r, n_leaves=nleaf, leaf_sizes=leafsize, leaf_labels=leaflab.tolist(), leaf_freq=leaffreq.tolist(),
               flipped=flip.tolist(), n_expert=len(E), n_work=len(W), n_test=len(te), test_pos_rate=float(yt.mean()),
               ctx_pos_rate=float(yr.mean()))
    arms = {}
    def put(name, p):
        arms[name] = dict(ll=ll(yt, p), auc=auc(yt, p))
    put("TRIV", np.full(len(yt), yr.mean()))
    lt = apply_leaf(Xt)
    pB2 = leaffreq[lt]
    put("B2", pB2)
    put("ORACLE_LABEL", np.where(leaflab[lt] == 1, 1 - EPS, EPS))
    pA0 = tabpfn_proba(Xr, yr, Xt, seed); put("A0", pA0)
    pA1 = {}
    for m in MS[1:]:
        Xa = np.vstack([RX[m], Xr]); ya = np.concatenate([leaflab[RL[m]], yr])
        pA1[m] = tabpfn_proba(Xa, ya, Xt, seed); put(f"A1_m{m}", pA1[m])
    cv, oof0, folds = gate_cv(Xr, yr, RX, RL, leaflab, seed)
    mstar = min(MS, key=lambda m: (cv[m], m))
    put("A1g", pA0 if mstar == 0 else pA1[mstar])
    rec["gate_cv"] = cv; rec["m_chosen"] = mstar
    oh = lambda Z: np.eye(nleaf)[apply_leaf(Z)]
    put("B1", tabpfn_proba(np.hstack([Xr, oh(Xr)]), yr, np.hstack([Xt, oh(Xt)]), seed))
    pB2_cv = leaffreq[apply_leaf(Xr)]
    ws = np.round(np.arange(0, 1.01, 0.1), 1)
    wl = [ll(yr, w_ * oof0 + (1 - w_) * pB2_cv) for w_ in ws]
    w = float(ws[int(np.argmin(wl))]); rec["b3_w"] = w
    put("B3", w * pA0 + (1 - w) * pB2)
    # B4: same pool rows as A1, labelled by A0's own argmax
    for m in MS[1:]:
        ya = np.concatenate([(tabpfn_proba(Xr, yr, RX[m], seed) > 0.5).astype(int), yr])
        put(f"B4_m{m}", tabpfn_proba(np.vstack([RX[m], Xr]), ya, Xt, seed))
    arms["B4"] = dict(arms[f"B4_m{mstar}"]) if mstar > 0 else dict(arms["A0"])
    lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, cv=5, max_iter=2000, scoring="neg_log_loss")).fit(Xr, yr)
    put("B5_lr", lr.predict_proba(Xt)[:, 1])
    rg = np.random.RandomState(seed); best, bp = np.inf, None
    for _ in range(8):
        p = dict(num_leaves=int(rg.choice([2, 4, 8])), learning_rate=float(rg.choice([0.03, 0.1])), n_estimators=int(rg.choice([30, 60, 120])),
                 min_child_samples=int(rg.choice([3, 5, 10])), reg_lambda=float(rg.choice([0.0, 1.0, 5.0])))
        sc = []
        for a, b in folds[:3]:
            mm = lgb.LGBMClassifier(**p, n_jobs=8, verbose=-1, random_state=seed).fit(Xr[a], yr[a])
            sc.append(ll(yr[b], mm.predict_proba(Xr[b])[:, 1]))
        if np.mean(sc) < best:
            best, bp = np.mean(sc), p
    put("B5_lgb", lgb.LGBMClassifier(**bp, n_jobs=8, verbose=-1, random_state=seed).fit(Xr, yr).predict_proba(Xt)[:, 1])
    # stress arm: corrupted leaf labels
    pC = {}
    for m in MS[1:]:
        Xa = np.vstack([RX[m], Xr]); ya = np.concatenate([leaflab_c[RL[m]], yr])
        pC[m] = tabpfn_proba(Xa, ya, Xt, seed); put(f"C1_m{m}", pC[m])
    cvc, _, _ = gate_cv(Xr, yr, RX, RL, leaflab_c, seed)
    mc = min(MS, key=lambda m: (cvc[m], m))
    put("C1g", pA0 if mc == 0 else pC[mc])
    rec["gate_cv_corrupt"] = cvc; rec["m_chosen_corrupt"] = mc
    rec["arms"] = arms; rec["time_s"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(rec, f)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=",".join(map(str, ALLOWED)))
    ap.add_argument("--resamples", type=int, default=10)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    out_dir = f"runs/P2-pilot-C03/{a.tag}"; os.makedirs(out_dir, exist_ok=True)
    tabs = [int(t) for t in a.tables.split(",")]
    assert all(t in ALLOWED for t in tabs)
    for tid in tabs:
        X, y, info = load(tid)
        with open(f"{out_dir}/info_{tid}.json", "w") as f:
            json.dump(info, f)
        for r in range(a.resamples):
            p = f"{out_dir}/t{tid}_r{r}.json"
            if os.path.exists(p):
                continue
            rec = run_one(tid, r, X, y, p)
            A = rec["arms"]
            print(tid, r, f"{rec['time_s']:.0f}s", "A0", round(A["A0"]["ll"], 4), "A1g", round(A["A1g"]["ll"], 4),
                  "m*", rec["m_chosen"], "B3", round(A["B3"]["ll"], 4), "C1g", round(A["C1g"]["ll"], 4), flush=True)

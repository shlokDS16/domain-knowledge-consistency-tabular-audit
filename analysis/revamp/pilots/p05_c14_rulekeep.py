"""P05 pilot for C14 RuleKeep. Design: research/revamp/topic/pilots/P05.md. CPU only. Run: .venv/Scripts/python.exe -I <this> [table ids]."""
import os, sys, json, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "16"); os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

ROOT = os.getcwd(); OUT = os.path.join(ROOT, "runs", "P2-pilot-C14"); os.makedirs(OUT, exist_ok=True)
TABLES = {31: ("class", "bin"), 37: ("class", "bin"), 1067: ("defects", "bin"), 1487: ("Class", "bin"), 1489: ("Class", "bin"),
          40983: ("class", "bin"), 44957: ("sound_pressure", "median"), 44959: ("strength", "median"), 44977: ("medianHouseValue", "median")}
SEEDS = [0, 1, 2, 3, 4]; NB = 16; CAP = 3000; BUDGET = 8; KMAX = 16
NJ = 16

def load(tid):
    tcol, kind = TABLES[tid]
    d = pd.read_parquet(os.path.join(ROOT, "data/raw/openml", f"dataset_{tid}.pq"))
    n0 = len(d)
    d = d.drop_duplicates().reset_index(drop=True); ndup = n0 - len(d)
    y = d[tcol]
    if kind == "median":
        y = (y.values > np.median(y.values)).astype(int)
    else:
        y = pd.Categorical(y).codes.astype(int)
    X = d.drop(columns=[tcol]).copy()
    drop = []
    for c in list(X.columns):
        if isinstance(X[c].dtype, pd.CategoricalDtype): X[c] = X[c].cat.codes.astype(float)
        else: X[c] = X[c].astype(float)
        if X[c].nunique() <= 1: drop.append(c)
        elif X[c].nunique() == len(X) and (X[c] % 1 == 0).all(): drop.append(c)
    X = X.drop(columns=drop)
    assert set(np.unique(y)) == {0, 1}, (tid, np.unique(y))
    return X.values, y, dict(n_raw=n0, n_dup_removed=ndup, dropped=drop, p=X.shape[1], pos_rate=float(y.mean()), cols=list(X.columns))

def leak_check(X, y, cols):
    from sklearn.metrics import roc_auc_score
    out = {}
    for j, c in enumerate(cols):
        try:
            a = roc_auc_score(y, X[:, j]); out[c] = float(max(a, 1 - a))
        except Exception: pass
    return out

# ---------- rule representation ----------
def tree_leaves(tree, maxleaf=None):
    t = tree.tree_; out = []
    def rec(node, conds):
        if t.children_left[node] == -1:
            v = t.value[node][0]; out.append((merge(conds), int(np.argmax(v)))); return
        f, th = int(t.feature[node]), int(np.floor(t.threshold[node]))
        rec(t.children_left[node], conds + [(f, "<=", th)])
        rec(t.children_right[node], conds + [(f, ">", th)])
    rec(0, []); return out

def merge(conds):
    best = {}
    for f, d, th in conds:
        k = (f, d)
        if k not in best: best[k] = th
        else: best[k] = min(best[k], th) if d == "<=" else max(best[k], th)
    return frozenset((f, d, th) for (f, d), th in best.items())

def mask(conds, Xb):
    m = np.ones(len(Xb), bool)
    for f, d, th in conds:
        m &= (Xb[:, f] <= th) if d == "<=" else (Xb[:, f] > th)
    return m

def predict_list(leaves, Xb, default=0, exceptions=()):
    p = np.full(len(Xb), default, int); done = np.zeros(len(Xb), bool)
    for conds, lab in exceptions[::-1]:  # latest exception has priority
        m = mask(conds, Xb) & ~done; p[m] = lab; done |= m
    for conds, lab in leaves:
        m = mask(conds, Xb) & ~done; p[m] = lab
    return p

def keyset(leaves): return {(c, l) for c, l in leaves}
def coarse(leaves): return {(frozenset((f, d, th // 2) for f, d, th in c), l) for c, l in leaves}
def churn(r0, rn, fn=keyset):
    a, b = fn(r0), fn(rn); return 1 - len(a & b) / max(len(a), 1)
def edits(r0, rn): return len(keyset(rn) - keyset(r0))

def cart(Xb, y, leaves, seed=0, depth=4):
    return DecisionTreeClassifier(max_depth=depth if leaves <= 16 else None, max_leaf_nodes=leaves, random_state=seed, min_samples_leaf=1).fit(Xb, y)

def thr_only(r0_tree, Xb, y):
    """Keep topology and features of R0 tree; re-optimise thresholds top-down by Gini; refit leaf labels."""
    t = r0_tree.tree_; leaves = []
    def gini(yy):
        if len(yy) == 0: return 0.0
        p = yy.mean(); return 2 * p * (1 - p)
    def rec(node, idx, conds):
        if t.children_left[node] == -1:
            lab = int(y[idx].mean() > 0.5) if len(idx) else int(np.argmax(t.value[node][0]))
            leaves.append((merge(conds), lab)); return
        f = int(t.feature[node]); xv = Xb[idx, f]; yy = y[idx]
        best, bt = None, int(np.floor(t.threshold[node]))
        for th in np.unique(xv)[:-1] if len(idx) else []:
            l = xv <= th; g = (l.sum() * gini(yy[l]) + (~l).sum() * gini(yy[~l]))
            if best is None or g < best: best, bt = g, int(th)
        l = xv <= bt
        rec(t.children_left[node], idx[l], conds + [(f, "<=", bt)])
        rec(t.children_right[node], idx[~l], conds + [(f, ">", bt)])
    rec(0, np.arange(len(Xb)), []); return leaves

def relabel_only(r0, Xb, y):
    out = []
    for c, l in r0:
        m = mask(c, Xb); out.append((c, int(y[m].mean() > 0.5) if m.any() else l))
    return out

def rulekeep(r0, Xb_pool, t_new, Xb_test, budget=KMAX, seed=0):
    cur = predict_list(r0, Xb_pool); exc = []; log = []; msl = max(5, int(0.005 * len(Xb_pool)))
    for it in range(budget):
        wrong = (cur != t_new).astype(int)
        if wrong.sum() == 0: break
        cands = []
        for depth in (2, 3):
            dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=msl, random_state=seed).fit(Xb_pool, wrong)
            tt = dt.tree_
            def rec(node, conds):
                if conds: cands.append(merge(conds))
                if tt.children_left[node] == -1: return
                f, th = int(tt.feature[node]), int(np.floor(tt.threshold[node]))
                rec(tt.children_left[node], conds + [(f, "<=", th)]); rec(tt.children_right[node], conds + [(f, ">", th)])
            rec(0, [])
        best = None
        for c in set(cands):
            m = mask(c, Xb_pool)
            if m.sum() == 0: continue
            lab = int(t_new[m].mean() > 0.5)
            gain = int((t_new[m] == lab).sum() - (cur[m] == t_new[m]).sum())
            if best is None or gain > best[0]: best = (gain, c, lab, int(m.sum()))
        if best is None or best[0] < 2: break
        gain, c, lab, mass = best; cur[mask(c, Xb_pool)] = lab; exc.append((c, lab))
        log.append(dict(k=it + 1, gain=gain, mass=mass, label=lab, n_cond=len(c)))
    return exc, log

def sirus_like(Xb, y_hard, seed, K=16, B=100):
    rng = np.random.RandomState(seed); cnt = {}
    for b in range(B):
        i = rng.randint(0, len(Xb), len(Xb))
        dt = DecisionTreeClassifier(max_depth=2, max_features="sqrt", random_state=int(rng.randint(1 << 30))).fit(Xb[i], y_hard[i])
        tt = dt.tree_
        def rec(node, conds):
            if conds:
                k = merge(conds); cnt[k] = cnt.get(k, 0) + 1
            if tt.children_left[node] == -1: return
            f, th = int(tt.feature[node]), int(np.floor(tt.threshold[node]))
            rec(tt.children_left[node], conds + [(f, "<=", th)]); rec(tt.children_right[node], conds + [(f, ">", th)])
        rec(0, [])
    top = [k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], str(sorted(kv[0]))))[:K]]
    return top

def sirus_fit(top, Xb, y_hard):
    Z = np.stack([mask(c, Xb) for c in top], 1).astype(float)
    if y_hard.min() == y_hard.max(): return None
    return LogisticRegression(C=1.0, max_iter=500).fit(Z, y_hard)

def sirus_pred(top, m, Xb): return m.predict(np.stack([mask(c, Xb) for c in top], 1).astype(float)) if m is not None else np.zeros(len(Xb), int)

def teacher(X, y, seed):
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=1.0,
                              random_state=seed, n_jobs=NJ, verbose=-1).fit(X, y)

def run_table(tid):
    fn = os.path.join(OUT, f"table_{tid}.json")
    if os.path.exists(fn): return json.load(open(fn))
    t0 = time.time(); X, y, info = load(tid)
    leak = leak_check(X, y, info["cols"])
    rows = []; parity = []
    for seed in SEEDS:
        rng = np.random.RandomState(1000 * seed + 7)
        idx = np.arange(len(y))
        if len(idx) > CAP: idx, _ = train_test_split(idx, train_size=CAP, stratify=y, random_state=seed)
        Xs, ys = X[idx], y[idx]
        ip, it = train_test_split(np.arange(len(ys)), test_size=0.3, stratify=ys, random_state=seed)
        Xp, yp, Xt, yt = Xs[ip], ys[ip], Xs[it], ys[it]
        # bins from pool quantiles
        edges = [np.unique(np.quantile(Xp[:, j], np.linspace(0, 1, NB + 1)[1:-1])) for j in range(Xp.shape[1])]
        binz = lambda M: np.stack([np.searchsorted(edges[j], M[:, j], side="left") for j in range(M.shape[1])], 1)
        Bp, Bt = binz(Xp), binz(Xt)
        perm = rng.permutation(len(yp)); half = len(yp) // 2; A, Bh = perm[:half], perm[half:]
        t_old = teacher(Xp[A], yp[A], seed)
        scen = {"S1": perm, "S2": perm[:int(0.75 * len(yp))], "N": Bh}
        old_pool, old_test = t_old.predict(Xp), t_old.predict(Xt)
        r0_tree = cart(Bp, old_pool, 16, seed); r0 = tree_leaves(r0_tree)
        sir_top0 = sirus_like(Bp, old_pool, seed); sir_m0 = sirus_fit(sir_top0, Bp, old_pool)
        if seed == 0:  # (a) parity on this table: majority, logistic, default LGBM, tuned LGBM, fixed teacher at 100% pool; test accuracy
            tn = teacher(Xp, yp, seed); rs = np.random.RandomState(seed); best = (-1, None)
            skf = StratifiedKFold(3, shuffle=True, random_state=seed)
            for _ in range(20):
                prm = dict(num_leaves=int(rs.choice([4, 7, 15, 31])), learning_rate=float(rs.choice([0.02, 0.05, 0.1])), n_estimators=int(rs.choice([100, 200, 400])),
                           min_child_samples=int(rs.choice([5, 10, 20, 40])), colsample_bytree=float(rs.choice([0.6, 0.8, 1.0])), subsample=0.8, subsample_freq=1)
                sc = cross_val_score(lgb.LGBMClassifier(random_state=seed, n_jobs=NJ, verbose=-1, **prm), Xp, yp, cv=skf).mean()
                if sc > best[0]: best = (sc, prm)
            tuned = lgb.LGBMClassifier(random_state=seed, n_jobs=NJ, verbose=-1, **best[1]).fit(Xp, yp)
            dflt = lgb.LGBMClassifier(random_state=seed, n_jobs=NJ, verbose=-1).fit(Xp, yp)
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Xp, yp)
            maj = int(yp.mean() > 0.5)
            parity = dict(majority=float((yt == maj).mean()), logistic=float(lr.score(Xt, yt)), lgbm_default=float(dflt.score(Xt, yt)),
                          lgbm_tuned=float(tuned.score(Xt, yt)), teacher_fixed_100=float(tn.score(Xt, yt)),
                          teacher_old_50=float(t_old.score(Xt, yt)))
        for sc_name, sub in scen.items():
            t_new = teacher(Xp[sub], yp[sub], seed + 100)
            new_pool, new_test = t_new.predict(Xp), t_new.predict(Xt)
            flip_test = float((old_test != new_test).mean()); flip_pool = float((old_pool != new_pool).mean())
            agr = lambda pr: float((pr == new_test).mean())
            res = dict(table=tid, seed=seed, scen=sc_name, n_pool=len(yp), n_test=len(yt), flip_test=flip_test, flip_pool=flip_pool,
                       r0_rules=len(r0), r0_agree_old=float((predict_list(r0, Bt) == old_test).mean()))
            res["keep_agree"] = agr(predict_list(r0, Bt))
            r16 = tree_leaves(cart(Bp, new_pool, 16, seed)); r24 = tree_leaves(cart(Bp, new_pool, 24, seed))
            tho = thr_only(r0_tree, Bp, new_pool); rel = relabel_only(r0, Bp, new_pool)
            for nm, rl in (("redistil16", r16), ("redistil24", r24), ("thronly", tho), ("relabel", rel)):
                res[nm + "_agree"] = agr(predict_list(rl, Bt)); res[nm + "_churn"] = churn(r0, rl); res[nm + "_churn8"] = churn(r0, rl, coarse)
                res[nm + "_edits"] = edits(r0, rl); res[nm + "_rules"] = len(rl)
            exc, log = rulekeep(r0, Bp, new_pool, Bt, KMAX, seed)
            for k in (2, 4, 8, 16):
                res[f"rk{k}_agree"] = agr(predict_list(r0, Bt, exceptions=exc[:k])); res[f"rk{k}_edits"] = min(k, len(exc))
            res["rk_log"] = log
            # first k reaching within 1 point of redistil16 on test
            tgt = res["redistil16_agree"] - 0.01; kk = None
            for k in range(0, len(exc) + 1):
                if agr(predict_list(r0, Bt, exceptions=exc[:k])) >= tgt: kk = k; break
            res["rk_k_to_within1"] = kk
            # SIRUS-like
            top1 = sirus_like(Bp, new_pool, seed); m1 = sirus_fit(top1, Bp, new_pool)
            res["sirus_agree"] = agr(sirus_pred(top1, m1, Bt)); res["sirus_keep_agree"] = agr(sirus_pred(sir_top0, sir_m0, Bt))
            res["sirus_churn"] = 1 - len(set(sir_top0) & set(top1)) / len(sir_top0)
            rows.append(res)
    out = dict(table=tid, info={k: v for k, v in info.items() if k != "cols"}, leak_max_single_auc=max(leak.values()) if leak else None,
               parity=parity, rows=rows, secs=time.time() - t0)
    json.dump(out, open(fn, "w"))
    return out

if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or list(TABLES)
    for tid in ids:
        r = run_table(tid); print(tid, "done", round(r["secs"], 1), "s", flush=True)

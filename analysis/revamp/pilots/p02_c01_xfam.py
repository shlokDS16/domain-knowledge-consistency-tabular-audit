"""P2 pilot C01 XFAM-Defer. CPU only. One result file per (table, seed).
Run from project root: python analysis/revamp/pilots/p02_c01_xfam.py [--smoke] [--tables 31,37] [--seeds 0,1,2]"""
import os, sys, json, time, argparse, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "10"; os.environ["MKL_NUM_THREADS"] = "10"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
import gc
import lightgbm as lgb, xgboost as xgb
import torch; torch.set_num_threads(10)
from tabpfn import TabPFNClassifier

ROOT = os.getcwd(); OUT = os.path.join(ROOT, "runs", "P2-pilot-C01")
W = "C:/Users/Shlok/AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors"
CAP = 3000; NJ = 10


def load(tid):
    d = pd.read_parquet(f"data/raw/openml/dataset_{tid}.pq")
    n0 = len(d)
    y = d.iloc[:, -1].astype(str); X = d.iloc[:, :-1].copy()
    dup = pd.concat([X.astype(str), y], axis=1).duplicated().values
    X, y = X[~dup], y[~dup]
    drop = []
    for c in X.columns:
        nu = X[c].nunique(dropna=False)
        if nu <= 1 or (nu == len(X) and not pd.api.types.is_float_dtype(X[c])):
            drop.append(c)
    X = X.drop(columns=drop)
    cat = [i for i, c in enumerate(X.columns) if str(X[c].dtype) in ("category", "object", "bool")]
    Xo = X.copy()
    for i in cat:
        Xo.iloc[:, i] = pd.Categorical(Xo.iloc[:, i]).codes
    Xo = Xo.astype(float).values
    yc = pd.Categorical(y).codes
    best = 0.0
    for j in range(Xo.shape[1]):
        col = np.nan_to_num(Xo[:, j], nan=-1)
        if len(np.unique(col)) < 2:
            continue
        for k in np.unique(yc):
            a = roc_auc_score(yc == k, col); best = max(best, a, 1 - a)
    meta = dict(table=tid, n_raw=n0, n_dedup=int(len(X)), dups_removed=int(dup.sum()), dropped_cols=drop,
                p=int(Xo.shape[1]), classes=int(len(np.unique(yc))), max_single_feature_auc=float(best),
                majority_rate=float(np.bincount(yc).max() / len(yc)))
    return Xo, yc, cat, meta


def tv(a, b): return 0.5 * np.abs(a - b).sum(1)
def ent(p): return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
def bpred(m, X, bs=400):
    return np.vstack([m.predict_proba(X[i:i + bs]) for i in range(0, len(X), bs)])


def pad(p, classes, K):
    o = np.zeros((len(p), K)); o[:, classes] = p; return o


def fit_lgb(Xtr, ytr, cat, seed):
    K = int(ytr.max() + 1); rng = np.random.RandomState(seed)
    obj = dict(objective="multiclass", num_class=K) if K > 2 else dict(objective="binary")
    base = dict(n_jobs=NJ, verbose=-1, random_state=seed, **obj)
    best, bl = None, 1e9
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    for _ in range(20):
        prm = dict(num_leaves=int(rng.choice([4, 8, 16, 31, 63])), learning_rate=float(10 ** rng.uniform(-2, -0.7)),
                   n_estimators=int(rng.choice([100, 200, 400])), min_child_samples=int(rng.choice([5, 10, 20, 40])),
                   subsample=float(rng.uniform(0.6, 1)), subsample_freq=1, colsample_bytree=float(rng.uniform(0.5, 1)),
                   reg_lambda=float(10 ** rng.uniform(-2, 1)))
        ls = []
        for a, b in skf.split(Xtr, ytr):
            m = lgb.LGBMClassifier(**base, **prm).fit(Xtr[a], ytr[a], categorical_feature=cat or "auto")
            ls.append(log_loss(ytr[b], np.clip(pad(m.predict_proba(Xtr[b]), m.classes_, K), 1e-9, 1), labels=list(range(K))))
        if np.mean(ls) < bl:
            bl, best = np.mean(ls), prm
    return best, base


def run_fold(Xtr, ytr, Xte, cat, seed):
    K = int(ytr.max() + 1)
    t = {}
    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 100)
    a, b = next(skf.split(Xtr, ytr))
    t0 = time.time(); prm, base = fit_lgb(Xtr, ytr, cat, seed); t["lgb_tune"] = time.time() - t0

    def mk_tab():
        return TabPFNClassifier(device="cpu", random_state=seed, model_path=W,
                                categorical_features_indices=cat or None, n_preprocessing_jobs=1, fit_mode="low_memory", memory_saving_mode=True)
    t0 = time.time()
    mt = mk_tab().fit(Xtr[a], ytr[a]); pin_t = pad(bpred(mt, Xtr[b]), mt.classes_, K); del mt; gc.collect()
    ml = lgb.LGBMClassifier(**base, **prm).fit(Xtr[a], ytr[a], categorical_feature=cat or "auto")
    pin_l = pad(ml.predict_proba(Xtr[b]), ml.classes_, K)
    ll_t = log_loss(ytr[b], np.clip(pin_t, 1e-9, 1), labels=list(range(K)))
    ll_l = log_loss(ytr[b], np.clip(pin_l, 1e-9, 1), labels=list(range(K)))
    t["inner"] = time.time() - t0
    t0 = time.time()
    mt = mk_tab().fit(Xtr, ytr); P_t = pad(bpred(mt, Xte), mt.classes_, K); del mt; gc.collect(); t["tabpfn"] = time.time() - t0
    t0 = time.time()
    m = lgb.LGBMClassifier(**base, **prm).fit(Xtr, ytr, categorical_feature=cat or "auto")
    P_l = pad(m.predict_proba(Xte), m.classes_, K)
    sf = []
    for s in range(5):  # same-family control: 5 LightGBM models, different seeds, bagging and feature subsampling
        pr = dict(prm); pr["subsample"] = 0.8; pr["subsample_freq"] = 1; pr["colsample_bytree"] = 0.8
        bb = dict(base); bb["random_state"] = 1000 + s
        mm = lgb.LGBMClassifier(**bb, **pr).fit(Xtr, ytr, categorical_feature=cat or "auto")
        sf.append(pad(mm.predict_proba(Xte), mm.classes_, K))
    sp = np.mean([tv(sf[i], sf[j]) for i in range(5) for j in range(i + 1, 5)], axis=0)
    t["lgb_all"] = time.time() - t0
    t0 = time.time()
    mx = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=NJ, random_state=seed, verbosity=0).fit(Xtr, ytr)
    P_x = pad(mx.predict_proba(Xte), mx.classes_, K)
    ncat = {i: int(Xtr[:, i].max()) + 1 for i in cat}

    def oh(X):
        X = np.nan_to_num(X, nan=0.0)
        parts = [X[:, [i for i in range(X.shape[1]) if i not in cat]]]
        for i in cat:
            parts.append(np.eye(ncat[i] + 1)[np.clip(X[:, i].astype(int), -1, ncat[i] - 1) + 1])
        return np.hstack(parts)
    Ztr, Zte = oh(Xtr), oh(Xte); s2 = StandardScaler().fit(Ztr)
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(s2.transform(Ztr), ytr)
    P_r = pad(lr.predict_proba(s2.transform(Zte)), lr.classes_, K)
    t["xgb_lr"] = time.time() - t0
    return dict(T=P_t, L=P_l, X=P_x, R=P_r, spread=sp, decider_best="T" if ll_t <= ll_l else "L",
                ll_in_t=float(ll_t), ll_in_l=float(ll_l), times=t)


def aurc(unc, err, rng):
    o = np.lexsort((rng.rand(len(unc)), unc)); e = err[o]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def acc_at(unc, err, rng, cov=0.8):
    o = np.lexsort((rng.rand(len(unc)), unc)); k = int(np.ceil(cov * len(unc)))
    return float(1 - err[o][:k].mean())


def scores_for(P):
    T, L = P["T"], P["L"]
    mT, mL = T.max(1), L.max(1); D = tv(T, L); avg = (T + L) / 2
    # XFAM gate fixed ex ante: D * (1 - min(maxprob_T, maxprob_L))
    return {"msp_T": 1 - mT, "msp_L": 1 - mL, "ent_T": ent(T), "ent_L": ent(L), "msp_X": 1 - P["X"].max(1),
            "msp_R": 1 - P["R"].max(1), "spread_sf": P["spread"], "D_tv": D, "minconf": 1 - np.minimum(mT, mL),
            "xfam": D * (1 - np.minimum(mT, mL)), "ens_msp": 1 - avg.max(1), "ens_ent": ent(avg)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--tables", default="31,37,1067,1487,1489,40983,46941,46963")
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "per_table_seed"), exist_ok=True)
    for tid in [int(x) for x in a.tables.split(",")]:
        Xo, yc, cat, meta = load(tid)
        if a.smoke:
            idx = np.random.RandomState(0).choice(len(yc), size=min(len(yc), 400), replace=False)
            Xo, yc = Xo[idx], yc[idx]; meta["smoke_n"] = int(len(yc))
        json.dump(meta, open(os.path.join(OUT, f"{'smoke_' if a.smoke else ''}meta_{tid}.json"), "w"), indent=1)
        for seed in [int(x) for x in a.seeds.split(",")]:
            fn = os.path.join(OUT, "per_table_seed", f"{'smoke_' if a.smoke else ''}t{tid}_s{seed}.json")
            if os.path.exists(fn):
                print("skip", fn); continue
            t0 = time.time(); n = len(yc); K = int(yc.max() + 1)
            P = {k: np.zeros((n, K)) for k in "TLXR"}; sp = np.zeros(n); dec = np.empty(n, dtype="<U1"); fold_t = []
            skf = StratifiedKFold(a.folds, shuffle=True, random_state=seed); rs = np.random.RandomState(seed)
            for f, (tr, te) in enumerate(skf.split(Xo, yc)):
                if len(tr) > CAP:  # stratified subsample of training rows, same rows for all learners
                    tr = np.concatenate([rs.choice(tr[yc[tr] == k], max(1, int(round(CAP * np.mean(yc[tr] == k)))), replace=False)
                                         for k in np.unique(yc[tr])])
                r = run_fold(Xo[tr], yc[tr], Xo[te], cat, seed)
                for k in "TLXR": P[k][te] = r[k]
                sp[te] = r["spread"]; dec[te] = r["decider_best"]
                fold_t.append(r["times"] | {"ll_in_t": r["ll_in_t"], "ll_in_l": r["ll_in_l"], "dec": r["decider_best"]})
                print(tid, seed, f, {k: round(v, 1) for k, v in r["times"].items()}, flush=True)
            P["spread"] = sp
            S = scores_for(P); S["random"] = rs.rand(n)
            out = dict(table=tid, seed=seed, n=n, wall_s=time.time() - t0, fold_times=fold_t, decider_best_share_T=float((dec == "T").mean()))
            out["acc"] = {k: float((P[k].argmax(1) == yc).mean()) for k in "TLXR"}
            try:
                out["auc"] = {k: float(roc_auc_score(yc, P[k][:, 1])) if K == 2 else float(roc_auc_score(yc, P[k], multi_class="ovr")) for k in "TLXR"}
            except Exception as e:
                out["auc"] = {"err": str(e)}
            out["logloss"] = {k: float(log_loss(yc, np.clip(P[k], 1e-9, 1), labels=list(range(K)))) for k in "TLXR"}
            deciders = {"T": P["T"].argmax(1), "L": P["L"].argmax(1), "best": np.where(dec == "T", P["T"].argmax(1), P["L"].argmax(1))}
            res = {}
            for dn, pr in deciders.items():
                err = (pr != yc).astype(float)
                o = {"acc_full": float(1 - err.mean()), "oracle_aurc": aurc(err, err, np.random.RandomState(1))}
                msp_d = S["msp_T"] if dn == "T" else S["msp_L"] if dn == "L" else np.where(dec == "T", S["msp_T"], S["msp_L"])
                ent_d = S["ent_T"] if dn == "T" else S["ent_L"] if dn == "L" else np.where(dec == "T", S["ent_T"], S["ent_L"])
                cand = dict(S); cand["msp_dec"] = msp_d; cand["ent_dec"] = ent_d
                o["aurc"], o["acc80"], o["rho"] = {}, {}, {}
                for sn, v in cand.items():
                    o["aurc"][sn] = aurc(v, err, np.random.RandomState(1)); o["acc80"][sn] = acc_at(v, err, np.random.RandomState(1))
                    o["rho"][sn] = float(spearmanr(v, err)[0]) if np.std(v) > 0 else 0.0
                res[dn] = o
            out["deciders"] = res
            json.dump(out, open(fn, "w"), indent=1, default=float)
            print("DONE", tid, seed, round(out["wall_s"], 1), flush=True)


if __name__ == "__main__":
    main()

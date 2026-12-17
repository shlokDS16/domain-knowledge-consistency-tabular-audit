"""P04 pilot for C09 NoiseMarg. CPU only.
Run: .venv/Scripts/python.exe -I analysis/revamp/pilots/p04_c09_noisemarg.py [--tables 31,37] [--smoke]
One result JSON per table in runs/P2-pilot-C09/; resumable."""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "16"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.special import ndtr, expit
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

OUT = "runs/P2-pilot-C09"; NJ = 16
SCALES = [0.25, 0.5]; MULTS = np.array([0.5, 1.0, 2.0]); NREP = 3; NMC = 50
CLS = [31, 37, 1067, 1487, 1489, 40983]; REG = [44957, 44959]
P = dict(n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=10,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=NJ)


def load(tid):
    d = pd.read_parquet(f"data/raw/openml/dataset_{tid}.pq")
    task = "cls" if tid in CLS else "reg"
    n0 = len(d)
    d = d.drop_duplicates().reset_index(drop=True)          # dedupe before any split
    n_dup = n0 - len(d)
    y = d.iloc[:, -1]; X = d.iloc[:, :-1].copy()
    y = pd.Series(pd.factorize(y.astype(str), sort=True)[0]) if task == "cls" else y.astype(float)
    dropped = []
    for c in list(X.columns):
        if X[c].nunique() <= 1:
            X = X.drop(columns=c); dropped.append((c, "const"))
        elif X[c].nunique() == len(X) and str(X[c].dtype).startswith(("int", "uint")):
            X = X.drop(columns=c); dropped.append((c, "id"))
    if len(X) > 3000:
        rs = np.random.RandomState(0)
        if task == "reg":
            idx = rs.choice(len(X), 3000, replace=False)
        else:
            idx = np.concatenate([rs.choice(np.where(y.values == k)[0], int(round(3000 * (y.values == k).mean())), replace=False)
                                  for k in np.unique(y)])
        idx = np.sort(idx); X = X.iloc[idx].reset_index(drop=True); y = y.iloc[idx].reset_index(drop=True)
    num, cat = [], []
    for c in X.columns:
        if str(X[c].dtype) == "bool":
            X[c] = X[c].astype(np.uint8)
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            cat.append(c)
        else:
            X[c] = X[c].astype(float)
            (num if X[c].nunique() > 10 else cat).append(c)      # noisy = continuous-like numeric only
    Xc = X.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            Xc[c] = X[c].cat.codes.astype(float)
    parts = [Xc[num]]
    for c in cat:
        parts.append(pd.get_dummies(X[c].astype(str), prefix=c).astype(float) if isinstance(X[c].dtype, pd.CategoricalDtype) else Xc[[c]])
    Xl = pd.concat(parts, axis=1)
    leak = 0.0
    for c in Xc.columns:
        v = Xc[c].fillna(Xc[c].median()).values
        if task == "reg":
            leak = max(leak, abs(np.corrcoef(v, y.values)[0, 1]))
        else:
            leak = max(leak, abs(roc_auc_score(y.values, v) - 0.5) * 2)
    info = dict(dropped=dropped, nan=int(Xc.isna().sum().sum()), max_single_feature_leak=float(leak), n=len(Xc), p=Xc.shape[1],
                p_noisy=len(num), n_cat_or_discrete=len(cat), n_dup_removed=n_dup, noisy_cols=[Xc.columns[j] for j in [Xc.columns.get_loc(c) for c in num]])
    return Xc, Xl, y.values, task, [Xc.columns.get_loc(c) for c in num], info


# ---- exact marginalisation through the model dump ----
def build_entries(booster):
    feats, los, his, leafid, leafval = [], [], [], [], []
    cnt = [0]

    def rec(node, bounds):
        if "leaf_value" in node:
            if not bounds:
                feats.append(0); los.append(-np.inf); his.append(np.inf); leafid.append(cnt[0])
            for f, (lo, hi) in bounds.items():
                feats.append(f); los.append(lo); his.append(hi); leafid.append(cnt[0])
            leafval.append(node["leaf_value"]); cnt[0] += 1
            return
        assert node["decision_type"] == "<="
        f, t = node["split_feature"], node["threshold"]
        lo, hi = bounds.get(f, (-np.inf, np.inf))
        b1 = dict(bounds); b1[f] = (lo, min(hi, t)); rec(node["left_child"], b1)
        b2 = dict(bounds); b2[f] = (max(lo, t), hi); rec(node["right_child"], b2)

    for t in booster.dump_model()["tree_info"]:
        rec(t["tree_structure"], {})
    leafid = np.array(leafid)
    starts = np.r_[0, np.where(np.diff(leafid) != 0)[0] + 1]
    return dict(f=np.array(feats), lo=np.array(los), hi=np.array(his), starts=starts, val=np.array(leafval))


def marginal_raw(E, MU, SD, chunk=100):
    """Exact expected raw score under independent x_j ~ N(MU_ij, SD_ij^2). Leaf probability is the product over features of
    P(x_j in leaf interval), exact even when a feature repeats on a path. SD=0 -> point mass with the '<=' rule."""
    out = np.empty(len(MU))
    for a in range(0, len(MU), chunk):
        mu = MU[a:a + chunk][:, E["f"]]; sd = SD[a:a + chunk][:, E["f"]]
        with np.errstate(divide="ignore", invalid="ignore"):
            pr = ndtr((E["hi"] - mu) / sd) - ndtr((E["lo"] - mu) / sd)
        pt = ((mu <= E["hi"]) & (mu > E["lo"])).astype(float)
        pr = np.where(sd > 0, pr, pt)
        lp = np.add.reduceat(np.log(np.clip(pr, 1e-300, None)), E["starts"], axis=1)
        out[a:a + chunk] = (np.exp(lp) * E["val"]).sum(1)
    return out


def loss(task, y, r):
    if task == "cls":
        p = np.clip(expit(r), 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(np.sqrt(np.mean((y - r) ** 2)))


def fit_lgb(task, X, y, seed, params=None):
    p = dict(P, random_state=seed); p.update(params or {})
    return (lgb.LGBMClassifier if task == "cls" else lgb.LGBMRegressor)(**p).fit(X, y)


def raw_pred(task, m, X):
    return m.predict(X, raw_score=True) if task == "cls" else m.predict(X)


def run_table(tid, smoke=False):
    t0 = time.time()
    Xc, Xl, y, task, noisy, info = load(tid)
    if smoke:
        k = 300; Xc, Xl, y = Xc.iloc[:k], Xl.iloc[:k], y[:k]
    X = Xc.values; n, p = X.shape
    cols = list(Xl.columns)
    folds = (StratifiedKFold if task == "cls" else KFold)(3, shuffle=True, random_state=0)
    recs, chk = [], []; times = dict(A=0.0, B=0.0, C=0.0, D=0.0)
    for fi, (tr, te) in enumerate(folds.split(X, y)):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        mean = Xtr.mean(0); sdj = Xtr.std(0); var = sdj ** 2
        mA = fit_lgb(task, Xtr, ytr, 0); mA2 = fit_lgb(task, Xtr, ytr, 1)
        E = build_entries(mA.booster_)
        L_clean = loss(task, yte, raw_pred(task, mA, Xte)); L_clean2 = loss(task, yte, raw_pred(task, mA2, Xte))
        d0 = float(np.max(np.abs(marginal_raw(E, Xte, np.zeros_like(Xte)) - raw_pred(task, mA, Xte))))
        Xl_tr, Xl_te = Xl.values[tr], Xl.values[te]; sc = StandardScaler().fit(Xl_tr)
        if task == "cls":
            lin = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xl_tr), ytr)
            pr0 = np.clip(ytr.mean(), 1e-6, 1 - 1e-6); triv = loss(task, yte, np.full(len(yte), np.log(pr0 / (1 - pr0))))
            lin_raw = lambda M: lin.decision_function(sc.transform(M))
        else:
            lin = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(sc.transform(Xl_tr), ytr)
            triv = loss(task, yte, np.full(len(yte), ytr.mean()))
            lin_raw = lambda M: lin.predict(sc.transform(M))
        L_lin_clean = loss(task, yte, lin_raw(Xl_te))
        # tuned LightGBM: 12 random configs (<= 20), inner 3-fold CV on the training fold, clean
        rs = np.random.RandomState(100 + fi); best = (np.inf, None)
        inner = (StratifiedKFold if task == "cls" else KFold)(3, shuffle=True, random_state=1)
        for _ in range(12):
            pr = dict(max_depth=int(rs.choice([2, 3, 4, 6, 8])), num_leaves=int(rs.choice([7, 15, 31])), learning_rate=float(rs.choice([0.03, 0.05, 0.1])),
                      n_estimators=int(rs.choice([150, 300, 500])), min_child_samples=int(rs.choice([5, 10, 20, 40])), reg_lambda=float(rs.choice([0, 1, 10])))
            sc_ = [loss(task, ytr[b], raw_pred(task, fit_lgb(task, Xtr[a], ytr[a], 0, pr), Xtr[b])) for a, b in inner.split(Xtr, ytr)]
            if np.mean(sc_) < best[0]:
                best = (np.mean(sc_), pr)
        mT = fit_lgb(task, Xtr, ytr, 0, best[1]); L_tuned_clean = loss(task, yte, raw_pred(task, mT, Xte))
        for s in SCALES:
            rsE = np.random.RandomState(7 + fi); sig_avg = s * sdj * MULTS.mean()
            Xe = np.vstack([Xtr.copy() for _ in range(3)]); ye = np.tile(ytr, 3)
            for k in range(3):
                blk = slice(k * len(Xtr), (k + 1) * len(Xtr))
                for j in noisy:
                    Xe[blk, j] += rsE.randn(len(Xtr)) * sig_avg[j]
            mE = fit_lgb(task, Xe, ye, 0)
            for rep in range(NREP):
                rs2 = np.random.RandomState(1000 * fi + 10 * rep + int(s * 100))
                m_i = rs2.choice(MULTS, len(Xte)); SIG = np.zeros_like(Xte)
                for j in noisy:
                    SIG[:, j] = s * sdj[j] * m_i
                Xn = Xte + rs2.randn(*Xte.shape) * SIG
                t = time.time(); rA = raw_pred(task, mA, Xn); times["A"] += time.time() - t
                t = time.time(); draws = Xn[None] + rs2.randn(NMC, *Xn.shape) * SIG[None]
                rB = raw_pred(task, mA, draws.reshape(-1, p)).reshape(NMC, -1).mean(0); times["B"] += time.time() - t
                t = time.time(); rC = marginal_raw(E, Xn, SIG); times["C"] += time.time() - t
                PM = Xn.copy(); PS = np.zeros_like(Xte)
                for j in noisy:
                    lam = var[j] / (var[j] + SIG[:, j] ** 2)
                    PM[:, j] = mean[j] + lam * (Xn[:, j] - mean[j]); PS[:, j] = np.sqrt(lam * SIG[:, j] ** 2)
                t = time.time(); rD = marginal_raw(E, PM, PS); times["D"] += time.time() - t
                Ml = Xl_te.copy()
                for j in noisy:
                    Ml[:, cols.index(Xc.columns[j])] = Xn[:, j]
                recs.append(dict(table=tid, fold=fi, s=s, rep=rep, L_clean=L_clean, L_clean_seed2=L_clean2, L_triv=triv, L_lin_clean=L_lin_clean,
                                 L_tuned_clean=L_tuned_clean, A=loss(task, yte, rA), B=loss(task, yte, rB), C=loss(task, yte, rC), D=loss(task, yte, rD),
                                 E=loss(task, yte, raw_pred(task, mE, Xn)), F=loss(task, yte, lin_raw(Ml)), T=loss(task, yte, raw_pred(task, mT, Xn)),
                                 trav_sd0_maxdiff=d0))
                if rep == 0 and fi == 0:                      # unit check: exact vs Monte Carlo with 2000 draws, 5 rows
                    r5 = np.arange(5); rsm = np.random.RandomState(5)
                    dr = PM[r5][None] + rsm.randn(2000, 5, p) * PS[r5][None]
                    mc = raw_pred(task, mA, dr.reshape(-1, p)).reshape(2000, 5); ex = marginal_raw(E, PM[r5], PS[r5])
                    dr2 = Xn[r5][None] + rsm.randn(2000, 5, p) * SIG[r5][None]
                    mc2 = raw_pred(task, mA, dr2.reshape(-1, p)).reshape(2000, 5); ex2 = marginal_raw(E, Xn[r5], SIG[r5])
                    chk.append(dict(s=s, maxabs_D=float(np.max(np.abs(mc.mean(0) - ex))), max_mc_se_D=float((mc.std(0) / np.sqrt(2000)).max()),
                                    maxabs_C=float(np.max(np.abs(mc2.mean(0) - ex2))), max_mc_se_C=float((mc2.std(0) / np.sqrt(2000)).max())))
    return dict(table=tid, task=task, info=info, recs=recs, unit_check=chk, times=times, wall=time.time() - t0, noisy_idx=noisy,
                tuned_params_last=best[1], n_leaf_entries=int(len(E["f"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tables", default=",".join(map(str, CLS + REG))); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    for tid in map(int, a.tables.split(",")):
        fn = f"{OUT}/{'smoke_' if a.smoke else ''}table_{tid}.json"
        if os.path.exists(fn):
            print("skip", tid); continue
        r = run_table(tid, a.smoke); json.dump(r, open(fn, "w"), default=float)
        d = pd.DataFrame(r["recs"])
        print(tid, r["task"], f"wall={r['wall']:.1f}s", d.groupby("s")[["L_clean", "A", "B", "C", "D", "E", "F"]].mean().round(4).to_dict("index"), flush=True)

"""C02 MonoGuard pilot (exploratory, development tables only, CPU only). One result file per (table, seed).
Usage: python analysis/revamp/pilots/c02_monoguard_pilot.py [--tables 44959,...] [--seeds 0,1,2] [--folds 5] [--probe 300] [--tag run]
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "10"
os.environ["MKL_NUM_THREADS"] = "10"
import gc, argparse, json, time, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
import lightgbm as lgb
warnings.filterwarnings("ignore")

OUT = "runs/P2-pilot-C02"
CKPT = "C:/Users/Shlok/AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors"
# table -> (task, target, positive label, documented signs {feature: (sign, source note)})
TABLES = {
    44957: ("reg", "sound_pressure", None, {"free_stream_velocity": (+1, "Brooks-Pope-Marcolini 1989 NASA RP-1218 scaling: self-noise rises with flow speed [NV exact line]")}),
    44959: ("reg", "strength", None, {"cement": (+1, "Abrams/Feret strength law: more binder, higher strength [NV line]"),
                                       "age": (+1, "strength gain with curing age [NV line]"),
                                       "water": (-1, "Abrams water-cement law [NV line]")}),
    44977: ("reg", "medianHouseValue", None, {"medianIncome": (+1, "income raises house value (standard in housing-price monotone-constraint work) [NV line]")}),
    37: ("clf", "class", "tested_positive", {"plas": (+1, "plasma glucose raises diabetes risk (ADA criteria) [NV line]"),
                                              "mass": (+1, "BMI raises diabetes risk [NV line]")}),
    31: ("clf", "class", "bad", {"duration": (+1, "longer loan duration raises default risk (standard credit scorecard rule) [NV line]")}),
    1067: ("clf", "defects", True, {"loc": (+1, "larger modules more defect-prone [NV line]"),
                                    "v(g)": (+1, "cyclomatic complexity raises defect risk [NV line]")}),
}
NGRID = 20
MAXTOTAL = 6000  # cap on rows per (table, seed) before the 50/50 partition


def load(tid, seed):
    task, tgt, pos, doc = TABLES[tid]
    d = pd.read_parquet(f"data/raw/openml/dataset_{tid}.pq")
    n0 = len(d)
    d = d.drop_duplicates().reset_index(drop=True)
    y = d[tgt]
    X = d.drop(columns=[tgt])
    dropped = []
    for c in list(X.columns):
        if X[c].nunique() <= 1:
            dropped.append(c + ":const")
        elif str(X[c].dtype) != "category" and X[c].dtype.kind in "iu" and X[c].nunique() == len(X):
            dropped.append(c + ":idlike")
    X = X.drop(columns=[c.split(":")[0] for c in dropped])
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes.astype(float)
        else:
            X[c] = X[c].astype(float)
    yv = (y == pos).astype(int).values if task == "clf" else y.astype(float).values
    rng = np.random.RandomState(seed)
    idx = np.arange(len(X))
    if len(idx) > MAXTOTAL:
        idx = rng.choice(idx, MAXTOTAL, replace=False)
    rng.shuffle(idx)
    half = len(idx) // 2
    return X, yv, idx[:half], idx[half:], dict(n_raw=n0, n_dup=n0 - len(d), dropped=dropped)


def pava(y, inc=True):
    y = np.asarray(y, float)
    if not inc:
        return -pava(-y, True)
    n = len(y)
    vals, wts, cnt = [], [], []
    for v in y:
        vals.append(v); wts.append(1.0); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    out = np.empty(n)
    k = 0
    for v, c in zip(vals, cnt):
        out[k:k + c] = v; k += c
    return out


def tune_lgb(Xtr, ytr, task, seed, nconf=8):
    rng = np.random.RandomState(seed)
    best, bp = np.inf, None
    kf = (StratifiedKFold if task == "clf" else KFold)(3, shuffle=True, random_state=seed)
    for _ in range(nconf):
        p = dict(num_leaves=int(rng.choice([4, 8, 16, 31])), learning_rate=float(rng.choice([0.03, 0.05, 0.1])),
                 n_estimators=int(rng.choice([100, 200, 400])), min_child_samples=int(rng.choice([5, 10, 20])),
                 subsample=float(rng.choice([0.7, 1.0])), subsample_freq=1, colsample_bytree=float(rng.choice([0.7, 1.0])),
                 reg_lambda=float(rng.choice([0.0, 1.0, 5.0])))
        sc = []
        for a, b in kf.split(Xtr, ytr if task == "clf" else None):
            m = (lgb.LGBMClassifier if task == "clf" else lgb.LGBMRegressor)(**p, n_jobs=10, verbose=-1, random_state=seed)
            m.fit(Xtr.iloc[a], ytr[a])
            if task == "clf":
                sc.append(log_loss(ytr[b], np.clip(m.predict_proba(Xtr.iloc[b])[:, 1], 1e-6, 1 - 1e-6), labels=[0, 1]))
            else:
                sc.append(np.sqrt(np.mean((m.predict(Xtr.iloc[b]) - ytr[b]) ** 2)))
        s = np.mean(sc)
        if s < best:
            best, bp = s, p
    return bp


def predf(m, X, task, bs=256):
    out = []
    for i in range(0, len(X), bs):
        xb = X.iloc[i:i + bs]
        out.append(m.predict_proba(xb)[:, 1] if task == "clf" else m.predict(xb))
    return np.concatenate(out)


def loss(y, p, task):
    if task == "clf":
        return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
    return float(np.sqrt(np.mean((p - y) ** 2)))


def viol(curves, sign, tol):
    d = np.diff(curves, axis=1) * sign
    v = d < -tol
    return v.mean(), v.any(1).mean(), np.maximum(0, -d).sum(1), np.abs(d).sum(1)


def run(tid, seed, K, probe, outdir):
    fn = f"{outdir}/res_{tid}_s{seed}.json"
    if os.path.exists(fn):
        return
    t0 = time.time()
    task, tgt, pos, doc = TABLES[tid]
    X, y, iexp, iwork, meta = load(tid, seed)
    pseudo = {}
    for c in X.columns:
        r = spearmanr(X.iloc[iexp][c], y[iexp])[0]
        pseudo[c] = 0.0 if np.isnan(r) else float(r)
    top = sorted(pseudo, key=lambda c: -abs(pseudo[c]))
    feats = list(doc.keys())
    for c in top[:2]:
        if c not in feats:
            feats.append(c)
    truth, src = {}, {}
    for c in feats:
        if c in doc:
            truth[c], src[c] = doc[c][0], "documented"
        else:
            truth[c], src[c] = (1 if pseudo[c] > 0 else -1), "pseudo"
    Xw, yw = X.iloc[iwork].reset_index(drop=True), y[iwork]
    kf = (StratifiedKFold if task == "clf" else KFold)(K, shuffle=True, random_state=seed)
    from tabpfn import TabPFNRegressor, TabPFNClassifier
    rows = []
    mk = (lgb.LGBMClassifier if task == "clf" else lgb.LGBMRegressor)
    for fold, (a, b) in enumerate(kf.split(Xw, yw if task == "clf" else None)):
        Xtr, ytr, Xte, yte = Xw.iloc[a], yw[a], Xw.iloc[b], yw[b]
        if len(Xtr) > 3000:
            sel = np.random.RandomState(seed).choice(len(Xtr), 3000, replace=False)
            Xtp, ytp = Xtr.iloc[sel], ytr[sel]
        else:
            Xtp, ytp = Xtr, ytr
        kw = dict(model_path=CKPT, device="cpu", random_state=seed, n_estimators=2, n_preprocessing_jobs=1)
        tp = (TabPFNClassifier if task == "clf" else TabPFNRegressor)(**kw)
        t1 = time.time(); tp.fit(Xtp, ytp); tfit = time.time() - t1
        best = tune_lgb(Xtr, ytr, task, seed)
        gu = mk(**best, n_jobs=10, verbose=-1, random_state=seed).fit(Xtr, ytr)
        if task == "clf":
            lin = make_pipeline(StandardScaler(), LogisticRegressionCV(max_iter=2000)).fit(Xtr, ytr)
        else:
            lin = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xtr, ytr)
        base = float(ytr.mean())
        rng = np.random.RandomState(seed * 100 + fold)
        pi = rng.choice(len(Xte), min(probe, len(Xte)), replace=False)
        Xp, yp = Xte.iloc[pi].reset_index(drop=True), yte[pi]
        orng = 1.0 if task == "clf" else float(np.ptp(ytr))
        tol, tol2 = 1e-6 * orng, 1e-3 * orng
        t1 = time.time(); ptf = predf(tp, Xp, task); tpred_base = time.time() - t1
        pu, pl = predf(gu, Xp, task), predf(lin, Xp, task)
        pb = np.full(len(yp), base)
        L = {k: loss(yp, v, task) for k, v in dict(tabpfn=ptf, lgb=pu, linear=pl, trivial=pb).items()}
        for f in feats:
            grid = np.unique(np.quantile(Xtr[f].values, np.linspace(0, 1, NGRID)))
            if len(grid) < 4:
                continue
            G = len(grid)
            n = len(Xp)
            big = np.repeat(Xp.values, G + 1, axis=0).copy()
            ci = list(Xp.columns).index(f)
            gm = np.empty((n, G + 1))
            gm[:, :G] = grid
            gm[:, G] = Xp[f].values
            big[:, ci] = gm.reshape(-1)
            bigdf = pd.DataFrame(big, columns=Xp.columns)
            t1 = time.time(); ctf = predf(tp, bigdf, task).reshape(n, G + 1); tpred_probe = time.time() - t1
            cu = predf(gu, bigdf, task).reshape(n, G + 1)
            cl = predf(lin, bigdf, task).reshape(n, G + 1)
            order = np.argsort(gm, axis=1)
            for sgn_name, sgn in (("right", truth[f]), ("wrong", -truth[f])):
                mc = [0] * Xtr.shape[1]; mc[ci] = int(sgn)
                gm_ = mk(**best, n_jobs=10, verbose=-1, random_state=seed, monotone_constraints=mc).fit(Xtr, ytr)
                pm = predf(gm_, Xp, task)
                cm = predf(gm_, bigdf, task).reshape(n, G + 1)
                rec = dict(table=tid, seed=seed, fold=fold, feature=f, source=src[f], truth_sign=int(truth[f]), sign_case=sgn_name,
                           claimed_sign=int(sgn), pseudo_rho=pseudo[f], n_grid=G, n_probe_rows=n, task=task)
                for lname, cur in (("tabpfn", ctf), ("lgb", cu), ("linear", cl), ("lgb_mono", cm)):
                    vr, ra, mass, tv = viol(cur[:, :G], sgn, tol)
                    vr2, ra2, _, _ = viol(cur[:, :G], sgn, tol2)
                    rec[f"viol_pair_{lname}"] = float(vr); rec[f"viol_row_{lname}"] = float(ra)
                    rec[f"viol_pair_tol1e-3_{lname}"] = float(vr2); rec[f"viol_row_tol1e-3_{lname}"] = float(ra2)
                    rec[f"mass_{lname}"] = float(mass.sum()); rec[f"tv_{lname}"] = float(tv.sum())
                for lname, cur in (("tabpfn", ctf), ("lgb", cu)):
                    t1 = time.time()
                    proj = np.empty_like(cur)
                    for r in range(n):
                        o = order[r]
                        proj[r, o] = pava(cur[r, o], inc=(sgn > 0))
                    tproj = time.time() - t1
                    pp = proj[:, G]
                    if task == "clf":
                        pp = np.clip(pp, 1e-6, 1 - 1e-6)
                    rec[f"loss_{lname}"] = loss(yp, cur[:, G], task)
                    rec[f"loss_proj_{lname}"] = loss(yp, pp, task)
                    rec[f"viol_after_{lname}"] = float(viol(proj[:, :G], sgn, tol)[0])
                    rec[f"t_proj_{lname}"] = tproj
                    if task == "clf":
                        rec[f"auc_{lname}"] = float(roc_auc_score(yp, cur[:, G])); rec[f"auc_proj_{lname}"] = float(roc_auc_score(yp, pp))
                rec["loss_lgb_mono"] = loss(yp, pm, task)
                rec["loss_linear"] = L["linear"]; rec["loss_trivial"] = L["trivial"]
                if task == "clf":
                    rec["auc_lgb_mono"] = float(roc_auc_score(yp, pm)); rec["auc_linear"] = float(roc_auc_score(yp, pl))
                    rec["acc_tabpfn"] = float(accuracy_score(yp, ctf[:, G] > .5)); rec["acc_lgb_mono"] = float(accuracy_score(yp, pm > .5))
                rec["t_tabpfn_probe"] = tpred_probe; rec["t_tabpfn_base_predict"] = tpred_base; rec["t_tabpfn_fit"] = tfit
                rec["lgb_params"] = json.dumps(best)
                rows.append(rec)
        del tp; gc.collect()
        print(f"table {tid} seed {seed} fold {fold} done {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(meta=meta, table=tid, seed=seed, features=feats, truth={k: int(v) for k, v in truth.items()},
                   source=src, pseudo_rho={k: pseudo[k] for k in feats}, n_work=len(Xw), n_expert=len(iexp),
                   wall_s=time.time() - t0, rows=rows), open(fn, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=",".join(map(str, TABLES)))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--probe", type=int, default=300)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    od = f"{OUT}/{a.tag}"
    os.makedirs(od, exist_ok=True)
    open(f"{od}/command.txt", "w").write(" ".join(["python"] + os.sys.argv))
    for s in map(int, a.seeds.split(",")):
        for t in map(int, a.tables.split(",")):
            run(t, s, a.folds, a.probe, od)

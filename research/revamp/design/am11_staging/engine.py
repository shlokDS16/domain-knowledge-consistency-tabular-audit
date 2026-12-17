"""Repair-evaluation engine of the C02 main study: in-support grids, composed repaired predictors, E1/E2/E1b rows per fold.

Model-agnostic: it takes `fit_fn(Xtr, ytr) -> predict(X) -> 1-d array` (mean for regression, P(class 1) for classification), so unit tests
use stub models and the real run plugs in TabPFN, LightGBM, ... through models.py. Plan s2 (repairs), s3 (endpoints), s2.1 line 116 (A16).
"""
from __future__ import annotations

import numpy as np

import repairs as RP
from constants import (STOP_RULE_SHIFTS, STOP_RULE_D0_MAX_REL, STOP_RULE_BATCH_MULT, STOP_RULE_ALL_FEATURES, STOP_RULE_SORT_ARMS, K1_ZERO_ARMS, STOP_RULE_ROWS, E1_SUBSET_PAIRS, E1_SUBSET_ROWS, E1_SUBSET_SEEDS, MAX_DOMINANCE_PAIRS, A15_N_REF, A16_ALPHAS, A16_CAL_FRACTION, E1_TOLERANCE, MAX_CONSTRAINED_FEATURES, N_NEIGHBOURS, NGRID)
from endpoints import curve_vpr, dominance_violations, loss


# ---------------------------------------------------------------- in-support grid (ported from p07_run.knn_grid; plan s3 line 133)
def train_medians(Xtr):
    """AM-11 (plan s5 line 185, OI-036): per-column median of the TRAINING rows, NaN ignored; an all-NaN column gets 0.0. Used only to fill NaN
    where a distance or a median-imputed model (A10, A19) needs finite numbers; TFMs and GBDTs never see a filled matrix."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN column
        med = np.nanmedian(np.asarray(Xtr, float), axis=0)
    return np.where(np.isnan(med), 0.0, med)


def fill_nan(X, med):
    """X with NaN replaced by the training medians `med`; X itself (same object, same bytes) when it holds no NaN."""
    return np.where(np.isnan(X), med, X) if np.isnan(X).any() else X


def knn_neighbors(Xtr, Xq, col, catmask, k=N_NEIGHBOURS, chunk=25):
    # AM-11 (2026-11-24, OI-036): training-fold median imputation for the DISTANCE only (plan s5 line 185). The constrained column is not in
    # the distance (keep[col] = False below) and categorical codes are never NaN (data_loader: .cat.codes), so only the other numeric
    # columns change. A table with no NaN takes the unchanged path (same objects, same bytes). The caller still reads Xtr[nb, col] raw.
    if np.isnan(Xtr).any() or np.isnan(Xq).any():
        med = train_medians(Xtr)
        Xtr, Xq = fill_nan(Xtr, med), fill_nan(Xq, med)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd == 0, 1, sd)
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


def knn_grid(Xtr, Xq, col, catmask, k=N_NEIGHBOURS, ngrid=NGRID, lo=0.05, hi=0.95):
    """21 quantiles (5%..95%) of the constrained feature among the row's k nearest training rows plus the row's own value, sorted.
    The 41-point audit grid (plan s3 line 133 (iv), s10.5 c2) is ngrid=41 with lo=0.025, hi=0.975 [NV: 'offset' read as half-step shifted
    outer quantiles, 2.5% steps]."""
    nb = knn_neighbors(Xtr, Xq, col, catmask, k)
    q = np.quantile(Xtr[nb, col], np.linspace(lo, hi, ngrid), axis=1).T
    return np.sort(np.concatenate([q, Xq[:, [col]]], axis=1), axis=1)


def knn_nodes(Xtr, Xq, col, catmask, k=N_NEIGHBOURS, ngrid=NGRID, lo=0.05, hi=0.95):
    """P3-07 / plan s10.19: the 21 kNN-quantile nodes of the constrained feature (the row's own value is NOT a node). Sorted ascending, repeats
    kept (they are merged with multiplicity weights in repairs.node_fit_row). Depends only on the other features of the row (keep[col] = False
    in knn_neighbors), so the nodes are fixed along the constrained feature."""
    nb = knn_neighbors(Xtr, Xq, col, catmask, k)
    return np.quantile(Xtr[nb, col], np.linspace(lo, hi, ngrid), axis=1).T


def expand(Xq, col, xg):
    big = np.repeat(Xq, xg.shape[1], axis=0)
    big[:, col] = xg.reshape(-1)
    return big


def curves(predict, Xq, col, xg):
    return np.asarray(predict(expand(Xq, col, xg)), float).reshape(xg.shape)


def own_index(xg, own):
    """Index of the row's own value in its sorted grid (first match), consistent with np.sort and np.searchsorted (NaN last).
    AM-05a (2026-11-20): the earlier argmin |xg - own| returned the first NaN whenever the path held a NaN (reference or own value)."""
    xg = np.asarray(xg, float)
    own = np.asarray(own, float)
    lt = np.where(np.isnan(own)[:, None], ~np.isnan(xg), xg < own[:, None])
    return lt.sum(1)


# ---------------------------------------------------------------- composed repaired predictors
def node_pi(predict, Xtr, catmask, col, sign, kind, X):
    """Pi_j(x) of plan s10.19 for every row of X: the base curve of `predict` on the 21 kNN nodes of feature `col`, monotone fit ('pava' =
    A2/A5/A13r, 'sort' = A8a/A8b), read at x_j by linear interpolation (constant beyond the end nodes). 21 forward rows per row."""
    X = np.asarray(X, float)
    xn = knn_nodes(Xtr, X, col, catmask)
    F = curves(predict, X, col, xn)
    return RP.node_readoff(xn, F, X[:, col], sign, kind)[0]


def compose_grid_repair(predict, Xtr, catmask, col, sign, kind):
    """Single-feature repaired predictor g(X) = Pi_j(X) of plan s10.19 (the k = 1 case of the additive rule). At k = 1 it is monotone in
    feature `col` by construction (nodes depend only on the other features, own value not a node)."""
    return lambda X: node_pi(predict, Xtr, catmask, col, sign, kind, X)


def compose_additive_repair(predict, Xtr, catmask, cols, signs, kind, clip=False):
    """Plan s10.18 + s10.19 (RULING P3-06/P3-07): parallel (Jacobi) additive repair f_rep(x) = f(x) + sum_j [Pi_j(x) - f(x)]. For k = 1 it
    returns Pi_1(x) exactly (21 rows per row); for k >= 2 it costs 1 + 21 k rows per row. The sum does not depend on the feature order.
    clip: classification (predict_proba) clipped to [0, 1]. Not guaranteed monotone for k >= 2."""
    cols, signs = list(cols), list(signs)

    def g(X):
        X = np.asarray(X, float)
        if len(cols) == 1:
            out = node_pi(predict, Xtr, catmask, cols[0], signs[0], kind, X)
        else:
            f0 = np.asarray(predict(X), float)
            out = f0 + sum(node_pi(predict, Xtr, catmask, c, s, kind, X) - f0 for c, s in zip(cols, signs))
        return np.clip(out, 0.0, 1.0) if clip else out
    return g


def compose_nested_repair(predict, Xtr, catmask, cols, signs, kind, clip=False):
    """EXPLORATORY ONLY (A2-nest, checks S1 and S2): the earlier sequential composition, each stage the single-feature repair of plan s10.19
    applied to the previous stage's predictor. Costs 21^k rows per row (k = 2: 441)."""
    g = predict
    for c, s in zip(cols, signs):
        g = compose_grid_repair(g, Xtr, catmask, c, s, kind)
    if clip:
        return lambda X: np.clip(np.asarray(g(X), float), 0.0, 1.0)
    return g


# ---------------------------------------------------------------- shared node evaluation (plan s10.20 item 1)
def readoff_grid(xn, F, xq, sign, kind):
    """Pi_j read at G values per row: xn, F (n, 21) fixed node vector and base curve of each row, xq (n, G). The monotone fit is made once per row;
    np.interp per row is the same call as repairs.node_readoff, so the values are identical to the unshared read at each point."""
    out = np.empty(xq.shape)
    for i in range(len(xn)):
        ux, fit = RP.node_fit_row(xn[i], F[i], sign, kind)
        out[i] = np.interp(xq[i], ux, fit)
    return out


def node_multi_predict(predict, Xtr, catmask, cols, signs, kinds, X, clip=False, f0=None):
    """Deployed additive repair (s10.18/s10.19) for several read-offs of ONE base curve per (row, feature): the node base curve F of feature c is
    evaluated once and every kind in `kinds` ('pava', 'sort') fits it. Returns ({kind: predictions}, parts) with parts = dict(f0, xn, F)
    for reuse in the E1 read (xn, F: {col: (n, 21)}; f0 None at k = 1). Same arithmetic as compose_additive_repair per kind."""
    X = np.asarray(X, float)
    cols, signs = list(cols), list(signs)
    xn = {c: knn_nodes(Xtr, X, c, catmask) for c in cols}
    F = {c: curves(predict, X, c, xn[c]) for c in cols}
    out = {}
    if len(cols) == 1:
        f0 = None
        for kind in kinds:
            out[kind] = RP.node_readoff(xn[cols[0]], F[cols[0]], X[:, cols[0]], signs[0], kind)[0]
    else:
        f0 = np.asarray(predict(X) if f0 is None else f0, float)
        for kind in kinds:
            out[kind] = f0 + sum(RP.node_readoff(xn[c], F[c], X[:, c], s, kind)[0] - f0 for c, s in zip(cols, signs))
    if clip:
        out = {k: np.clip(v, 0.0, 1.0) for k, v in out.items()}
    return out, dict(f0=f0, xn=xn, F=F)


def node_grid_curves(predict, Xtr, catmask, cols, signs, kinds, j, Xe, xg, parts, clip=False):
    """Deployed curves of the node repairs along probed feature j on the 22 grid points of rows Xe, from the shared node evaluation (plan s10.20
    item 1). Pi_j: read off parts (xn_j, F_j of the loss pass): the nodes of feature j do not depend on x_j (s10.19), so no forward row is
    needed (k = 1: zero extra rows). k >= 2: f0 and Pi_l (l != j) are recomputed at every grid point (their nodes move with x_j) and shared
    between the kinds; per row and feature 22 x (1 + 21 (k - 1)) rows. Returns {kind: (n, 22)}, same values as curves(compose_additive_repair)."""
    cols, signs = list(cols), list(signs)
    n, G = xg.shape
    jp = cols.index(j)
    pij = {kind: readoff_grid(parts["xn"][j][:n], parts["F"][j][:n], xg, signs[jp], kind) for kind in kinds}
    if len(cols) == 1:
        out = pij
    else:
        big = expand(Xe, j, xg)
        f0g = np.asarray(predict(big), float).reshape(n, G)
        pil = {}
        for c, s in zip(cols, signs):
            if c == j:
                continue
            xn = knn_nodes(Xtr, big, c, catmask)
            Fl = curves(predict, big, c, xn)
            for kind in kinds:
                pil[(kind, c)] = RP.node_readoff(xn, Fl, big[:, c], s, kind)[0].reshape(n, G)
        out = {kind: f0g + sum((pij[kind] if c == j else pil[(kind, c)]) - f0g for c in cols) for kind in kinds}
    if clip:
        out = {k: np.clip(v, 0.0, 1.0) for k, v in out.items()}
    return out


def _stop_check(arm, name, c, s, xg, Fshared, g_unshared, Xe, tol, flat_floor, k, predict=None, base_shared=None):
    """Run-time stop rule of plan s10.20 item 2 for one (arm, feature) on the first STOP_RULE_ROWS rows: re-evaluate the UNSHARED deployed predictor
    at all grid points; (i) at k = 1 the unshared E1 VPR of A2 and A5 is exactly 0, (ii) max |shared - unshared| <= tol x the row's output range
    (range of its unshared curve; a flat row is held to the jitter floor, or exactly equal when none is measured), at every k.
    AM-05b (2026-11-20, owner-approved): the base model's own batch-size noise d0 = max |base curve in the deployed (full) batch - base curve of
    the same m rows predicted alone| is measured in the same check (predict, base_shared given), and every row also admits
    STOP_RULE_BATCH_MULT x d0. A deterministic base model gives d0 = 0, i.e. the frozen rule."""
    m = min(STOP_RULE_ROWS, len(xg))
    Fu = curves(g_unshared, Xe[:m], c, xg[:m])
    rg = np.ptp(Fu, axis=1)
    d0 = 0.0
    if predict is not None and base_shared is not None:
        Bs = np.asarray(base_shared[:m], float)
        Z = expand(Xe[:m], c, xg[:m])
        Fz = np.asarray(predict(Z), float)
        d0 = float(np.max(np.abs(Bs - Fz.reshape(Bs.shape))))
        for p in STOP_RULE_SHIFTS:   # AM-07: batch-POSITION noise (the unshared predictor re-predicts identical inputs at other offsets)
            pad = np.resize(Z[::-1], (p, Z.shape[1]))
            d0 = max(d0, float(np.max(np.abs(np.asarray(predict(np.vstack([pad, Z])), float)[p:] - Fz))))
        span = float(np.ptp(Bs))
        print(f"stop-check d0 arm={arm} feature={name} k={k} d0={d0:.3g} base_span={span:.3g}", flush=True)   # AM-06 R1: logged per check
        if d0 > STOP_RULE_D0_MAX_REL * span:   # AM-06 R2: a base model this batch-sensitive would make the allowance vacuous
            raise RuntimeError(f"STOP RULE (plan s10.20 item 2, AM-06): base batch noise d0 {d0:.3g} exceeds {STOP_RULE_D0_MAX_REL} x the base "
                               f"curve span {span:.3g} on {arm} feature {name}")
    allowed = np.maximum(np.where(rg > 0, tol * rg, 0.0 if flat_floor is None else flat_floor), STOP_RULE_BATCH_MULT * d0)
    diff = np.abs(np.asarray(Fshared[:m], float) - Fu)
    bad = diff.max(1) > allowed
    if bad.any():
        raise RuntimeError(f"STOP RULE (plan s10.20 item 2): shared and unshared deployed values of {arm} on feature {name} differ by "
                           f"{float(diff.max()):.3g} (> tolerance x row range; batch d0 {d0:.3g}) on {int(bad.sum())} of {m} rows")
    if k == 1 and arm in K1_ZERO_ARMS:
        v = curve_vpr(xg[:m], Fu, s, tol, flat_abs_floor=flat_floor)
        if v["viol_pairs"] != 0 or v["mass_sum"] != 0.0:
            # AM-08: with measured batch noise (d0 > 0) the unshared curve, rebuilt per grid point from separately predicted node values, may
            # dip by noise; a decrease counts only beyond the same per-row allowance as condition (ii). d0 = 0 keeps the frozen exact rule.
            dd = np.diff(np.asarray(Fu, float), axis=1) * s
            still = (d0 == 0.0) or bool((dd < -allowed[:, None]).any())
            if still:
                raise RuntimeError(f"STOP RULE (plan s10.20 item 2): unshared deployed E1 VPR of {arm} on feature {name} is {v['viol_pairs']} "
                                   f"violating pairs, not exactly 0 at k = 1 (batch d0 {d0:.3g})")
            print(f"stop-check (i) arm={arm} feature={name}: {v['viol_pairs']} noise-level pair(s) admitted, d0={d0:.3g}", flush=True)


def rows_inside(Xtr, X, cols, catmask):
    """Boolean per row: every constrained feature of the row lies inside its node range [min node, max node] (plan s10.19 descriptive)."""
    X = np.asarray(X, float)
    ok = np.ones(len(X), bool)
    for c in cols:
        xn = knn_nodes(Xtr, X, c, catmask)
        ok &= (X[:, c] >= xn[:, 0]) & (X[:, c] <= xn[:, -1])
    return ok


def a15_refs(Xtr, cols, seed, tag=0):
    """A15 references (plan s10.20 item 3): ONE fixed sample of A15_N_REF training values per (fold, feature), sorted. `seed` = seed x 100 + fold
    (the caller), then the feature's column index; tag 0 is the main draw, tag >= 1 the exploratory stability draws. The sample does not depend on
    any row, so the reshaped predictor is a deterministic function of x. Together with the row's own value a path has A15_N_REF + 1 = 51 points."""
    out = {}
    for c in cols:
        rng = np.random.RandomState([int(seed), int(c)] + ([int(tag)] if tag else []))
        out[c] = np.sort(Xtr[rng.randint(0, len(Xtr), size=A15_N_REF), c])
    return out


def _own_pos(refs_c, v):
    """Insertion index of the own value among the sorted references (first match, as own_index on the sorted path)."""
    return np.searchsorted(refs_c, v, side="left")


def a15_predictor(predict, Xtr, cols, signs, seed, tag=0):
    """UNSHARED A15 reshaping on all constrained coordinates jointly (IISO, plan s2 lines 95-96) with the fixed references of s10.20 item 3. g(X)
    is row-wise: a row alone, repeated, or permuted in a batch gets the same value (batch-order invariant for a batch-invariant base model).
    Kept as the reference implementation for the stop rule and the tests; the study reads the shared version (A15Shared)."""
    refs = a15_refs(Xtr, cols, seed, tag)

    def g(X):
        X = np.asarray(X, float)
        paths, owns = [[] for _ in range(len(X))], [[] for _ in range(len(X))]
        for c in cols:
            xg = np.sort(np.concatenate([np.broadcast_to(refs[c], (len(X), A15_N_REF)), X[:, [c]]], axis=1), axis=1)
            F = curves(predict, X, c, xg)
            j = own_index(xg, X[:, c])
            for i in range(len(X)):
                paths[i].append(F[i])
                owns[i].append(int(j[i]))
        return RP.a15_reshape(paths, owns, list(signs))
    return g


class A15Shared:
    """A15 with shared reference evaluations (plan s10.20 item 3). Same values as a15_predictor. The reference evaluations of feature c
    (f at x with x_c := each reference) do not depend on x_c, so along the probed feature j they are evaluated once per row and reused at every
    grid point; at k >= 2 the other features' references are evaluated per grid point (50 rows each) and the own evaluation f(x') is shared."""

    def __init__(self, predict, Xtr, cols, signs, seed, tag=0):
        self.predict, self.cols, self.signs = predict, list(cols), list(signs)
        self.refs = a15_refs(Xtr, cols, seed, tag)

    def parts(self, X, f_own=None):
        X = np.asarray(X, float)
        f_own = np.asarray(self.predict(X) if f_own is None else f_own, float)
        Fref = {c: curves(self.predict, X, c, np.broadcast_to(self.refs[c], (len(X), A15_N_REF))) for c in self.cols}
        return dict(f_own=f_own, Fref=Fref, X=X)

    def _reshape(self, fown, Fref, pos):
        """fown: (m,), Fref: {c: (m, nref)}, pos: {c: (m,)} -> (m,) reshaped values."""
        out = np.empty(len(fown))
        for i in range(len(fown)):
            paths = [np.insert(Fref[c][i], int(pos[c][i]), fown[i]) for c in self.cols]
            out[i] = RP.a15_reshape_point(paths, [int(pos[c][i]) for c in self.cols], self.signs)[0]
        return out

    def predict_with_parts(self, X, f_own=None):
        pt = self.parts(X, f_own)
        pos = {c: _own_pos(self.refs[c], pt["X"][:, c]) for c in self.cols}
        return self._reshape(pt["f_own"], pt["Fref"], pos), pt

    def curve(self, Xe, j, xg, f_own_grid, pt):
        """Deployed A15 curve along feature j on the rows Xe at grid xg (n, G); f_own_grid (n, G) = f(x with x_j = grid value) (the base arm's
        own curve), pt = parts of a pass over (a superset of) these rows."""
        Xe = np.asarray(Xe, float)
        n, G = xg.shape
        Fref = {}
        pos = {}
        for c in self.cols:
            if c == j:
                Fref[c] = np.repeat(pt["Fref"][c][:n], G, axis=0)
                pos[c] = _own_pos(self.refs[c], xg.reshape(-1))
            else:
                big = expand(Xe, j, xg)
                Fref[c] = curves(self.predict, big, c, np.broadcast_to(self.refs[c], (len(big), A15_N_REF)))
                Fref[c] = Fref[c].reshape(n * G, A15_N_REF)
                pos[c] = np.repeat(_own_pos(self.refs[c], Xe[:, c]), G)
        return self._reshape(np.asarray(f_own_grid, float).reshape(-1), Fref, pos).reshape(n, G)


def a16_fit(predict_pt, Xcal, Xtr, cols, signs, alpha, seed):
    """Calibrate the A16 width per constrained feature (plan s2 lines 104-106): tester draw = (X1 from calibration rows, x2 from the
    feature's marginal in the calibration rows, X2 = X1 with the feature replaced). Returns offset-adjusted predictor and the widths."""
    rng = np.random.RandomState(seed)
    ws, knots = [], []
    for c, s in zip(cols, signs):
        i2 = rng.randint(0, len(Xcal), len(Xcal))
        X1, X2 = Xcal.copy(), Xcal.copy()
        X2[:, c] = Xcal[i2, c]
        v = RP.a16_violation_sizes(predict_pt(X1), predict_pt(X2), X1[:, c], X2[:, c], s)
        ws.append(RP.a16_calibrate(v, alpha))
        knots.append(np.quantile(Xtr[:, c], np.linspace(0, 1, 21)))

    def g(X):
        X = np.asarray(X, float)
        out = np.asarray(predict_pt(X), float).copy()
        for c, s, w, kn in zip(cols, signs, ws, knots):
            out += RP.a16_offset(X[:, c], kn, w["w"], s)
        return out
    return g, ws


# ---------------------------------------------------------------- rows
def row(table, seed, arm, metric, value, feature="", fold=-1, **extra):
    return dict(table=table, seed=seed, arm=arm, feature=feature, metric=metric, value=float(value), fold=fold, **extra)


def probe_rows(rng_seed, n_test, n_probe):
    rng = np.random.RandomState(rng_seed)
    return np.sort(rng.choice(n_test, min(n_probe, n_test), replace=False))


def run_repair_suite(table, task, seed, folds, X, y, cat, feats, fit_fn, base_arm, rep_arms, probe=200, fit_cal_fn=None, e1_repaired=True,
                     tol=E1_TOLERANCE, a16_alphas=A16_ALPHAS, ngrid=NGRID, grid_lo=0.05, grid_hi=0.95, flat_floor=None, curve_sink=None,
                     max_dom_pairs=MAX_DOMINANCE_PAIRS, dominance=True, a16_only=False, skip_e1_k2=(), a15_tag=0, stop_rule=True, grid_fn=None):
    """Per fold: fit the base once, then evaluate base and repaired arms on the same probe rows.

    feats: list of (name, column index, sign) in sign-file order, capped at MAX_CONSTRAINED_FEATURES by the caller or here.
    rep_arms: dict kind -> arm id, kind in {'pava', 'sort', 'a15', 'a16'} (e.g. {'pava': 'A2', 'sort': 'A8a', 'a15': 'A15a', 'a16': 'A16a'}).
    'pava' and 'sort' are the additive node-read-off repairs of plan s10.18/s10.19 (RULINGS P3-06, P3-07; classification clipped to [0, 1]).
    fit_cal_fn: fit function for the A16 proper-train model (same family and configuration); default = fit_fn.
    a16_only: build only the A16 arms (fit_fn is called on the proper-train rows only, never on the full training rows), so a TFM never holds two
    fitted instances at once (observed: 2.9 GB USS with two TabPFN-3.5 instances on CPU against the 2.5 GB cap).
    E1 of EVERY arm, repairs included, is the curve of the predictor that is actually deployed (P3-04), on the 21-point grid. For a repaired arm
    (pava, sort, a15, a16 kinds) on a table with k >= 2 constrained features, E1 and E1b(a) use only the first E1_SUBSET_ROWS probe rows by row
    index of each fold, only at seeds in E1_SUBSET_SEEDS, with up to E1_SUBSET_PAIRS dominance pairs per fold (plan s10.18; x' through the
    deployed predictor); their loss stays on all probe rows. At k = 1 repaired arms keep all probe rows and all seeds. Base, unrepaired and
    native arms are unchanged. Descriptive rows (plan s10.19) for pava/sort arms: loss_inside, outside_share.
    fit_fn.wants_fold = True: called as fit_fn(Xtr, ytr, fold=f, tr=tr) (fold-specific teacher labels of the factorial).
    flat_floor: absolute jitter floor of the table (plan s10.12); rows with grid range below 100 x floor are excluded and counted (F5).
    curve_sink: dict; receives (base_arm, feature, fold) -> (grid, curve) so the VPR can be recomputed after the fact (tolerance, flat set).
    Shared evaluation and stop rule (plan s10.20 items 1 to 3): the node repairs (kinds 'pava', 'sort') read ONE base node curve per (row, feature)
    for the loss pass, E1 and E1b(a), and the A15 arm shares its reference evaluations along the probed feature; their deployed values equal
    those of the unshared predictors (kept as compose_additive_repair and a15_predictor). At seed 0 the unshared predictor is re-evaluated on the
    first STOP_RULE_ROWS probe rows of each fold and the unit raises "STOP RULE" on a mismatch (stop_rule=False only in tests of the unshared path).
    skip_e1_k2: arm ids whose deployed E1 and E1b(a) are not read when k >= 2 (A13r_a15, item 4); a15_tag: A15 reference draw (0 = main).
    Returns a list of tidy rows: VPR/mass per (arm, feature) pooled over folds; loss per arm pooled over folds (probe rows, same for all
    arms); E1b(a) counterfactual dominance rate for tables with >= 2 constrained features. Plan s3 lines 133-138."""
    feats = feats[:MAX_CONSTRAINED_FEATURES]
    cols = [c for _, c, _ in feats]
    signs = [s for _, _, s in feats]
    multi = len(cols) >= 2
    clip = task == "clf"
    pooled = {}   # (arm, feat) -> [pairs, viol, mass_sum, n_incl, n_excl, n_flat]
    ys, preds, dom, inside = [], {}, {}, {}
    for f, (tr, te) in enumerate(folds):
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        pi = probe_rows(seed * 100 + f, len(te), probe)
        Xp, yp = Xte[pi], yte[pi]
        ys.append(yp)
        predict = None if a16_only else (fit_fn(Xtr, ytr, fold=f, tr=tr) if getattr(fit_fn, "wants_fold", False) else fit_fn(Xtr, ytr))
        arms = {} if a16_only else {base_arm: predict}
        repaired, node_arms, a15_arm = set(), [], None
        node_kind = {}
        for kind in ("pava", "sort"):
            if kind in rep_arms and not a16_only:
                arms[rep_arms[kind]] = compose_additive_repair(predict, Xtr, cat, cols, signs, kind, clip=clip)   # UNSHARED (stop rule)
                repaired.add(rep_arms[kind])
                node_arms.append(rep_arms[kind])
                node_kind[rep_arms[kind]] = kind
        a15s = None
        if "a15" in rep_arms and not a16_only:
            a15_arm = rep_arms["a15"]
            arms[a15_arm] = a15_predictor(predict, Xtr, cols, signs, seed * 100 + f, a15_tag)   # UNSHARED reference implementation
            a15s = A15Shared(predict, Xtr, cols, signs, seed * 100 + f, a15_tag)
            repaired.add(a15_arm)
        if "a16" in rep_arms:
            ncal = int(round(A16_CAL_FRACTION * len(tr)))
            rs = np.random.RandomState(seed * 100 + f + 7)
            perm = rs.permutation(len(tr))
            cal_i, prop_i = perm[:ncal], perm[ncal:]
            pp = (fit_cal_fn or fit_fn)(Xtr[prop_i], ytr[prop_i])
            for a in a16_alphas:
                g, ws = a16_fit(pp, Xtr[cal_i], Xtr[prop_i], cols, signs, a, seed * 100 + f)
                arms[f"{rep_arms['a16']}_a{int(round(a * 100)):02d}"] = g
                repaired.add(f"{rep_arms['a16']}_a{int(round(a * 100)):02d}")
        ins = rows_inside(Xtr, Xp, cols, cat) if node_arms else None
        xg_cache, base_F, grid_cache, domb_cache = {}, {}, {}, {}
        node_pred, node_parts, a15_pt, f0_base = {}, None, None, None
        for arm, g in arms.items():
            if arm in node_kind:   # loss pass: one node evaluation for every node arm of the fold
                if node_parts is None:
                    byk, node_parts = node_multi_predict(predict, Xtr, cat, cols, signs, sorted(set(node_kind.values())), Xp, clip=clip, f0=f0_base)
                    node_pred = {a_: byk[k_] for a_, k_ in node_kind.items()}
                pr = node_pred[arm]
            elif arm == a15_arm:
                pr, a15_pt = a15s.predict_with_parts(Xp, f_own=f0_base)
            else:
                pr = np.asarray(g(Xp), float)
                if arm == base_arm:
                    f0_base = pr
            preds.setdefault(arm, []).append(pr)
            if arm in node_arms:
                inside.setdefault(arm, []).append((ins, yp, pr))
            sub = (arm in repaired) and multi
            if sub and seed not in E1_SUBSET_SEEDS:
                continue   # plan s10.18: repaired arms on k >= 2 tables read E1 and E1b(a) at seed 0 only
            if multi and arm in skip_e1_k2:
                continue   # plan s10.20 item 4: A13r-A15a deployed E1 and E1b(a) at k >= 2 are not read
            nr = min(E1_SUBSET_ROWS, len(Xp)) if sub else len(Xp)
            Xe = Xp[:nr]
            for name, c, s in feats:
                if c not in xg_cache:
                    xg_cache[c] = (grid_fn or knn_grid)(Xtr, Xp, c, cat, ngrid=ngrid, lo=grid_lo, hi=grid_hi)   # AM-11 (sensitivity i): grid_fn=None -> unchanged
                xg = xg_cache[c][:nr]
                if not (arm == base_arm or e1_repaired or arm in repaired):
                    continue
                if arm in node_kind:
                    if (c, nr) not in grid_cache:
                        grid_cache[(c, nr)] = node_grid_curves(predict, Xtr, cat, cols, signs, sorted(set(node_kind.values())), c, Xe, xg, node_parts, clip)
                    F = grid_cache[(c, nr)][node_kind[arm]]
                elif arm == a15_arm:
                    fown = base_F[c][:nr] if c in base_F else curves(predict, Xe, c, xg)
                    F = a15s.curve(Xe, c, xg, fown, a15_pt)
                else:
                    F = curves(g, Xe, c, xg)
                    if arm == base_arm:
                        base_F[c] = F
                if (stop_rule and seed == 0 and (STOP_RULE_ALL_FEATURES or c == cols[0])
                        and ((arm in node_kind and (STOP_RULE_SORT_ARMS or node_kind[arm] == "pava")) or arm == a15_arm)):
                    _stop_check(arm, name, c, s, xg, F, g, Xe, tol, flat_floor, len(cols), predict=predict, base_shared=base_F.get(c))
                if curve_sink is not None and arm == base_arm:
                    curve_sink[(arm, name, f)] = (xg.copy(), np.asarray(F, float).copy())
                m = curve_vpr(xg, F, s, tol, flat_abs_floor=flat_floor)
                acc = pooled.setdefault((arm, name), [0, 0, 0.0, 0, 0, 0])
                acc[0] += m["pairs"]; acc[1] += m["viol_pairs"]; acc[2] += m["mass_sum"]; acc[3] += m["n_incl"]; acc[4] += m["n_excl"]; acc[5] += m["n_flat"]
            if dominance and multi:   # E1b(a): counterfactual dominance pairs (plan s3 line 135; subset rule s10.18)
                S = Xe[:, cols] * np.asarray(signs)[None, :]
                ge = (S[None, :, :] >= S[:, None, :]).all(2)
                gt = (S[None, :, :] > S[:, None, :]).any(2)
                ii, jj = np.nonzero(ge & gt)
                cap_pairs = E1_SUBSET_PAIRS if sub else max_dom_pairs
                if len(ii) > cap_pairs:   # plan s3 E1b(a): "up to 1,000 such pairs per fold"; 200 for the repaired-arm subset
                    sel = np.random.RandomState(seed * 100 + f + 11).choice(len(ii), cap_pairs, replace=False)
                    ii, jj = ii[sel], jj[sel]
                if len(ii):
                    Xa = Xe[ii]
                    Xb = Xa.copy()
                    Xb[:, cols] = Xe[jj][:, cols]
                    if arm in node_kind:   # g(Xa) = loss-pass value of those probe rows; x' read with one node evaluation shared by the kinds
                        fa = pr[:nr][ii]
                        if nr not in domb_cache:
                            domb_cache[nr] = node_multi_predict(predict, Xtr, cat, cols, signs, sorted(set(node_kind.values())), Xb, clip=clip)[0]
                        fb = domb_cache[nr][node_kind[arm]]
                    elif arm == a15_arm:
                        fa, fb = pr[:nr][ii], np.asarray(g(Xb), float)
                    else:
                        fa, fb = np.asarray(g(Xa), float), np.asarray(g(Xb), float)
                    rg = float(max(np.ptp(pr), 1e-12))
                    r = dominance_violations(fa, fb, rg, tol)
                    d = dom.setdefault(arm, [0, 0])
                    d[0] += r["n"]; d[1] += r["viol"]
    out = []
    yall = np.concatenate(ys)
    for (arm, name), (pairs, viol, mass, n_incl, n_excl, n_flat) in pooled.items():
        out.append(row(table, seed, arm, "vpr", viol / pairs if pairs else np.nan, feature=name))
        out.append(row(table, seed, arm, "vpr_mass", mass / pairs if pairs else np.nan, feature=name))
        out.append(row(table, seed, arm, "excl_share", n_excl / max(n_incl + n_excl + n_flat, 1), feature=name))
        if flat_floor is not None:
            out.append(row(table, seed, arm, "flat_share", n_flat / max(n_incl + n_excl + n_flat, 1), feature=name))
    for arm, p in preds.items():
        out.append(row(table, seed, arm, "loss", loss(task, yall, np.concatenate(p))))
    for arm, (n, v) in dom.items():
        out.append(row(table, seed, arm, "e1b_rate", v / n if n else np.nan))
    for arm, parts in inside.items():   # plan s10.19: loss on rows with every x_j inside its node range, and the share outside it
        ins = np.concatenate([p[0] for p in parts])
        yy, pp = np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
        out.append(row(table, seed, arm, "outside_share", float(1.0 - ins.mean())))
        out.append(row(table, seed, arm, "loss_inside", loss(task, yy[ins], pp[ins]) if ins.any() else np.nan))
    return out


def compare_fold(task, seed, f, tr, te, X, y, cat, feats, fit_fn, kind="pava", probe=20):
    """One outer fold of checks S1/S2 (plan s10.18): returns dict(y, additive, nested, base) on the first `probe` probe rows of the fold."""
    feats = feats[:MAX_CONSTRAINED_FEATURES]
    cols, signs = [c for _, c, _ in feats], [s for _, _, s in feats]
    clip = task == "clf"
    Xtr, ytr = X[tr], y[tr]
    pi = probe_rows(seed * 100 + f, len(te), probe)
    Xp, yp = X[te][pi], y[te][pi]
    predict = fit_fn(Xtr, ytr)
    return dict(y=yp, additive=np.asarray(compose_additive_repair(predict, Xtr, cat, cols, signs, kind, clip=clip)(Xp), float),
                nested=np.asarray(compose_nested_repair(predict, Xtr, cat, cols, signs, kind, clip=clip)(Xp), float),
                base=np.asarray(predict(Xp), float))


def summarize_compare(task, y_table, parts, k):
    """Pools the per-fold dicts of compare_fold. Median absolute difference of the repaired predictions as a share of the output range (range of
    y over the table for regression, 1 for probabilities); relative loss difference (nested - additive) / additive. No decision rule."""
    ya, pa, pn, pb = (np.concatenate([p[key] for p in parts]) for key in ("y", "additive", "nested", "base"))
    rng = 1.0 if task == "clf" else float(np.ptp(y_table))
    la, ln, lb = loss(task, ya, pa), loss(task, ya, pn), loss(task, ya, pb)
    return dict(n_rows=int(len(ya)), n_folds=len(parts), k=k, median_abs_diff_share=float(np.median(np.abs(pa - pn)) / rng),
                mean_abs_diff_share=float(np.mean(np.abs(pa - pn)) / rng), max_abs_diff_share=float(np.max(np.abs(pa - pn)) / rng), output_range=rng,
                loss_additive=la, loss_nested=ln, loss_base=lb, rel_loss_diff=float((ln - la) / la), abs_rel_loss_diff=float(abs(ln - la) / la))


def compare_additive_nested(task, seed, folds, X, y, cat, feats, fit_fn, kind="pava", probe=20):
    """Checks S1 (development tables) and S2 (A2-nest, held-out, exploratory) of plan s10.18: additive (plan s10.18/s10.19) against nested A2
    on the first `probe` probe rows of every fold. Needs k >= 2 constrained features."""
    parts = [compare_fold(task, seed, f, tr, te, X, y, cat, feats, fit_fn, kind, probe) for f, (tr, te) in enumerate(folds)]
    return summarize_compare(task, y, parts, min(len(feats), MAX_CONSTRAINED_FEATURES))

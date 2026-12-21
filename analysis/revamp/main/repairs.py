"""Post-hoc monotone repairs of the C02 main study: A2/A5 grid PAVA, A8 rearrangement, A15 reshaping, A16 conformal alignment.

All repairs work on ONE-FEATURE CURVES: F[r, g] = model output for probe row r with the constrained feature set to grid value
x[r, g]; x[r] is strictly increasing in g (callers dedup, as p07_run.dedup does). `sign` is +1 (output non-decreasing in the
feature) or -1 (non-increasing). Repairs never see labels. Plan: research/revamp/topic/C02_HELDOUT_PLAN.md ("plan").
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------------------------------------------------
# PAVA core (shared by A2, A5 and A15)
# --------------------------------------------------------------------------------------------------------------------


def pava_blocks(y):
    """L2 isotonic (non-decreasing) fit of y. Returns (block_values, block_counts); the fit is np.repeat(values, counts)."""
    vals, wts = [], []
    for v in np.asarray(y, float):
        vals.append(v)
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2 = vals.pop(), wts.pop()
            v1, w1 = vals.pop(), wts.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
    return np.array(vals), np.array(wts)


def pava(y, inc=True):
    """L2 isotonic fit, increasing if inc else decreasing."""
    y = np.asarray(y, float)
    if len(y) == 0:
        return y.copy()
    if not inc:
        return -pava(-y, True)
    v, w = pava_blocks(y)
    return np.repeat(v, w)


# --------------------------------------------------------------------------------------------------------------------
# A2 / A5: grid PAVA projection
# --------------------------------------------------------------------------------------------------------------------


def grid_pava_curves(F, sign):
    """A2 (TabPFN) and A5 (LightGBM) grid PAVA projection (plan s2 line 77-78: 'per row and constrained feature: L2 isotonic fit
    along a 21-point grid'). Returns the projected curves, same shape as F. Identity on a curve that is already monotone."""
    F = np.asarray(F, float)
    return np.vstack([pava(f, inc=(sign > 0)) for f in F]) if len(F) else F.copy()


def grid_pava_readoff(F, own_idx, sign):
    """Read-off at the row's own grid node (plan s2 line 77: 'read-off at the row's own value'; s2.1 line 115: own value is a grid node
    so the repaired value equals f at the own value only if PAVA leaves that node unchanged)."""
    P = grid_pava_curves(F, sign)
    return P[np.arange(len(P)), np.asarray(own_idx, int)]


# --------------------------------------------------------------------------------------------------------------------
# A8: rearrangement (Chernozhukov, Fernandez-Val, Galichon 2009)
# --------------------------------------------------------------------------------------------------------------------


def rearrange_curves(F, sign):
    """A8a/A8b monotone rearrangement (plan s2 line 80: 'sort the grid outputs'). Increasing -> ascending sort of each row's curve;
    decreasing -> descending. Reuses the forward passes of A2. Identity on monotone curves."""
    F = np.asarray(F, float)
    S = np.sort(F, axis=1)
    return S if sign > 0 else S[:, ::-1].copy()


def rearrange_readoff(F, own_idx, sign):
    """Rearranged value at the row's own node (read-off, same convention as A2)."""
    R = rearrange_curves(F, sign)
    return R[np.arange(len(R)), np.asarray(own_idx, int)]


# --------------------------------------------------------------------------------------------------------------------
# P3-07 / plan s10.19: node read-off of A2, A5, A8a, A8b, A13r (fit on the 21 kNN-quantile nodes only, read at x_j by interpolation)
# --------------------------------------------------------------------------------------------------------------------


def pava_weighted(y, w, inc=True):
    """Weighted L2 isotonic fit (pool adjacent violators), increasing if inc else decreasing. Returns an array of len(y)."""
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    if len(y) == 0:
        return y.copy()
    if not inc:
        return -pava_weighted(-y, w, True)
    vals, wts, cnt = [], [], []
    for v, wi in zip(y, w):
        vals.append(v)
        wts.append(wi)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


def rearrange_weighted(y, w, sign):
    """Weighted monotone rearrangement of node values y (multiplicities w, integer counts): the multiset of values (each repeated w times) is
    sorted (ascending for sign > 0, descending otherwise) and each unique node takes the mean of its own slice of the sorted multiset. With
    all w = 1 this is plain sorting (A8)."""
    y = np.asarray(y, float)
    w = np.asarray(w, int)
    s = np.sort(np.repeat(y, w))
    if sign < 0:
        s = s[::-1]
    ends = np.cumsum(w)
    starts = ends - w
    return np.array([s[a:b].mean() for a, b in zip(starts, ends)])


def node_fit_row(xn, fn, sign, kind):
    """One row: nodes xn (sorted ascending, may repeat), f at the nodes fn. Repeated node values are merged (value = mean of f over the group,
    weight = multiplicity); the monotone fit ('pava' weighted isotonic, 'sort' weighted rearrangement) is returned on the unique nodes."""
    ux, inv, cnt = np.unique(np.asarray(xn, float), return_inverse=True, return_counts=True)
    fv = np.bincount(inv, weights=np.asarray(fn, float)) / cnt
    fit = pava_weighted(fv, cnt, inc=(sign > 0)) if kind == "pava" else rearrange_weighted(fv, cnt, sign)
    return ux, fit


def node_readoff(XN, FN, xq, sign, kind):
    """A2/A5/A8/A13r repaired value Pi_j(x) of every row: fit on the nodes only (own value NOT a node), read at xq by linear interpolation,
    constant beyond the first and last node. XN, FN: (n, 21); xq: (n,). Returns (values, inside) where inside = xq in [min node, max node]."""
    out = np.empty(len(xq))
    inside = np.empty(len(xq), bool)
    for i in range(len(xq)):
        ux, fit = node_fit_row(XN[i], FN[i], sign, kind)
        out[i] = np.interp(xq[i], ux, fit)
        inside[i] = ux[0] <= xq[i] <= ux[-1]
    return out, inside


# --------------------------------------------------------------------------------------------------------------------
# A15: Prediction Rule Reshaping, black-box method (Bonakdarpour et al. 2018, arXiv 1805.06439, section 2.1, BBOPT/IISO)
# --------------------------------------------------------------------------------------------------------------------


def _tail_blocks(y, sign):
    """PAVA blocks (values, counts) of a tail in the constraint direction `sign` (original orientation)."""
    y = np.asarray(y, float)
    if len(y) == 0:
        return np.array([]), np.array([], dtype=int)
    v, n = pava_blocks(y * sign)
    return v * sign, n


def a15_reshape_point(paths, own_idx, signs):
    """A15 for ONE point: intersecting isotonic regression (IISO), plan s2 line 92-98 (steps 1-3).

    paths: list of R arrays; paths[r] = model values along constrained coordinate r, ordered by increasing coordinate value, the
    point's own copy sitting at own_idx[r]. signs[r] in {+1,-1} (direction of the constraint). Solves exactly
        min sum_r ||g_r - f_r||^2  s.t. each g_r monotone in its direction and g_r(own_r) = c for one common c.
    For fixed c the optimum on each tail is the tail's PAVA fit clipped at c, so with PAVA blocks (v_b, n_b) the objective is the
    convex piecewise quadratic
        h(c) = sum_r (c - f_r(own_r))^2 + sum_blocks n_b max(0, v_b - c)^2   [block on the 'must be <= c' side]
                                        + sum_blocks n_b max(0, c - v_b)^2   [block on the 'must be >= c' side]
    (increasing path: left tail <= c, right tail >= c; decreasing: the reverse). Its derivative is piecewise linear and increasing;
    the root is found exactly by locating the segment where it changes sign. Returns (c, fitted_paths) in the original orientation.
    R = 1 equals the own-node grid PAVA read-off (internal check). NOT equal to A2 since P3-07: A2 now reads a node-only fit by interpolation."""
    R = len(paths)
    own_v, tails = [], []   # tails: (values, counts, side) side=+1 'must be <= c', -1 'must be >= c'
    fs = [np.asarray(p, float) for p in paths]
    for r in range(R):
        f, j, s = fs[r], int(own_idx[r]), signs[r]
        own_v.append(f[j])
        lv, ln = _tail_blocks(f[:j], s)
        rv, rn = _tail_blocks(f[j + 1:], s)
        tails.append(((lv, ln, +1 if s > 0 else -1), (rv, rn, -1 if s > 0 else +1)))
    own_v = np.array(own_v)

    def phi(c):   # h'(c) / 2
        t = float(np.sum(c - own_v))
        for pair in tails:
            for vb, nb, side in pair:
                if len(vb):
                    t += -float(np.sum(nb * np.maximum(0.0, vb - c))) if side > 0 else float(np.sum(nb * np.maximum(0.0, c - vb)))
        return t

    def slope(c):
        t = float(R)
        for pair in tails:
            for vb, nb, side in pair:
                if len(vb):
                    t += float(np.sum(nb[vb > c])) if side > 0 else float(np.sum(nb[vb < c]))
        return t

    pts = [own_v] + [vb for pair in tails for vb, _, _ in pair if len(vb)]
    bps = np.unique(np.concatenate(pts))
    vals = np.array([phi(b) for b in bps])
    k = int(np.argmax(vals >= 0)) if np.any(vals >= 0) else len(bps)
    if k == len(bps):                      # root right of the last breakpoint
        c = bps[-1] - vals[-1] / slope(bps[-1] + 1.0)
    elif vals[k] == 0:
        c = bps[k]
    elif k == 0:                           # root left of the first breakpoint
        c = bps[0] - vals[0] / slope(bps[0] - 1.0)
    else:
        c = bps[k] - vals[k] / slope(0.5 * (bps[k - 1] + bps[k]))
    fitted = []
    for r in range(R):
        f, j = fs[r], int(own_idx[r])
        g = np.empty(len(f))
        g[j] = c
        (lv, ln, ls), (rv, rn, rs) = tails[r]
        if j > 0:
            gl = np.repeat(lv, ln.astype(int))
            g[:j] = np.minimum(gl, c) if ls > 0 else np.maximum(gl, c)
        if j + 1 < len(f):
            gr = np.repeat(rv, rn.astype(int))
            g[j + 1:] = np.minimum(gr, c) if rs > 0 else np.maximum(gr, c)
        fitted.append(g)
    return float(c), fitted


def a15_reshape(point_paths, point_own, signs):
    """A15 reshaped predictions f*(x_i) for a batch of points (plan s2 line 93: 'returns reshaped predictions for those points only').
    point_paths[i] = list of R path arrays, point_own[i] = list of R own indices, signs = list of R directions."""
    return np.array([a15_reshape_point(p, o, signs)[0] for p, o in zip(point_paths, point_own)])


def a15_single_feature_curves(F, sign):
    """R = 1 reshaping over a whole curve set equals grid PAVA on the same reference points (plan s2 line 98 (ii), s2.1 line 115)."""
    return grid_pava_curves(F, sign)


# --------------------------------------------------------------------------------------------------------------------
# A16: conformal property alignment (Overman et al. NeurIPS 2024, arXiv 2406.18777, Algorithm 1, sections 3.2 and 4.1)
# --------------------------------------------------------------------------------------------------------------------


def a16_violation_sizes(f1, f2, x1, x2, sign):
    """Size v of the interval-separated violation for tester draws (plan s2 line 104). For a pair ordered by the feature, a monotone
    function of direction `sign` needs sign*(f_hi - f_lo) >= 0; v = -sign*(f_hi - f_lo) (positive = violation). With the set predictor
    F(x) = [f - d_minus, f + d_plus] the tester rejects iff v > d_plus + d_minus, so only the width w = d_plus + d_minus matters.
    Pairs with x1 == x2 carry v = -inf (never rejected)."""
    f1, f2, x1, x2 = (np.asarray(a, float) for a in (f1, f2, x1, x2))
    lo_is_1 = x1 <= x2
    f_lo = np.where(lo_is_1, f1, f2)
    f_hi = np.where(lo_is_1, f2, f1)
    v = -sign * (f_hi - f_lo)
    return np.where(x1 == x2, -np.inf, v)


def a16_calibrate(v, alpha):
    """Conformal risk control for the tester-rejection loss (plan s2 line 105; Table 1 alpha in {0.1, 0.05, 0.01}).
    Loss L_i(w) = 1[v_i > w] is non-increasing in the band width w and bounded by B = 1. Choose the smallest w in {0} u {v_i > 0}
    with n/(n+1) * mean_i L_i(w) + B/(n+1) <= alpha. If none exists (n < 1/alpha - 1) return the largest v and flag unattainable.
    Returns dict(w, d_plus, d_minus, emp_rate, attained). The plan fixes (d_plus, d_minus) as a pair but only their sum enters the
    tester; the symmetric split d_plus = d_minus = w/2 is used [NV: the paper's own split of the pair was not read for this build]."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return dict(w=0.0, d_plus=0.0, d_minus=0.0, emp_rate=0.0, attained=False, n=0)
    cands = np.unique(np.concatenate([[0.0], v[v > 0]]))
    best, attained = float(cands[-1]), False
    for w in cands:
        risk = (n / (n + 1.0)) * float(np.mean(v > w)) + 1.0 / (n + 1.0)
        if risk <= alpha + 1e-15:
            best, attained = float(w), True
            break
    return dict(w=best, d_plus=best / 2, d_minus=best / 2, emp_rate=float(np.mean(v > best)), attained=attained, n=n)


def a16_offset(x, knots, w, sign):
    """Data-independent monotone offset in the constrained feature (plan s2 line 106; paper section 4.1): k quantile knots of the
    feature (from the proper-train rows), linear interpolation from -w/2 at the lowest knot to +w/2 at the highest for an increasing
    constraint (+d_plus at the lowest down to -d_minus at the highest for a decreasing one). w = 0 gives a zero offset (identity)."""
    knots = np.asarray(knots, float)
    ramp = np.linspace(-w / 2.0, w / 2.0, len(knots))
    return sign * np.interp(np.asarray(x, float), knots, ramp)


def a16_adjust_curves(F, X, knots, w, sign):
    """Adjusted curves F + offset(x) (plan s2 line 106). Tolerance-based: residual violations smaller than the band are hidden, larger
    ones may remain (plan s2 line 107, 109; E3 note line 116: A16 shows a non-zero E1 by design and is ranked in its own column)."""
    return np.asarray(F, float) + a16_offset(X, knots, w, sign)


def clip_probs(p, eps=1e-4):
    """Same clip for every arm before log loss (plan s2.1 line 116)."""
    return np.clip(np.asarray(p, float), eps, 1 - eps)

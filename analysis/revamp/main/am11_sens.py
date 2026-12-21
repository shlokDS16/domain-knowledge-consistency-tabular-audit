"""AM-11 (proposal): E1 grid sensitivities (i) and (ii) of plan s3 line 135 for A1 (and A3), built from existing code paths. NEW file; pure numpy.

(i)  marginal_grid: the P01 marginal-quantile grid, unclipped: the 21 quantiles (5% to 95%) of the constrained feature over ALL training rows, the same
     for every probe row, no own value (same definition as the E10 counterfactual path, executors._e10_curve_rows). Plugs into run_repair_suite as
     `grid_fn` (staged change in engine.py would be one argument; see AM11_PROPOSAL.md s2).
(ii) density_mask / curve_vpr_density: "keep a probe point only if its distance to its 10th nearest training row is at most the 95th percentile of the
     leave-one-out value over training rows" (plan s3 line 135 (ii)). Distance = the neighbour-search distance of engine.knn_neighbors on ALL columns
     (standardised numerics after training-median fill, plus the categorical mismatch count); a probe point is the probe row with the constrained
     feature set to the grid value. Dropped points are removed before the adjacent-pair rule of endpoints.curve_vpr (NaN x is dropped by dedup_rows),
     so the two grid neighbours of a dropped point become adjacent. [NV: the plan does not say how pairs are formed across a dropped point.]
     This is reading A (D0027), the primary reading.
     Reading B (D0030, S23; disclosed alternative implementation of the same sensitivity (ii), computed from the same saved curves): curve_vpr_density_b. A pair
     counts only if its two points are adjacent on the full deduplicated grid (the grid of the frozen curve_vpr: sorted by x, first of each distinct x, NaN x
     dropped) AND both endpoints are kept; a dropped point removes the pairs it belongs to and nothing bridges the gap. Row range and flat-row floor use the
     kept points (as in A); a row needs at least MIN_ADMISSIBLE_PAIRS such pairs. With every point kept B equals the frozen curve_vpr.
"""
from __future__ import annotations

import numpy as np

from constants import E1_TOLERANCE, MIN_ADMISSIBLE_PAIRS
from endpoints import curve_vpr, dedup_rows

NGRID = 21


def marginal_grid(Xtr, Xq, col, catmask=None, k=None, ngrid=NGRID, lo=0.05, hi=0.95):
    """(n_query, ngrid) marginal quantile grid; NaN in the training column is ignored (nanquantile; identical to np.quantile when there is none)."""
    q = np.nanquantile(np.asarray(Xtr, float)[:, col], np.linspace(lo, hi, ngrid))
    return np.tile(q, (len(Xq), 1))


def _std_fill(Xtr, Xs):
    """Training-median fill (engine.train_medians / fill_nan semantics) then standardise with training mean and std."""
    import engine as EN
    med = EN.train_medians(Xtr)
    A = EN.fill_nan(np.asarray(Xtr, float), med)
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd == 0, 1, sd)
    return (A - mu) / sd, [(EN.fill_nan(np.asarray(X, float), med) - mu) / sd for X in Xs]


def _d2(B, A, Bc, Ac, catmask, chunk=500):
    """Squared distance of every row of B to every row of A (generator of (start, block)); categorical columns add a 0/1 mismatch."""
    nm = ~catmask
    a2 = (A[:, nm] ** 2).sum(1)
    cats = np.where(catmask)[0]
    for s in range(0, len(B), chunk):
        b = B[s:s + chunk][:, nm]
        d = (b ** 2).sum(1)[:, None] + a2[None, :] - 2 * b @ A[:, nm].T
        for c in cats:
            d = d + (Bc[s:s + chunk, c][:, None] != Ac[:, c][None, :])
        yield s, np.maximum(d, 0.0)


def density_threshold(Xtr, catmask, m=10, q=0.95):
    """q-quantile over training rows of the squared distance to their m-th nearest OTHER training row (leave-one-out)."""
    A, _ = _std_fill(Xtr, [])
    Xr = np.asarray(Xtr, float)
    m = min(m, len(A) - 1)
    out = np.empty(len(A))
    for s, d in _d2(A, A, Xr, Xr, catmask):
        d[np.arange(len(d)), s + np.arange(len(d))] = np.inf        # leave the row itself out
        out[s:s + len(d)] = np.partition(d, m - 1, axis=1)[:, m - 1]
    return float(np.quantile(out, q))


def density_mask(Xtr, Xp, col, xg, catmask, m=10, q=0.95, thr=None):
    """(n_rows, n_grid) bool: True where the probe point (Xp[i] with column `col` set to xg[i, j]) is within the density limit."""
    thr = density_threshold(Xtr, catmask, m, q) if thr is None else thr
    n, g = xg.shape
    P = np.repeat(np.asarray(Xp, float), g, axis=0)
    P[:, col] = np.asarray(xg, float).reshape(-1)
    A, (B,) = _std_fill(Xtr, [P])
    Xr = np.asarray(Xtr, float)
    m = min(m, len(A))
    d10 = np.empty(len(P))
    for s, d in _d2(B, A, P, Xr, catmask):
        d10[s:s + len(d)] = np.partition(d, m - 1, axis=1)[:, m - 1]
    return (d10 <= thr).reshape(n, g) & np.isfinite(np.asarray(xg, float))   # a NaN grid value (NaN neighbour values, e.g. 196 horsepower) is never a kept point


def curve_vpr_density(xg, F, sign, mask, tol, flat_abs_floor=None):
    """E1 on the kept points only (see module note)."""
    return curve_vpr(np.where(mask, xg, np.nan), F, sign, tol, flat_abs_floor=flat_abs_floor)


def curve_vpr_density_b(xg, F, sign, mask, tol=E1_TOLERANCE, flat_abs_floor=None, min_pairs=MIN_ADMISSIBLE_PAIRS):
    """Reading B (D0030): E1 over the pairs that are adjacent on the full deduplicated grid and have both endpoints kept. Same keys as endpoints.curve_vpr."""
    rows = dedup_rows(xg, F)
    mrows = dedup_rows(xg, np.asarray(mask, float))          # same x, same stable sort, same first-of-distinct rule: aligned with rows
    n_incl = n_excl = n_flat = pairs = viol = rows_any = 0
    mass = 0.0
    for (xs, fs), (_, ms) in zip(rows, mrows):
        ms = ms > 0.5
        pv = ms[:-1] & ms[1:]
        npair = int(pv.sum())
        if npair < max(min_pairs, 1):
            n_excl += 1
            continue
        rg = float(fs[ms].max() - fs[ms].min())
        if flat_abs_floor is not None and rg < 100.0 * flat_abs_floor:
            n_flat += 1
            continue
        d = (np.diff(fs) * sign)[pv]
        n_incl += 1
        pairs += npair
        if rg > 0:
            ta = tol * rg
            v = d < -ta
            viol += int(v.sum())
            rows_any += int(v.any())
            mass += float(np.maximum(0.0, -d - ta).sum() / rg)
    return dict(n_rows=len(rows), n_incl=n_incl, n_excl=n_excl, n_flat=n_flat, flat_share=n_flat / max(len(rows), 1), pairs=pairs, viol_pairs=viol, rows_any=rows_any, mass_sum=mass,
                vpr=(viol / pairs if pairs else float("nan")), mass=(mass / pairs if pairs else float("nan")),
                excl_share=n_excl / max(len(rows), 1))

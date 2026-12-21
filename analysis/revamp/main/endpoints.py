"""Endpoints of plan s3: violation pair rate (E1), violation mass, E1b(a) counterfactual dominance pairs, loss and price (E2).

Pure numpy; no model, no file access. Pair definition = P01 / p07_run.curve_metrics: adjacent distinct grid points of the row's
in-support grid; 'range' = max - min of the output over the row's grid; tolerance is a share of that range (plan s3 lines 133-134).
"""
from __future__ import annotations

import numpy as np

from constants import CLF_CLIP, E1_TOLERANCE, MIN_ADMISSIBLE_PAIRS


def dedup_rows(x, f):
    """Per row: sort by x, keep the first of each distinct x (plan s3 line 133: only grid points inside the neighbour range count)."""
    out = []
    for r in range(len(x)):
        o = np.argsort(x[r], kind="stable")
        xs, fs = x[r][o], f[r][o]
        keep = np.concatenate([[True], np.diff(xs) > 0])
        out.append((xs[keep], fs[keep]))
    return out


def curve_vpr(x, f, sign, tol=E1_TOLERANCE, min_pairs=MIN_ADMISSIBLE_PAIRS, flat_abs_floor=None):
    """E1 on in-support curves (plan s3 line 133-134 (iv)). x, f: (n_rows, n_grid). A pair violates when
    sign * (f_next - f_prev) < -tol * range_row. Rows with fewer than min_pairs admissible pairs are excluded and their share
    reported. Returns counts (so folds can be pooled) plus vpr and violation mass (mean decrease beyond tolerance as a share of range,
    plan s3 line 134 (iii))."""
    rows = dedup_rows(x, f)
    n_incl = n_excl = n_flat = pairs = viol = rows_any = 0
    mass = 0.0
    for xs, fs in rows:
        npair = len(xs) - 1
        if npair < max(min_pairs, 1):
            n_excl += 1
            continue
        rg = float(fs.max() - fs.min())
        if flat_abs_floor is not None and rg < 100.0 * flat_abs_floor:   # red-team F5: flat row, relative noise inflated; excluded, share printed
            n_flat += 1
            continue
        d = np.diff(fs) * sign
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


def pool_vpr(parts):
    """Pool per-fold curve_vpr dicts into one pooled VPR (pairs-weighted)."""
    pairs = sum(p["pairs"] for p in parts)
    viol = sum(p["viol_pairs"] for p in parts)
    return viol / pairs if pairs else float("nan")


def dominance_violations(fx, fxp, out_range, tol=E1_TOLERANCE):
    """E1b(a) counterfactual dominance pairs (plan s3 line 135): x' = x with its constrained features replaced by those of a dominating
    probe row z; violation if f(x') < f(x) - tol * range."""
    fx, fxp = np.asarray(fx, float), np.asarray(fxp, float)
    if len(fx) == 0:
        return dict(n=0, viol=0, rate=float("nan"))
    v = int((fxp < fx - tol * out_range).sum())
    return dict(n=int(len(fx)), viol=v, rate=v / len(fx))


def loss(task, y, p):
    """Price metric (plan s2.1 line 112, s3 line 138): RMSE (regression) or log loss (classification), probabilities clipped to
    [1e-4, 1-1e-4] for every arm (plan s2.1 line 116). Never accuracy."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if task == "clf":
        p = np.clip(p, CLF_CLIP, 1 - CLF_CLIP)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(np.sqrt(np.mean((p - y) ** 2)))


def price(loss_repaired, loss_base):
    """E2 Pi_r = loss(base + repair) / loss(base) - 1 (plan s3 line 138)."""
    return loss_repaired / loss_base - 1.0


def log_ratio(num, den):
    """log(loss ratio), the loss-based table value (plan s4 line 150)."""
    return float(np.log(num / den))

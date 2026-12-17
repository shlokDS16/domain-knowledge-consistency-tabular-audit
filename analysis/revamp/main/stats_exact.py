"""Exact small-sample statistics for the C02 analysis (plan s4 line 150, s5 lines 176-180, s10.7).

Signed-rank test by enumerating all 2^m sign patterns (zero differences dropped, midranks for ties, exact with ties);
Hodges-Lehmann estimate and exact Walsh-average interval with the achieved coverage; Holm; attainability rule.
No normal approximation anywhere.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata

from constants import ALPHA, CI_LEVEL, HOLM_K

ENUM_MAX_M = 22   # 2^22 patterns; plan sizes are m <= 17


def signed_rank_stat(d):
    """T+ = sum of midranks of |d| over positive d (zeros already dropped). Plan s4 line 150."""
    d = np.asarray(d, float)
    r = rankdata(np.abs(d), method="average")
    return float(r[d > 0].sum())


def signed_rank_null(abs_d):
    """All 2^m values of T+ under the sign-flip null, enumerated (plan s5 line 176). Ranks are midranks of |d|."""
    r2 = np.rint(2 * rankdata(np.abs(np.asarray(abs_d, float)), method="average")).astype(np.int64)   # doubled -> integers
    m = len(r2)
    if m > ENUM_MAX_M:
        raise ValueError(f"m={m} exceeds enumeration cap {ENUM_MAX_M}")
    if m == 0:
        return np.array([0.0])
    codes = np.arange(2 ** m, dtype=np.int64)
    bits = ((codes[:, None] >> np.arange(m)[None, :]) & 1).astype(np.int64)
    return (bits @ r2) / 2.0


def min_attainable_p(m, alternative="less"):
    """Smallest attainable exact p: 2^-m one-sided, 2^(1-m) two-sided (plan s4 line 149)."""
    if m <= 0:
        return 1.0
    return 2.0 ** (-m) if alternative != "two-sided" else min(1.0, 2.0 ** (1 - m))


def signed_rank_exact(d, alternative="less", null=0.0):
    """Exact signed-rank test of d - null.
    alternative: 'less' (H: median < null), 'greater', 'two-sided'.  Plan s4 line 150 and s5 line 176.
    Zero differences are dropped and m falls accordingly (s4 line 150). Returns dict(p, m, n_dropped, stat, min_p)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)] - null
    nz = d[d != 0.0]
    m = int(len(nz))
    out = dict(m=m, n_dropped=int(len(d) - m), alternative=alternative)
    if m == 0:
        return dict(out, p=1.0, stat=0.0, min_p=1.0)
    t_obs = signed_rank_stat(nz)
    null_t = signed_rank_null(np.abs(nz))
    eps = 1e-9
    p_le = float(np.mean(null_t <= t_obs + eps))
    p_ge = float(np.mean(null_t >= t_obs - eps))
    if alternative == "less":
        p = p_le
    elif alternative == "greater":
        p = p_ge
    elif alternative == "two-sided":
        p = min(1.0, 2 * min(p_le, p_ge))
    else:
        raise ValueError(alternative)
    return dict(out, p=p, stat=t_obs, min_p=min_attainable_p(m, alternative))


def family_attainable(m, k=HOLM_K, alpha=ALPHA):
    """Attainability rule (plan s4 line 149, s10.2 line 260): a Holm family of size k runs confirmatory only if
    2^-m <= alpha/k.  k=3 -> m >= 6; k=4 -> m >= 7."""
    return min_attainable_p(m, "less") <= alpha / k + 1e-15


def walsh_averages(x):
    x = np.asarray(x, float)
    i, j = np.triu_indices(len(x))
    return np.sort((x[i] + x[j]) / 2.0)


def hodges_lehmann(x):
    """Pseudo-median: median of the Walsh averages (plan s4 line 150)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.median(walsh_averages(x)))


def _tplus_cdf(m):
    """P(T+ <= c) for integer ranks 1..m, c = 0..m(m+1)/2, by DP over subset sums (exact)."""
    mx = m * (m + 1) // 2
    cnt = [0] * (mx + 1)
    cnt[0] = 1
    for r in range(1, m + 1):
        new = cnt[:]
        for s in range(r, mx + 1):
            new[s] += cnt[s - r]
        cnt = new
    cum, tot = [], 0
    for c in cnt:
        tot += c
        cum.append(tot / 2 ** m)
    return np.array(cum)


def hl_interval(x, level=CI_LEVEL):
    """Exact Hodges-Lehmann interval from Walsh averages (plan s5 line 180, s10.7).
    Interval [W_(c+1), W_(M-c)], c the largest integer with P(T+ <= c) <= (1-level)/2, M = m(m+1)/2.
    Zeros are ordinary values here (the interval uses all finite values). Returns dict(est, lo, hi, coverage, m, c).
    When m is too small for any c >= 0 (m <= 5 at 95 %), the full Walsh range is returned with coverage 1 - 2^(1-m)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = len(x)
    if m == 0:
        return dict(est=float("nan"), lo=float("nan"), hi=float("nan"), coverage=float("nan"), m=0, c=None)
    w = walsh_averages(x)
    M = len(w)
    cdf = _tplus_cdf(m)
    a2 = (1 - level) / 2
    ok = np.where(cdf <= a2 + 1e-12)[0]
    if len(ok) == 0:
        return dict(est=float(np.median(w)), lo=float(w[0]), hi=float(w[-1]), coverage=1 - 2 * float(cdf[0]), m=m, c=-1)
    c = int(ok.max())
    return dict(est=float(np.median(w)), lo=float(w[c]), hi=float(w[M - c - 1]), coverage=1 - 2 * float(cdf[c]), m=m, c=c)


def holm(pvals, alpha=ALPHA):
    """Holm step-down. pvals: dict name -> p. Returns dict name -> dict(p, adj, reject, threshold).
    Thresholds alpha/k, alpha/(k-1), ..., alpha in increasing-p order (k=3: 0.0167, 0.025, 0.05). Plan s5 line 176."""
    names = sorted(pvals, key=lambda n: (pvals[n], n))
    k = len(names)
    out, running, stop = {}, 0.0, False
    for i, n in enumerate(names):
        thr = alpha / (k - i)
        adj = min(1.0, (k - i) * pvals[n])
        running = max(running, adj)
        rej = (not stop) and pvals[n] <= thr + 1e-15
        if not rej:
            stop = True
        out[n] = dict(p=pvals[n], adj=running, reject=bool(rej), threshold=thr)
    return out


def brute_force_p(d, alternative="less", null=0.0):
    """Reference implementation with itertools (used by the tests to check signed_rank_exact)."""
    d = np.asarray(d, float) - null
    nz = d[d != 0]
    m = len(nz)
    r = rankdata(np.abs(nz), method="average")
    t_obs = float(r[nz > 0].sum())
    ts = []
    for signs in itertools.product([0, 1], repeat=m):
        ts.append(sum(ri for ri, s in zip(r, signs) if s))
    ts = np.array(ts)
    ple = float(np.mean(ts <= t_obs + 1e-9))
    pge = float(np.mean(ts >= t_obs - 1e-9))
    return {"less": ple, "greater": pge, "two-sided": min(1.0, 2 * min(ple, pge))}[alternative]

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

import repairs as RP

RNG = np.random.RandomState(0)
TOL = 1e-3


def viol(F, sign):
    """max violation as a share of each row's range"""
    d = np.diff(F, axis=1) * sign
    rg = np.maximum(F.max(1) - F.min(1), 1e-12)
    return (np.maximum(0, -d).max(1) / rg)


@pytest.mark.parametrize("sign", [1, -1])
def test_grid_pava_and_rearrange_monotone_on_random_input(sign):
    F = RNG.randn(60, 22)
    for fn in (RP.grid_pava_curves, RP.rearrange_curves):
        assert viol(fn(F, sign), sign).max() <= TOL


@pytest.mark.parametrize("sign", [1, -1])
def test_repairs_identity_on_monotone_input(sign):
    F = np.sort(RNG.randn(30, 22), axis=1)
    if sign < 0:
        F = F[:, ::-1].copy()
    for fn in (RP.grid_pava_curves, RP.rearrange_curves):
        assert np.allclose(fn(F, sign), F)
    c, fit = RP.a15_reshape_point([F[0]], [7], [sign])
    assert np.isclose(c, F[0, 7]) and np.allclose(fit[0], F[0])


def test_pava_matches_sklearn():
    for _ in range(50):
        y = RNG.randn(25)
        assert np.allclose(RP.pava(y), IsotonicRegression().fit_transform(np.arange(25), y))


def test_a15_single_path_equals_own_node_pava():   # A15 internal check only; the A2 equivalence is withdrawn (P3-07, plan s10.19)
    for _ in range(100):
        f, j, s = RNG.randn(21), RNG.randint(21), RNG.choice([-1, 1])
        c, _ = RP.a15_reshape_point([f], [j], [s])
        assert abs(c - RP.pava(f, s > 0)[j]) < 1e-9


def _cost(c, paths, own, signs):
    t = 0.0
    for f, j, s in zip(paths, own, signs):
        t += (c - f[j]) ** 2
        for sl, left in ((slice(0, j), True), (slice(j + 1, None), False)):
            y = f[sl]
            if len(y) == 0:
                continue
            inc = s > 0
            le = left == inc
            ir = IsotonicRegression(increasing=inc, y_max=c if le else None, y_min=None if le else c)
            t += ((ir.fit_transform(np.arange(len(y)), y) - y) ** 2).sum()
    return t


def test_a15_iiso_matches_independent_convex_solver_and_outputs_monotone():
    for _ in range(40):
        paths = [RNG.randn(9), RNG.randn(13), RNG.randn(7)]
        own = [RNG.randint(9), RNG.randint(13), RNG.randint(7)]
        signs = [RNG.choice([-1, 1]) for _ in range(3)]
        c, fit = RP.a15_reshape_point(paths, own, signs)
        r = minimize_scalar(lambda z: _cost(z, paths, own, signs), bounds=(-6, 6), method="bounded", options=dict(xatol=1e-9))
        assert abs(r.x - c) < 1e-4
        for g, s, j in zip(fit, signs, own):
            assert np.all(np.diff(g) * s >= -1e-12) and abs(g[j] - c) < 1e-12


def test_a16_calibration_controls_empirical_rejection_and_offset_is_monotone():
    v = RNG.randn(400) * 0.3
    for alpha in (0.05, 0.01):
        r = RP.a16_calibrate(v, alpha)
        n = len(v)
        assert r["attained"] and (n / (n + 1)) * r["emp_rate"] + 1 / (n + 1) <= alpha + 1e-12
    x = np.linspace(0, 1, 50)
    kn = np.quantile(x, np.linspace(0, 1, 21))
    for sign in (1, -1):
        off = RP.a16_offset(x, kn, 0.4, sign)
        assert np.all(np.diff(off) * sign >= -1e-12)
        assert np.allclose(RP.a16_offset(x, kn, 0.0, sign), 0)   # identity when no violation seen


def test_a16_zero_violations_gives_zero_width_and_identity():
    F = np.sort(RNG.randn(50, 22), axis=1)
    x = np.sort(RNG.rand(50, 22), axis=1)
    v = RP.a16_violation_sizes(F[:, 3], F[:, 15], x[:, 3], x[:, 15], 1)
    r = RP.a16_calibrate(v, 0.05)
    assert r["w"] == 0.0


def test_readoff_functions_pick_own_node():
    F = RNG.randn(10, 22)
    own = RNG.randint(0, 22, 10)
    assert np.allclose(RP.grid_pava_readoff(F, own, 1), RP.grid_pava_curves(F, 1)[np.arange(10), own])
    assert np.allclose(RP.rearrange_readoff(F, own, -1), RP.rearrange_curves(F, -1)[np.arange(10), own])


def test_clip_probs():
    assert RP.clip_probs([0.0, 1.0]).tolist() == [1e-4, 1 - 1e-4]

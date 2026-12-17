"""Tests of the A11b bridge (AM-03): synthetic data only, no held-out table. They need the lattice venv (C02_LATTICE_PY); skipped when it is absent."""
import os
import time

import numpy as np
import pytest

import lattice_bridge as LB
import models as M

pytestmark = pytest.mark.skipif(not os.path.exists(LB.LATTICE_PY), reason="lattice venv not installed")


@pytest.fixture(autouse=True)
def _fast_and_cleanup():
    M.configure(seed=0, fast=True)
    yield
    M.configure(seed=0, fast=False)
    LB.shutdown()


def data(task="reg", n=300, d=5, seed=0):
    r = np.random.RandomState(seed)
    X = r.randn(n, d)
    z = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.3 * r.randn(n)
    y = z if task == "reg" else (z > 0).astype(float)
    return X, y


MONO = [1, -1, 0, 0, 0]


def probe_monotone(pred, X, j, sign, n=200):
    """All other columns fixed at a random training row; column j on a grid that extends beyond the training range; prediction must be monotone."""
    r = np.random.RandomState(1)
    for _ in range(5):
        base = np.repeat(X[r.randint(len(X))][None, :], n, 0)
        base[:, j] = np.linspace(X[:, j].min() - 2, X[:, j].max() + 2, n)
        p = pred(base)
        assert np.all(np.diff(p) * sign >= -1e-9), (j, sign, np.diff(p).min())


def test_space_has_k16_entries_default_first():
    sp = LB.lattice_space(16)
    assert len(sp) == 16 and sp[0] == {}
    assert all({"lr", "num_keypoints", "depth", "wd"} <= set(c) for c in sp[1:])
    assert all(1e-3 <= c["lr"] <= 1e-2 and 1e-6 <= c["wd"] <= 1e-2 and c["num_keypoints"] in (5, 10, 20) and c["depth"] in (2, 3) for c in sp[1:])
    assert sp == LB.lattice_space(16)                      # deterministic (Sobol seed 0)
    assert LB.lattice_space(64)[:16] == sp                  # K = 64 contains the K = 16 configurations


def test_resolve_cfg_defaults_are_author_defaults():
    c = LB.resolve_cfg({})
    assert (c["lr"], c["wd"], c["num_keypoints"], c["epochs"], c["batch_size"], c["output_keypoints"]) == (1e-3, 0.0, 5, 50, 64, None)
    assert LB.resolve_cfg(dict(depth=3))["output_keypoints"] == 10


@pytest.mark.parametrize("task", ["reg", "clf"])
def test_fit_predict_shape_and_exact_monotonicity(task):
    X, y = data(task)
    pred = LB.fit_lattice(task, X, y, MONO, LB.lattice_space(16)[3], epochs=8)
    p = pred(X[:37])
    assert p.shape == (37,) and np.isfinite(p).all() and p.dtype == float
    if task == "clf":
        assert ((p >= 0) & (p <= 1)).all()
    probe_monotone(pred, X, 0, +1)
    probe_monotone(pred, X, 1, -1)
    assert LB.ping()["lattice"] == "0.2.0"


def test_learns_signal_and_nan_is_median_imputed():
    X, y = data("reg", n=400)
    pred = LB.fit_lattice("reg", X, y, MONO, {}, epochs=30)
    assert np.corrcoef(pred(X), y)[0, 1] > 0.8
    Xn = X[:20].copy()
    Xn[:, 2] = np.nan
    Xm = X[:20].copy()
    Xm[:, 2] = np.median(X[:, 2])
    assert np.allclose(pred(Xn), pred(Xm), atol=1e-9)


def test_deterministic_given_seed():
    X, y = data("reg", n=200)
    a = LB.fit_lattice("reg", X, y, MONO, {}, epochs=4)(X[:30])
    b = LB.fit_lattice("reg", X, y, MONO, {}, epochs=4)(X[:30])
    assert np.array_equal(a, b)


def test_constant_and_categorical_columns():
    X, y = data("reg", n=250)
    X = np.column_stack([X, np.ones(len(X)), np.random.RandomState(2).randint(0, 3, len(X)).astype(float)])
    mono = MONO + [0, 0]
    cat = np.array([False] * 5 + [False, True])
    pred = LB.fit_lattice("reg", X, y, mono, {}, cat=cat, epochs=4)
    assert pred.n_features_used == 6                          # the constant column is dropped
    Xu = X[:5].copy()
    Xu[:, 6] = 99.0                                           # unseen category -> learned missing value, no crash
    assert pred(Xu).shape == (5,)


def test_too_wide_table_raises_named_error_without_worker():
    LB.shutdown()
    X = np.random.RandomState(0).randn(50, LB.MAX_FEATURES + 1)
    with pytest.raises(LB.LatticeTooWide):
        LB.fit_lattice("reg", X, X[:, 0], [0] * X.shape[1], {}, epochs=1)
    assert LB.worker_pid() is None


def test_holdout_search_interface_with_sibling_arms():
    X, y = data("reg", n=240)
    sp = LB.lattice_space(3)
    pf, rec = M.holdout_search(lambda c, Xa, ya: LB.fit_lattice("reg", Xa, ya, MONO, c, epochs=3), sp, "reg", X, y)
    assert pf(X[:10]).shape == (10,) and rec["n_configs"] == 3 and not rec["errors"]


def _alive(pid):
    import psutil
    return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE


def test_worker_killed_on_shutdown_restarts_and_dead_worker_raises():
    X, y = data("reg", n=120)
    pred = LB.fit_lattice("reg", X, y, MONO, {}, epochs=2)
    pids = LB.worker_pids()
    assert pids and all(_alive(p) for p in pids)
    LB.shutdown()
    time.sleep(0.5)
    assert not any(_alive(p) for p in pids) and LB.worker_pid() is None
    with pytest.raises(LB.LatticeError):                      # model ids died with the worker
        pred(X[:3])
    assert LB.fit_lattice("reg", X, y, MONO, {}, epochs=2)(X[:3]).shape == (3,)   # a fresh worker starts lazily


def test_timeout_kills_worker(monkeypatch):
    LB.ping()
    pids = LB.worker_pids()
    monkeypatch.setattr(LB, "FIT_TIMEOUT_S", 0.05)
    X, y = data("reg", n=2000)
    with pytest.raises(LB.LatticeError, match="timeout"):
        LB.fit_lattice("reg", X, y, MONO, {}, epochs=500)
    time.sleep(0.5)
    assert pids and not any(_alive(p) for p in pids)


def test_worker_exits_when_parent_pipe_closes():
    LB.ping()
    pids = LB.worker_pids()
    LB._W.proc.stdin.close()                                  # EOF on stdin = parent gone
    for _ in range(40):
        if not any(_alive(p) for p in pids):
            break
        time.sleep(0.25)
    assert pids and not any(_alive(p) for p in pids)


# ------------------------------------------------------------------------------------------------------------------ A11e (CalibratedLinear)
def test_linear_space_k16_same_configs():
    assert LB.linear_space(16) == LB.lattice_space(16) and len(LB.linear_space(16)) == 16 and LB.linear_space(16)[0] == {}


@pytest.mark.parametrize("task", ["reg", "clf"])
def test_calibrated_linear_shapes_and_exact_monotonicity(task):
    X, y = data(task)
    for cfg in (LB.linear_space(16)[0], LB.linear_space(16)[3]):       # default and one drawn config (output calibrator when depth 3)
        pred = LB.fit_calibrated_linear(task, X, y, MONO, cfg, epochs=8)
        p = pred(X[:37])
        assert p.shape == (37,) and np.isfinite(p).all()
        if task == "clf":
            assert ((p >= 0) & (p <= 1)).all()
        probe_monotone(pred, X, 0, +1)
        probe_monotone(pred, X, 1, -1)


def test_calibrated_linear_has_no_feature_cap_and_learns():
    X, y = data("reg", n=300, d=LB.MAX_FEATURES + 5, seed=3)
    mono = [1, -1] + [0] * (X.shape[1] - 2)
    pred = LB.fit_calibrated_linear("reg", X, y, mono, dict(lr=1e-2), epochs=30)
    assert pred.n_features_used == X.shape[1] and np.corrcoef(pred(X), y)[0, 1] > 0.8
    with pytest.raises(LB.LatticeTooWide):                   # the lattice itself still refuses
        LB.fit_lattice("reg", X, y, mono, {}, epochs=1)


def test_calibrated_linear_nan_and_cleanup():
    X, y = data("reg", n=200)
    pred = LB.fit_calibrated_linear("reg", X, y, MONO, {}, epochs=4)
    Xn = X[:10].copy(); Xn[:, 2] = np.nan
    Xm = X[:10].copy(); Xm[:, 2] = np.median(X[:, 2])
    assert np.allclose(pred(Xn), pred(Xm), atol=1e-9)
    pids = LB.worker_pids()
    LB.shutdown()
    time.sleep(0.5)
    assert pids and not any(_alive(p) for p in pids)

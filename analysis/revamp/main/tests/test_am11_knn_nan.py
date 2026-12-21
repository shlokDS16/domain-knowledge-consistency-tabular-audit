"""AM-11 staged tests (OI-036, D0025): training-fold median imputation in the neighbour distance (engine.knn_neighbors), A10 (models.fit_linear_signed)
and A19 (models.fit_knn). Nothing here touches a table or a TFM.

Layout: the STAGED engine.py and models.py sit in the parent folder; this file puts that folder first on sys.path, so `import engine`, `import models`
are the staged copies. The FROZEN (pre-AM11) files are loaded by path from tests/fixtures/pre_am11 under the names engine_frozen / models_frozen, read-only.
Run: python -m pytest research/revamp/design/am11_staging/tests -q   (from the project root; main dir is added after the staging folder)
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from am11_paths import MAIN, REF, STAGE  # noqa: E402
sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(STAGE))   # staged engine.py / models.py win over the frozen ones for `import engine`, `import models`

import engine as EN   # noqa: E402  (staged)
import models as MO   # noqa: E402  (staged)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EF = _load("engine_frozen", REF / "engine.py")
MF = _load("models_frozen", REF / "models.py")

K = 50


def toy(n=300, d=6, nq=12, seed=0, nan_train=None, nan_query=None, cat_col=None):
    rng = np.random.RandomState(seed)
    Xtr = rng.randn(n, d)
    Xq = rng.randn(nq, d)
    cat = np.zeros(d, bool)
    if cat_col is not None:
        Xtr[:, cat_col] = rng.randint(-1, 3, n).astype(float)
        Xq[:, cat_col] = rng.randint(-1, 3, nq).astype(float)
        cat[cat_col] = True
    for r, c in (nan_train or []):
        Xtr[r, c] = np.nan
    for r, c in (nan_query or []):
        Xq[r, c] = np.nan
    return Xtr, Xq, cat


def sets(nb):
    return {frozenset(r.tolist()) for r in nb}


def brute(Xtr, Xq, col, cat, k=K):
    """Independent reference: fill with the training median, standardise, exclude the constrained column, add the category mismatch count."""
    med = np.nanmedian(Xtr, 0)
    A, B = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xq), med, Xq)
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd == 0, 1, sd)
    keep = np.ones(A.shape[1], bool)
    keep[col] = False
    nm = keep & ~cat
    out = []
    for b, bq in zip(B, Xq):
        d2 = (((A[:, nm] - mu[nm]) / sd[nm] - (b[nm] - mu[nm]) / sd[nm]) ** 2).sum(1)
        for c in np.where(keep & cat)[0]:
            d2 = d2 + (bq[c] != A[:, c])
        out.append(frozenset(np.argsort(d2, kind="stable")[:k].tolist()))
    return out


# ---------------------------------------------------------------- 1. the defect and its correction on a toy NaN matrix
def test_old_function_gives_the_degenerate_set():
    Xtr, Xq, cat = toy(nan_train=[(7, 3)])
    nb = EF.knn_neighbors(Xtr, Xq, 0, cat)
    assert len(sets(nb)) == 1                                   # every probe row gets the same 50 rows
    assert next(iter(sets(nb))) == frozenset(range(K))          # ... the first 50 training rows in file order


def test_new_function_gives_distinct_sets_equal_to_the_reference():
    Xtr, Xq, cat = toy(nan_train=[(7, 3)])
    nb = EN.knn_neighbors(Xtr, Xq, 0, cat)
    assert len(sets(nb)) > 1
    assert [frozenset(r.tolist()) for r in nb] == brute(Xtr, Xq, 0, cat)


def test_nan_only_in_the_probe_rows():
    Xtr, Xq, cat = toy(nan_query=[(2, 4), (5, 1)])
    assert len(sets(EF.knn_neighbors(Xtr, Xq, 0, cat))) >= 1    # frozen: NaN d2 rows 2 and 5 collapse to arange(50)
    bad = EF.knn_neighbors(Xtr, Xq, 0, cat)
    assert set(bad[2].tolist()) == set(range(K))
    nb = EN.knn_neighbors(Xtr, Xq, 0, cat)
    assert [frozenset(r.tolist()) for r in nb] == brute(Xtr, Xq, 0, cat)
    assert set(nb[2].tolist()) != set(range(K))


def test_medians_are_fit_on_the_training_rows_only():
    """The neighbour set of one probe row does not depend on which other probe rows are in the batch (no probe statistic enters the fill)."""
    Xtr, Xq, cat = toy(nan_train=[(7, 3)], nan_query=[(0, 3)])
    alone = EN.knn_neighbors(Xtr, Xq[:1], 0, cat)
    Xq2 = Xq.copy()
    Xq2[1:] = 1e6
    together = EN.knn_neighbors(Xtr, Xq2, 0, cat)
    assert set(alone[0].tolist()) == set(together[0].tolist())


# ---------------------------------------------------------------- 2. the constrained column and the categorical codes
def test_nan_only_in_the_constrained_column_is_unchanged():
    """The constrained column is not in the distance, so a NaN only there never broke the neighbours; the new code returns the same sets."""
    Xtr, Xq, cat = toy(nan_train=[(7, 0), (9, 0)])
    assert np.array_equal(EF.knn_neighbors(Xtr, Xq, 0, cat), EN.knn_neighbors(Xtr, Xq, 0, cat))


def test_constrained_column_values_stay_raw_in_the_grid():
    """knn_grid reads Xtr[nb, col] raw: a NaN neighbour value in the constrained column still gives a NaN grid row (open item (c), not changed)."""
    Xtr, Xq, cat = toy(nan_train=[(7, 0)])
    nb = EN.knn_neighbors(Xtr, Xq, 0, cat)
    g = EN.knn_grid(Xtr, Xq, 0, cat)
    has = np.array([7 in r for r in nb])
    # the 21 quantile nodes are NaN, only the row's own value (always appended, sorted last among NaN) is finite
    assert has.any() and (np.isnan(g[has]).sum(1) == 21).all() and np.isfinite(g[~has]).all()


def test_categorical_codes_are_not_imputed_and_keep_their_mismatch_term():
    Xtr, Xq, cat = toy(nan_train=[(7, 3)], cat_col=2)
    nb = EN.knn_neighbors(Xtr, Xq, 0, cat)
    assert [frozenset(r.tolist()) for r in nb] == brute(Xtr, Xq, 0, cat)
    assert (Xtr[:, 2] == -1).any()           # the missing-category code -1 is a code, not NaN, and stays as it is


def test_all_nan_column_is_filled_with_zero_not_nan():
    Xtr, Xq, cat = toy()
    Xtr[:, 4] = np.nan
    nb = EN.knn_neighbors(Xtr, Xq, 0, cat)
    assert nb.shape == (len(Xq), K) and len({tuple(sorted(r)) for r in nb}) > 1


# ---------------------------------------------------------------- 3. clean tables: byte-identical
@pytest.mark.parametrize("cat_col", [None, 3])
def test_nan_free_matrix_is_byte_identical(cat_col):
    Xtr, Xq, cat = toy(cat_col=cat_col)
    for col in (0, 1, 5):
        a, b = EF.knn_neighbors(Xtr, Xq, col, cat), EN.knn_neighbors(Xtr, Xq, col, cat)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
        assert EF.knn_grid(Xtr, Xq, col, cat).tobytes() == EN.knn_grid(Xtr, Xq, col, cat).tobytes()
        assert EF.knn_nodes(Xtr, Xq, col, cat).tobytes() == EN.knn_nodes(Xtr, Xq, col, cat).tobytes()
    assert EN.fill_nan(Xtr, EN.train_medians(Xtr)) is Xtr     # the NaN-free path returns the same object


def test_nan_free_models_are_byte_identical():
    Xtr, Xq, _ = toy(n=200)
    ytr = Xtr[:, 0] * 2 - Xtr[:, 1] + 0.1 * np.random.RandomState(1).randn(len(Xtr))
    mono = [1, 0, 0, 0, 0, 0]
    assert MF.fit_linear_signed("reg", Xtr.copy(), ytr, mono)(Xq).tobytes() == MO.fit_linear_signed("reg", Xtr.copy(), ytr, mono)(Xq).tobytes()
    yb = (ytr > 0).astype(float)
    assert MF.fit_linear_signed("clf", Xtr.copy(), yb, mono)(Xq).tobytes() == MO.fit_linear_signed("clf", Xtr.copy(), yb, mono)(Xq).tobytes()
    cfg = dict(k=5, weights="uniform", p=2)
    assert MF.fit_knn("reg", Xtr, ytr, cfg)(Xq).tobytes() == MO.fit_knn("reg", Xtr, ytr, cfg)(Xq).tobytes()
    assert MF.fit_knn("clf", Xtr, yb, cfg)(Xq).tobytes() == MO.fit_knn("clf", Xtr, yb, cfg)(Xq).tobytes()


# ---------------------------------------------------------------- 4. A10 and A19 on a toy NaN table
def _nan_table():
    Xtr, Xq, _ = toy(n=200, nan_train=[(3, 2), (11, 4), (40, 4)], nan_query=[(1, 2), (4, 4)])
    ytr = Xtr[:, 0] * 2 - np.nan_to_num(Xtr[:, 1]) + 0.1 * np.random.RandomState(2).randn(len(Xtr))
    return Xtr, Xq, ytr


def test_a10_regression_is_finite_on_a_nan_table_and_the_frozen_one_is_not():
    Xtr, Xq, ytr = _nan_table()
    mono = [1, 0, 0, 0, 0, 0]
    try:
        old = MF.fit_linear_signed("reg", Xtr.copy(), ytr, mono)(Xq)
        old_ok = bool(np.isfinite(old).all())
    except Exception:  # noqa: BLE001  (the frozen run recorded LinAlgError on 196)
        old_ok = False
    assert not old_ok
    p = MO.fit_linear_signed("reg", Xtr.copy(), ytr, mono)(Xq)
    assert np.isfinite(p).all()
    # sign constraint still holds: prediction is non-decreasing in feature 0 when the other columns are fixed
    g = np.repeat(Xq[:1], 5, 0)
    g[:, 0] = np.linspace(-2, 2, 5)
    assert (np.diff(MO.fit_linear_signed("reg", Xtr.copy(), ytr, mono)(g)) >= -1e-12).all()


def test_a10_classification_is_finite_on_a_nan_table():
    Xtr, Xq, ytr = _nan_table()
    p = MO.fit_linear_signed("clf", Xtr.copy(), (ytr > 0).astype(float), [1, 0, 0, 0, 0, 0])(Xq)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_a19_knn_is_finite_on_a_nan_table_and_the_frozen_one_raises():
    Xtr, Xq, ytr = _nan_table()
    cfg = dict(k=5, weights="uniform", p=2)
    with pytest.raises(ValueError):
        MF.fit_knn("reg", Xtr, ytr, cfg)
    assert np.isfinite(MO.fit_knn("reg", Xtr, ytr, cfg)(Xq)).all()
    q = MO.fit_knn("clf", Xtr, (ytr > 0).astype(float), cfg)(Xq)
    assert np.isfinite(q).all()


def test_models_do_not_modify_the_callers_matrix():
    Xtr, Xq, ytr = _nan_table()
    before = Xtr.copy()
    MO.fit_linear_signed("reg", Xtr, ytr, [1, 0, 0, 0, 0, 0])
    MO.fit_knn("reg", Xtr, ytr, dict(k=5, weights="uniform", p=2))
    EN.knn_neighbors(Xtr, Xq, 0, np.zeros(6, bool))
    assert np.array_equal(before, Xtr, equal_nan=True)         # TFMs and GBDTs get X unchanged: nothing is written back

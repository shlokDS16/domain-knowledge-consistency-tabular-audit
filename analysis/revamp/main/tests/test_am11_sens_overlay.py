"""AM-11 staged tests for am11_sens.py (sensitivities i, ii) and am11_overlay.py. Toy data only."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from am11_paths import MAIN, STAGE  # noqa: E402
sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(STAGE))

import am11_overlay as OV  # noqa: E402
import am11_sens as SE  # noqa: E402
from endpoints import curve_vpr  # noqa: E402


def test_marginal_grid_is_row_independent_and_quantile():
    rng = np.random.RandomState(0)
    Xtr = rng.randn(500, 4)
    g = SE.marginal_grid(Xtr, rng.randn(7, 4), 1)
    assert g.shape == (7, 21) and (g == g[0]).all()
    assert np.allclose(g[0], np.quantile(Xtr[:, 1], np.linspace(0.05, 0.95, 21)))
    Xtr[3, 1] = np.nan
    assert np.isfinite(SE.marginal_grid(Xtr, Xtr[:2], 1)).all()


def test_density_rule_drops_far_points_and_keeps_near_ones():
    rng = np.random.RandomState(1)
    Xtr = rng.randn(400, 3)
    cat = np.zeros(3, bool)
    Xp = rng.randn(5, 3)
    xg = np.tile(np.array([-0.5, 0.0, 0.5, 50.0]), (5, 1))      # the last grid value is far outside the data in every row
    mask = SE.density_mask(Xtr, Xp, 0, xg, cat)
    assert mask.shape == xg.shape
    assert not mask[:, 3].any()
    assert mask[:, :3].mean() > 0.5
    thr = SE.density_threshold(Xtr, cat)
    assert thr > 0 and np.isfinite(thr)


def test_density_vpr_ignores_a_violation_that_sits_on_a_dropped_point():
    xg = np.tile(np.arange(8, dtype=float), (4, 1))
    F = np.tile(np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5]), (4, 1))   # one decrease at the last point
    full = curve_vpr(xg, F, +1, 1e-3)
    mask = np.ones_like(xg, bool)
    mask[:, 7] = False
    kept = SE.curve_vpr_density(xg, F, +1, mask, 1e-3)
    assert full["viol_pairs"] == 4 and kept["viol_pairs"] == 0 and kept["pairs"] == 24


def test_overlay_replaces_units_and_leaves_the_frozen_run_untouched(tmp_path):
    fr, am, out = tmp_path / "fr", tmp_path / "am", tmp_path / "ov"
    for d in (fr / "results", am / "results", fr / "floors", am / "floors"):
        d.mkdir(parents=True)
    (fr / "results" / "196__s0__tfm_grid.json").write_text('{"v": "old"}')
    (fr / "results" / "196__s0__tfm_grid.curves.npz").write_bytes(b"old")
    (fr / "results" / "1050__s0__tfm_grid.json").write_text('{"v": "keep"}')
    (am / "results" / "196__s0__tfm_grid.json").write_text('{"v": "new"}')
    (fr / "floors" / "196.json").write_text("{}")
    (am / "floors" / "196.json").write_text('{"x": 1}')
    before = sorted((p.name, p.read_bytes()) for p in (fr / "results").iterdir())
    man = OV.build(fr, am, out)
    assert json.loads((out / "results" / "196__s0__tfm_grid.json").read_text())["v"] == "new"
    assert not (out / "results" / "196__s0__tfm_grid.curves.npz").exists()      # the old curves of a replaced unit are not mixed with new rows
    assert json.loads((out / "results" / "1050__s0__tfm_grid.json").read_text())["v"] == "keep"
    assert json.loads((out / "floors" / "196.json").read_text()) == {"x": 1}
    assert man["replaced_units"] == ["196__s0__tfm_grid"]
    assert before == sorted((p.name, p.read_bytes()) for p in (fr / "results").iterdir())

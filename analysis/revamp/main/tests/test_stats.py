import numpy as np
import pytest

import constants as K
import stats_exact as SE

RNG = np.random.RandomState(1)


@pytest.mark.parametrize("alt", ["less", "greater", "two-sided"])
def test_exact_p_equals_bruteforce_including_ties_and_zeros(alt):
    for _ in range(25):
        d = np.round(RNG.randn(8), 1)   # rounding makes ties and some zeros
        assert abs(SE.signed_rank_exact(d, alt)["p"] - SE.brute_force_p(d, alt)) < 1e-12


def test_known_small_m_minimum_p():
    d = -np.arange(1, 6.0)
    assert SE.signed_rank_exact(d, "less")["p"] == pytest.approx(1 / 32)
    assert SE.signed_rank_exact(-d, "greater")["p"] == pytest.approx(1 / 32)
    assert SE.min_attainable_p(5) == 1 / 32 and SE.min_attainable_p(5, "two-sided") == 1 / 16


def test_zero_differences_dropped():
    r = SE.signed_rank_exact([0, 0, -1, -2, -3, -4, -5, -6], "less")
    assert r["m"] == 6 and r["n_dropped"] == 2 and r["p"] == pytest.approx(1 / 64)


def test_m14_enumerates_16384_patterns():
    assert len(SE.signed_rank_null(np.arange(1, 15))) == 2 ** 14
    assert SE.signed_rank_exact(-np.arange(1, 15.0), "less")["p"] == pytest.approx(2.0 ** -14)


def test_null_value_shift_for_h1():
    d = np.full(14, 0.2)
    r = SE.signed_rank_exact(d, "greater", null=0.05)
    assert r["p"] == pytest.approx(2.0 ** -14)


def test_hl_interval_coverage_m9_and_toy():
    ci = SE.hl_interval(np.arange(1, 10.0))
    assert ci["coverage"] == pytest.approx(1 - 2 * 10 / 512, abs=1e-9)   # 96.1 %
    assert ci["est"] == 5.0 and ci["lo"] <= 5 <= ci["hi"]
    ci14 = SE.hl_interval(RNG.randn(14))
    assert 0.95 - 1e-9 <= ci14["coverage"] < 0.97   # exact coverage is at least nominal; 14 tables: 0.9506
    small = SE.hl_interval([1.0, 2.0, 3.0])
    assert small["lo"] == 1.0 and small["hi"] == 3.0 and small["coverage"] == pytest.approx(1 - 2 / 8)


def test_hl_coverage_by_simulation_is_at_least_nominal():
    hit = 0
    for _ in range(400):
        x = RNG.randn(9)
        ci = SE.hl_interval(x)
        hit += ci["lo"] <= 0 <= ci["hi"]
    assert hit / 400 > 0.92


def test_holm_ordering_and_thresholds():
    h = SE.holm({"a": 0.030, "b": 0.001, "c": 0.04})
    assert [h[n]["threshold"] for n in ("b", "a", "c")] == pytest.approx([0.05 / 3, 0.025, 0.05])
    assert h["b"]["reject"] and not h["a"]["reject"] and not h["c"]["reject"]   # step-down stops at a

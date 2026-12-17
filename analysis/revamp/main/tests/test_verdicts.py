import constants as K
import verdicts as V


def P(est, lo, hi, holm=True, n=12, m=14):
    return dict(est=est, lo=lo, hi=hi, holm_reject=holm, n_above=n, m=m)


E6OK = dict(est=0.2, n_above=10, m=14)
H1_OK = P(0.2, 0.1, 0.3, n=12)
H2B_OK = P(-0.05, -0.08, -0.02)


# ---------------------------------------------------------------- base rules and counts (s10.7, D5)
def test_h1_count_rules_at_m14_come_from_constants_and_scale_with_m():
    assert V.h1_counts(14) == (K.H1_SUPPORT_MIN_TABLES, K.H1_REFUTE_MAX_TABLES) == (9, 5)
    assert V.h1c_title_min(14) == K.H1C_LGBM_TITLE_MIN_TABLES == 5
    assert V.h1_counts(10) == (7, 4) and V.h1_counts(13) == (8, 5) and V.h1_counts(9) == (6, 3)   # 0.6m floor+1, 0.4m floor (9 -> 6/3 as in s4)
    assert V.h1c_title_min(9) == 3 and V.h1c_title_min(10) == 4
    assert V.classify("H1", P(0.2, 0.1, 0.3, n=9)) == V.SUPPORT
    assert V.classify("H1", P(0.2, 0.1, 0.3, n=8)) == V.INCONCLUSIVE
    assert V.classify("H1", P(0.2, 0.1, 0.3, n=5)) == V.REFUTE
    assert V.classify("H1", P(0.04, 0.01, 0.05, n=7)) == V.REFUTE
    assert V.classify("H1", P(0.2, 0.1, 0.3, n=7, m=10)) == V.SUPPORT          # 7 of 10 supports
    assert V.classify("H1", P(0.2, 0.1, 0.3, holm=False, n=12)) == V.INCONCLUSIVE


def test_attainability_minimums_d5():
    assert V.min_m_attainable("H1") == V.min_m_attainable("H2b") == 6 and V.min_m_attainable("H1c") == 7


def test_h1c_h2b_hdi_base_words():
    assert V.base_word("H1c", P(0.1, 0.05, 0.2)) == V.DIFFERS
    assert V.base_word("H1c", P(0.1, 0.05, 0.2), attainable=False) == V.ESTIMATE_DIFFERS
    assert V.base_word("H1c", P(0.0, -0.02, 0.02, holm=False)) == V.NO_DIFF
    assert V.base_word("H1c", P(0.0, -0.05, 0.05, holm=False)) == V.INCONCLUSIVE
    assert V.base_word("H2b", H2B_OK) == V.SUPPORT and V.base_word("H2b", H2B_OK, attainable=False) == V.FAVOURS
    assert V.base_word("H2b", P(0.03, 0.01, 0.06, holm=False)) == V.REFUTE
    assert V.base_word("HDI", P(-0.05, -0.08, -0.02)) == V.FAVOURS            # HDI never reads SUPPORT


# ---------------------------------------------------------------- D1 ladder
def test_drop_one_level_ladder_and_floor():
    d = V.drop_one_level
    assert d(V.SUPPORT) == V.FAVOURS and d(V.FAVOURS) == V.FAVOURS and d(V.INCONCLUSIVE) == V.INCONCLUSIVE
    assert d(V.REFUTE) == V.INCONCLUSIVE and d(V.DIFFERS) == V.ESTIMATE_DIFFERS and d(V.NO_DIFF) == V.INCONCLUSIVE
    assert d(V.ESTIMATE_DIFFERS) == V.ESTIMATE_DIFFERS


def test_drops_never_stack_and_qualifiers_in_fixed_order():
    r = V.verdict("H2b", H2B_OK, strata=dict(B=dict(est=0.02)), concordance=dict(without_46929=dict(est=0.02, lo=0.0, hi=0.0)),
                  k64=dict(med16=-0.05, med64=0.0), imputation=dict(est=0.03, lo=0.0, hi=0.05))
    assert r["word"] == V.FAVOURS                                   # one level, though four rules fired
    assert r["qualifiers"] == [V.Q_K64, V.Q_S, V.Q_STRATUM, V.Q_MISS]
    assert r["label"].startswith("ESTIMATE_FAVOURS, budget-dependent, sensitivity-discordant: without_46929, source-stratum-dependent")
    assert V.QUALIFIER_ORDER == (V.Q_E6, V.Q_TOL, V.Q_K64, V.Q_S, V.Q_STRATUM, V.Q_RES, V.Q_MISS)   # s10.18 adds the residual-violation wording


def test_refute_drops_to_inconclusive_and_inconclusive_stays():
    r = V.verdict("H2b", P(0.03, 0.01, 0.06, holm=False), strata=dict(B=dict(est=-0.01)))
    assert r["base_word"] == V.REFUTE and r["word"] == V.INCONCLUSIVE and V.Q_STRATUM in r["qualifiers"]
    r = V.verdict("H2b", P(0.005, -0.01, 0.02, holm=False), strata=dict(B=dict(est=-0.01)))
    assert r["word"] == V.INCONCLUSIVE and V.Q_STRATUM in r["qualifiers"]       # unchanged word, qualifier appended
    r = V.verdict("H2b", H2B_OK, attainable=False, strata=dict(B=dict(est=0.02)))
    assert r["word"] == V.FAVOURS                                               # floor
    assert V.verdict("H1c", P(0.1, 0.05, 0.2), strata=dict(B=dict(est=-0.05)))["word"] == V.ESTIMATE_DIFFERS
    assert V.verdict("H1c", P(0.0, -0.02, 0.02, holm=False), strata=dict(B=dict(est=0.0)), concordance=dict(
        without_46929=dict(est=0.0, lo=-0.05, hi=0.05)))["word"] == V.INCONCLUSIVE   # NO_DIFF discordant by interval -> drops


def test_no_rule_fires_without_cause_and_nothing_raises_a_word():
    r = V.verdict("H1", H1_OK, e6=E6OK, strata=dict(B=dict(est=0.08)), concordance=dict(without_46929=dict(est=0.19, lo=0.1, hi=0.3)))
    assert r["word"] == V.SUPPORT and r["qualifiers"] == [] and r["label"] == "SUPPORT"


# ---------------------------------------------------------------- E6 gate (F1 / D5 / D9)
def test_e6_gate():
    assert V.verdict("H1", H1_OK, e6=E6OK)["word"] == V.SUPPORT
    r = V.verdict("H1", H1_OK, e6=dict(est=0.03, n_above=10, m=14))
    assert r["word"] == V.FAVOURS and r["qualifiers"] == [V.Q_E6]
    assert V.verdict("H1", H1_OK, e6=dict(est=0.2, n_above=8, m=14))["word"] == V.FAVOURS
    assert V.verdict("H1", H1_OK, e6=None)["word"] == V.FAVOURS
    assert V.verdict("H1", P(0.2, 0.1, 0.3, n=7, m=10), e6=dict(est=0.2, n_above=7, m=10))["word"] == V.SUPPORT   # count scales with m


# ---------------------------------------------------------------- D2 concordance set
def test_concordance_exclusion_member_side_or_interval():
    q = H2B_OK
    assert V.verdict("H2b", q, concordance=dict(without_46929=dict(est=-0.04, lo=-0.07, hi=-0.01)))["word"] == V.SUPPORT
    r = V.verdict("H2b", q, concordance=dict(without_46929=dict(est=0.01, lo=-0.02, hi=0.03)))
    assert r["word"] == V.FAVOURS and r["discordant"] == ["without_46929"]
    r = V.verdict("H2b", q, concordance=dict(without_46919=dict(est=-0.10, lo=-0.12, hi=-0.08)))     # same side, outside the interval
    assert r["discordant"] == ["without_46919"]


def test_concordance_side_only_for_tolerance_and_minA4A6():
    q = H2B_OK
    assert V.verdict("H2b", q, concordance=dict(minA4A6=dict(est=-0.20)))["word"] == V.SUPPORT      # outside interval, same side: concordant
    assert V.verdict("H2b", q, concordance=dict(minA4A6=dict(est=0.02)))["word"] == V.FAVOURS
    assert V.verdict("H1", H1_OK, e6=E6OK, concordance={"tol_1e-2": dict(est=0.08)})["word"] == V.SUPPORT   # VPR falls: still above 0.05
    assert V.verdict("H1", H1_OK, e6=E6OK, concordance={"tol_1e-2": dict(est=0.03)})["word"] == V.FAVOURS


def test_concordance_identical_member_and_h1c_waiver():
    q = H2B_OK
    assert not V.discordant_member("H2b", q, "without_46929", dict(est=-0.05, lo=-0.08, hi=-0.02), V.SUPPORT)
    p = P(0.005, -0.04, 0.05)
    assert not V.discordant_member("H1c", p, "without_46929", dict(est=-0.01, lo=-0.04, hi=0.05), V.INCONCLUSIVE)    # side waived
    assert V.discordant_member("H1c", p, "without_46929", dict(est=0.2, lo=0.1, hi=0.3), V.INCONCLUSIVE)             # outside interval
    assert V.discordant_member("H1c", P(0.05, 0.01, 0.1), "without_46929", dict(est=-0.01, lo=-0.02, hi=0.1), V.DIFFERS)


# ---------------------------------------------------------------- D3 K=64
def test_k64_rule_uses_median_d_and_direction():
    assert V.k64_fires(-0.05, -0.01, -0.08, -0.02)         # moved +0.04 > half width 0.03
    assert not V.k64_fires(-0.05, -0.03, -0.08, -0.02)     # moved +0.02
    assert not V.k64_fires(-0.05, -0.20, -0.08, -0.02)     # a move toward A2 never fires
    r = V.verdict("H2b", H2B_OK, k64=dict(med16=-0.05, med64=-0.01))
    assert r["word"] == V.FAVOURS and r["qualifiers"] == [V.Q_K64]
    r = V.verdict("H2b", P(0.03, 0.01, 0.06, holm=False))
    assert r["word"] == V.REFUTE and any("tuned native" in x for x in r["reasons"])


# ---------------------------------------------------------------- D6 B-only stratum, D7 tolerance, D4 imputation
def test_b_only_rule_and_waiver():
    assert V.stratum_fires("H1", 0.2, 0.04) and not V.stratum_fires("H1", 0.2, 0.08)
    assert V.stratum_fires("H2b", -0.05, 0.01) and not V.stratum_fires("H2b", -0.05, -0.01)
    assert not V.stratum_fires("H1c", 0.005, -0.1)           # pooled |median| < 0.01: waived
    assert V.stratum_fires("H1c", 0.05, -0.01)
    r = V.verdict("H1", H1_OK, e6=E6OK, strata=dict(B=dict(est=0.04), D=dict(est=0.5)))
    assert r["word"] == V.FAVOURS and r["qualifiers"] == [V.Q_STRATUM]


def test_tolerance_rule_reevaluates_without_holm():
    alt = P(0.04, 0.01, 0.05, n=6)
    r = V.verdict("H1", H1_OK, e6=E6OK, alt_tolerance=[alt])
    assert r["word"] == V.FAVOURS and r["qualifiers"] == [V.Q_TOL]
    assert V.verdict("H1", H1_OK, e6=E6OK, alt_tolerance=[H1_OK])["qualifiers"] == []
    # Holm status is ignored on both sides: a non-significant primary with the same classification at the alternative tolerance does not fire
    assert V.verdict("H1", P(0.2, 0.1, 0.3, holm=False, n=12), alt_tolerance=[P(0.2, 0.1, 0.3, holm=True, n=12)])["qualifiers"] == []


def test_adverse_imputation_member():
    r = V.verdict("H2b", H2B_OK, imputation=dict(est=0.0, lo=-0.03, hi=0.03))     # opposite-or-zero side: 0 is not strictly opposite, inside interval? no (lo -0.08 .. -0.02)
    assert r["qualifiers"] == [V.Q_MISS]                                           # outside the primary interval -> discordant
    r = V.verdict("H2b", H2B_OK, imputation=dict(est=-0.04, lo=-0.07, hi=-0.01))
    assert r["qualifiers"] == []


# ---------------------------------------------------------------- s10.18: residual-violation qualifier (H2b, wording only) and S3 strata
def test_residual_violation_qualifier_is_wording_only_and_placed_after_stratum():
    base = V.verdict("H2b", H2B_OK)
    hi = V.verdict("H2b", H2B_OK, residual=0.02)
    assert hi["word"] == base["word"] == V.SUPPORT and "residual-violation" in hi["label"] and hi["base_word"] == base["base_word"]
    assert "residual-violation" not in V.verdict("H2b", H2B_OK, residual=0.01)["label"]       # strictly above 1 %
    assert "residual-violation" not in V.verdict("H2b", H2B_OK, residual=None)["label"]
    assert "residual-violation" not in V.verdict("H1", H1_OK, e6=E6OK, residual=0.5)["label"]   # H2b only
    both = V.verdict("H2b", H2B_OK, strata=dict(B=dict(est=0.03)), residual=0.5)
    assert both["word"] == V.FAVOURS and both["qualifiers"] == [V.Q_STRATUM, V.Q_RES]
    assert V.QUALIFIER_ORDER.index(V.Q_RES) == V.QUALIFIER_ORDER.index(V.Q_STRATUM) + 1


def test_s3_strata_by_k_are_descriptive():
    import analyze_main as AM
    h2b = {"a": -0.1, "b": -0.2, "c": 0.05, "d": -0.3, "e": 0.0, "f": -0.05}
    out = AM.k_strata(h2b, {"a": 1, "b": 1, "c": 2, "d": 3, "e": 4, "f": 2})
    assert out["k=1"]["m"] == 2 and out["k=2"]["m"] == 2 and out["k>=3"]["m"] == 2
    assert abs(out["k=1"]["hl"] + 0.15) < 1e-12 and out["k>=3"]["sign_counts"]["below"] == 1
    assert AM.k_strata({}, {})["k=1"] == dict(m=0)

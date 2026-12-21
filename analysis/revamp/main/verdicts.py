"""ALL verdict-word logic of the C02 analysis lives in verdict() (one function, one place to audit).

Rules: plan s4 (lines 152-169), s10.1, s10.7, red-team F1-F10 (REDTEAM_C02_S8_SIGNOFF.md) as refined by the statistician's STAT-C02H-5
D1-D9 (research/revamp/topic/C02_HELDOUT_STATS_REVIEW.md, last section; plan s10.17+). Pure function of numbers: no I/O.

10.17 ladder (D1): SUPPORT > ESTIMATE_FAVOURS > INCONCLUSIVE; REFUTE is a separate branch. H1c analogues: DIFFERS (the TFM differs) drops to
ESTIMATE_DIFFERS; NO_MATERIAL_DIFFERENCE drops to INCONCLUSIVE. A fired drop rule turns SUPPORT into ESTIMATE_FAVOURS and REFUTE into
INCONCLUSIVE; ESTIMATE_FAVOURS, ESTIMATE_DIFFERS and INCONCLUSIVE are unchanged. Drops never stack (at most one level) and nothing can raise
a word. Each fired rule appends its qualifier in the fixed order QUALIFIER_ORDER. HDI starts at ESTIMATE_FAVOURS (never SUPPORT).
Six drop rules: E6 gate, tolerance (D7), K=64 (D3), concordance set S (D2), B-only stratum (D6), adverse imputation (10.13, D4).
"""
from __future__ import annotations

import math

import constants as K

SUPPORT, REFUTE, INCONCLUSIVE = "SUPPORT", "REFUTE", "INCONCLUSIVE"
FAVOURS = "ESTIMATE_FAVOURS"
DIFFERS, ESTIMATE_DIFFERS, NO_DIFF = "DIFFERS", "ESTIMATE_DIFFERS", "NO_MATERIAL_DIFFERENCE"

Q_E6 = "ensemble-size dependent"
Q_TOL = "tolerance-dependent"
Q_K64 = "budget-dependent"
Q_S = "sensitivity-discordant"
Q_STRATUM = "source-stratum-dependent"
Q_RES = "residual-violation"   # plan s10.18 (P3-06): wording only, never a drop rule
Q_MISS = "missingness-dependent"
QUALIFIER_ORDER = (Q_E6, Q_TOL, Q_K64, Q_S, Q_STRATUM, Q_RES, Q_MISS)   # D1: fixed order; Q_RES placed after the source-stratum qualifier (s10.18)
RESIDUAL_THRESHOLD = 0.01   # s10.18: table-level HL median of A2's E1b(a) rate above 1 %

SIDE_ONLY_MEMBERS = ("tol_1e-2", "minA4A6")   # D2: side-of-threshold test only


# ------------------------------------------------------------------ counts (D5: scale with m)
def h1_counts(m):
    """(support_min, refute_max): support needs a count above 0.6 m (floor(0.6 m) + 1), refute at most floor(0.4 m). 9 and 5 at m = 14
    (s10.7, read from constants.py at m = M_A)."""
    if m == K.M_A:
        return K.H1_SUPPORT_MIN_TABLES, K.H1_REFUTE_MAX_TABLES
    return math.floor(K.H1_SUPPORT_FRACTION * m + 1e-9) + 1, math.floor(K.H1_REFUTE_FRACTION * m + 1e-9)


def h1c_title_min(m):
    """H1c title rule: LightGBM above 0.05 on at least ceil(m/3) tables (5 at m = 14)."""
    return K.H1C_LGBM_TITLE_MIN_TABLES if m == K.M_A else math.ceil(m / 3)


def min_m_attainable(hyp):
    """Smallest number of non-zero tables for a test to be confirmatory: 6 one-sided (H1, H2b), 7 two-sided (H1c) (D5)."""
    return 7 if hyp == "H1c" else 6


# ------------------------------------------------------------------ base rules
def classify(hyp, p, use_holm=True):
    """s4 interval and count rules. Returns SUPPORT-like 'Q' word names: for use_holm=False the SUPPORT-qualifying classification
    (used by the D7 tolerance re-evaluation, which has no Holm step). p: dict(est, lo, hi, holm_reject, n_above (H1), m)."""
    est, lo, hi = p["est"], p["lo"], p["hi"]
    holm = True if not use_holm else bool(p.get("holm_reject", False))
    if hyp == "H1":
        smin, rmax = h1_counts(p["m"])
        n = p["n_above"]
        if est > K.VPR_ANCHOR and lo > K.VPR_ANCHOR and n >= smin and holm:
            return SUPPORT
        if (est <= K.VPR_ANCHOR and hi <= K.VPR_ANCHOR) or n <= rmax:
            return REFUTE
        return INCONCLUSIVE
    if hyp == "H1c":
        if holm and (lo > 0 or hi < 0):
            return DIFFERS
        if lo >= -K.H1C_EQUIV_MARGIN and hi <= K.H1C_EQUIV_MARGIN:
            return NO_DIFF
        return INCONCLUSIVE
    if hyp == "H2b":
        if est < 0 and holm:
            return SUPPORT
        if est > K.PRICE_MARGIN and lo > 0:
            return REFUTE
        return INCONCLUSIVE
    if hyp == "HDI":   # estimation only (s10.1): starts at ESTIMATE_FAVOURS
        if est < 0:
            return FAVOURS
        if est > K.PRICE_MARGIN and lo > 0:
            return REFUTE
        return INCONCLUSIVE
    raise ValueError(hyp)


def base_word(hyp, p, attainable=True):
    """Starting word: the s4 rule, and attainability (D1): SUPPORT -> ESTIMATE_FAVOURS (DIFFERS -> ESTIMATE_DIFFERS) when the test has too
    few non-zero tables."""
    w = classify(hyp, p)
    if not attainable:
        if w == SUPPORT:
            return FAVOURS
        if w == DIFFERS:
            return ESTIMATE_DIFFERS
    return w


def drop_one_level(word):
    """10.17: SUPPORT -> FAVOURS, DIFFERS -> ESTIMATE_DIFFERS, REFUTE and NO_DIFF -> INCONCLUSIVE; the rest unchanged."""
    return {SUPPORT: FAVOURS, DIFFERS: ESTIMATE_DIFFERS, REFUTE: INCONCLUSIVE, NO_DIFF: INCONCLUSIVE}.get(word, word)


def threshold(hyp):
    """Threshold t of the hypothesis (D2, D6): 0.05 for H1; 0 for H1c and H2b."""
    return K.VPR_ANCHOR if hyp == "H1" else 0.0


def opposite_side(t, a, b):
    return (a - t) * (b - t) < 0


def discordant_member(hyp, primary, name, mem, word):
    """D2. Exclusion and imputation members: opposite side of t from the primary HL median, or outside the primary exact interval.
    tol_1e-2 and minA4A6: side-of-t only. A member identical to the primary is concordant. H1c: side condition waived when the primary
    |HL median| < 0.01; for the word NO_MATERIAL_DIFFERENCE a member is also discordant when its interval is not inside +-0.03."""
    if abs(mem["est"] - primary["est"]) < 1e-15 and mem.get("lo", primary["lo"]) == primary["lo"] and mem.get("hi", primary["hi"]) == primary["hi"]:
        return False
    t = threshold(hyp)
    side_bad = opposite_side(t, primary["est"], mem["est"])
    if hyp == "H1c" and abs(primary["est"]) < 0.01:
        side_bad = False
    out = False
    if name in SIDE_ONLY_MEMBERS:
        out = side_bad
    else:
        out = side_bad or not (primary["lo"] <= mem["est"] <= primary["hi"])
    if hyp == "H1c" and word == NO_DIFF and "lo" in mem and "hi" in mem:
        out = out or not (mem["lo"] >= -K.H1C_EQUIV_MARGIN and mem["hi"] <= K.H1C_EQUIV_MARGIN)
    return bool(out)


def stratum_fires(hyp, pooled_est, b_est):
    """D6: B-only and pooled HL medians on opposite sides of t; for H1c waived when the pooled |HL median| < 0.01."""
    if hyp == "H1c" and abs(pooled_est) < 0.01:
        return False
    return opposite_side(threshold(hyp), pooled_est, b_est)


def k64_fires(med16, med64, lo, hi):
    """D3: the K = 64 median d minus the K = 16 median d exceeds one half of the width of the primary exact 95% interval for H2b (seed 0,
    tables where A4, A6 and A17 completed both budgets). A move toward A2 (more negative d) never fires."""
    return (med64 - med16) > (hi - lo) / 2.0


def verdict(hyp, primary, *, attainable=True, e6=None, strata=None, concordance=None, k64=None, alt_tolerance=None, imputation=None, residual=None):
    """The single verdict function. Returns dict(word, label, base_word, qualifiers, fired, discordant).

    primary      dict(est, lo, hi, holm_reject, n_above (H1 only), m)
    attainable   test has >= 6 (H1c: 7) non-zero tables; otherwise it starts at 'estimate favours/differs'
    e6           H1 only: dict(est, n_above, m) of the default-ensemble table VPR (n_above counts a table without E6 as not above, over the
                 same m tables as the primary); None = E6 missing -> the gate fires when the base word is SUPPORT-like
    strata       dict(B=dict(est)): B-only HL median (D6)
    concordance  dict name -> dict(est[, lo, hi]) members of S relevant to hyp (D2)
    k64          H2b only: dict(med16, med64)
    alt_tolerance list of primaries (no Holm step) at the table-specific 10 x floor (H1, H1c; D7)
    imputation   dict(est, lo, hi): adverse imputation of 10.13 (only when a table was dropped from the contrast)
    residual     H2b only: table-level HL median of A2's E1b(a) rate (float) or None; above 1 % appends 'residual-violation' (wording only)
    """
    fired = {}
    base = base_word(hyp, primary, attainable)
    word = base
    # E6 gate (H1): SUPPORT only with default-ensemble evidence
    if hyp == "H1" and word in (SUPPORT, FAVOURS):
        smin, _ = h1_counts(primary["m"])
        if not e6 or not (e6["est"] > K.VPR_ANCHOR and e6["n_above"] >= smin):
            fired[Q_E6] = "E6 default-ensemble VPR does not clear 0.05 with the count rule" if e6 else "E6 missing"
    # tolerance (D7): classification without Holm differs from the primary classification without Holm
    if hyp in ("H1", "H1c") and alt_tolerance:
        c0 = classify(hyp, primary, use_holm=False)
        if any(classify(hyp, a, use_holm=False) != c0 for a in alt_tolerance):
            fired[Q_TOL] = "classification at 10 x floor differs"
    # K = 64 (D3)
    if hyp == "H2b" and k64 and k64_fires(k64["med16"], k64["med64"], primary["lo"], primary["hi"]):
        fired[Q_K64] = "K=64 median moved away from A2 by more than half the primary interval"
    # concordance set S (D2)
    discordant = [n for n, m in (concordance or {}).items() if discordant_member(hyp, primary, n, m, word)]
    if discordant:
        fired[Q_S] = ": ".join([Q_S, ", ".join(discordant)])
    # B-only stratum (D6)
    if strata and "B" in strata and stratum_fires(hyp, primary["est"], strata["B"]["est"]):
        fired[Q_STRATUM] = "B-only median on the other side of the threshold"
    # adverse imputation (10.13, D4): same discordance test as an exclusion member
    if imputation and discordant_member(hyp, primary, "adverse_imputation", imputation, word):
        fired[Q_MISS] = "adverse imputation discordant"
    if fired:
        word = drop_one_level(word)   # one level at most, however many rules fired
    quals = [q for q in QUALIFIER_ORDER if q in fired]
    residual_flag = hyp == "H2b" and residual is not None and residual > RESIDUAL_THRESHOLD   # wording only: not in `fired`, no drop
    if residual_flag:
        quals = [q for q in QUALIFIER_ORDER if q in fired or q == Q_RES]
        fired[Q_RES] = f"A2 table-level median E1b(a) {residual:.4f} above {RESIDUAL_THRESHOLD}"
    labels = [(f"{Q_S}: {', '.join(discordant)}" if q == Q_S else q) for q in quals]
    label = word + (", " + ", ".join(labels) if labels else "")
    reasons = [fired[q] for q in quals]
    if hyp == "H2b" and base == REFUTE:
        reasons.append("REFUTE wording: a tuned native GBDT is better at this budget (F3)")
    return dict(word=word, label=label, base_word=base, qualifiers=quals, reasons=reasons, discordant=discordant)

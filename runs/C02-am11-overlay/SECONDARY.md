# C02 main study: secondary and exploratory quantities

Script analysis/revamp/main/analyze_secondary.py. Every item is exploratory or secondary (estimation only; no Holm slot, no verdict word). Plan references are lines of research/revamp/topic/C02_HELDOUT_PLAN.md. Exact Hodges-Lehmann intervals; F8 missing-arm drops are listed beside each item. Tier B is the 15 evaluable tables (DV-TB2: 44, 44992 excluded from the design, not missing-arm drops).

Provenance (AM-10): run runs/C02-am11-overlay; E7 file runs\C02-am11-overlay\results\SIM__s0__e7_sim.json; AM-11 (D0029): only the requested seeds are averaged.

## Tier B exploratory estimates (15 evaluable tables, seed 0)
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s5 line 182; s10.5 line 295; s10.20 item 5 (line 380); DV-TB2.
Note: Signs of tier B are not verified. VPR is the engine's own per-arm value (A1 and A3 flat sets are not recomputed on a common floor, unlike tier A). No p-value, no verdict word. Excluded by DV-TB2: 44, 44992.

- H1-analogue VPR(A1), count above 0.05:
  HL 0.2674 [0.1471, 0.4257] (exact coverage 95.2%), m=15, above 0.05 on 11, above/below 0: 11/4
- VPR(A3):
  HL 0.1726 [0.1096, 0.2267] (exact coverage 95.2%), m=15, above 0.05 on 12, above/below 0: 12/3
- H1c-analogue VPR(A1)-VPR(A3):
  HL 0.1135 [-0.0129, 0.2306] (exact coverage 95.2%), m=15, above/below 0: 10/4
- H2b-analogue log(L_A2 / min(L_A4, L_A6, L_A17)):
  HL -0.0331 [-0.2011, 0.0617] (exact coverage 95.1%), m=14, above/below 0: 3/11; dropped (F8): 46920
- E2 price Pi of A2 against A1:
  HL 0.0219 [-0.0004, 0.2131] (exact coverage 95.1%), m=14, above/below 0: 9/5; dropped (F8): 46920

## H2a: A5 (LightGBM + grid PAVA) against A4 (native LightGBM), log loss ratio
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s4 line 163, s2 / s10.1.
Note: No Holm slot since the OI-022 merge. Conditions are the plan's arithmetic checks, not a verdict.

- d = mean over seeds of log(L_A5 / L_A4), one-sided exact p of d < 0 (unadjusted):
  HL 0.0122 [0.0022, 0.0587] (exact coverage 95.8%), m=12, exact p=1 (unadjusted), above/below 0: 12/0, seed SD 0.0140; cond_hl_lt_0_and_p_lt_0.05=False, cond_hl_gt_0.01_and_lo_gt_0=True; dropped (F8): 196, 46950
- E1 table VPR of A5 (seed 0):
  HL 0.0659 [0.0323, 0.1266] (exact coverage 95.1%), m=14, above/below 0: 10/0
- E1 table VPR of A4 (seed 0):
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=14, above/below 0: 0/0

## Distillation factorial: HDI, S, D1, gain, constraint prices
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s3 line 144; s4 lines 167 and 172; s10.1; s10.8 (line 316).
Note: HDI is estimation only (K2, s10.1): no p-value and no Holm slot. R0 and R1 are hold-out tuned (s10.8), not A3 and A4. Table value = mean over 3 seeds (seed 0 for the ablation).

- HDI: I = [log L(A22) - log L(A21)] - [log L(R1) - log L(R0)] (T1,T0,R1,R0), no p-value (estimation only):
  HL 0.0005 [-0.0049, 0.0134] (exact coverage 95.2%), m=13, above/below 0: 7/6, seed SD 0.0151; cond_hl_gt_0.01_and_lo_gt_0=False; dropped (F8): UCI-304
- S = log L(A22) - log L(A24) (T1 against G1, TFM specificity), one-sided exact p of S < 0 (unadjusted):
  HL -0.0441 [-0.0759, -0.0232] (exact coverage 95.2%), m=13, exact p=0.0001221 (unadjusted), above/below 0: 0/13, seed SD 0.0140; dropped (F8): UCI-304
- D1 = log L(A22) - log L(A2) (student against TabPFN + grid PAVA):
  HL 0.0112 [-0.0343, 0.0376] (exact coverage 95.8%), m=11, above/below 0: 7/4, seed SD 0.0083; upper_exp_minus_1=0.038288660176602, upper_le_1pct=False; dropped (F8): 196, 46950, UCI-304
- distillation gain log L(A21) - log L(R0) (T0 against R0):
  HL -0.0405 [-0.0715, -0.0225] (exact coverage 95.2%), m=13, above/below 0: 1/12, seed SD 0.0194; dropped (F8): UCI-304
- constraint price, raw labels: log L(R1) - log L(R0):
  HL -0.0022 [-0.0060, 0.0026] (exact coverage 95.1%), m=14, above/below 0: 4/10, seed SD 0.0142
- constraint price, TFM teacher labels: log L(A22) - log L(A21):
  HL -0.0005 [-0.0054, 0.0108] (exact coverage 95.2%), m=13, above/below 0: 5/8, seed SD 0.0052; dropped (F8): UCI-304
- constraint price, CatBoost teacher labels: log L(A24) - log L(A23):
  HL -0.0012 [-0.0086, 0.0014] (exact coverage 95.1%), m=14, above/below 0: 5/9, seed SD 0.0061
- protocol diagnostic: log L(R0) - log L(A3) (hold-out tuned R0 against CV tuned A3):
  HL 0.0074 [0.0021, 0.0153] (exact coverage 95.1%), m=14, above/below 0: 11/3, seed SD 0.0121
- protocol diagnostic: log L(R1) - log L(A4) (hold-out tuned R1 against CV tuned A4):
  HL 0.0113 [0.0056, 0.0188] (exact coverage 95.1%), m=14, above/below 0: 14/0, seed SD 0.0120
- E9 ablation without augmentation: I_n with T1n, T0n (seed 0):
  HL 0.0024 [-0.0124, 0.0228] (exact coverage 95.2%), m=13, above/below 0: 8/5; dropped (F8): UCI-304

## Price level of A2 (E2): Pi = L_A2 / L_A1 - 1
Label: secondary. Plan: C02_HELDOUT_PLAN.md s3 line 141; s4 line 166.
Note: The seed SD of the table value is printed when above 0.5% (s4 line 166). The tables dropped by the F8 rule are listed.

- median Pi of A2 (HL) with exact 95% interval:
  HL 0.0102 [-0.0002, 0.0905] (exact coverage 95.8%), m=11, above/below 0: 8/3, seed SD 0.0039; upper_le_0.01=False, lower_gt_0.02=False; dropped (F8): 196, 46950, UCI-304

## H2 ranking table: price Pi = mean over seeds of L_repair / L_base - 1
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s3 line 141; s4 line 162.
Note: No price is defined for A10, A11a, A11b, A11c, A11d (no unconstrained same-library base is named in s3 line 141); their loss against A4 is in the contrasts block. E4 (predict-time multiple) is not available in the stored results.

- TabPFN/TabICLv2:
  - arms:
    - A2:
      HL 0.0102 [-0.0002, 0.0905] (exact coverage 95.8%), m=11, above/below 0: 8/3, seed SD 0.0039; dropped (F8): 196, 46950, UCI-304
    - A8a:
      HL 0.0161 [-0.0001, 0.1281] (exact coverage 95.8%), m=11, above/below 0: 8/3, seed SD 0.0046; dropped (F8): 196, 46950, UCI-304
    - A15a:
      HL 0.0074 [-0.0009, 0.1096] (exact coverage 95.2%), m=13, above/below 0: 9/4, seed SD 0.0033; dropped (F8): UCI-304
    - A13r_pava:
      HL 0.0327 [0.0004, 0.1016] (exact coverage 95.8%), m=12, above/below 0: 9/3, seed SD 0.0034; dropped (F8): 196, 46950
  - m_common: 11
- LightGBM:
  - arms:
    - A5:
      HL 0.0076 [-0.0031, 0.0502] (exact coverage 95.8%), m=12, above/below 0: 6/6, seed SD 0.0025; dropped (F8): 196, 46950
    - A8b:
      HL 0.0086 [-0.0046, 0.0488] (exact coverage 95.8%), m=12, above/below 0: 7/5, seed SD 0.0037; dropped (F8): 196, 46950
    - A15b:
      HL -0.0008 [-0.0031, 0.0011] (exact coverage 95.1%), m=14, above/below 0: 5/9, seed SD 0.0011
    - A4:
      HL -0.0059 [-0.0150, -0.0010] (exact coverage 95.1%), m=14, above/below 0: 2/12, seed SD 0.0127
  - m_common: 12
- other:
  - arms:
    - A6:
      HL -0.0023 [-0.0098, 0.0023] (exact coverage 95.1%), m=14, above/below 0: 5/9, seed SD 0.0054
    - A17:
      HL 0.0030 [-0.0008, 0.0098] (exact coverage 95.1%), m=14, above/below 0: 10/4, seed SD 0.0140
    - A9:
      HL -0.0002 [-0.0030, 0.0030] (exact coverage 95.1%), m=14, above/below 0: 6/8, seed SD 0.0056
    - A9m:
      HL -0.0006 [-0.0019, 0.0001] (exact coverage 95.1%), m=14, above/below 0: 4/10, seed SD 0.0036
  - m_common: 14
- A16 (tolerance-based, own column, not ranked against the others):
  - arms:
    - A16a_a01:
      HL 0.0502 [0.0156, 0.3572] (exact coverage 95.8%), m=11, above/below 0: 10/1, seed SD 0.0190; dropped (F8): 196, 46950, UCI-304
    - A16a_a05:
      HL 0.0324 [0.0069, 0.1342] (exact coverage 95.8%), m=11, above/below 0: 10/1, seed SD 0.0196; dropped (F8): 196, 46950, UCI-304
    - A16b_a01:
      HL 0.0103 [0.0011, 0.0760] (exact coverage 95.8%), m=12, above/below 0: 10/2, seed SD 0.0223; dropped (F8): 196, 46950
    - A16b_a05:
      HL 0.0034 [-0.0019, 0.0243] (exact coverage 95.8%), m=12, above/below 0: 7/5, seed SD 0.0132; dropped (F8): 196, 46950
- student A22 (listed beside A2):
  - arms:
    - A22:
      HL -0.0005 [-0.0047, 0.0111] (exact coverage 95.2%), m=13, above/below 0: 5/8, seed SD 0.0052; dropped (F8): UCI-304

## Exploratory loss contrasts (log L_first / L_second)
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s4 line 167.
Note: No adjustment. 'equiv_within_0.3pct' (only A15b/A5 and A2/A8a, the contrasts the plan words this way): the exact interval, converted to a loss ratio, lies within +-0.3% (s4 line 167).

- A13r (TabICLv2 + PAVA) against A2:
  HL 0.0057 [-0.0224, 0.0148] (exact coverage 95.8%), m=11, above/below 0: 8/3; dropped (F8): 196, 46950, UCI-304
- A4 against A6:
  HL 0.0059 [-0.0047, 0.0174] (exact coverage 95.1%), m=14, above/below 0: 8/6
- A4 against A9:
  HL -0.0033 [-0.0482, 0.0184] (exact coverage 95.1%), m=14, above/below 0: 7/7
- A4 against A9m:
  HL -0.0030 [-0.0477, 0.0168] (exact coverage 95.1%), m=14, above/below 0: 7/7
- A4 against A17:
  HL 0.0047 [-0.0077, 0.0365] (exact coverage 95.1%), m=14, above/below 0: 8/6
- A6 against A9:
  HL -0.0084 [-0.0645, 0.0130] (exact coverage 95.1%), m=14, above/below 0: 4/10
- A6 against A9m:
  HL -0.0095 [-0.0639, 0.0092] (exact coverage 95.1%), m=14, above/below 0: 5/9
- A6 against A17:
  HL 0.0003 [-0.0138, 0.0206] (exact coverage 95.1%), m=14, above/below 0: 6/8
- A9 against A9m:
  HL 0.0002 [-0.0023, 0.0028] (exact coverage 95.1%), m=14, above/below 0: 8/6
- A9 against A17:
  HL 0.0059 [-0.0303, 0.0760] (exact coverage 95.1%), m=14, above/below 0: 8/6
- A9m against A17:
  HL 0.0055 [-0.0293, 0.0734] (exact coverage 95.1%), m=14, above/below 0: 8/6
- A11a (monotone net / lattice) against A4, seed 0:
  HL 0.0148 [-0.0158, 0.1547] (exact coverage 95.1%), m=10, above/below 0: 6/4; dropped (F8): 196, 46929, 46950, 982
- A11b (monotone net / lattice) against A4, seed 0:
  HL 0.1383 [0.0061, 0.2707] (exact coverage 95.3%), m=7, above/below 0: 7/0; dropped (F8): 1050, 1068, 1510, 46919, 46932, 46950, UCI-304
- A11c (monotone net / lattice) against A4, seed 0:
  HL 0.1753 [0.0333, 0.4246] (exact coverage 95.1%), m=10, above/below 0: 10/0; dropped (F8): 196, 46929, 46950, 982
- A11d (monotone net / lattice) against A4, seed 0:
  HL 0.0161 [-0.0100, 0.1889] (exact coverage 96.1%), m=8, above/below 0: 5/3; dropped (F8): 1068, 1510, 196, 46929, 46950, 982
- A15b against A5, all tier-A tables:
  HL -0.0061 [-0.0466, 0.0016] (exact coverage 95.8%), m=12, above/below 0: 3/9; equiv_within_0.3pct=False; dropped (F8): 196, 46950
- A15b against A5, tables with k >= 2:
  HL -0.0062 [-0.0583, 0.0026] (exact coverage 96.1%), m=8, above/below 0: 3/5; equiv_within_0.3pct=False; dropped (F8): 196, 46950
- A5 against A15b, tables with k >= 2 (the plan's listing; the sign-reversed contrast above):
  HL 0.0062 [-0.0026, 0.0583] (exact coverage 96.1%), m=8, above/below 0: 5/3; equiv_within_0.3pct=False; dropped (F8): 196, 46950
- A2 against A4:
  HL -0.0323 [-0.0767, 0.0054] (exact coverage 95.8%), m=11, above/below 0: 3/8; dropped (F8): 196, 46950, UCI-304
- A2 against A6:
  HL -0.0243 [-0.0588, 0.0162] (exact coverage 95.8%), m=11, above/below 0: 3/8; dropped (F8): 196, 46950, UCI-304
- A2 against A8a (rearrangement against grid PAVA):
  HL -0.0004 [-0.0286, 0.0024] (exact coverage 95.8%), m=11, above/below 0: 5/6; equiv_within_0.3pct=False, abs_median_below_0.003=True; dropped (F8): 196, 46950, UCI-304
- A2 against A15a (the TabPFN family):
  HL 0.0022 [-0.0048, 0.0574] (exact coverage 95.8%), m=11, above/below 0: 6/5; dropped (F8): 196, 46950, UCI-304
- A8b against A5:
  HL -0.0004 [-0.0025, 0.0025] (exact coverage 95.8%), m=12, above/below 0: 3/9; dropped (F8): 196, 46950

## Secondary endpoints
Label: secondary. Plan: C02_HELDOUT_PLAN.md s3 line 146 (secondary), s5 line 183.
Note: Not computable from the stored results: rows with any violation, wrong-sign cost per family (see not_implemented).

- violation mass (share of range), table value, A1, tier A:
  HL 0.0496 [0.0326, 0.0604] (exact coverage 95.2%), m=13, above/below 0: 13/0; dropped (F8): UCI-304
- violation mass, A1, tier B seed 0:
  HL 0.0371 [0.0075, 0.0657] (exact coverage 95.2%), m=15, above/below 0: 15/0
- violation mass (share of range), table value, A3, tier A:
  HL 0.0211 [0.0127, 0.0383] (exact coverage 95.1%), m=14, above/below 0: 14/0
- violation mass, A3, tier B seed 0:
  HL 0.0257 [0.0080, 0.0445] (exact coverage 95.2%), m=15, above/below 0: 14/0
- tier A against tier B, VPR(A1): descriptive, no interaction test:
  - tier_A:
    HL 0.3420 [0.2718, 0.4127] (exact coverage 95.2%), m=13, above 0.05 on 13, above/below 0: 13/0
  - tier_B:
    HL 0.2674 [0.1471, 0.4257] (exact coverage 95.2%), m=15, above 0.05 on 11, above/below 0: 11/4
- VPR(A1) by task (descriptive, no interaction test):
  - reg:
    HL 0.2114 [0.1566, 0.2661] (exact coverage 50.0%), m=2, above 0.05 on 2, above/below 0: 2/0
  - clf:
    HL 0.3691 [0.2957, 0.4310] (exact coverage 95.8%), m=11, above 0.05 on 11, above/below 0: 11/0
- VPR(A1) - VPR(A3) by task (descriptive, no interaction test):
  - reg:
    HL 0.0471 [0.0183, 0.0759] (exact coverage 50.0%), m=2, above/below 0: 2/0
  - clf:
    HL 0.2764 [0.1780, 0.3873] (exact coverage 95.8%), m=11, above/below 0: 11/0
- log(L_A2 / min native) by task (descriptive, no interaction test):
  - reg:
    HL -0.0109 [-0.0109, -0.0109] (exact coverage 0.0%), m=1, above/below 0: 0/1
  - clf:
    HL -0.0166 [-0.0479, 0.0195] (exact coverage 95.1%), m=10, above/below 0: 3/7
- feature-wise heterogeneity: per table, min / median / max over documented features of the seed-mean VPR (tier A):
  - A1:
    - 1050:
      n_features=1; min=0.431; median=0.431; max=0.431
    - 1068:
      n_features=1; min=0.5296; median=0.5296; max=0.5296
    - 1480:
      n_features=4; min=0.1764; median=0.247; max=0.3274
    - 1510:
      n_features=1; min=0.4221; median=0.4221; max=0.4221
    - 1590:
      n_features=2; min=0.2261; median=0.2962; max=0.3662
    - 196:
      n_features=3; min=0.1366; median=0.2661; max=0.3891
    - 42192:
      n_features=4; min=0.01168; median=0.2032; max=0.9035
    - 44972:
      n_features=2; min=0.115; median=0.1566; max=0.1982
    - 46919:
      n_features=1; min=0.2957; median=0.2957; max=0.2957
    - 46929:
      n_features=4; min=0.1075; median=0.387; max=0.6786
    - 46932:
      n_features=4; min=0.1341; median=0.3882; max=0.6416
    - 46950:
      n_features=4; min=0.4215; median=0.4651; max=0.4707
    - 982:
      n_features=2; min=0.352; median=0.3718; max=0.3915
    - UCI-304:
      n_features=4; min=0.1015; median=0.3452; max=0.4409
  - A3:
    - 1050:
      n_features=1; min=0.02342; median=0.02342; max=0.02342
    - 1068:
      n_features=1; min=0.1457; median=0.1457; max=0.1457
    - 1480:
      n_features=4; min=0.04062; median=0.08622; max=0.1036
    - 1510:
      n_features=1; min=0.03145; median=0.03145; max=0.03145
    - 1590:
      n_features=2; min=0.1617; median=0.1732; max=0.1848
    - 196:
      n_features=3; min=0.1506; median=0.1902; max=0.237
    - 42192:
      n_features=4; min=0.1149; median=0.1387; max=0.1829
    - 44972:
      n_features=2; min=0.1312; median=0.1383; max=0.1453
    - 46919:
      n_features=1; min=0.09107; median=0.09107; max=0.09107
    - 46929:
      n_features=4; min=0; median=0.0116; max=0.2343
    - 46932:
      n_features=4; min=0.09916; median=0.1553; max=0.2518
    - 46950:
      n_features=4; min=0.01936; median=0.03382; max=0.08033
    - 982:
      n_features=2; min=0.1345; median=0.1352; max=0.1359
    - UCI-304:
      n_features=4; min=0.1257; median=0.1375; max=0.1598

## E1 sensitivities that the stored results support
Label: secondary. Plan: C02_HELDOUT_PLAN.md s3 line 135 (iv); s10.9 line 289.
Note: Tolerance 1e-2 is already in analysis.json (sensitivity tol_1e-2).

- 41-point against 21-point grid, A1 seed 0, tables with both:
  - m: 5
  - mean_abs_difference: 0.03072
  - mean_signed_difference: 0.01568
  - mean_abs_within_0_01: False
- tolerance 1e-6: H1 table VPR(A1), count above 0.05:
  HL 0.3477 [0.2785, 0.4164] (exact coverage 95.2%), m=13, above 0.05 on 13, above/below 0: 13/0
- tolerance 1e-6: H1c VPR(A1) - VPR(A3):
  HL 0.2373 [0.1437, 0.3276] (exact coverage 95.2%), m=13, above/below 0: 13/0

## E5 context size: VPR against n_train
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s3 line 139.
Note: Pre-stated expectation, not a hypothesis. Table value = VPR rule of s4 line 156 at seed 0; 'common' = tables with every n.

- E5:
  - TabPFN:
    - m_common: 8
    - by_n:
      - 100:
        m=14; median_vpr_all=0.3972; median_vpr_common=0.3764; median_mass_common=0.0664
      - 300:
        m=13; median_vpr_all=0.3876; median_vpr_common=0.3829; median_mass_common=0.07068
      - 1000:
        m=9; median_vpr_all=0.3365; median_vpr_common=0.3678; median_mass_common=0.05031
      - full:
        m=13; median_vpr_all=0.3317; median_vpr_common=0.3138; median_mass_common=0.0382
  - TabICLv2:
    - m_common: 9
    - by_n:
      - 100:
        m=14; median_vpr_all=0.3318; median_vpr_common=0.3124; median_mass_common=0.03203
      - 300:
        m=13; median_vpr_all=0.3172; median_vpr_common=0.3172; median_mass_common=0.03185
      - 1000:
        m=9; median_vpr_all=0.3066; median_vpr_common=0.3066; median_mass_common=0.03287
      - full:
        m=14; median_vpr_all=0.2373; median_vpr_common=0.2384; median_mass_common=0.03119
  - LightGBM:
    - m_common: 9
    - by_n:
      - 100:
        m=14; median_vpr_all=0.06333; median_vpr_common=0.05549; median_mass_common=0.01001
      - 300:
        m=13; median_vpr_all=0.06916; median_vpr_common=0.06036; median_mass_common=0.01326
      - 1000:
        m=9; median_vpr_all=0.1069; median_vpr_common=0.1069; median_mass_common=0.01795
      - full:
        m=14; median_vpr_all=0.1205; median_vpr_common=0.1085; median_mass_common=0.01587

## E10 ceteris-paribus probe
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s3 line 145.
Note: A table has a value only where the e10_cp unit produced a finite VPR.

- A4:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=14, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.2%), m=13, above/below 0: 0/0
- A6:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=14, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.2%), m=13, above/below 0: 0/0
- A17:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=14, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.2%), m=13, above/below 0: 0/0
- A9:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=14, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.2%), m=13, above/below 0: 0/0
- A9m:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=14, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.2%), m=13, above/below 0: 0/0
- A11a:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 96.1%), m=9, above/below 0: 0/0
- A11b:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.3%), m=7, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.3%), m=7, above/below 0: 0/0
- A11c:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 96.1%), m=9, above/below 0: 0/0
- A11d:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 96.1%), m=8, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.3%), m=7, above/below 0: 0/0
- A22:
  - in_support:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.2%), m=13, above/below 0: 0/0
  - counterfactual:
    HL 0.0000 [0.0000, 0.0000] (exact coverage 95.8%), m=12, above/below 0: 0/0
- A9 against A9m, in-support VPR difference (A9 - A9m): the direct test of the plan, descriptive:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=14, above/below 0: 0/0
- A9 against A9m, counterfactual VPR difference (A9 - A9m), descriptive:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.2%), m=13, above/below 0: 0/0

## E1b joint monotonicity
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s3 lines 138 and 140; s10.18 (line 351).
Note: Per-table mean of the stored rows (A1 and natives 3 seeds where run; repaired arms at k >= 2 seed 0 by s10.18). No test, no verdict word.

- E1b(a) rate A1:
  HL 0.0289 [0.0150, 0.0440] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A10:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A11a:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 96.9%), m=6, above/below 0: 0/0
- E1b(a) rate A11b:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.3%), m=7, above/below 0: 0/0
- E1b(a) rate A11c:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 96.9%), m=6, above/below 0: 0/0
- E1b(a) rate A11d:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 96.9%), m=6, above/below 0: 0/0
- E1b(a) rate A11e:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A13:
  HL 0.0248 [0.0047, 0.0410] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A13r_a16_a01:
  HL 0.0035 [0.0000, 0.0342] (exact coverage 95.1%), m=10, above/below 0: 5/0
- E1b(a) rate A13r_a16_a05:
  HL 0.0036 [0.0000, 0.0437] (exact coverage 95.1%), m=10, above/below 0: 6/0
- E1b(a) rate A13r_pava:
  HL 0.0000 [0.0000, 0.0911] (exact coverage 95.1%), m=10, above/below 0: 3/0
- E1b(a) rate A13r_sort:
  HL 0.0028 [0.0000, 0.0743] (exact coverage 95.1%), m=10, above/below 0: 5/0
- E1b(a) rate A15a:
  HL 0.0184 [0.0011, 0.0496] (exact coverage 96.1%), m=9, above/below 0: 7/0
- E1b(a) rate A15b:
  HL 0.0484 [0.0119, 0.0804] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A16a_a01:
  HL 0.0083 [0.0022, 0.0314] (exact coverage 96.1%), m=9, above/below 0: 7/0
- E1b(a) rate A16a_a05:
  HL 0.0083 [0.0023, 0.0503] (exact coverage 96.1%), m=9, above/below 0: 7/0
- E1b(a) rate A16b_a01:
  HL 0.0246 [0.0084, 0.0683] (exact coverage 95.1%), m=10, above/below 0: 8/0
- E1b(a) rate A16b_a05:
  HL 0.0353 [0.0102, 0.0774] (exact coverage 95.1%), m=10, above/below 0: 8/0
- E1b(a) rate A17:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A17u:
  HL 0.0222 [0.0121, 0.0904] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A18:
  HL 0.0628 [0.0002, 0.1158] (exact coverage 96.9%), m=6, above/below 0: 6/0
- E1b(a) rate A19:
  HL 0.0829 [0.0526, 0.1423] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A2:
  HL 0.0195 [0.0022, 0.0369] (exact coverage 96.1%), m=9, above/below 0: 8/0
- E1b(a) rate A20:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A21:
  HL 0.0312 [0.0063, 0.0581] (exact coverage 96.1%), m=9, above/below 0: 9/0
- E1b(a) rate A22:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 96.1%), m=9, above/below 0: 0/0
- E1b(a) rate A23:
  HL 0.0210 [0.0059, 0.0942] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A24:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A3:
  HL 0.0480 [0.0246, 0.0839] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A4:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A5:
  HL 0.0086 [0.0028, 0.0205] (exact coverage 95.1%), m=10, above/below 0: 9/0
- E1b(a) rate A6:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A6u:
  HL 0.0368 [0.0166, 0.0726] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate A8a:
  HL 0.0150 [0.0019, 0.0280] (exact coverage 96.1%), m=9, above/below 0: 9/0
- E1b(a) rate A8b:
  HL 0.0053 [0.0006, 0.0099] (exact coverage 95.1%), m=10, above/below 0: 7/0
- E1b(a) rate A9:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A9m:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate A9u:
  HL 0.0303 [0.0061, 0.1052] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate R0:
  HL 0.0525 [0.0318, 0.1044] (exact coverage 95.1%), m=10, above/below 0: 10/0
- E1b(a) rate R1:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 95.1%), m=10, above/below 0: 0/0
- E1b(a) rate T0n:
  HL 0.0177 [0.0039, 0.0890] (exact coverage 96.1%), m=9, above/below 0: 9/0
- E1b(a) rate T1n:
  HL 0.0000 [0.0000, 0.0000] (exact coverage 96.1%), m=9, above/below 0: 0/0
- E1b(b) diagonal-path VPR A1:
  HL 0.0542 [0.0000, 0.1542] (exact coverage 95.1%), m=10, above/below 0: 6/0
- E1b(b) diagonal-path VPR A15a:
  HL 0.0083 [0.0000, 0.0833] (exact coverage 95.1%), m=10, above/below 0: 6/0
- E1b(b) diagonal-path VPR A2:
  HL 0.0167 [0.0000, 0.0583] (exact coverage 95.1%), m=10, above/below 0: 6/0
- E1b(c) pairwise-grid rate A1:
  HL 0.0638 [0.0000, 0.1323] (exact coverage 95.1%), m=10, above/below 0: 5/0
- E1b(c) pairwise-grid rate A15a:
  HL 0.0348 [0.0000, 0.1133] (exact coverage 95.1%), m=10, above/below 0: 5/0
- E1b(c) pairwise-grid rate A2:
  HL 0.0457 [0.0000, 0.0885] (exact coverage 95.1%), m=10, above/below 0: 6/0
- harness unit test: arms that must give exactly 0 (s3 lines 138 and 140), tier A rows:
  - A4:
    max_vpr=0.0003394; n_vpr_nonzero=1; max_e1b=0; n_e1b_nonzero=0
  - A6:
    max_vpr=0; n_vpr_nonzero=0; max_e1b=0; n_e1b_nonzero=0
  - A17:
    max_vpr=0; n_vpr_nonzero=0; max_e1b=0; n_e1b_nonzero=0
  - A10:
    max_vpr=0.0001844; n_vpr_nonzero=1; max_e1b=0; n_e1b_nonzero=0
  - A22:
    max_vpr=0.001697; n_vpr_nonzero=8; max_e1b=0; n_e1b_nonzero=0

## Pre-set checks S2 and A15 reference stability
Label: exploratory. Plan: C02_HELDOUT_PLAN.md line 352 (S2); line 376.
Note: A relative loss difference above 0.5% is stated in one sentence in the paper (line 352); no decision rule.

- S2 nested A2 against additive A2, k = 2 tables, seed 0:
  - 1590:
    median_abs_diff_share=1.201e-05; rel_loss_diff=-0.004371; loss_s2=0.2859
  - 44972:
    median_abs_diff_share=0.001121; rel_loss_diff=0.005293; loss_s2=0.6548
  - 982:
    median_abs_diff_share=0.00175; rel_loss_diff=-0.009535; loss_s2=0.3135
- A15a reference-draw stability, 5 smallest tier-A tables, seed 0 (main draw beside two alternatives):
  - A15a:
    - vpr:
      1068=0.4957; 1480=0.1903; 1510=0.3982; 196=0.04387; 982=0.2884
    - loss:
      1068=0.1926; 1480=0.5053; 1510=0.07894; 196=3.088; 982=0.37
  - A15a_ref1:
    - vpr:
      1068=0.4944; 1480=0.1852; 1510=0.4013; 196=0.08667; 982=0.2796
    - loss:
      1068=0.1927; 1480=0.5053; 1510=0.07985; 196=3.009; 982=0.3704
  - A15a_ref2:
    - vpr:
      1068=0.4951; 1480=0.184; 1510=0.3978; 196=0.08667; 982=0.2811
    - loss:
      1068=0.1923; 1480=0.5054; 1510=0.07823; 196=2.951; 982=0.3707

## H2b beside-quantities: A2 VPR, E1b(a), loss on all rows, loss inside the node range, share outside
Label: secondary. Plan: C02_HELDOUT_PLAN.md line 350; line 354 (s10.19).
Note: a2_loss_all_rows_finite_seeds below 3 means the A2 loss is non-finite on a seed (F8 drop from H2b); see SECONDARY_AND_NAN_S20.md for the cause.

- per table:
  - 196:
    d=None; in_h2b=False; a2_vpr_seed0=0.2463; a2_e1b_seed0=0; a2_loss_all_rows_finite_seeds=0; a2_loss_inside=1.872; a2_outside_share=0.6516
  - 982:
    d=-0.05495; in_h2b=True; a2_vpr_seed0=0.329; a2_e1b_seed0=0.04729; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.4044; a2_outside_share=0.2483
  - 1050:
    d=-0.06199; in_h2b=True; a2_vpr_seed0=0; a2_e1b_seed0=None; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.2526; a2_outside_share=0.038
  - 1068:
    d=-0.05861; in_h2b=True; a2_vpr_seed0=0; a2_e1b_seed0=None; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.1971; a2_outside_share=0.05486
  - 1480:
    d=-0.02911; in_h2b=True; a2_vpr_seed0=0.3358; a2_e1b_seed0=0.002336; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.5503; a2_outside_share=0.3047
  - 1510:
    d=-0.04075; in_h2b=True; a2_vpr_seed0=0; a2_e1b_seed0=None; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.08436; a2_outside_share=0.07088
  - 1590:
    d=0.04967; in_h2b=True; a2_vpr_seed0=0.2325; a2_e1b_seed0=0.03688; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.3238; a2_outside_share=0.16
  - 42192:
    d=-0.004183; in_h2b=True; a2_vpr_seed0=0.09524; a2_e1b_seed0=0.002551; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.6378; a2_outside_share=0.1523
  - 44972:
    d=-0.01089; in_h2b=True; a2_vpr_seed0=0.104; a2_e1b_seed0=0.006237; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.6057; a2_outside_share=0.1837
  - 46919:
    d=0.008706; in_h2b=True; a2_vpr_seed0=0; a2_e1b_seed0=None; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.4065; a2_outside_share=0.06067
  - 46929:
    d=0.0682; in_h2b=True; a2_vpr_seed0=0.02899; a2_e1b_seed0=0.003464; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.1286; a2_outside_share=0.1947
  - 46932:
    d=-0.01355; in_h2b=True; a2_vpr_seed0=0.3127; a2_e1b_seed0=0.002193; a2_loss_all_rows_finite_seeds=3; a2_loss_inside=0.526; a2_outside_share=0.176
  - 46950:
    d=None; in_h2b=False; a2_vpr_seed0=0.4364; a2_e1b_seed0=0.04796; a2_loss_all_rows_finite_seeds=0; a2_loss_inside=0.06675; a2_outside_share=0.3637
  - UCI-304:
    d=None; in_h2b=False; a2_vpr_seed0=None; a2_e1b_seed0=None; a2_loss_all_rows_finite_seeds=1; a2_loss_inside=16.56; a2_outside_share=0.16

## Numeric jitter floor per table (context)
Label: secondary. Plan: C02_HELDOUT_PLAN.md line 331; s10.9.

- floors:
  - 196:
    floor_rel_p99=0.0001363; tier=A; above_1e_4=True
  - 982:
    floor_rel_p99=0.001449; tier=A; above_1e_4=True
  - 1050:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - 1068:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - 1480:
    floor_rel_p99=0.0002448; tier=A; above_1e_4=True
  - 1510:
    floor_rel_p99=0.0003383; tier=A; above_1e_4=True
  - 1590:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - 42192:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - 44972:
    floor_rel_p99=2.478e-05; tier=A; above_1e_4=False
  - 46919:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - 46929:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - 46932:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - 46950:
    floor_rel_p99=0; tier=A; above_1e_4=False
  - UCI-304:
    floor_rel_p99=9.565e-06; tier=A; above_1e_4=False
  - 44956:
    floor_rel_p99=2.543e-05; tier=B; above_1e_4=False
  - 46940:
    floor_rel_p99=0; tier=B; above_1e_4=False
  - 44960:
    floor_rel_p99=1.799e-05; tier=B; above_1e_4=False
  - 46962:
    floor_rel_p99=0; tier=B; above_1e_4=False
  - 44994:
    floor_rel_p99=1.583e-05; tier=B; above_1e_4=False
  - 44970:
    floor_rel_p99=0; tier=B; above_1e_4=False
  - 45012:
    floor_rel_p99=2.004e-05; tier=B; above_1e_4=False
  - 46956:
    floor_rel_p99=0; tier=B; above_1e_4=False
  - 44974:
    floor_rel_p99=1.101e-05; tier=B; above_1e_4=False
  - 44984:
    floor_rel_p99=5.326e-07; tier=B; above_1e_4=False
  - 44990:
    floor_rel_p99=0.0001385; tier=B; above_1e_4=True
  - 44962:
    floor_rel_p99=0.004924; tier=B; above_1e_4=True
  - 38:
    floor_rel_p99=1.032e-07; tier=B; above_1e_4=False
  - 46922:
    floor_rel_p99=0; tier=B; above_1e_4=False
  - 46920:
    floor_rel_p99=0; tier=B; above_1e_4=False

## E7 simulated monotone truth: VPR by n_train (the estimator-noise floor)
Label: exploratory. Plan: C02_HELDOUT_PLAN.md s3 line 139; constants.E7_REPEATS.
Note: y = tanh(2 x1) + noise, one constrained feature; per-repeat VPR averaged over folds. Descriptive floor for a truly monotone truth; no test, no verdict word. Source file: runs\C02-am11-overlay\results\SIM__s0__e7_sim.json.

- E7:
  - A1_n100:
    model=A1; n_train=100; repeats=20; repeats_expected=20; mean=0.08188; median=0.07631; q05=0.009607; q95=0.1833; max=0.1836; n_repeats_with_violation=20; n_nonfinite_rows_dropped=0; mass_mean=0.001341; loss_mean=0.3118
  - A1_n300:
    model=A1; n_train=300; repeats=20; repeats_expected=20; mean=0.04562; median=0.04702; q05=0.00325; q95=0.08773; max=0.1305; n_repeats_with_violation=20; n_nonfinite_rows_dropped=0; mass_mean=0.0003129; loss_mean=0.2991
  - A1_n1000:
    model=A1; n_train=1000; repeats=20; repeats_expected=20; mean=0.0198; median=0.0194; q05=0.001167; q95=0.04662; max=0.0819; n_repeats_with_violation=20; n_nonfinite_rows_dropped=0; mass_mean=8.787e-05; loss_mean=0.3033
  - A3_n100:
    model=A3; n_train=100; repeats=20; repeats_expected=20; mean=0.02933; median=0.0269; q05=0; q95=0.07018; max=0.1052; n_repeats_with_violation=15; n_nonfinite_rows_dropped=0; mass_mean=0.0003104; loss_mean=0.3273
  - A3_n300:
    model=A3; n_train=300; repeats=20; repeats_expected=20; mean=0.1739; median=0.1738; q05=0.1378; q95=0.2179; max=0.2364; n_repeats_with_violation=20; n_nonfinite_rows_dropped=0; mass_mean=0.002608; loss_mean=0.3282
  - A3_n1000:
    model=A3; n_train=1000; repeats=20; repeats_expected=20; mean=0.2376; median=0.2361; q05=0.2142; q95=0.268; max=0.279; n_repeats_with_violation=20; n_nonfinite_rows_dropped=0; mass_mean=0.005121; loss_mean=0.3325

## Not implemented (named in the plan, not supported by the stored results)
- E4 predict-time multiple per repair (C02_HELDOUT_PLAN.md s3 line 143; s4 line 162 and 168): no timing metric or E4 unit in the stored results
- E3 and H3 admission check (documented, stress, flipped units) (C02_HELDOUT_PLAN.md s3 line 142; s4 H3): dropped by small cut c1 (s10.5); no rows
- E1 sensitivities (i) marginal grid, (ii) density rule, (iii) 20 and 100 neighbours, logit scale (C02_HELDOUT_PLAN.md s3 lines 135 and 137): no arm for them in the results
- Rows with any violation; wrong-sign cost per family (C02_HELDOUT_PLAN.md s3 line 146): needs row-level probe output and flipped-sign runs; not stored
- E9 ablations: in-sample teacher labels, EBM-monotone and Lipschitz student, teacher A13 (C02_HELDOUT_PLAN.md s3 line 144): no arms in the results (only T0n and T1n exist)
- Price of A10, A11a-A11d (no same-library unconstrained base) (C02_HELDOUT_PLAN.md s3 line 141): the plan names no base; their loss against A4 is reported
- Selected tuned hyper-parameters / A19, A20, A18 floor contrasts (C02_HELDOUT_PLAN.md s4 line 162): the plan defines no quantity for them beyond the H2 table
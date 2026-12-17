"""Pre-registered constants of the C02 main study (plan research/revamp/topic/C02_HELDOUT_PLAN.md).

Every number here quotes a plan line. The analysis reads thresholds ONLY from this file, so the md5 freeze covers them.
Nothing here depends on any held-out number.
"""
# --- Family and Holm (plan s10.1 line 253-255; s5 line 176) -------------------------------------------------------
ALPHA = 0.05                       # s5 line 176: Holm at alpha = 0.05
CONFIRMATORY_FAMILY = ("H1", "H1c", "H2b")   # s10.1: HDI is estimation only (K2); Holm over three
HOLM_K = 3                         # thresholds 0.0167, 0.025, 0.05 (s10.1 line 255)
ESTIMATION_ONLY = ("HDI",)         # s10.1: no p-value enters the family

# --- Table counts (plan s10.2 line 256-261 and s10.7 line 297-301) ---------------------------------------------------
M_A = 14                           # s10.7: "Rescaling to m_A = 14"
# s10.7 quote: "H1 counts: support needs more than 60% of tables above 0.05, i.e. at least 9 of 14 (was 6 of 9);
# refute at most 40%, i.e. at most 5 of 14 (was 3 of 9). The H1c wording rule 'LightGBM above 0.05 on at least 3 of 9'
# becomes at least 5 of 14."
H1_SUPPORT_MIN_TABLES = 9
H1_REFUTE_MAX_TABLES = 5
H1C_LGBM_TITLE_MIN_TABLES = 5
H1_SUPPORT_FRACTION = 0.60         # s4 line 153 ("more than 60%"), used only when m differs from M_A (descriptive strata)
H1_REFUTE_FRACTION = 0.40          # s4 line 154 ("at most 40%")

# --- Thresholds (plan s4 lines 153-169) -----------------------------------------------------------------------------
VPR_ANCHOR = 0.05                  # H1 anchor, s4 line 153
H1C_EQUIV_MARGIN = 0.03            # s4 line 157: whole interval within +-0.03
PRICE_MARGIN = 0.01                # s4 lines 161, 169: refute when HL median > +0.01 with exact lower bound > 0
PRICE_WITHIN = 0.01                # s4 line 163: "within +1%"
PRICE_ABOVE = 0.02                 # s4 line 163: "above +2%"
SEED_SD_PRINT = 0.005              # s4 line 163: print seed SD beside verdict when above 0.5%
CI_LEVEL = 0.95                    # exact Hodges-Lehmann interval (s5 line 180)

# --- Measurement (plan s10.4 line 281; s3 line 134; s10.9) --------------------------------------------------------
E1_TOLERANCE = 1e-3                # frozen, both devices (s10.9)
E1_TOLERANCE_SENS = (1e-6, 1e-2)   # sensitivities (s3 line 134)
NGRID = 21                         # s3 line 133: 21 quantiles 5%..95% plus own value
N_NEIGHBOURS = 50                  # s3 line 133
MIN_ADMISSIBLE_PAIRS = 5           # s3 line 134 (iv)
PROBE_ROWS = 200                   # s5 line 181
OUTER_FOLDS = 5
TIER_A_SEEDS = (0, 1, 2)           # s5 line 181
TIER_B_SEEDS = (0,)
ROW_CAP = 3000
CLF_CLIP = 1e-4                    # s2.1 line 116: probabilities clipped to [1e-4, 1-1e-4], same for every arm
A15_N_REF = 50                     # s2 line 98: 50 random training values plus own
A16_ALPHAS = (0.05, 0.01)          # s2 line 109: reported at alpha = 0.05 and 0.01
A16_CAL_FRACTION = 0.30            # s2 line 109: 70/30 proper-train / calibration split
K_CONFIGS = 16                     # s2.1 line 112 / s10.3
INNER_CV_FOLDS = 5                 # s10.3 K3-C3
MAX_CONSTRAINED_FEATURES = 4       # s2 line 100
E1_SUBSET_ROWS = 20                # s10.18: repaired arms on tables with k >= 2 constrained features: first 20 probe rows (by row index) per fold
E1_SUBSET_PAIRS = 200              # s10.18: up to 200 dominance pairs per fold for those arms
E1_SUBSET_SEEDS = (0,)             # s10.18: seed 0 only for those arms
STOP_RULE_ROWS = 5                 # s10.20 item 2: first 5 probe rows of each fold at seed 0 are re-evaluated with the UNSHARED deployed predictor
STOP_RULE_ALL_FEATURES = False     # s10.20 item 2 + clarification (PRP4-S16): first feature only (True would re-evaluate every constrained feature; cost lever)
STOP_RULE_SORT_ARMS = False        # s10.20 item 2 + clarification (PRP4-S16): pava arms and A15 only (True would add the sort arms A8a, A8b, A13r-sort; cost lever)
STOP_RULE_BATCH_MULT = 10          # AM-05b (2026-11-20, owner): the check also admits 10 x d0, d0 = the BASE model's own max |full-batch - m-row batch|
STOP_RULE_D0_MAX_REL = 0.01        # AM-06 (GATE AM05 R2): d0 above 1 % of the base curves' overall range on the checked rows stops the unit
STOP_RULE_SHIFTS = (37, 64, 101)   # AM-07: d0 also probes the base model on the same rows shifted by these offsets inside its 128-row batches
K1_ZERO_ARMS = ("A2", "A5")        # s10.20 item 2 (i): unshared deployed E1 VPR of these arms at k = 1 must be exactly 0
A15_STABILITY_TAGS = (1, 2)        # s10.20 item 3: two alternative reference draws (exploratory, 5 smallest tier-A tables, seed 0, A15a only)
A15_STABILITY_TABLES = 5
MAX_DOMINANCE_PAIRS = 1000         # s3 (E3 note on E1b(a)): up to 1,000 counterfactual dominance pairs per fold
FLAT_ROW_FACTOR = 100.0            # s10.12: rows with grid range below 100 x the absolute jitter floor are flat (endpoints.curve_vpr)
JITTER_FLOOR_FLAG = 1e-4           # s10.12: a table whose floor exceeds 1e-4 of range is also reported at 10 x floor
K_CONFIGS_BUDGET = 64              # s10.16: K = 64 budget check (tier A seed 0)
E5_N_TRAIN = (100, 300, 1000)      # s3 E5: n_train in {100, 300, 1000, full}
E6_NE_TABPFN = (1, 2, None)        # s2.1 E6: n_estimators in {1, 2, default}; None = package default
E6_RANDOM_STATES = (1, 2)          # s10.10: two further random_state values at n_estimators=2
E6_NE_TABICL = (1, 8)              # s2.1 E6 extension to TabICLv2
E1B_DIAG_ROWS, E1B_DIAG_POINTS = 20, 7   # s3 E1b (b)
E1B_GRID_ROWS, E1B_GRID_SIDE = 10, 5     # s3 E1b (c)
E7_REPEATS = 20                    # s3 E7
GRID41 = (41, 0.025, 0.975)        # s3 (iv) 41-point audit grid [NV: outer quantiles at half-step offset]

# --- Memory (plan s10.6 line 313-314; s10.4 line 279-280) -------------------------------------------------------------
CPU_USS_CAP_GB = 2.5
GPU_HOST_CAP_GB = 4.0
GPU_TEACHER_MIN_FREE_GB = 4.5     # free RAM needed at LAUNCH of a GPU-class unit (plan s10.4 'launch only at >= 4.5 GB free')
GPU_RUN_MIN_FREE_GB = 1.0         # AM-04 (2026-11-20): free-RAM floor DURING a GPU-class unit; the 4 GB USS host cap is unchanged

# --- Sensitivities (plan s10.2 lines 261-267) -----------------------------------------------------------------------
SENS_WITHOUT = ("46929", "UCI-304", "46919")   # tables dropped one at a time
SENS_CONCORDANCE = ("without_46929", "without_UCI-304", "without_46919", "leave_one_out")   # concordance rule applies
SENS_DESCRIPTIVE = ("D_only", "B_only")        # estimates and sign counts only, no test, no Holm

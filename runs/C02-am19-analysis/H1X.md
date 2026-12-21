# AM-19 H1x: LimiX-2 (arm A25)

Plan: AM19_SECOND_MODEL_PROPOSAL.md s2, s7, s8 (binding). Evaluable tables m = 13 of 13; dropped: none.

## Estimate first
- Hodges-Lehmann median of table VPR(A25): **0.3519 [0.2732, 0.4202]**, exact two-sided 95 % interval, achieved coverage 0.9521
- tables above 0.05: 13 of 13 (count-rule minimum 8, refute maximum 5); non-zero tables 13
- one-sided exact signed-rank p of VPR - 0.05: 0.0001221 (alpha of F2 = 0.05); minimum attainable p 0.0001221

## Class word
**SUPPORT** (base word SUPPORT; qualifiers none)
- drop rules: the frozen `drop_one_level` as for H1 (plan s9.4)
- table states (plan s8.5): all tables complete

Band sentence (plan s7.7): Two foundation models from different teams (TabPFN-3.5 and LimiX-2) violate documented directions, confirmatory for both
Contrast sentence (plan s7.6): The level of violation is not distinguished from TabPFN-3.5 on these tables; LimiX-2 violates more than unconstrained LightGBM.

## Drop rules (plan s7.3)
- tolerance-dependent: does not fire
- without_46929: does not fire
- without_46919: does not fire
- tol_1e-2: does not fire
- source-stratum-dependent: does not fire
- missingness-dependent: does not fire (no table dropped by the missing-arm rule)

## Estimation-only contrasts (plan s7.4: no class word, no Holm slot)
- VPR(A25) - VPR(A1) [I_1]: -0.0007 [-0.0325, 0.0440], coverage 0.9521, m = 13
- VPR(A25) - VPR(A3) [I_3]: 0.2501 [0.1495, 0.3497], coverage 0.9521, m = 13
- TabICLv2 (runs/C02-am17 per_table A13 (corrected set, plan s9.5; the tables both completed)): common tables m = 13; A25 above 0.05 on 13, TabICLv2 on 12, both 12, A25 only 1, TabICLv2 only 0; contrast A25 - TabICLv2: 0.0502 [0.0052, 0.0975], coverage 0.9521, m = 13

## Multiplicity (plan s7.5)
Under the null the probability that H1x is declared SUPPORT is at most 0.05 (exact signed-rank) and at most 0.025 (it also needs the lower end of the two-sided 95 % interval above 0.05); no joint control of F1 and F2 (union bound 0.10)
- four-test Holm (descriptive; thresholds [0.0125, 0.0167, 0.025, 0.05]): H1 p=0.0001221 reject=True, H1x p=0.0001221 reject=True, H1c p=0.0002441 reject=True, H2b p=0.1392 reject=False
- sentence: H1x also rejects under four-test Holm

## Self-check numbers beside H1x (plan s8.1)
- units with numbers: 39; loss below A20 on 39; determinism passed on 39; chunk gross-failure test (d0 <= 0.10 of the range, plan s9.1) passed on 39; diagnostic 0.01 passed on 19; max d0 0.06078, max d0 share of the range 0.04911
- LimiX-2's configured preprocessing is chunk-dependent: the classification configuration has 32 preprocessing pipelines (regression 8), 8 of which fit a standardiser on the training rows together with the query chunk; regression is chunk-invariant to 1e-6. About one grid curve in 23 straddles a chunk boundary (512 is not a multiple of 22); the effect on VPR is expected to be at most 0.1 percentage point (reviewer estimate, not measured). The registered value is chunk 512, shift 0; d0 is reported beside H1x (plan s9.1, s10.3).

## Per-table values
| table | class | VPR(A25) | VPR(A1) | VPR(A3) | above 0.05 |
|---|---|---|---|---|---|
| 196 | B | 0.2358 | 0.2661 | 0.1902 | True |
| 982 | B | 0.3646 | 0.3718 | 0.1352 | True |
| 1050 | D | 0.4495 | 0.4310 | 0.0234 | True |
| 1068 | D | 0.5452 | 0.5296 | 0.1457 | True |
| 1480 | D | 0.2416 | 0.2470 | 0.0862 | True |
| 1510 | D | 0.4051 | 0.4221 | 0.0314 | True |
| 1590 | B | 0.2854 | 0.2962 | 0.1732 | True |
| 42192 | B | 0.3392 | 0.2032 | 0.1387 | True |
| 44972 | D | 0.0820 | 0.1566 | 0.1383 | True |
| 46919 | B | 0.3909 | 0.2957 | 0.0911 | True |
| 46929 | B | 0.3907 | 0.3870 | 0.0116 | True |
| 46932 | B | 0.3047 | 0.3882 | 0.1553 | True |
| 46950 | B | 0.4793 | 0.4651 | 0.0338 | True |

## Descriptive sensitivities (plan s8.2)
- tol_1e-2: 0.3253 [0.2338, 0.3875] m = 13, tables above 0.05: 13
- tol_1e-6: 0.3542 [0.2779, 0.4225] m = 13, tables above 0.05: 13
- leave-one-table-out: loo_196 0.3650; loo_982 0.3478; loo_1050 0.3422; loo_1068 0.3409; loo_1480 0.3650; loo_1510 0.3467; loo_1590 0.3625; loo_42192 0.3514; loo_44972 0.3663; loo_46919 0.3467; loo_46929 0.3467; loo_46932 0.3625; loo_46950 0.3409

## Own-model jitter (exploratory, tolerance context only; plan s9.2)
tolerance context only; never replaces the A1 floors in any primary or in H1x (plan s9.2)
| table | own abs p99 | A1 abs p99 | ratio | own rel p99 | A1 rel p99 | ratio |
|---|---|---|---|---|---|---|
| 196 | 0.00956 | 0.000133 | 71.7 | 0.0115 | 0.000136 | 84.5 |
| 982 | 0.0104 | 6.38e-05 | 163 | 0.298 | 0.00145 | 206 |
| 1050 | 0.0053 | 0 |  | 0.764 | 0 |  |
| 1068 | 0.0113 | 0 |  | 0.966 | 0 |  |
| 1480 | 0.00943 | 1.47e-05 | 643 | 0.124 | 0.000245 | 508 |
| 1510 | 0.00103 | 3.78e-06 | 273 | 0.0241 | 0.000338 | 71.2 |
| 1590 | 0.00287 | 0 |  | 1.08 | 0 |  |
| 42192 | 0.00368 | 0 |  | 1.01 | 0 |  |
| 44972 | 0.000109 | 1.17e-05 | 9.25 | 0.00024 | 2.48e-05 | 9.68 |
| 46919 | 0.00183 | 0 |  | 0.841 | 0 |  |
| 46932 | 0.0029 | 0 |  | 1.04 | 0 |  |
| 46950 | 0.00219 | 0 |  | 0.236 | 0 |  |

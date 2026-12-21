# E1 neighbour-count sensitivity (iii): k = 20 and 100 against the registered k = 50, confirmatory reading of H1 and H1c (AM-18 / PG4)

Provenance: am18_pg4_report.py; run `runs/C02-am18-pg4`; registered reference `runs/C02-am11-overlay`. EXPLORATORY post-freeze check: no Holm slot, no p-value in the family (none printed), no verdict word chosen for the paper. Class word = s4 interval-and-count rule without Holm and with attainability (report_e1_sens.word); the E6 gate and the other drop rules of the primary word are not applied. Four class readings (two hypotheses at two k) are unadjusted and correlated. 'Matched primary' is the registered primary (plain A1 and A3 rows, no Holm) on exactly the sensitivity's table set and serves attribution only. Estimates and intervals come before class words.

## Self-checks (before any reading)
- (c) matched primary on the registered table set against analysis.json, tolerance 1e-12: {"H1": {"matched_est": 0.3419711493994414, "analysis_est": 0.3419711493994414, "diff": 0.0, "m_matched": 13, "m_analysis": 13, "ok": true}, "H1c": {"matched_est": 0.23477212588220486, "analysis_est": 0.23477212588220486, "diff": 0.0, "m_matched": 13, "m_analysis": 13, "ok": true}, "ok": true}
- (a) LightGBM refit at k = 50 against the stored A3 curves: **PASS** (max |dF| = 0 and max |dx| = 0 on at least 3 tables): 982: ok; 196: ok; 1068: ok
- (b) A1 at k = 50 on the run device against the registered cuda A1 curves: **PASS** (x grids bit-equal; p99 |dF| <= 10 x floor_abs_p99; VPR within 0.005; at least 2 tables): 982: ok (p99 |dF| 0 vs 0.000638; VPR max diff 0.0000; x equal True); 196: ok (p99 |dF| 0 vs 0.00133; VPR max diff 0.0000; x equal True); 1068: missing
  A cuda self-check FAIL means: rerun A1 at k = 50 on all 13 tables on cuda and print it as a third reading (device-noise control); the bands keep the registered class c0 as reference. The check gates only the reference choice, never a verdict.

## H1
- registered primary (analysis.json): 0.3420 [0.2718, 0.4127], m=13, count above 0.05 13 of 13; class SUPPORT (no Holm); printed verdict: SUPPORT
- k = 20: 0.3372 [0.2668, 0.4113], m=13 (non-zero 13), count above 0.05 13 of 13; class SUPPORT; matched primary on this table set: 0.3420 [0.2718, 0.4127], m=13, count above 0.05 13 of 13, class SUPPORT; attribution none (holds); **cell status ROBUST** (word SUPPORT)
- k = 100: 0.3323 [0.2439, 0.4058], m=13 (non-zero 13), count above 0.05 12 of 13; class SUPPORT; matched primary on this table set: 0.3420 [0.2718, 0.4127], m=13, count above 0.05 13 of 13, class SUPPORT; attribution none (holds); **cell status ROBUST** (word SUPPORT)
- stability shift at k = 20 (table value at k minus registered table value, common tables, HL median with exact interval): 0.0103 [-0.0034, 0.0230] (coverage 0.952), m=13, interval excludes 0: False
- stability shift at k = 100 (table value at k minus registered table value, common tables, HL median with exact interval): -0.0082 [-0.0170, -0.0026] (coverage 0.952), m=13, interval excludes 0: True
- **hypothesis reading (precedence rule 3): robust**: robust at the values tried (k = 20, 100); not a statement for all k

## H1c
- registered primary (analysis.json): 0.2348 [0.1403, 0.3221], m=13; class DIFFERS (no Holm); printed verdict: DIFFERS
- k = 20: 0.2510 [0.1557, 0.3292], m=13 (non-zero 13); class DIFFERS; matched primary on this table set: 0.2348 [0.1403, 0.3221], m=13, class DIFFERS; attribution none (holds); **cell status ROBUST** (word DIFFERS, median 0.2510 > 0)
- k = 100: 0.2089 [0.0970, 0.3041], m=13 (non-zero 13); class DIFFERS; matched primary on this table set: 0.2348 [0.1403, 0.3221], m=13, class DIFFERS; attribution none (holds); **cell status ROBUST** (word DIFFERS, median 0.2089 > 0)
- stability shift at k = 20 (table value at k minus registered table value, common tables, HL median with exact interval): 0.0255 [0.0079, 0.0437] (coverage 0.952), m=13, interval excludes 0: True
- stability shift at k = 100 (table value at k minus registered table value, common tables, HL median with exact interval): -0.0220 [-0.0498, -0.0148] (coverage 0.952), m=13, interval excludes 0: True
- **hypothesis reading (precedence rule 3): robust**: robust at the values tried (k = 20, 100); not a statement for all k

## Descriptives (s7.1 b; no class word, no test)
| table | arm | k | features | units | audited share | flat share | flat share k=50 (registered) | excluded share | n_train | n_train / k |
|---|---|---|---|---|---|---|---|---|---|---|
| 196 | A1_nn20 | 20 | 3 | 3 | 0.917 | 0.000 | 0.000 | 0.083 | 318 | 15.900 |
| 196 | A1_nn100 | 100 | 3 | 3 | 0.761 | 0.000 | 0.000 | 0.239 | 318 | 3.180 |
| 982 | A1_nn20 | 20 | 2 | 3 | 0.920 | 0.080 | 0.075 | 0.000 | 241 | 12.050 |
| 982 | A1_nn100 | 100 | 2 | 3 | 0.934 | 0.066 | 0.075 | 0.000 | 241 | 2.410 |
| 1050 | A1_nn20 | 20 | 1 | 3 | 0.549 | 0.000 | 0.000 | 0.451 | 1151 | 57.550 |
| 1050 | A1_nn100 | 100 | 1 | 3 | 0.508 | 0.000 | 0.000 | 0.492 | 1151 | 11.510 |
| 1068 | A1_nn20 | 20 | 1 | 3 | 0.647 | 0.000 | 0.000 | 0.353 | 763 | 38.150 |
| 1068 | A1_nn100 | 100 | 1 | 3 | 0.566 | 0.000 | 0.000 | 0.434 | 763 | 7.630 |
| 1480 | A1_nn20 | 20 | 4 | 3 | 0.996 | 0.001 | 0.001 | 0.003 | 456 | 22.800 |
| 1480 | A1_nn100 | 100 | 4 | 3 | 0.999 | 0.001 | 0.001 | 0.000 | 456 | 4.560 |
| 1510 | A1_nn20 | 20 | 1 | 3 | 0.997 | 0.003 | 0.001 | 0.000 | 455 | 22.750 |
| 1510 | A1_nn100 | 100 | 1 | 3 | 1.000 | 0.000 | 0.001 | 0.000 | 455 | 4.550 |
| 1590 | A1_nn20 | 20 | 2 | 3 | 0.531 | 0.000 | 0.000 | 0.469 | 2400 | 120.000 |
| 1590 | A1_nn100 | 100 | 2 | 3 | 0.507 | 0.000 | 0.000 | 0.493 | 2400 | 24.000 |
| 42192 | A1_nn20 | 20 | 4 | 3 | 0.302 | 0.000 | 0.000 | 0.698 | 2400 | 120.000 |
| 42192 | A1_nn100 | 100 | 4 | 3 | 0.253 | 0.000 | 0.000 | 0.747 | 2400 | 24.000 |
| 44972 | A1_nn20 | 20 | 2 | 3 | 1.000 | 0.000 | 0.000 | 0.000 | 1087 | 54.350 |
| 44972 | A1_nn100 | 100 | 2 | 3 | 1.000 | 0.000 | 0.000 | 0.000 | 1087 | 10.870 |
| 46919 | A1_nn20 | 20 | 1 | 3 | 0.263 | 0.000 | 0.000 | 0.737 | 2400 | 120.000 |
| 46919 | A1_nn100 | 100 | 1 | 3 | 0.041 | 0.000 | 0.000 | 0.959 | 2400 | 24.000 |
| 46929 | A1_nn20 | 20 | 4 | 3 | 0.273 | 0.000 | 0.000 | 0.727 | 2400 | 120.000 |
| 46929 | A1_nn100 | 100 | 4 | 3 | 0.251 | 0.000 | 0.000 | 0.749 | 2400 | 24.000 |
| 46932 | A1_nn20 | 20 | 4 | 3 | 0.583 | 0.000 | 0.000 | 0.417 | 2400 | 120.000 |
| 46932 | A1_nn100 | 100 | 4 | 3 | 0.528 | 0.000 | 0.000 | 0.472 | 2400 | 24.000 |
| 46950 | A1_nn20 | 20 | 4 | 3 | 0.968 | 0.000 | 0.000 | 0.032 | 2400 | 120.000 |
| 46950 | A1_nn100 | 100 | 4 | 3 | 0.954 | 0.000 | 0.000 | 0.046 | 2400 | 24.000 |
| 196 | A3_nn20 | 20 | 3 | 3 | 0.915 | 0.002 | 0.000 | 0.083 | 318 | 15.900 |
| 196 | A3_nn100 | 100 | 3 | 3 | 0.761 | 0.000 | 0.000 | 0.239 | 318 | 3.180 |
| 982 | A3_nn20 | 20 | 2 | 3 | 0.875 | 0.125 | 0.111 | 0.000 | 241 | 12.050 |
| 982 | A3_nn100 | 100 | 2 | 3 | 0.895 | 0.105 | 0.111 | 0.000 | 241 | 2.410 |
| 1050 | A3_nn20 | 20 | 1 | 3 | 0.549 | 0.000 | 0.000 | 0.451 | 1151 | 57.550 |
| 1050 | A3_nn100 | 100 | 1 | 3 | 0.508 | 0.000 | 0.000 | 0.492 | 1151 | 11.510 |
| 1068 | A3_nn20 | 20 | 1 | 3 | 0.647 | 0.000 | 0.000 | 0.353 | 763 | 38.150 |
| 1068 | A3_nn100 | 100 | 1 | 3 | 0.566 | 0.000 | 0.000 | 0.434 | 763 | 7.630 |
| 1480 | A3_nn20 | 20 | 4 | 3 | 0.952 | 0.045 | 0.020 | 0.003 | 456 | 22.800 |
| 1480 | A3_nn100 | 100 | 4 | 3 | 0.993 | 0.007 | 0.020 | 0.000 | 456 | 4.560 |
| 1510 | A3_nn20 | 20 | 1 | 3 | 0.236 | 0.764 | 0.716 | 0.000 | 455 | 22.750 |
| 1510 | A3_nn100 | 100 | 1 | 3 | 0.329 | 0.671 | 0.716 | 0.000 | 455 | 4.550 |
| 1590 | A3_nn20 | 20 | 2 | 3 | 0.531 | 0.000 | 0.000 | 0.469 | 2400 | 120.000 |
| 1590 | A3_nn100 | 100 | 2 | 3 | 0.507 | 0.000 | 0.000 | 0.493 | 2400 | 24.000 |
| 42192 | A3_nn20 | 20 | 4 | 3 | 0.302 | 0.000 | 0.000 | 0.698 | 2400 | 120.000 |
| 42192 | A3_nn100 | 100 | 4 | 3 | 0.253 | 0.000 | 0.000 | 0.747 | 2400 | 24.000 |
| 44972 | A3_nn20 | 20 | 2 | 3 | 1.000 | 0.000 | 0.000 | 0.000 | 1087 | 54.350 |
| 44972 | A3_nn100 | 100 | 2 | 3 | 1.000 | 0.000 | 0.000 | 0.000 | 1087 | 10.870 |
| 46919 | A3_nn20 | 20 | 1 | 3 | 0.263 | 0.000 | 0.000 | 0.737 | 2400 | 120.000 |
| 46919 | A3_nn100 | 100 | 1 | 3 | 0.041 | 0.000 | 0.000 | 0.959 | 2400 | 24.000 |
| 46929 | A3_nn20 | 20 | 4 | 3 | 0.273 | 0.000 | 0.000 | 0.727 | 2400 | 120.000 |
| 46929 | A3_nn100 | 100 | 4 | 3 | 0.251 | 0.000 | 0.000 | 0.749 | 2400 | 24.000 |
| 46932 | A3_nn20 | 20 | 4 | 3 | 0.583 | 0.000 | 0.000 | 0.417 | 2400 | 120.000 |
| 46932 | A3_nn100 | 100 | 4 | 3 | 0.528 | 0.000 | 0.000 | 0.472 | 2400 | 24.000 |
| 46950 | A3_nn20 | 20 | 4 | 3 | 0.968 | 0.000 | 0.000 | 0.032 | 2400 | 120.000 |
| 46950 | A3_nn100 | 100 | 4 | 3 | 0.954 | 0.000 | 0.000 | 0.046 | 2400 | 24.000 |

## Band text (AM18_PG4_PROPOSAL.md s7.3, as encoded)

> 7.3 Bands. Cell = (hypothesis, k). The word of a cell is `report_e1_sens.word` (complete-case reading; the companion adverse imputation is printed beside it, as AM-12, and never changes a flag). With c0 = registered class, ck = class at k, cM = matched-primary class on the same table set (`holds()['attribution']` as AM-12).
> - Cell status ROBUST: H1 word SUPPORT; H1c word DIFFERS with the A1-A3 median > 0.
> - Cell status NOT READABLE: word ESTIMATE_FAVOURS or ESTIMATE_DIFFERS, or m < 6 (H1) or m < 7 (H1c), or no table survives (m_nonzero below the attainable minimum, from table drops or exact A1 = A3 ties). No class word is used for it.
> - Cell status DEPENDENT: any other word (H1: INCONCLUSIVE, REFUTE; H1c: INCONCLUSIVE, NO_MATERIAL_DIFFERENCE, or DIFFERS with the median < 0) AND attribution = "grid" (ck != c0 and cM = c0).
> - Cell status TABLE-SET: a word different from c0 with attribution "table set", "grid and table set" or "not attributable" (cM = ck, or neither). Reading: not attributable to the neighbour count.
> - A table dropped by the missing-arm rule (every probe row excluded by the admissible-pair rule, as 46919 under the marginal grid) is listed; the cell is read on the remaining set with its matched primary.
> Hypothesis reading, by precedence: (1) any DEPENDENT cell -> "neighbour-dependent" (name k and word; if the other k is ROBUST say so); (2) else any TABLE-SET or NOT READABLE cell -> "not attributable / not readable at k = ..." (name the cells; a hypothesis ROBUST at one k and not readable at the other is reported as "robust at k = ..., not readable at k = ...", never "robust"); (3) else both cells ROBUST -> "robust". "Robust" means at the two values tried, not for all k.
> Implementation clarification of s7.3 (C02_POST_FREEZE_RECORD.md, AM-18, before any unit): for a sign-reversed H1c cell (word DIFFERS, A1-A3 median < 0) holds() gives attribution 'none (holds)'; such a cell is DEPENDENT when the matched-set median of A1-A3 is > 0 (registered sign), TABLE-SET otherwise; all other cells follow holds(). It never turns a ROBUST cell into another status.
> devices of the A1 (TabPFN) units: cuda

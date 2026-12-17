# E1 sensitivity: logit scale (plan s3 line 137 (E3)(i)), H1 and H1c

Provenance: AM-13 report_e1_logit.py; read-only; no Holm slot; p-values are exact signed-rank, unadjusted. Classification tables: VPR recomputed on the logit of the saved
probability curves (clip [0.0001, 1 - 0.0001], tolerance 0.001 of the row range recomputed on the logit scale, 21-point grid, flat-row set of the primary). Regression tables are unchanged by definition.
Class = s4 interval-and-count rule without Holm, with attainability; compared with the REGISTERED primary class computed the same way; 'primary matched' = the primary on exactly the sensitivity's table set (attribution only).

## overlay (corrected, citable)  (`runs/C02-am11-overlay`)  [citable primary: corrected AM-11 overlay]
- classification tables (11): 1050, 1068, 1480, 1510, 1590, 42192, 46919, 46929, 46932, 46950, 982; regression tables (unchanged): 196, 44972, UCI-304
- self-check (probability-scale primary values vs analysis.json, 1e-12): {"H1": {"recomputed_est": 0.3419711493994414, "analysis_est": 0.3419711493994414, "diff": 0.0, "m": 13, "m_analysis": 13, "ok": true}, "H1c": {"recomputed_est": 0.23477212588220486, "analysis_est": 0.23477212588220486, "diff": 0.0, "m": 13, "m_analysis": 13, "ok": true}, "ok": true}
### H1
- primary registered (analysis.json): 0.3420 [0.2718, 0.4127], p=0.0001221, m=13, count above 0.05 13 of 13; class SUPPORT; printed verdict: SUPPORT
- primary matched (sensitivity's table set): 0.3420 [0.2718, 0.4127], p=0.0001221, m=13, count above 0.05 13 of 13; class SUPPORT
- logit scale: 0.3408 [0.2747, 0.4023], p=0.0001221, m=13 (non-zero 13), count above 0.05 13 of 13; class SUPPORT; holds [attribution: none (holds)]
  dropped: UCI-304 A1 seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.3285 [0.2347, 0.3992] m=14 (non-zero 14); class SUPPORT; discordant with complete case: False
### H1c
- primary registered (analysis.json): 0.2348 [0.1403, 0.3221], p=0.0002441, m=13; class DIFFERS; printed verdict: DIFFERS
- primary matched (sensitivity's table set): 0.2348 [0.1403, 0.3221], p=0.0002441, m=13; class DIFFERS
- logit scale: 0.2300 [0.1403, 0.3104], p=0.0002441, m=13 (non-zero 13); class DIFFERS; same class [attribution: none (holds)]
  dropped: UCI-304 A1 seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.2207 [0.0895, 0.3071] m=14 (non-zero 14); class DIFFERS; discordant with complete case: False
### per-table values, VPR probability scale -> logit scale (A1 | A3)
| table | task | A1 prob | A1 logit | A3 prob | A3 logit |
|---|---|---|---|---|---|
| 1050 | clf | 0.4310 | 0.4310 | 0.0234 | 0.0234 |
| 1068 | clf | 0.5296 | 0.5297 | 0.1457 | 0.1457 |
| 1480 | clf | 0.2470 | 0.2470 | 0.0862 | 0.0862 |
| 1510 | clf | 0.4221 | 0.4118 | 0.0314 | 0.0314 |
| 1590 | clf | 0.2962 | 0.3097 | 0.1732 | 0.1740 |
| 196 | reg | 0.2661 | 0.2661 | 0.1902 | 0.1902 |
| 42192 | clf | 0.2032 | 0.2032 | 0.1387 | 0.1388 |
| 44972 | reg | 0.1566 | 0.1566 | 0.1383 | 0.1383 |
| 46919 | clf | 0.2957 | 0.2957 | 0.0911 | 0.0911 |
| 46929 | clf | 0.3870 | 0.3927 | 0.0116 | 0.0116 |
| 46932 | clf | 0.3882 | 0.3883 | 0.1553 | 0.1553 |
| 46950 | clf | 0.4651 | 0.4101 | 0.0338 | 0.0338 |
| 982 | clf | 0.3718 | 0.3719 | 0.1352 | 0.1351 |
| UCI-304 | reg |  |  | 0.1375 | 0.1375 |

### clip and flat rows per classification table and arm (R1 of STAT_AM13_READING_S27; counts over all seeds, features and folds)
| table | arm | curve points | clipped at 1e-4 / 1-1e-4 | share clipped | flat rows removed (probability-scale set) |
|---|---|---|---|---|---|
| 1050 | A1 | 66000 | 0 | 0.0000 | 0 |
| 1050 | A3 | 66000 | 0 | 0.0000 | 0 |
| 1068 | A1 | 62964 | 0 | 0.0000 | 0 |
| 1068 | A3 | 62964 | 0 | 0.0000 | 0 |
| 1480 | A1 | 150326 | 0 | 0.0000 | 7 |
| 1480 | A3 | 147510 | 0 | 0.0000 | 135 |
| 1510 | A1 | 37532 | 2613 | 0.0696 | 1 |
| 1510 | A3 | 10648 | 0 | 0.0000 | 1223 |
| 1590 | A1 | 132000 | 310 | 0.0023 | 0 |
| 1590 | A3 | 132000 | 0 | 0.0000 | 0 |
| 42192 | A1 | 264000 | 0 | 0.0000 | 0 |
| 42192 | A3 | 264000 | 0 | 0.0000 | 0 |
| 46919 | A1 | 66000 | 0 | 0.0000 | 0 |
| 46919 | A3 | 66000 | 0 | 0.0000 | 0 |
| 46929 | A1 | 264000 | 0 | 0.0000 | 0 |
| 46929 | A3 | 264000 | 0 | 0.0000 | 0 |
| 46932 | A1 | 264000 | 0 | 0.0000 | 0 |
| 46932 | A3 | 264000 | 0 | 0.0000 | 0 |
| 46950 | A1 | 264000 | 45496 | 0.1723 | 0 |
| 46950 | A3 | 264000 | 0 | 0.0000 | 0 |
| 982 | A1 | 36872 | 0 | 0.0000 | 136 |
| 982 | A3 | 35420 | 0 | 0.0000 | 202 |
- flat rows were identified on the probability scale and the same rows removed on the logit scale

## frozen  (`runs/C02-main`)  [reported beside]
- classification tables (11): 1050, 1068, 1480, 1510, 1590, 42192, 46919, 46929, 46932, 46950, 982; regression tables (unchanged): 196, 44972, UCI-304
- self-check (probability-scale primary values vs analysis.json, 1e-12): {"H1": {"recomputed_est": 0.3196001296866845, "analysis_est": 0.3196001296866845, "diff": 0.0, "m": 13, "m_analysis": 13, "ok": true}, "H1c": {"recomputed_est": 0.20451905422309363, "analysis_est": 0.20451905422309363, "diff": 0.0, "m": 13, "m_analysis": 13, "ok": true}, "ok": true}
### H1
- primary registered (analysis.json): 0.3196 [0.2495, 0.3991], p=0.0001221, m=13, count above 0.05 13 of 13; class SUPPORT; printed verdict: SUPPORT
- primary matched (sensitivity's table set): 0.3196 [0.2495, 0.3991], p=0.0001221, m=13, count above 0.05 13 of 13; class SUPPORT
- logit scale: 0.3176 [0.2495, 0.3979], p=0.0001221, m=13 (non-zero 13), count above 0.05 13 of 13; class SUPPORT; holds [attribution: none (holds)]
  dropped: UCI-304 A1 seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.3027 [0.2155, 0.3872] m=14 (non-zero 14); class SUPPORT; discordant with complete case: False
### H1c
- primary registered (analysis.json): 0.2045 [0.0940, 0.2982], p=0.001221, m=13; class DIFFERS; printed verdict: DIFFERS
- primary matched (sensitivity's table set): 0.2045 [0.0940, 0.2982], p=0.001221, m=13; class DIFFERS
- logit scale: 0.2012 [0.1001, 0.2946], p=0.001221, m=13 (non-zero 13); class DIFFERS; same class [attribution: none (holds)]
  dropped: UCI-304 A1 seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.1743 [0.0414, 0.2841] m=14 (non-zero 14); class DIFFERS; discordant with complete case: False
### per-table values, VPR probability scale -> logit scale (A1 | A3)
| table | task | A1 prob | A1 logit | A3 prob | A3 logit |
|---|---|---|---|---|---|
| 1050 | clf | 0.4310 | 0.4310 | 0.0234 | 0.0234 |
| 1068 | clf | 0.5296 | 0.5297 | 0.1457 | 0.1457 |
| 1480 | clf | 0.2470 | 0.2470 | 0.0862 | 0.0862 |
| 1510 | clf | 0.4221 | 0.4118 | 0.0314 | 0.0314 |
| 1590 | clf | 0.2962 | 0.3097 | 0.1732 | 0.1740 |
| 196 | reg | 0.2661 | 0.2661 | 0.1721 | 0.1721 |
| 42192 | clf | 0.2032 | 0.2032 | 0.1387 | 0.1388 |
| 44972 | reg | 0.1566 | 0.1566 | 0.1383 | 0.1383 |
| 46919 | clf | 0.2957 | 0.2957 | 0.0911 | 0.0911 |
| 46929 | clf | 0.1637 | 0.1738 | 0.2573 | 0.2599 |
| 46932 | clf | 0.3882 | 0.3883 | 0.1553 | 0.1553 |
| 46950 | clf | 0.4360 | 0.4094 | 0.0532 | 0.0532 |
| 982 | clf | 0.3622 | 0.3626 | 0.1497 | 0.1497 |
| UCI-304 | reg |  |  | 0.1375 | 0.1375 |

### clip and flat rows per classification table and arm (R1 of STAT_AM13_READING_S27; counts over all seeds, features and folds)
| table | arm | curve points | clipped at 1e-4 / 1-1e-4 | share clipped | flat rows removed (probability-scale set) |
|---|---|---|---|---|---|
| 1050 | A1 | 66000 | 0 | 0.0000 | 0 |
| 1050 | A3 | 66000 | 0 | 0.0000 | 0 |
| 1068 | A1 | 62964 | 0 | 0.0000 | 0 |
| 1068 | A3 | 62964 | 0 | 0.0000 | 0 |
| 1480 | A1 | 150326 | 0 | 0.0000 | 7 |
| 1480 | A3 | 147510 | 0 | 0.0000 | 135 |
| 1510 | A1 | 37532 | 2613 | 0.0696 | 1 |
| 1510 | A3 | 10648 | 0 | 0.0000 | 1223 |
| 1590 | A1 | 132000 | 310 | 0.0023 | 0 |
| 1590 | A3 | 132000 | 0 | 0.0000 | 0 |
| 42192 | A1 | 264000 | 0 | 0.0000 | 0 |
| 42192 | A3 | 264000 | 0 | 0.0000 | 0 |
| 46919 | A1 | 66000 | 0 | 0.0000 | 0 |
| 46919 | A3 | 66000 | 0 | 0.0000 | 0 |
| 46929 | A1 | 264000 | 0 | 0.0000 | 0 |
| 46929 | A3 | 264000 | 0 | 0.0000 | 0 |
| 46932 | A1 | 264000 | 0 | 0.0000 | 0 |
| 46932 | A3 | 264000 | 0 | 0.0000 | 0 |
| 46950 | A1 | 264000 | 31909 | 0.1209 | 0 |
| 46950 | A3 | 264000 | 0 | 0.0000 | 0 |
| 982 | A1 | 36894 | 0 | 0.0000 | 135 |
| 982 | A3 | 35640 | 0 | 0.0000 | 192 |
- flat rows were identified on the probability scale and the same rows removed on the logit scale

## Reading
- overlay (corrected, citable): H1 holds (registered SUPPORT, matched SUPPORT -> logit SUPPORT; attribution none (holds)); H1c same class (registered DIFFERS, matched DIFFERS -> logit DIFFERS; attribution none (holds))
- frozen: H1 holds (registered SUPPORT, matched SUPPORT -> logit SUPPORT; attribution none (holds)); H1c same class (registered DIFFERS, matched DIFFERS -> logit DIFFERS; attribution none (holds))
- wording of H1 and H1c under this sensitivity: owner decision (as OQ-S25-01); the script prints classes only

# E1 sensitivities (i) marginal grid and (ii) density rule, confirmatory reading

Provenance: AM-12 report_e1_sens.py; run `runs/C02-am11-overlay`; dens `runs/C02-am11-dens`. Read-only; no Holm slot; p-values are exact signed-rank, unadjusted.
Class = s4 interval-and-count rule without Holm and with attainability (as the tolerance re-evaluation D7); none of the 10.17 drop rules is applied to a sensitivity, and for H1 the sensitivity SUPPORT lacks the E6 gate and the other ladder drops that apply only to the primary word. 'holds' compares the class with the REGISTERED primary class computed the same way; 'primary matched' is the primary on exactly the sensitivity's table set (plain A1, A3 rows, no Holm) and serves attribution only.

## H1
- primary registered (analysis.json): 0.3420 [0.2718, 0.4127], p=0.0001221, m=13, count above 0.05 13 of 13; class SUPPORT; printed verdict: SUPPORT
- i_marginal_grid: primary matched (sensitivity's own table set): 0.3436 [0.2716, 0.4260], p=0.0002441, m=12, count above 0.05 12 of 12; class SUPPORT
  i_marginal_grid: sensitivity: 0.2360 [0.1603, 0.3173], p=0.0004883, m=12 (non-zero 12), count above 0.05 11 of 12; class SUPPORT; holds [attribution: none (holds)]
  dropped: 46919 A1_marg seeds [0, 1]: missing-arm rule (F8): no finite VPR for seeds [0, 1] [cause: every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share 1.00)]; UCI-304 A1_marg seeds [0, 1]: MEMCAP [cause: MEMCAP uss=4.00 GB free=7.11 GB; MEMCAP uss=8.35 GB free=0.78 GB]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.2062 [0.1117, 0.2866] m=14 (non-zero 14); class SUPPORT; discordant with complete case: False; agreed with complete case: True
- ii_density_A: primary matched (sensitivity's own table set): 0.3420 [0.2718, 0.4127], p=0.0001221, m=13, count above 0.05 13 of 13; class SUPPORT
  ii_density_A: sensitivity: 0.3265 [0.2458, 0.4034], p=0.0001221, m=13 (non-zero 13), count above 0.05 13 of 13; class SUPPORT; holds [attribution: none (holds)]
  dropped: UCI-304 A1_dens seeds [0, 1]: missing-arm rule (F8): no finite VPR for seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.3031 [0.2121, 0.3891] m=14 (non-zero 14); class SUPPORT; discordant with complete case: False; agreed with complete case: True
- ii_density_B: primary matched (sensitivity's own table set): 0.3420 [0.2718, 0.4127], p=0.0001221, m=13, count above 0.05 13 of 13; class SUPPORT
  ii_density_B: sensitivity: 0.3265 [0.2458, 0.4034], p=0.0001221, m=13 (non-zero 13), count above 0.05 13 of 13; class SUPPORT; holds [attribution: none (holds)]
  dropped: UCI-304 A1_dens seeds [0, 1]: missing-arm rule (F8): no finite VPR for seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.3031 [0.2121, 0.3891] m=14 (non-zero 14); class SUPPORT; discordant with complete case: False; agreed with complete case: True

## H1c
- primary registered (analysis.json): 0.2348 [0.1403, 0.3221], p=0.0002441, m=13; class DIFFERS; printed verdict: DIFFERS
- i_marginal_grid: primary matched (sensitivity's own table set): 0.2363 [0.1256, 0.3797], p=0.0004883, m=12; class DIFFERS
  i_marginal_grid: sensitivity: 0.0840 [-0.0326, 0.2042], p=0.1294, m=12 (non-zero 12); class INCONCLUSIVE; class differs [attribution: grid]
  dropped: 46919 A1_marg seeds [0, 1]: missing-arm rule (F8): no finite VPR for seeds [0, 1] [cause: every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share 1.00)]; UCI-304 A1_marg seeds [0, 1]: MEMCAP [cause: MEMCAP uss=4.00 GB free=7.11 GB; MEMCAP uss=8.35 GB free=0.78 GB]; 46919 A3_marg seeds [0, 1]: missing-arm rule (F8): no finite VPR for seeds [0, 1] [cause: every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share 1.00)]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.0144 [-0.1072, 0.1636] m=14 (non-zero 14); class INCONCLUSIVE; discordant with complete case: False; agreed with complete case: True; H1c imputed d has the sign opposite to this reading's own complete-case HL median (0.0840)
- ii_density_A: primary matched (sensitivity's own table set): 0.2348 [0.1403, 0.3221], p=0.0002441, m=13; class DIFFERS
  ii_density_A: sensitivity: 0.2068 [0.0997, 0.3065], p=0.0004883, m=13 (non-zero 13); class DIFFERS; same class [attribution: none (holds)]
  dropped: UCI-304 A1_dens seeds [0, 1]: missing-arm rule (F8): no finite VPR for seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.1877 [0.0494, 0.2927] m=14 (non-zero 14); class DIFFERS; discordant with complete case: False; agreed with complete case: True; H1c imputed d has the sign opposite to this reading's own complete-case HL median (0.2068)
- ii_density_B: primary matched (sensitivity's own table set): 0.2348 [0.1403, 0.3221], p=0.0002441, m=13; class DIFFERS
  ii_density_B: sensitivity: 0.2068 [0.0997, 0.3065], p=0.0004883, m=13 (non-zero 13); class DIFFERS; same class [attribution: none (holds)]
  dropped: UCI-304 A1_dens seeds [0, 1]: missing-arm rule (F8): no finite VPR for seeds [0, 1]
  adverse imputation (companion; complete case decides; does not enter the flag): 0.1877 [0.0494, 0.2927] m=14 (non-zero 14); class DIFFERS; discordant with complete case: False; agreed with complete case: True; H1c imputed d has the sign opposite to this reading's own complete-case HL median (0.2068)

## Reading
- i_marginal_grid: H1 holds (registered SUPPORT, matched SUPPORT -> sensitivity SUPPORT; attribution none (holds)); H1c class differs (registered DIFFERS, matched DIFFERS -> sensitivity INCONCLUSIVE; attribution grid)
- ii_density_A: H1 holds (registered SUPPORT, matched SUPPORT -> sensitivity SUPPORT; attribution none (holds)); H1c same class (registered DIFFERS, matched DIFFERS -> sensitivity DIFFERS; attribution none (holds))
- ii_density_B: H1 holds (registered SUPPORT, matched SUPPORT -> sensitivity SUPPORT; attribution none (holds)); H1c same class (registered DIFFERS, matched DIFFERS -> sensitivity DIFFERS; attribution none (holds))
- reading A and B class agreement (H1): yes (A SUPPORT, B SUPPORT); agree to the printed digits: yes
- reading A and B class agreement (H1c): yes (A DIFFERS, B DIFFERS); agree to the printed digits: yes
- reading A and B pair counts differ in 40 of 214 unit-by-feature rows of density_rows.json (information only)
- H1 verdict under the primary, (i) and (ii) (reading A): **holds under (i) and (ii)**; attribution (i): none (holds); (ii): none (holds)
- H1c wording under a sensitivity: owner decision OQ-S25-01 (pending)

Marginal-grid units without a usable VPR (MEMCAP: rows empty, never retried; or every probe row excluded by the admissible-pair rule): 46919__s0__e1_marg_lgb: every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share 1.00); 46919__s0__e1_marg_tfm: every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share 1.00); 46919__s1__e1_marg_lgb: every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share 1.00); 46919__s1__e1_marg_tfm: every probe row excluded (admissible-pair rule), no auditable pairs (vpr NaN, excl_share 1.00); UCI-304__s0__e1_marg_tfm: MEMCAP uss=8.35 GB free=0.78 GB; UCI-304__s1__e1_marg_tfm: MEMCAP uss=4.00 GB free=7.11 GB

Self-check (matched primary on the full registered set against analysis.json, tolerance 1e-12): {"H1": {"matched_est": 0.3419711493994414, "analysis_est": 0.3419711493994414, "diff": 0.0, "m_matched": 13, "m_analysis": 13, "ok": true}, "H1c": {"matched_est": 0.23477212588220486, "analysis_est": 0.23477212588220486, "diff": 0.0, "m_matched": 13, "m_analysis": 13, "ok": true}, "ok": true}

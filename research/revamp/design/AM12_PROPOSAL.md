# AM-12 PROPOSAL (PRP4-S25-am12, 2026-12-03): read-only report of the plan's E1 sensitivities (i) marginal grid and (ii) density rule for the confirmatory reading

Status: STAGED, not applied. Nothing under analysis/revamp/main was edited, no runs/ directory other than the disposable runs/C02-am12-dryrun/ was written, C02_POST_FREEZE_RECORD.md was not appended, nothing committed. Staged tests were run: 9 passed (`CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 python -m pytest research/revamp/design/am12_staging/tests/test_report_e1_sens.py -q`, 1.9 s, CPU, synthetic frames, no model). The full suite was not run.

Sources read: plan research/revamp/topic/C02_HELDOUT_PLAN.md l.135 (E1 sensitivities) and the RT-C02-S8 missing-arm rule (10.13, adverse imputation, attainability, counts, Holm thresholds, 10.17 ladder); design/AM11_PROPOSAL.md l.168, 192, 279-282; Record C02_POST_FREEZE_RECORD.md "## AM-11" (reading rule l.310) and addenda 3-5; decisions.jsonl D0030 (density reading A primary, B beside); analysis/revamp/main/analyze_main.py, verdicts.py, stats_exact.py (by import), constants.py, am11_density_pass.py; design/AM10_PROPOSAL.md (format).

## 1 Staged files (design/am12_staging/)

| Staged file | Tree file (before) | md5 of staged file (2026-12-03) |
|---|---|---|
| am12_staging/report_e1_sens.py (340 lines after R1-R5; was 241) | analysis/revamp/main/report_e1_sens.py (new, absent) | 685767c07bce4221544360a0d716c5b8 (superseded: f5aaa080f699eaa338bf8cf738cf1a8b) |
| am12_staging/tests/test_report_e1_sens.py (211 lines, 15 tests after R1-R5; was 119 lines, 9 tests) | analysis/revamp/main/tests/test_report_e1_sens.py (new, absent) | a403e772cf5860cbb7ed25e23e854986 (superseded: 7db3c7fc02451186ae5d9306b614be2f) |

Recompute with `md5sum` at apply time; any later edit changes them. Both files are new, so no frozen or unhashed file is overwritten.

## 2 What it does and why (the plan's own sentence is "the H1 verdict must hold under the primary and under (i) and (ii)", l.135; AM11_PROPOSAL l.168 says the AM-11 arms need "a small read-only reporting script")

`python report_e1_sens.py --run runs/C02-am11-overlay --dens runs/C02-am11-dens --out <NEW dir> [--self-check]` reads (never writes) `<run>/results/*e1_marg_*.json` (arms A1_marg, A3_marg), `<run>/analysis.json` (primary H1, H1c), `<dens>/density_table_vpr.json` (A1_dens, A3_dens; reading A, and reading B beside it as D0030 requires). It writes `e1_sens.json` and `E1_SENS.md` into a new `--out`. It refuses to write into any path under a directory named C02-main, into --run or --dens, or when either output exists (tested).

For (i) the marginal grid, (ii-A) the density rule and (ii-B) reading B it prints, beside the primary values from analysis.json: H1 (HL estimate, exact 95% interval, exact signed-rank p, m, non-zero m, count above 0.05) on A1_marg / A1_dens; H1c on A1 against A3 (table d = VPR(A1 arm) minus VPR(A3 arm)); the table values, the dropped tables with arm, seeds and cause read from the unit file (MEMCAP, or an all-NaN VPR with its excl_share); the adverse imputation of 10.13 beside the complete-case reading (companion); the "holds / does not hold (grid-dependent)" reading for H1 and "same class / class differs" for H1c; the final line "H1 verdict under the primary, (i) and (ii)". No new Holm slot, no p enters the family.

Reuse, no copied logic: `analyze_main.table_vpr` (per-feature seed mean, median over features; a table needs every seed, else dropped and listed: the missing-arm rule; an all-NaN table counts as dropped, D5), `analyze_main.estimate` and `stats_exact` (HL, exact interval, exact p), `analyze_main.adverse_imputation`, `verdicts.base_word` and `verdicts.discordant_member`, `roster.tier_a_tables`.

Reading used (labelled in the script header and every output; the plan supports it most directly): 'verdict' of a sensitivity = the s4 interval-and-count class at the sensitivity's table values, WITHOUT Holm and with attainability (>= 6 non-zero tables, 7 for H1c), exactly the treatment the plan gives the tolerance re-evaluation (10.12, D7); it is compared with the primary class computed the same way from analysis.json (so the primary SUPPORT with Holm and the sensitivity are on the same footing). None of the six 10.17 drop rules is applied to a sensitivity. A table enters a sensitivity only with all of seeds 0, 1, 2 in every arm of the contrast (10.13); the complete-case reading decides "holds"; the imputation is a companion. Rows' VPR is used as saved (the marg item and the density pass already apply the flat-row floor); `--self-check` shows the plain A1 rows reproduce the analysis.json primary H1 estimate (dry run: difference 0.0).

## 3 Dry run (runs/C02-am12-dryrun/try2, disposable; values NOT citable until applied and re-run under hash control)

Command: `python research/revamp/design/am12_staging/report_e1_sens.py --run runs/C02-am11-overlay --dens runs/C02-am11-dens --out runs/C02-am12-dryrun/try2 --self-check` (CPU, seconds; try1 in the same folder is an earlier version of the script, ignore).

| Reading | H1 HL [95% interval], p, m, count above 0.05 | H1 class | H1c HL [95% interval], p, m | H1c class |
|---|---|---|---|---|
| primary (analysis.json) | 0.3420 [0.2718, 0.4127], p 1.2e-4, 13, 13 of 13 | SUPPORT (printed SUPPORT) | 0.2348 [0.1403, 0.3221], p 2.4e-4, 13 | DIFFERS |
| (i) marginal grid | 0.2360 [0.1603, 0.3173], p 4.9e-4, 12, 11 of 12 | SUPPORT: holds | 0.0840 [-0.0326, 0.2042], p 0.129, 12 | INCONCLUSIVE: class differs |
| (ii) density, reading A | 0.3265 [0.2458, 0.4034], p 1.2e-4, 13, 13 of 13 | SUPPORT: holds | 0.2068 [0.0997, 0.3065], p 4.9e-4, 13 | DIFFERS: same |
| (ii) density, reading B | identical to A to all printed digits | SUPPORT: holds | identical to A | DIFFERS: same |

Companion adverse imputation (one table at VPR 0 / adverse d): (i) H1 0.2062 [0.1117, 0.2866] m 14 SUPPORT, H1c 0.0144 [-0.1072, 0.1636] INCONCLUSIVE; (ii) H1 0.3031 [0.2121, 0.3891] SUPPORT, H1c 0.1877 [0.0494, 0.2927] DIFFERS; none discordant with its complete case. Final line printed: "H1 verdict under the primary, (i) and (ii) (reading A): holds under (i) and (ii)".

Dropped tables (from the unit files): (i) UCI-304 A1_marg seeds 0 and 1: MEMCAP (uss 8.35 GB; uss 4.00 GB), A1_marg only; 46919 seeds 0 and 1 on BOTH A1_marg and A3_marg: no auditable pair (vpr NaN, excl_share 1.00; seed 2 has excl_share 0.40 and VPR 0.449 / 0.242), so the table is dropped by the missing-arm rule (F8) (superseded wording: 'D5 rule'; ruling 4 of STAT_AM12_READING_S25); consequence m = 12 for H1 and H1c under (i). (ii): UCI-304 A1_dens seeds 0 and 1 (no saved A1 grid curves, because the primary A1 MEMCAP'd on the same seeds); m = 13.

## 4 Not changed

analyze_main.py, analyze_secondary.py, constants.py, verdicts.py and every frozen file; the primary analysis.json; the plan's thresholds and the six drop rules; the Holm family; runs/C02-main; runs/C02-am11-overlay and runs/C02-am11-dens (read only). Not covered (as in AM-11): sensitivities (iii) 20 and 100 neighbours, (iv) the 41-point grid beyond what analyze_secondary already reports.

## 5 Commands for apply (project root, quoted path; precondition: free RAM >= 4 GB; no GPU job)

```
# 1. copy (both new; nothing overwritten)
cp research/revamp/design/am12_staging/report_e1_sens.py analysis/revamp/main/report_e1_sens.py
cp research/revamp/design/am12_staging/tests/test_report_e1_sens.py analysis/revamp/main/tests/test_report_e1_sens.py
md5sum analysis/revamp/main/report_e1_sens.py analysis/revamp/main/tests/test_report_e1_sens.py     # equal to the staged md5 of s1
# 2. tests (one pytest at a time)
CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 python -m pytest analysis/revamp/main/tests/test_report_e1_sens.py -q      # expect 15 passed (superseded: 9)
CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 python -m pytest analysis/revamp/main/tests -q
# 3. freeze
python -I tools/freeze_c02.py --amend AM12 --add --who <session id> \
  --files analysis/revamp/main/report_e1_sens.py analysis/revamp/main/tests/test_report_e1_sens.py \
  --reason "AM-12: read-only report of the plan's E1 sensitivities (i) marginal grid and (ii) density rule for the H1 and H1c reading (plan l.135, Record AM-11 reading rule); no new Holm slot, no change to a frozen file"
python -I tools/freeze_c02.py --verify          # expected: 60 files, 0 mismatch(es)  (56 after AM-11, +2 AM-10, +2 AM-12; if AM-10 is not yet applied: 58)
# 4. the report (CPU, no model; NEW directory, never runs/C02-main)
python analysis/revamp/main/report_e1_sens.py --run runs/C02-am11-overlay --dens runs/C02-am11-dens --out runs/C02-am11-e1sens      # the self-check and the matched primary now always run (--self-check is accepted, no effect)
```

After step 4: gate-auditor on staged-equals-applied md5 and on e1_sens.json against analysis.json, density_table_vpr.json and the unit files; statistician reads the reading rule (s2) and open items 1-3 before any word enters the paper.

## 6 Record block (append to research/revamp/decisions/C02_POST_FREEZE_RECORD.md after review)

```
## AM-12 ([APPLY-TIME: controller session id], 2026-12-03 [APPLY-TIME: HH:MM] IST): read-only report of the plan's E1 sensitivities (i) and (ii) for the H1 and H1c reading
Trigger. Plan line 135: "The H1 verdict must hold under the primary and under (i) and (ii), otherwise it is stated as grid-dependent." AM-11 produced the arms A1_marg, A3_marg (runs/C02-am11-overlay, items e1_marg_tfm, e1_marg_lgb) and A1_dens, A3_dens (runs/C02-am11-dens); analyze_main.py and analyze_secondary.py do not ingest them (AM11_PROPOSAL l.168: a small read-only reporting script is needed).
Change. New analysis/revamp/main/report_e1_sens.py and tests/test_report_e1_sens.py under hash control (freeze list 58 + 2 = 60). The script reads the overlay and density outputs and writes e1_sens.json and E1_SENS.md into a NEW directory; it refuses runs/C02-main, its inputs, and existing outputs. H1 is computed as the primary H1 (analyze_main.table_vpr, estimate, stats_exact) on A1_marg and A1_dens; H1c on A1 against A3 (marg, dens). Reading: s4 class without Holm and with attainability, compared with the primary class computed the same way; no 10.17 drop rule applies to a sensitivity; a table enters only with all three seeds in every arm (10.13); adverse imputation printed as a companion. No Holm slot, no new sensitivity (plan l.186 respected).
Dropped tables (from the unit files): marginal grid: UCI-304 A1_marg seeds 0, 1 (MEMCAP, addendum 4); 46919 seeds 0, 1 on A1_marg and A3_marg (missing-arm rule (F8): no finite VPR for seeds 0 and 1 on both arms; cause: every probe row excluded by the admissible-pair rule, excl_share 1.00; named beside UCI-304 in the AM-11 deviation row) [APPLY-TIME: confirm against the applied run]; density: UCI-304 A1_dens seeds 0, 1 (no saved primary A1 curves).
Outputs. runs/C02-am11-e1sens/e1_sens.json, E1_SENS.md [APPLY-TIME: values and the reading line, copied from the file].
Tests: [APPLY-TIME: pytest result; staged run 15 passed after R1-R5 (superseded: 9 passed)]. Validator: gate-auditor [APPLY-TIME: verdict file]; statistician on open items [APPLY-TIME].
Not changed: analyze_main.py, analyze_secondary.py, any frozen file, any threshold, the Holm family, the primary verdict wording (decided by the owner and the gate rule).
```

## 7 Open items for the controller (the plan is silent; not decided here)

1. Holm in a sensitivity. The plan names no Holm step for (i) and (ii). Implemented: none (precedent: the D7 tolerance re-evaluation; p printed unadjusted). Option: judge against the Holm-adjusted threshold of the primary rank (0.0167 for H1; with m = 12 and p 4.9e-4 it would still reject).
2. Dropped table in a sensitivity. The plan's missing-arm rule says drop, list with arm and seeds, reduce m, and use adverse imputation as a member of S. Implemented: complete case decides "holds"; imputation is a companion that never changes the flag. Option: treat the imputed set as a second member that must also hold (in the dry run it does for H1; for H1c under (i) both are INCONCLUSIVE).
3. Table set of the comparison. The primary has m = 13 (UCI-304 dropped); marginal grid has m = 12 (UCI-304 and 46919 dropped), so "primary vs (i)" compares different table sets for H1c (DIFFERS at 13, INCONCLUSIVE at 12, estimate 0.235 against 0.084). Option, not implemented: also print the primary on exactly the sensitivity's table set (needs the primary table values from the rows) so a change of word is separated from a change of tables. The H1c part of the reading rule is the Record's extension; the plan sentence names H1 only.
4. 46919 on the marginal grid: seeds 0 and 1 have every probe row excluded (excl_share 1.00) for both learners (PAY_0 on the unclipped quantile grid). Treated as 'no auditable feature, dropped' (D5) by table_vpr. This is a data fact of the sensitivity, not a MEMCAP; the Record's AM-11 deviation row and addendum 4 name only UCI-304 and should add 46919 [NV: the cause of the full exclusion was read from excl_share only, not investigated].
5. Reading B equals reading A to every printed digit for both H1 and H1c. Not investigated here (it may be a property of these curves, or B may not differ at the table level); D0030 asks that any A/B disagreement be stated, and here there is none in the printed digits. Worth a one-line check by whoever owns am11_sens.curve_vpr_density_b.
6. Untested at scale: the 9 tests use synthetic frames; the real inputs were exercised only by the dry run. The full suite was not run.

## Revision R1-R5 (PRP4-S25-am12b, 2026-12-03 IST)

Implements the statistician's required changes R1-R5 (research/revamp/audits/STAT_AM12_READING_S25.md l.53-59). Only the two staged files and this proposal changed; no frozen file, no analysis/revamp/main file, no existing runs/ directory.

- R1 matched primary: `matched_primary()` computes the primary (plain A1, A3 rows of --run, no Holm) on exactly each sensitivity's table set (H1 on its A1 tables, H1c on its A1-and-A3 tables) and prints estimate, interval, p, m and class beside the registered primary and the sensitivity. It always runs (the rows are loaded unconditionally; `--self-check` is accepted with no effect).
- R2 attribution: `holds()` keeps `concordant` (sensitivity class against the registered no-Holm class) and adds `matched_class` and `attribution` in {none (holds), grid, table set}; a fourth value "grid and table set" is printed if the matched class equals neither (the ruling does not cover it; flagged here for the statistician). "grid-dependent" appears only for attribution grid; for table set the text reads "class change coincides with the change of table set (m a to b)". The final line prints the attribution for (i) and (ii). `self_check()` asserts that the matched computation on the full registered set equals analysis.json's primary H1 and H1c estimates to 1e-12 (and m) and aborts with SystemExit otherwise.
- R3 A/B: per hypothesis "reading A and B class agreement: yes/no (classes)" plus agreement to the printed digits (4 decimals of estimate and bounds); the count of density_rows.json unit-by-feature rows with pairs != pairs_B is printed (information only); final line stays on reading A.
- R4 imputation: m_nonzero of the companion = complete-case m_nonzero + number imputed; label "companion; complete case decides; does not enter the flag"; H1c sign convention printed; dropped lines name the rule ("missing-arm rule (F8): no finite VPR for seeds s" with the cause "every probe row excluded (admissible-pair rule)" and excl_share; "MEMCAP" for UCI-304 A1_marg). Nothing dropped differently.
- R5 tests: 15 in total (9 old, one updated for the new `holds` signature; 6 new: three-case attribution and strings, matched equals registered plus self-check pass and fail, dropped table driving the class (attribution table set), A/B agreement and pairs-differ count, imputation m_nonzero/label/rule names, markdown reading lines). Staged run: 15 passed (CPU, 2.5 s). The full suite was not run.
- H1c wording under a sensitivity is not chosen by the script; it prints "H1c wording under a sensitivity: owner decision OQ-S25-01 (pending)".
- Dry run runs/C02-am12-dryrun/try3 (values not citable): self-check ok (diff 0.0 for H1 and H1c, m 13); (i) H1 holds (matched SUPPORT, attribution none), H1c class differs with attribution grid (registered DIFFERS, matched DIFFERS, sensitivity INCONCLUSIVE); (ii) A and B both: H1 holds, H1c same class; A/B class agreement yes for both, same printed digits yes, pair counts differ in 40 of 214 rows.
- New md5s (2026-12-03): report_e1_sens.py 685767c07bce4221544360a0d716c5b8; tests/test_report_e1_sens.py a403e772cf5860cbb7ed25e23e854986. Old md5s (f5aaa080..., 7db3c7fc...) superseded in s1; s5 and s6 updated in place with the old values marked.
- Section 7 open items 1-5 are answered by the statistician's rulings (1: no Holm; 2: companion only; 3: R1/R2; 4: F8 wording; 5: R3); item 6 stands; the H1c wording question is OQ-S25-01.

## Revision S25c (PRP4-S25 controller, 2026-12-03 ~15:10 IST; appended; earlier text and md5s superseded where they conflict)
Sources: research/revamp/audits/STAT_AM12_READING_S25.md "Addendum S25b" (changes 1-2, pinned-string test) and research/revamp/audits/GATE_AM12_STAGED_S25.md
(PASS-WITH-FIXES: item 9 wording; concerns a, c).
- report_e1_sens.py: holds() fourth case ("grid and table set") now reads "... class change not attributable to the grid alone: matched-set primary class {mc}
  differs from both the registered class {pc} and the sensitivity class {sc} (table set changed, m a to b)"; the aggregate H1 line says "coincides with the change of
  table set" only when every non-concordant sensitivity is attributed "table set", else "does not hold under (i) and/or (ii); not attributed to the grid alone (see
  attribution per sensitivity)"; AM12_FROZEN_DIR documented in a comment. tests: exact fourth-case strings pinned for H1 and H1c (still 15 tests; 15 passed).
- New staged md5: report_e1_sens.py 80534676241f75244b4a67d6988e186e; tests/test_report_e1_sens.py 8c806bef8f10b115ea030e02a7298a70 (supersede 685767c0..., a403e772...).
- Dry run runs/C02-am12-dryrun/try4 (log try4.log) equals try3: e1_sens.json 0 differing leaf paths, E1_SENS.md identical (no real case reaches the changed branches).
- Freeze count (gate item 9): AM-10 is applied (verify 58 files, 0 mismatch at 2026-12-03 14:37 IST), so after `--amend AM12 --add` with the two files the expected
  verify is 60 files, 0 mismatch; the earlier "56 after AM-11 ... if AM-10 not applied: 58" comment is superseded. The s3 dry-run table from try2 is superseded by
  try3/try4 (values still not citable until AM-12 is applied, gated and the statistician signs).
- The controller wrote these edits; a gate-auditor confirms them before application (proposer is never validator).

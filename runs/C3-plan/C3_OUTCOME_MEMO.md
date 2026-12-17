# C-3 outcome memo: sign validation yields K_pass = 0 (controller PRP4-S36, 2026-12-11 ~08:05 IST)

Status: FACTS + CARD CONSEQUENCES + OWNER DECISIONS. Nothing below changes a stage-A file. Nothing is committed.

## 1. What happened (all numbers from files named)

- Stage A committed 06:50 IST: ledger row D0063, protocol digest 83c486ba..., stage-A digest 431fdb0d..., OTS receipts 3/3,
  T_A 2026-12-11T01:20:32Z (`research/revamp/c3/C3_RECEIPTS_A.json`; sync event #661).
- Post-lock canary: V1 and V2 both passed (`research/revamp/c3/canary/post_lock/`; `C3_SIGN_SUMMARY.json` validators.*.canary).
- Validation: 51 tables, 102 calls, 0 interruptions, 0 tables rerun, 01:21:57Z to 02:21:53Z (`c3_validate.log`; event #662).
- `C3_SIGN_SUMMARY.json`: **K_pass 0, yield_share 0.0**; rejections: no agreeing sign 42, no eligible column 6, validator output void 3,
  all other classes 0; disagreements 11.
  - V1 (Codex): 894 features answered, 894 "none", 0 passages, 2 void.
  - V2 (Claude CLI): 891 answered, 880 "none", 11 signs proposed with 11 passages; all 11 failed the passage check, part
    `not_in_source`; 3 sources unavailable; 2 void.
- Sources (`research/revamp/c3/sources/INDEX.csv`): 6 cited references fetched; 3 returned HTTP 403 (ACM, Taylor & Francis, SAGE);
  3 returned 200 but the extracted text is 72, 178 and 312 bytes (publisher landing or consent stubs), so no passage could be found in them.

## 2. Controller check that the zero is not a code artefact

- The 11 V2 passages (tables 42733 Click_prediction_small, 44967 student_performance_por, 46947) are passages V2 supplied from its
  own knowledge; several are paraphrase-like. The fetched texts (72 to 312 bytes) contain none of them (grep of the cue words in all
  three `.txt` files: no hits). `not_in_source` is therefore the correct verdict under the frozen check; there is no checker defect.
- V1 returned "none" for every feature and cited nothing: consistent with a validator that signs only from supplied evidence.
- Tables with anonymous columns (e.g. 1462 banknote: V1..V4) are "no agreeing sign" by card 13 ("anonymous columns lead to
  'no agreeing sign'").
- Conclusion: K_pass = 0 is the genuine outcome of the frozen two-validator, source-verified protocol on this pool.
  (Independent check requested from the red-team; see section 5.)

## 3. What the card prescribes (CONF_PLAN_FINAL.md, no controller discretion)

- 6.10 item 12: "K < 7: estimation only (attainability) ... K_pass, K and the yield are reported as findings." With K_pass = 0, K = 0:
  no table is scheduled, no GPU run, H-C3.1 to H-C3.4b are not evaluable (attainability, 6.5: fewer than 7 non-zero differences).
- R19: "with fewer than 7, C-3 is estimation only and no class word is used."
- 6.10 item 3: stage B is hashed when `c3_signs.py` has written the sign file. This is unconditional, so stage B is still due. It commits the
  validation record (raw outputs, sources, sign files) that the yield finding rests on. The stage-B bundle requires
  `C3_PUBLIC_COPIES_A.md` (`c3_constants.py` l.220), which the owner makes. **Stage B waits for the owner.**
- The drand draw orders zero accepted tables, and the ordering has no consequence. Whether `c3_draw.py draw`, `run_c3.py` and
  `analyze_c3.py` accept K_pass = 0 is not tested (the dry-run fixtures use K_pass = len(TABLES)). Only an R-C2 amendment could fix
  a crash on that path, so it needs a check before stage B (section 5).

## 4. Consequences for the paper (owner decisions)

- The PG10 deciders' routes needed K >= 12 for E1 and E2 (card l.138), so none of them can be met. The PG10 re-vote has to be run on
  this fact.
- What C-3 can report honestly (reworded per red-team M1/M2, `research/revamp/audits/REDTEAM_C3_YIELD0.md`): a pre-registered
  attainability result ABOUT THE PROTOCOL, not about the pool. Under the frozen protocol, two tool-less LLM validators (sharing
  vendors' training data, so not independent in the sense of R16) must quote a verbatim source sentence from memory, and sources are
  fetched with a custom user agent that publishers block. On 51 unselected OpenML tables this gave no documented direction. The zero does
  NOT show that the pool lacks documented directions. The earlier 14 of 31 (`paper/c02_kbs/sections/data.tex` l.13-14) differs from C-3
  in at least five ways (human reading vs tool-less LLMs; full-text access vs bot-blocked fetch; matching rules; table selection;
  one vs two validators), so the gap cannot be attributed to any single one.
- Controller's own error (M2): the pre-lock canary already showed both validators answering "none" for an obvious direction. The
  yield assumptions (25 / 15 / 10 %) were never checked by an end-to-end pilot (validator, passage, fetch, alias check) on non-pool tables.
  The design review, the controller included, missed that the protocol could hardly reach K >= 7. The paper must say so (R24). It must
  not present C-3 as a test that "failed to find" directions.
- Owner decisions:
  1. **Public copies A, due TODAY 2026-12-11** (card 6.10: "Public copies the same day for each stage"; gist, Internet Archive, e-mail of `C3_STAGE_A.sha256`, `C3_RECEIPTS_A.json`, `C3_STAGE_A.sha256.ots`, digest S),
     then `C3_PUBLIC_COPIES_A.md`. This unblocks stage B.
  2. **Direction of the paper** given K = 0: (a) report C-3 as the registered attainability result next to the main family and re-run
     PG10 on that basis; (b) register a new study (C-4) whose sign acquisition the card did not allow: human-curated full-text sources,
     for example through VIT library access. That means a new card, new reviews and new stages, and it cannot be presented as C-3;
     (c) retarget the paper. The controller recommends (a) as the minimum and does not pick (b) or (c) without you.

## 5. Checks requested while the owner is away

- Red-team: independent check of section 2 (is the zero genuine; is any of the 11 rejections a checker false negative).
- Lab-engineer (read-only, no stage-A edit): does the K_pass = 0 path through stage B, draw, run and analyze execute or crash, using
  scratch copies only?

## 6. Check results

- K_pass = 0 path (lab-engineer, `runs/C3-plan/KPASS0_PATH_REPORT.md`, event #664). On scratch copies, the stage-B manifest, the draw
  (K 0, run_set empty), the launcher (empty COMPLETE.json, no GPU unit) and analyze_c3 (every hypothesis ESTIMATION ONLY, yield 0/51)
  all complete. Nothing crashes, so no R-C2 amendment is needed. One non-production defect: `c3_dryrun_fixtures.py` fails with
  TABLES=[] (l.115, l.121).
- Yield-0 check (red-team, `research/revamp/audits/REDTEAM_C3_YIELD0.md`, event #665): GENUINE. All 51 prompt hashes re-render; V1
  all-none decides it; all 11 V2 passages fail the frozen alias and sentence rules even under a perfect fetch (9 no_alias,
  2 not_same_sentence). M1, M2 handled above; M3 (3 script-wall fetches recorded "ok" rather than "unavailable"; the per-part
  failure shares are misreported, K_pass is not affected) is recorded as DV3 in `runs/C3-plan/DEVIATIONS_POST_A.md`, because
  DEVIATIONS.md is a stage-A file and must not change.

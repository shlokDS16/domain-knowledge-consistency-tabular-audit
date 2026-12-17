# AM-15 design brief (PRP4-S31 controller, 2026-12-08) — shared spec for the D0047 experiment debate

Owner decision D0047 (research/ledgers/decisions.jsonl): do not waive PG10; add experiments first, as a post-freeze
amendment frozen before any new result is seen. Weekly budget for the whole phase: from 31 % to at most 50 %.

## The objection to answer (all three PG10 deciders)
- H2b (best repaired TabPFN-3.5 vs best native monotone boosted tree, relative loss) is INCONCLUSIVE:
  HL -0.0163 [-0.0439, +0.0194], m = 11, exact sign-flip p = 0.139, 8 tables below 0 and 3 above
  (runs/C02-am11-overlay/analysis.json -> hypotheses.H2b; sensitivities.H2b; imputation_sensitivity.H2b).
  So the paper's decision rule (discussion.tex "What a builder ...", ~l.95-115) cannot rank its two actions.
- Only one foundation model (TabPFN-3.5) is confirmatory; TabICLv2 is exploratory.
- Verdict files: research/revamp/audits/PG10_COMBINED_S28.md, PG10_E1_S28.md (ends "what would make YES"),
  PG10_E2_S28.md; Codex research/debates/2026-12-08-PRP4-S28-pg10-c02-independent/round-04-codex.md, round-06-codex.md.

## Hard constraints
1. The frozen H2b verdict stands. An extension is reported BESIDE it as a pre-registered extension; it never overturns it.
2. Only data whose outcome has not been seen can be confirmatory. Tier-B tables, TabICLv2 results, and every table in
   runs/C02-main / runs/C02-am11-overlay are SEEN (H2b verdict even cites a "B-only median"). Re-using them can only be
   exploratory or a pre-specified pooled secondary.
3. Tier A means the documented direction is confirmed by a passage someone has read (research/revamp/topic/C02_SIGN_SOURCES.md,
   C02_SIGN_FILE.csv; data cards data/cards/c02_*.md). Paywalled sources need the owner to fetch them (OWNER_STEPS_SIGN_SOURCES.md);
   open-access sources can be read by agents.
4. CPU first. GPU only with the owner's yes and the lock protocol; the driver has crashed the laptop. Disk cap 40 GB.
5. Code under analysis/revamp/main is hash-frozen (research/revamp/decisions/C02_FREEZE*.md5; tools/freeze_c02.py).
   Amendments AM-01..AM-14 and their pattern: research/revamp/decisions/C02_POST_FREEZE_RECORD.md, design/AM14_PROPOSAL.md.
6. No number in any document unless it is in runs/<id>/ or a ledger row with a source. Your positions may cite numbers only
   with that pointer; estimates of compute must say where they come from (run_meta_*.json, logs, STATUS.json in runs/C02-main).

## Candidate extensions (judge all; you may propose a better one)
E-A. More held-out tier-A tables with verified sign sources, run with the frozen pipeline, H2b replicated on the NEW tables
     only (primary), optionally a pre-specified pooled secondary. Question: how many new tables exist with a readable
     sign source (open access or owner fetch), and what m makes H2b informative?
E-B. Higher precision per table (more seeds/folds on the existing 11). Question: is H2b's width driven by within-table
     noise or by between-table heterogeneity? If the latter, E-B cannot help.
E-C. Second confirmatory foundation model (TabICLv2) on NEW tables only (its existing results are seen).
E-D. Change the estimand of the extension to an equivalence / non-inferiority test with an externally justified margin,
     applied to new data only (a margin chosen after seeing the frozen interval on the same tables is not allowed).
Scale note: H2b is a log loss ratio; the paper prints exp(x)-1, i.e. -1.62 % [-4.29 %, +1.96 %] (STAT_SIGNOFF_S25 sec D).
"Informative" = the extension's interval either excludes 0 or lies inside a margin fixed before the data are seen.

## What each role delivers (write your file; reply to the controller in at most 5 lines)
- ml-expert: research/revamp/debates/S31_D2/ml_r{1,2}.md — the extension you propose, its tables (or the search to find them),
  models, arms (only arms that H2b needs: best repaired TabPFN-3.5 and best native monotone tree, plus anything the paper's
  decision rule needs), compute estimate CPU vs GPU with sources, and the stopping rule.
- red-team: research/revamp/debates/S31_D2/rt_r{1,2}.md — attack every candidate and the ml-expert proposal: forking paths,
  seen data, sign-source quality, power, whether the result can change PG10 at all, cost. Say which extension, if any, survives.
- statistician: research/revamp/debates/S31_D2/stat_power.md — from the per-table H2b differences on disk (find them in
  runs/C02-am11-overlay or runs/C02-main results; state the file), decompose within-table (seed) vs between-table variance,
  and give the m_new needed for (a) an exact HL/Wilcoxon interval that excludes 0 if the true shift equals the observed
  -0.0163, (b) non-inferiority at candidate margins (state them, no choice), at 80 % and 90 % power; and the gain, if any,
  from more seeds per table. Every number with its file.
Round 2 (if run): each reads the other's round-1 file and answers in at most 600 words.

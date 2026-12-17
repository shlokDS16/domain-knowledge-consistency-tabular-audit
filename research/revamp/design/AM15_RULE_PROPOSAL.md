# AM-15 proposal: held-out test of the paper's decision rule (PRP4-S31 controller, 2026-12-08; owner delegated the choice)

## Why (the residual PG10 objection, results-level)
The decision rule in discussion.tex ("What a builder ...") is untested and its two actions cannot be ranked (H2b INCONCLUSIVE,
runs/C02-am11-overlay/analysis.json). E1's stated YES condition: "a held-out check of the rule or a signed estimate with an interval
excluding a practically important cost" (research/revamp/audits/PG10_E1_S28.md, re-vote, last paragraph). New tables cannot be had
(D0049: 1 qualifying table of ~37). So test the rule on the study's own tables with selection made on data the study never used.

## Design
- Actions: T = A2 (TabPFN-3.5 + grid PAVA repair, the H2b arm); G = the H2b native comparator min(A4, A6, A17) (FEASIBILITY.md item 1).
  To keep G a deployable action, G for the rule is the native tree that wins on INNER validation among A4/A6/A17.
- Rule R (per table and seed): in each of the 5 outer folds, split the outer-training rows 80/20 (inner-fit / inner-val, seeded,
  stratified for classification); fit T on inner-fit (repair grid and every fit-side preprocessing from inner-fit rows only:
  leakage path engine.py:97-101); tune each native tree exactly as frozen (K = 16, its own 80/20 hold-out inside inner-fit),
  score both on inner-val with the frozen price metric (log loss / RMSE). Sum inner-val losses over the 5 folds; deploy the action
  with the lower sum for that table-seed. Outer-test losses are the EXISTING frozen per-seed pooled rows (fold -1) of A2 and of
  the selected tree: no outer refit, no new outer outcome.
- Tables: the 11 H2b tables (dropped units as frozen: 196, 46950 all seeds, UCI-304 seeds 0-1; analysis.json "dropped").
- Estimands (table level, mean over seeds, HL with exact interval, stats_exact.py): (1) regret = log(L_R / min(L_T, L_G)), oracle
  fixed as the lower mean outer loss; (2) log(L_R / L_G); (3) log(L_R / L_T). Reading for (1): "the rule costs less than the frozen
  harm threshold" if the exact one-sided 95 % upper bound < log(1.01) (C02_HELDOUT_PLAN.md l.142, E3, frozen 2026-11-19);
  log(1.02) and log(1.005) are the plan's harm sensitivities. (2), (3): two-sided, Holm over the three. Selection accuracy reported.
- Status: EXPLORATORY, post-freeze, on tables whose outer results are seen; selection uses only inner-validation data never
  computed before. Reported beside the frozen H2b verdict, never replacing it.
- Planning evidence (seen outer differences, so planning only): runs/S31-am15-rulesim (P(upper bound of (1) < 1 %) 0.89 at the
  derived validation noise, 0.01 at 2x; (2) excludes 0 with P 0.81 at 1x; (3) never; per-fold decision, so the per-seed
  aggregation above should do better: to be re-simulated by the statistician before the freeze).
- Compute: inner fits only. TFM: A1 + A2 on inner-fit rows, cuda as frozen (owner GPU yes + lock); trees on CPU. Estimate
  stated by the lab-engineer from runs/C02-main/results wall_s before the run.
- Stopping rule: one pass; no re-run of any unit after its inner losses are seen except a crash, resumed from checkpoint with the
  same seed; a unit that fails twice is missing and reported.

## Revision after D3 (ml.md, rt.md; controller, 2026-12-08) - supersedes the Design section where they differ
1. Decision PER OUTER FOLD from that fold's inner-val only; scored on that fold's own outer-test loss (no row overlap between
   selection and evaluation). The per-seed sum design is withdrawn (it leaks: rt.md fatal risk, ml.md fix 1).
2. Per-fold outer losses come from RE-RUN outer fits of A1, A2, A4, A6, A17 with fold losses logged. Reproduction check: the
   re-run fold-pooled losses must reproduce the frozen fold -1 rows (tolerance fixed in the analysis plan); a table-seed that
   fails is reported and excluded from the rule analysis, never patched.
3. Claim wording fixed now: "cross-validated selection check" / "validation-based choice"; never "held-out test of the trigger",
   never "beats always-T". Sole primary: per-table regret of R against the fixed oracle, exact one-sided 95 % upper bound vs
   log(1.01) (frozen E3 harm threshold). All thresholds (0.5 %, 2 %) and the regret of always-T and always-G against the same
   bound are reported beside it. R vs T and R vs G are secondary (Holm over two), stated in advance to add no new H2b finding.
4. Pre-specified descriptive stratum N < 1500 rows (small inner-val, e.g. 1510 about 91 rows: ml.md).
5. Assertions in code: tree-tuning hold-out rows, inner-fit rows and inner-val rows are disjoint where required; repair grid
   and preprocessing from inner-fit rows only for the inner T fit.
6. Order: CPU trees first; TFM timing pilot on one small table before the full cuda run (owner GPU yes + lock).

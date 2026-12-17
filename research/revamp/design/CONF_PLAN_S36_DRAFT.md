# C-3: costed plan and draft preregistration card for new confirmatory work on PG10 (PRP4-S36, hypothesis-designer, 2026-12-10)

Status: DRAFT. Nothing here is frozen, signed or run. No experiment, model or GPU job was started to write it. The only computation was a power simulation on stored numbers (script in Appendix A). Sign-offs: statistician PENDING, red-team PENDING. Section 4 is the draft card; Sections 1 to 3 and 5 are the plan around it.

Tags: every number carries a source (file and field) or the word PROPOSAL. "EST" marks an arithmetic estimate whose inputs are cited. Paths are relative to the project root.

## 0. Summary

- Package (recommended): one new confirmatory family of four hypotheses on one frozen, rule-drawn set of 12 to 20 unseen tables (target 16), one split seed, both foundation models at matched `n_estimators = 2`, with a decision-level harm endpoint and an unseen-table test of the AM-15 decision rule.
- Compute at 16 tables (EST): about 15.2 GPU-h and about 6.5 CPU-h (24 cores). CPU-only is not feasible for the foundation models (21.6 times slower than GPU, Section 2.0). Calendar about 6 to 8 days. Main-text pages net about +1 (29 to about 30), PROPOSAL.
- Biggest risk: the 1 % regret bar is probably out of statistical reach (simulated power 0.19 at 16 tables, Section 2.3). If Codex holds that bar as the only route to YES, this package will likely not move Codex; it is still the strongest unseen-table test available.
- Second risk: sign yield. Only tables with a verifiable documented direction can enter; the pool is about 65 tables (EST) and the yield is unknown, so 16 is not guaranteed (floor 12).

## 1. Route map

Routes are quoted from `research/revamp/audits/PG10_COMBINED_S36.md` lines 18 to 24 and the three vote files. W0 is the shared frozen table set; W1 to W4 are the work items of Section 2.

| Decider | Route to YES, as the decider wrote it | Work items that satisfy it | What result pattern the decider needs (my reading, not the decider's words) |
|---|---|---|---|
| E1 (ml-expert) | (a) AM-15B selection check on tables not used to build the rule, or a bound below 1 % (PG10_E1_S36.md, "Path to YES") | W0 + W3 | Unseen-table regret bound reported under a frozen rule; best case bound below 1 %. |
| E1 | (b) a pre-specified smallest practically important effect read confirmatorily | W2 (SEPI 1 % of rows) and W3 (1 % regret), both stated before outcomes | Confirmatory result against the stated SEPI, in either direction. |
| E1 | (c) multi-feature repairs read at all seeds, incl. the four rerun tables | Not covered. Option W5 (Section 2.6) | Out of the minimal package; E1 lists (a) to (d) as things that "would move it", not as a conjunction. |
| E1 | (d) second model confirmed in its own preregistered slot, matched estimators | W0 + W4 | TabICLv2 H1-rule result at `n_estimators = 2`, matched to TabPFN-3.5, in the Holm family. |
| E2 (red-team) | harm quantity: pairs crossing a real approval threshold at a materially nonzero rate (PG10_E2_S36.md, "Path to YES") | W0 + W2 | Wrong-way decision reversals at a pre-specified cut, lower bound above the SEPI. |
| E2 | confirmatory unseen test of the decision rule | W0 + W3 | As E1(a). |
| E2 | second model on a frozen, non-selected table set | W0 + W4 | As E1(d). |
| Codex | "a result that shows a consequential decision improvement or validates the rule against the 1 % regret bar" (PG10_CODEX_S36.md, "Path to YES") | W3 (bar), W2 secondary S3 (net decision gain of repair) | Only a regret bound below 1 % (W3) meets the bar as written. Pairing reversals removed with extra errors (W2 S3) is the "consequential decision" candidate. |
| All three | the 14 tier-A tables are a hand-selected convenience set (Codex; E2; STAT_SIGNOFF_AM17_S35.md section 5 item 2) | W0 | Selection by a preregistered rule with a rejection log; the residual selection is by signability only, and the paper says so. |

Coverage: E2 is fully covered. E1 is covered except (c). Codex is covered only if W3 clears 1 %, which is unlikely (Section 2.3).

## 2. Work items

### 2.0 Common frame and compute basis

Compute basis (all from `runs/C02-main/results/*.json`, field `wall_s`, summed per table and seed by the designer; tier-A tables, UCI-304 excluded because the TabPFN-3.5 units of UCI-304 hit the memory cap and have no device field):

- TabPFN-3.5 grid unit (`tfm_grid`, `n_estimators` resolved 2): 54,641 s over 13 tables times 3 seeds = 39 units, mean 1,401 s = 0.39 GPU-h per table-seed. Largest table 46950: 12,621 s over 3 seeds.
- TabICLv2 (`a13`, `n_estimators` 8): 46,915 s over 13 tables times 3 seeds, mean 1,203 s per table-seed. Total over all 42 a13 units 25.81 GPU-h.
- LightGBM unconstrained (`gbdt_lgb`): CPU, 8 to 933 s per table-seed.
- CPU against GPU for TabPFN-3.5: `runs/P2-pilot-C02-P07/compute_plan.json`, `inputs.sG_gpu_tabpfn` 6.30 s and `inputs.sG_cpu_tabpfn_6thr` 136.40 s per grid unit, ratio 21.6. At 16 tables the 6.2 GPU-h of W1 would be about 134 h on 6 CPU threads (EST). Any new foundation-model run therefore needs the GPU.
- Rule-check cost: `runs/C02-am15-rule/logs/chain.log`: tree passes 2026-12-08 15:58 to 2026-12-09 04:02 for 11 tables times 3 seeds, about 12.1 h wall, about 0.37 h per table-seed (EST, includes some waiting); TabPFN A2 inner pass on 46932, 09:32 to 10:12, 0.67 h for 3 seeds, 0.22 h per table-seed.
- Environment: the locked `.venv-am17` (HANDOFF_S36.md, "Update ~17:12 IST"); run with `.venv-am17/Scripts/python.exe`; do not bypass the lock check (the environment drifted once after 2026-12-03).

Cost caveat: the largest tables dominate and the new set is unknown; the plan caps rows at 3,000 per split (data.tex, "Tables and selection") and features at 100 (W0 rule), which removes UCI-304-type tails. A 25 % contingency is not added to the totals; the stop rule (Section 4.9) caps the GPU budget instead.

### 2.1 W0: a frozen, non-hand-selected table set

Estimand: none; W0 is the sampling frame of W1 to W4.

Pool facts (sources: `research/revamp/topic/DATA_LANDSCAPE.md`): the classification pool after de-duplication (TabArena v0.1 plus CC18, at most 100 features, 2 to 10 classes, at least 500 rows) has 79 tables (lines 11 and 57); CTR23 has 35 regression tables (line 56); TabArena has 13 regression tables (line 54); 7 CTR23 sources reappear in TabArena regression (line 16). Regression pool EST 35 + 13 - 7 = 41; union EST 120.

Removals before the draw: the 31 study tables (data.tex), any other id of the same source as a study table or development table (`research/revamp/topic/C02_HELDOUT_PLAN.md` line 12), the six C02 development tables 44957, 44959, 44977, 31, 37, 1067 (line 11) and the eight classification development tables 31, 37, 1067, 1487, 1489, 40983, 46941, 46963 (DATA_LANDSCAPE.md line 113). Parity is not used: it separated development from final tables in the main study (C02_HELDOUT_PLAN.md line 11), and the removal list already carries that purpose.

Eligible-pool size after removals: EST 65 (120 minus about 31 minus about 14 minus about 10 same-source duplicates). PROPOSAL: the data-steward counts it exactly from OpenML metadata alone (no data row is opened) and the count enters the frozen eligibility list.

Draw rule (PROPOSAL): rank key = SHA-256 of the string `<md5 of the frozen eligibility list>|<OpenML id>`, ascending. The seed is therefore the content of a file frozen before the draw, which nobody can tune. Tables are taken in rank order. Each goes to sign validation (W0a). The draw stops at 16 accepted tables, or after 100 ranked tables examined or the pool is exhausted, whichever is first. Rejected tables and their reasons are in the frozen log.

Sign validation (W0a, PROPOSAL): two independent validators (sonnet validator and a Codex read-only run, so neither proposes and validates its own output) receive only the table name, OpenML description, column names and the source link; no data row and no model output. Each lists features with a documented direction and quotes the source passage, using the class D and class B definitions of data.tex, "Origin and evidence level of each sign". A feature enters when both validators give the same sign; a disagreement is a conflict and the feature drops (the project's rule for the three conflicting rows, data.tex). A table is accepted when at least one feature enters. At most four features per table, taken in column order. The sign file with passages is frozen before any model run.

Yield: unknown. The main-study sign search accepted 14 tier-A tables of 31 sign-targeted candidates (data.tex), but those candidates were chosen for having a likely source. For a random draw I expect a lower yield (PROPOSAL planning value 25 %); at 25 % about 64 ranked tables would be examined for 16 accepted, which is about the pool size. Hence the floor: fewer than 12 accepted tables makes C-3 estimation-only (Section 4.9).

Residual selection bias, to be stated in the paper: tables are selected by signability. The rejection log shows how many were examined and why each was rejected. The hand-selection by the author is gone; the filter by availability of a literature direction remains and cannot be removed.

Downloads: raw files of about 65 candidate tables are about 150 to 250 MB (DATA_LANDSCAPE.md line 76 for the 79-table pool, EST). No download near the 5 GB approval line; the 40 GB disk cap is not binding (same line). Model checkpoints are already pinned and loaded with `allow_auto_download=False` (`analysis/revamp/main/models.py` lines 123 to 124).

Null risk: not applicable (W0 is the frame). Failure mode: fewer than 12 signed tables; then C-3 is reported as estimation-only and the paper says the signed-direction pool is small, which is itself a finding about the field.

### 2.2 W1: TabPFN-3.5 on the frozen set (H1 rule transplanted) and the shared run

Estimand: median over tables of the violation pair rate VPR of unconstrained TabPFN-3.5 (methods.tex, Eq. vpr). Same definition, tolerance 1e-3, grid, 200 probes per fold, 5 outer folds, in-support grid, 3,000-row cap.

Model and settings: TabPFN-3.5 pinned checkpoint, `n_estimators = 2` (`analysis/revamp/main/models.py` line 112, `make_tabpfn(ne=2)`), unchanged from H1.

Seeds: split seed 0 only (PROPOSAL). Reason: the main study states that seeds reshuffle the same rows and are never replicates (methods.tex, Design of the audit) and tier B already uses seed 0. Three seeds would triple the GPU cost (about 45 GPU-h at 16 tables, EST) for a table-level estimand whose between-table spread (SD 0.158 over 14 tables, `runs/C02-am17/am17.json` estimands.G1.per_table) dominates. Sensitivity if budget allows: seeds 1 and 2 on the six cheapest accepted tables.

Primary test: H-C3.1 in Section 4.3, Holm family of four, alpha 0.05, thresholds 0.0125, 0.0167, 0.025, 0.05.

Smallest effect of practical importance: the frozen anchor 0.05 (methods.tex, H1) and the more-than-60 % rule.

Power: the existing result is far above the anchor: HL 0.342, exact 95 % interval 0.272 to 0.413 on 13 tables, all 13 above 0.05 (`runs/C02-am11-overlay/analysis.json` hypotheses.H1.primary). Simulation (Appendix A) draws tables with replacement from the 14 observed TabICLv2 values and from the signed values; the probability of meeting the H1 rule is 1.00 at 12, 16 and 20 tables for the TabICLv2 population (SD 0.158, minimum 0.016, `am17.json`); TabPFN-3.5 is higher still. The test is not informative about power; its value is that it can fail on tables nobody chose.

Compute (EST): 16 tables times 1,401 s = 22,416 s = 6.2 GPU-h. A2 (grid isotonic repair) and flip counts are post-processing of the stored curves and add negligible compute (`a2_nest`, 14 units, 0.09 h total, `runs/C02-main` result files).

Null risk: if TabPFN-3.5 stays below 0.05 on more than 40 % of unseen tables (the refutation branch), the paper says the confirmatory finding did not carry over, which changes the title claim. That is the point of a confirmatory replication. Probability: low given 13 of 13 on the first set.

### 2.3 W2: a decision-level harm quantity at a pre-specified cut

Estimand (primary): the decision-reversal rate DFR, the share of probe rows for which at least one adjacent pair of in-support grid points violates the documented direction and the decision (output at or above the cut) changes against the direction. This is the existing AM-15 quantity (`runs/C02-am15-flips/flips.json`, key `A1.dfr`; code `research/revamp/design/am15_staging/am15_flips.py`), now at a cut fixed from the table's domain or by quantile rule before any outcome. In applicant terms: the share of people for whom improving a documented feature moves the decision the wrong way.

Cut rule (PROPOSAL, frozen per table before any model run):
1. If the source of the table or of its sign documents an operating decision rule or published score cut, use it. The validators record the passage (W0a).
2. Otherwise, classification: flag the share of rows equal to the training prevalence, fixed in each training fold (this is the AM-15 primary threshold; `results.tex` line 159). Regression: the 75th percentile of the training target (a change from the AM-15 median; the 75th percentile is an upper-tail flag rule, stated here because a median cut flags half of all rows and is not a realistic approval cut).
3. Sensitivities, no verdict: classification cut 0.5 and flag share 0.20; regression median.

Why this answers "prevalence, not harm": it fixes the cut from the table's domain where a documented one exists and a fixed quantile elsewhere, it counts decisions and not pairs, and it pairs the harm with its removal cost (S3 below). It still has no loss matrix, so it measures decision reversals, not monetary harm, and the paper says that.

Secondary endpoints (estimation, no verdict word):
- S1: pair flip rate PFR (share of violating or all adjacent pairs that cross the cut; `flips.json` key `A1.pfr`, existing median 0.00235 over 13 tables, EST from the 13 values).
- S2: DFR at the sensitivity cuts.
- S3: net decision gain of repair at the same cut: DFR(A1) minus DFR(A2) (A2 is monotone, so DFR(A2) = 0 by construction on the audited feature) against the change in misclassification rate at the cut on outer test rows, per 100 rows. This gives reversals removed per extra error and is the closest to a "consequential decision improvement" that is available without a cost matrix.
- S4: DFR of unconstrained LightGBM (A3), HL difference against A1 (existing: HL 0.019, exact interval 0.0026 to 0.046, `flips.json` A2_difference.dfr.hl95; read with the 3-point caution of results.tex line 161).

Smallest effect of practical importance (PROPOSAL): DFR of 1 % of probe rows. Rationale from existing numbers: the existing HL estimate is 0.0334 and its exact 95 % interval is 0.0158 to 0.0611 over 13 tables (`flips.json` A1_intervals.dfr: est 0.03344, lo 0.01579, hi 0.06110, m 13); 1 % is below the existing lower bound, so a confirmatory result above it is plausible without being forced; 1 % is also the scale of the regret bar named by Codex and used in AM-15B (`analysis.json` thresholds.1_percent = 0.00995). A 2 % SEPI is reported as a sensitivity only (power below).

Primary test: H-C3.3 in Section 4.3.

Power (Appendix A; smoothed bootstrap from the 13 per-table DFR values of `flips.json` A1.dfr, 1,500 draws per cell; criterion = HL exact lower bound above SEPI and more than 60 % of tables above SEPI):

| Tables | SEPI 1 %, level 0.95 | SEPI 1 %, level 0.975 | SEPI 2 %, level 0.95 | SEPI 2 %, level 0.975 |
|---|---|---|---|---|
| 12 | 0.69 | 0.59 | 0.25 | 0.16 |
| 16 | 0.84 | 0.80 | 0.39 | 0.27 |
| 20 | 0.88 | 0.85 | 0.43 | 0.35 |

Level 0.975 approximates the first Holm step (one-sided 0.0125); the exact signed-rank p is not simulated for m above 16 because enumeration is slow, so the 0.975 column is the one to read. The 2 % SEPI is not powered and is therefore not the primary.

Compute: no extra model runs beyond W1 (stored curves). CPU minutes.

Null risk: moderate (power 0.80 at 16 tables for a 1 % SEPI; the existing HL lower bound is only 0.0158). A null result reads: wrong-way decision reversals at a realistic cut occur at or below one row in a hundred; the 0.34 pair rate is a property of the function surface, not of decisions. That is publishable in KBS as a bounded-harm statement and it makes the paper's "audit, not alarm" stance an estimate with an interval.

### 2.4 W3: confirmatory test of the AM-15 decision rule on unseen tables

Estimand: per-table regret of the frozen rule R of AM-15B: in each outer fold choose the repaired foundation model (A2) if its inner-validation loss is at most that of the best inner-selected native tree, else the tree (ties to A2); regret is the log ratio of the loss of the choice to the loss of the better fixed action, averaged over seeds; the better fixed action is fixed per table by lower mean outer loss. The rule is not changed (R is frozen in `research/revamp/design/AM15_RULE_PROPOSAL.md`, md5 listed in `research/revamp/decisions/C02_FREEZE_AM15.md5`). Code: `am15_staging/run_am15_rule.py`, `analyze_am15_rule.py`.

Settings: A2 on the TabPFN-3.5 grid (`n_estimators = 2`); trees A4, A6, A17 (native monotone LightGBM, XGBoost, CatBoost) with K = 16 configurations per outer fold, as in the main study (methods.tex, Arms). Seed 0 only (PROPOSAL; the AM-15B check used 3 seeds). Classification and regression tables both enter; regret in log loss (classification) and log RMSE ratio (regression), as in AM-15B.

Smallest effect of practical importance: a regret of 1 %, log 1.01 = 0.00995, stated by Codex and used in the sign-off (`runs/C02-am15-rule/analysis.json` thresholds.1_percent 0.009950; `research/revamp/audits/STAT_SIGNOFF_AM15B_S31.md` S1). Secondary ladder step: 2 %, log 1.02 = 0.0198 (thresholds.2_percent).

Existing variance: 9 tables, HL regret 0.00785, exact one-sided 95 % upper bound 0.01830, SD 0.0119 (`analysis.json` primary.est, primary.hi; SD computed by the designer from `per_table[*].regret`: values 0.0123, 0.0385, 0.0095, 0.0141, 0.0083, 0.0014, 0.0035, -0.0019, 0.0034).

Power (Appendix A; smoothed bootstrap from those 9 values, one-sided 95 % HL upper bound below the bar):

| Tables | Bound below 1 % | Bound below 2 % |
|---|---|---|
| 8 | 0.15 | 0.49 |
| 12 | 0.18 | 0.70 |
| 16 | 0.19 | 0.82 |
| 20 | 0.24 | 0.89 |

If the true regret were lower than observed by 0.002, 0.004 or 0.006 the power to clear 1 % at 16 tables would be 0.42, 0.59 or 0.70 (at 20 tables 0.48, 0.66, 0.78). The bar sits at the observed centre (median 0.0083), so the test cannot clear it unless the rule is better on unseen tables than on the nine seen ones. This is the central statistical fact of the plan and the owner and the deciders should read it before approving.

Compute (EST): trees 16 tables times 0.37 h = 5.9 CPU-h on 24 cores; A2 inner pass 16 times 0.22 = 3.6 GPU-h; the A1 outer grid is shared with W1. LightGBM unconstrained for S4 about 0.6 CPU-h (140 s per table-seed, EST from `gbdt_lgb` mean).

Not proposed (reason): "always choose the repaired foundation model" at 1 % on the unseen set. Its regret is zero wherever the repaired model is the oracle, by construction of the per-table oracle; STAT_SIGNOFF_AM15B_S31.md check 6 and "Not citable" forbid reading it as a result.

Optional rule variant (not in the minimal package, flagged for the owner): the nine seen regrets are dominated by tables where the repaired model is the oracle (7 of 9, `analysis.json` per_table[*].oracle). A rule biased toward the repaired model would do better on such tables. Building one on the 14 seen tables and confirming it on the unseen set is legitimate (development and confirmation are different tables), but it adds a second rule to the family and a CPU-only development step. I do not recommend it before the owner decides whether the deciders accept a 2 % bar.

Null risk: high for the 1 % claim (power about 0.2). The paper then says: on unseen tables the rule's regret is bounded below 2 % (power 0.82 at 16 tables) but not below 1 %; the rule remains a screen. For a 2 % result the Codex reading is still "not validated against the 1 % bar", so a null at 1 % must not be presented as a failure of the study. A refutation (regret lower bound above 1 %) has low probability (HL lower bound 0.0034 over the nine seen tables, `analysis.json` primary.lo).

### 2.5 W4: TabICLv2 in its own preregistered slot

Estimand: median over tables of VPR of unconstrained TabICLv2, same definition as H1.

Settings: TabICLv2 pinned checkpoints, `n_estimators = 2` (`models.py` line 120, `make_tabicl(ne=...)`; the main run used 8, `a13.json` and STAT_SIGNOFF_AM17_S35.md condition C3), so that A1 and A13 are matched at 2. The ne = 2 setting for TabICLv2 is new and not run before; one timing unit on the cheapest accepted table is part of the plan.

Seeds: split seed 0, same as W1; same tables, same probe rows.

Primary test: H-C3.2 in Section 4.3 (H1 rule). Contrast with TabPFN-3.5 on the same tables is estimation only: HL median difference with exact 95 % interval, no verdict word.

Smallest effect of practical importance: the 0.05 anchor and the 60 % rule, as H1.

Variance and precision (existing): TabICLv2 VPR over 14 tables, HL 0.293, exact interval 0.211 to 0.389, 13 of 14 above 0.05 (`runs/C02-am17/am17.json` estimands.G1). Paired difference TabICLv2 minus TabPFN-3.5 over 13 tables: median -0.045, 3 above and 10 below, SD 0.0892 (computed by the designer from `estimands.G2.per_table`), HL -0.0509, exact 95 % interval -0.1087 to +0.0078 at `n_estimators` 8 against 2. Precision target for the difference: half-width at most 0.06 at 12 tables, 0.051 at 16, 0.044 at 20 (simulation, Appendix A). The H1c equivalence margin of 0.03 (methods.tex) cannot be met at these sizes, so no "no material difference" word is planned.

Power for the H1 rule on TabICLv2: 1.00 at 12, 16, 20 tables for both interval levels (Appendix A); informative only as a test on tables nobody chose.

Compute (EST, upper bound): 16 tables times 1,203 s (the `n_estimators` 8 mean) = 19,248 s = 5.3 GPU-h; the `n_estimators` 2 cost should be lower and is measured by the timing unit.

Null risk: low for the existence claim. If TabICLv2 fails the 60 % rule on unseen tables the paper reports that the violation is not shared by the two in-context transformers; that would be an important refutation of the AM-16/AM-17 sentence "not specific to TabPFN-3.5", and the exploratory section would be reworded.

### 2.6 W5 (optional, not costed): multi-feature repairs on the four rerun tables

E1 route (c). The AM-17 repairs ran on 4 single-feature tables only (condition C7, STAT_SIGNOFF_AM17_S35.md line 35); the four rerun tables (196, 982, 46929, 46950) are multi-feature. I could not establish from the files read whether the joint multi-feature algorithm (A15, "prediction rule reshaping", methods.tex) can be run CPU-only on stored TabICLv2 curves for those tables; `runs/C02-main` holds `a15_refseed` for 5 units only (2.32 GPU-h). Needs a lab-engineer check of stored curves before any cost is stated. Not in the recommended package.

## 3. Recommended minimal package

Package C-3 = W0 + W1 + W2 + W3 + W4 (they share one frozen table set and one TabPFN-3.5 run).

| Quantity | K = 12 (floor) | K = 16 (target) | K = 20 (cap) | Source |
|---|---|---|---|---|
| W1 TabPFN-3.5 grid, GPU-h | 4.7 | 6.2 | 7.8 | 1,401 s per table-seed (Section 2.0) |
| W4 TabICLv2 `n_estimators` 2, GPU-h (upper bound) | 4.0 | 5.3 | 6.7 | 1,203 s per table-seed at ne 8 |
| W3 A2 inner pass, GPU-h | 2.7 | 3.6 | 4.5 | 0.22 h per table-seed (chain.log) |
| GPU total, GPU-h | 11.4 | 15.2 | 19.0 | sum (EST) |
| W3 trees, CPU-h on 24 cores | 4.4 | 5.9 | 7.4 | 0.37 h per table-seed (chain.log) |
| W2 and W4 post-processing and LightGBM contrast, CPU-h | 0.5 | 0.6 | 0.8 | EST |

Reference: the AM-17 GPU run of the same kind took 6.2 GPU-h and ran overnight without a crash (HANDOFF_S36.md, "Update 2026-12-10 ~05:45": walls 21,212 s against frozen 22,813 s). The C-3 target is 2.5 times that run.

GPU needed: yes. CPU-only fallback exists only for post-processing of stored curves on the existing 13 tables (a descriptive DFR at the new cut rule, minutes of CPU); it is exploratory and, by all three votes, cannot move PG10.

Calendar (PROPOSAL, working days, agent time unless stated):
1. Day 1: owner decisions (Section 5); data-steward counts the eligible pool; analysis plan v1 and card frozen after statistician and red-team sign-off.
2. Days 1 to 3: sign validation in rank order (two validators, no compute); sign file frozen.
3. Day 3: dry run with `StubTFM` (`models.py` line 129) and the frozen test suite; freeze by `tools/freeze_c02.py --amend <label> --add --files ...`; one timing unit.
4. Days 4 to 5: GPU run, about 15 GPU-h wall plus RAM and GPU-lock waits (use the AM-17 launcher pattern, `runs/C02-am17/launch_am17.ps1`); trees on CPU in parallel with the GPU run is not allowed to compete for RAM (the guard stopped earlier runs, `runs/C02-am15-rule/logs/tfm_a2.log`), so run trees first or after.
5. Day 6: analysis with the frozen script, statistician sign-off.
6. Days 7 to 8: writer, numbers check, PG10 re-vote, re-gate.
Total about 6 to 8 days.

Main-text pages (PROPOSAL, EST; the writer measures): the main text is 29 pp (progress.md, "PRP4-S36 close"). New confirmatory section with one forest figure (four hypotheses) and one table: about +2.5 pp; short prereg paragraph and abstract and conclusion edits: +0.3 pp; moving the AM-15 and AM-16/AM-17 exploratory subsections (results.tex lines 154 to 190 and 201 to 215, two figures and two tables) to the supplement leaving a two-paragraph pointer: about -2.0 pp. Net about +0.8 pp, so about 30 pp. Supplement grows by about 3 pp (sign file, rejection log, per-table values). Not counted: any KBS page limit; none was found in the files read.

## 4. Draft preregistration card for C-3

### 4.1 Claim, mechanism, competing explanations

Primary claim: the finding of the main study carries to tables that no author chose, and the violation has a decision-level consequence of measurable size.

Mechanism: in-context transformers condition on the training rows and have no monotonicity prior, so the output along a feature can move against the documented direction; whether that changes a decision depends on where the cut lies relative to the output.

Competing explanations: (a) the first set was a convenience set that favoured violations (tables with signs are tables with strong, noisy effects); the new draw tests this. (b) The pair rate is driven by flat regions where outputs differ at the third decimal; the tolerance 1e-3 of range and the flat-row exclusion are frozen to control this. (c) Violations are real but never cross a decision cut; W2 tests this directly. (d) The rule works because the tables it was built on were few; W3 tests this.

### 4.2 Design

- Table set: frozen by W0, 12 to 20 tables, target 16. Task mix not stratified; regression and classification enter in the order drawn.
- Splits: 5-fold outer CV, 200 probe rows per fold, grid of 21 in-support quantiles, 3,000-row cap, split seed 0, TFM `random_state` 0 (as `main_config.json`; PROPOSAL to reuse the frozen config and constants md5, `runs/C02-main/run_meta_20261119_173509.json` fields `config_md5` 9f9b70e1... and `constants_md5` b9ec97da...).
- Arms: A1 TabPFN-3.5 `n_estimators` 2 (unconstrained) and A2 (its isotonic repair); A13 TabICLv2 `n_estimators` 2 (unconstrained); A3 LightGBM unconstrained K = 16; A4, A6, A17 native monotone trees K = 16 for W3. Foundation models are untuned, as in the main study; trained families receive K = 16 each (budget parity within trained families, methods.tex).
- Negative controls (pipeline checks, no verdict): (1) native monotone arms A4, A6, A17 must score VPR exactly 0 on every table; any nonzero value stops the run for debugging before any hypothesis is read. (2) the same arms audited with the sign flipped must score a large VPR (the project's "flipped" sign case, `C02_HELDOUT_PLAN.md` line 142).
- Ablation: none beyond the matched `n_estimators`; the E6 default-ensemble gate is not repeated (cost).

### 4.3 Hypotheses (statements)

Family: four hypotheses, one Holm family, alpha 0.05, thresholds 0.0125, 0.0167, 0.025, 0.05 (k = 4), fixed here and never resized. Unit: the table. Exact tests only (methods.tex, Statistics). Attainability: a one-sided test needs at least 7 non-zero tables to reach 0.0125 (minimum p = 2^-m, 2^-7 = 0.0078).

- H-C3.1. Unconstrained TabPFN-3.5 violates a documented direction on the frozen set. Estimand: median over tables of VPR(A1). SUPPORT: HL median above 0.05, exact 95 % lower bound above 0.05, more than 60 % of tables above 0.05, Holm-significant one-sided signed-rank test of VPR minus 0.05. REFUTE: median at or below 0.05 with upper bound at or below 0.05, or at most 40 % of tables above 0.05. Otherwise INCONCLUSIVE. (Same words as H1; the E6 gate is not repeated.)
- H-C3.2. Unconstrained TabICLv2 at `n_estimators` 2 violates a documented direction on the same set. Same estimand, rule, words as H-C3.1 applied to VPR(A13).
- H-C3.3. At the pre-specified cut, wrong-way decision reversals of TabPFN-3.5 exceed one row in a hundred. Estimand: median over tables of DFR(A1) at the primary cut (W2). SUPPORT: HL median above 0.01, exact 95 % lower bound above 0.01, more than 60 % of tables above 0.01, Holm-significant. REFUTE: median at or below 0.01 with upper bound at or below 0.01, or at most 40 % of tables above 0.01. Otherwise INCONCLUSIVE.
- H-C3.4. The AM-15 selection rule R costs less than one per cent in loss on unseen tables. Estimand: HL median over tables of regret (W3). Ladder, in this order, one hypothesis in the family (nested thresholds, no extra multiplicity): (i) "below 1 %" if the exact one-sided 95 % HL upper bound is below log 1.01 and the one-sided signed-rank test of regret minus log 1.01 is Holm-significant; (ii) else "below 2 %" if the upper bound is below log 1.02 and the test against log 1.02 is significant at the same Holm threshold; (iii) REFUTE if the exact one-sided 95 % lower bound is above log 1.01; (iv) otherwise INCONCLUSIVE. Selection and evaluation use different tables from those that built R, and inner and outer folds are disjoint (checked as in STAT_SIGNOFF_AM15B_S31.md check 1).

Estimation-only quantities (no verdict word, exact intervals): TabICLv2 minus TabPFN-3.5 VPR (W4); S1 to S4 of W2; per-table regret of R against always choosing either action (descriptive; "beats", "validates" and "optimal" banned as in AM15B "Not citable"); class-D and class-B strata (descriptive); the 2 % sensitivity of H-C3.3.

### 4.4 Which outcomes support, refute or leave the claim inconclusive

| Outcome | Reading |
|---|---|
| H-C3.1 and H-C3.2 SUPPORT, H-C3.3 SUPPORT, H-C3.4 "below 1 %" | Strongest case. Violations generalise to unchosen tables in both models, cause reversals above 1 %, and the rule is validated against the bar. Expected probability low (see 4.7). |
| H-C3.1 and H-C3.2 SUPPORT, H-C3.3 SUPPORT, H-C3.4 "below 2 %" or INCONCLUSIVE | Most likely. Audit and harm confirmed; rule is a screen with a bounded cost, not validated at 1 %. Paper: audit plus protocol plus bounded harm. |
| H-C3.1 or H-C3.2 SUPPORT, H-C3.3 INCONCLUSIVE or REFUTE | Violations are common but rarely change a decision at a realistic cut. Paper: the audit measures a property of the function, harm is bounded below the SEPI. Publishable; the "prevalence, not harm" objection is answered with a number. |
| H-C3.1 REFUTE | The first-set result did not carry over. Title and abstract rewritten to the narrower claim; the paper reports the failure first. |
| H-C3.2 REFUTE with H-C3.1 SUPPORT | Violation is specific to TabPFN-3.5 among the two; exploratory "not specific" sentence is withdrawn. |
| H-C3.4 REFUTE | The rule costs more than 1 % on unseen tables; the paper withdraws any recommendation based on it. |
| Fewer than 12 accepted tables | All four become estimation-only (attainability rule extended to m below 12 by this card); paper reports the yield as a finding. |

### 4.5 Endpoints

Primary: VPR(A1), VPR(A13), DFR(A1) at the primary cut, regret of R (per table). Secondary: S1 PFR, S2 DFR at sensitivity cuts, S3 reversals removed versus extra errors per 100 rows (A2 against A1), S4 DFR(A3) and VPR(A3) with the A1 minus A3 HL difference, TabICLv2 minus TabPFN-3.5 VPR difference, regret of always-A2 and always-tree (descriptive), price of A2 against the unconstrained learner (Eq. price of methods.tex). Expected regressions: A2 price positive on some tables (existing HL +1.3 %, results.tex "Price" subsection; PROPOSAL not to cite a number here).

### 4.6 Exclusion rules fixed in advance

1. A table enters a test only if every arm of that contrast completed seed 0 (missing-arm rule, methods.tex); a memory-cap breach is recorded, not retried and not raised; the table is dropped from that test and listed with the arm.
2. A row with fewer than five admissible pairs and a flat row (range below 100 times the jitter floor) are excluded as in methods.tex; the excluded shares are reported.
3. A table with no matched signed feature after the three mechanical matching rules (Supplementary S3 of the main study) is rejected before any model run and logged.
4. No table is dropped after an outcome is seen. A table failing the negative control (monotone arms non-zero) halts the run; the defect is fixed and recorded as an amendment before any hypothesis is read, with the frozen value of nothing changed.
5. Tables are never replaced; the rank order decides.

### 4.7 Smallest effects and expected results

Taken from the existing 13 or 14 tables (outcome-seen; used for power only): VPR HL 0.342 (TabPFN-3.5, `C02-am11-overlay/analysis.json`) and 0.293 (TabICLv2, `am17.json`); DFR HL 0.0334 [0.0158, 0.0611]; regret HL 0.00785, upper bound 0.0183 (9 tables). Expected probability of the four primary SUPPORT outcomes at 16 tables (EST, product of the Appendix A values, treating the tests as independent): about 1.0 x 1.0 x 0.80 x 0.19 = 0.15 for the full "all four with 1 %" pattern; about 0.65 for the three audit-and-harm hypotheses with the rule at 2 % or inconclusive (1.0 x 1.0 x 0.80 x 0.82). These are priors from seen data, not promises.

### 4.8 Stop and go thresholds

Go (to the GPU run): sign file frozen with at least 12 accepted tables; dry run with `StubTFM` passes the frozen tests; negative-control dry run passes; owner GPU approval recorded; `freeze_c02.py --verify` reports 0 mismatches; free RAM above 5 GB and no other GPU compute process (the AM-17 launcher rule, HANDOFF_S36.md "Update ~23:40").
Stop: projected cumulative GPU time above 20 GPU-h (PROPOSAL; about 1.3 times the target) after the timing unit stops further tables in rank order; the tables already complete stay, the rest are listed "not run (cost)" (the fallback style of AM-17: whole tables, fixed order, set before any outcome). Any NVIDIA driver error or system fault stops all GPU work until the owner decides (14 and 16 October crashes, CLAUDE.md). The run is resumable by unit.

### 4.9 Table-draw rule and seed (frozen)

See Section 2.1: eligibility list (id, name, source, n, p, task, suite, removal reason) frozen first; rank key SHA-256(`<md5 of that file>|<id>`); stop at 16 accepted, or 100 examined, or pool exhausted; accepted below 12 means estimation-only. K_target 16 and K_floor 12 are PROPOSAL values fixed here.

### 4.10 What is frozen by hash before any outcome

Files (PROPOSAL) added by `python -I tools/freeze_c02.py --amend <label> --add --files ... --reason ... --who ...` (the tool's `--add` brings files outside the base list under hash control; it never rewrites `C02_FREEZE.md`): this card as the analysis plan; the eligibility list; the draw script and its test; the sign-validation protocol, the sign file with passages and the rejection log; the cut file per table; `main_config.json` and `constants.py` (existing md5); `requirements.lock` (so that `.venv-am17` matches); the pinned checkpoint hashes (`constants.py` PINS); the analysis script and its tests, reusing `am15_flips.py`, `run_am15_rule.py`, `analyze_am15_rule.py` (md5 in `C02_FREEZE_AM15.md5` lines 8 to 12) and `analyze_am17.py` logic; the dry-run output on the stub. Not frozen and not allowed to change a hypothesis: figure code, prose.

Governance note for the owner: the existing record says no amendment changes the confirmatory family (prereg.tex, "Post-freeze records"). C-3 adds a second, separate family sized four in advance, with its own freeze label; it does not resize the original three. State this plainly in the paper, and let the statistician rule whether it is labelled an amendment or a registered extension.

### 4.11 Sign-off record

- statistician: PENDING.
- red-team: PENDING.
- Items I expect them to attack: the 1 % rule bar and its power; the DFR cut rule (the regression 75th percentile is new); one split seed; selection by signability; the TabICLv2 `n_estimators` 2 setting being new; the "union bound" character of DFR (a row counts once if any of up to 20 pairs flips, so DFR grows with grid size).

## 5. Owner decisions needed

1. GPU: yes or no. The package needs about 15.2 GPU-h at 16 tables (11.4 floor, 19.0 cap, EST). CPU-only is not possible for the foundation-model arms (Section 2.0: 21.6 times slower). The project rule is CPU first, one GPU job at a time across sessions, ask before any GPU job, and the driver has crashed the laptop before (14 and 16 Oct). I propose the AM-17 pattern: `.venv-am17`, detached launcher that waits for free RAM above 5 GB and no other GPU compute process, resumable by unit, laptop open and on power, keep-awake requested. If the owner says no GPU, I recommend not running C-3 and choosing waive or retarget instead, since a CPU-only package cannot move any decider.
2. GPU budget and K: target 16, floor 12, cap 20 tables, stop at 20 GPU-h (all PROPOSAL).
3. The rule bar: keep 1 % as the Holm-family claim with the 2 % reading as a ladder step (my proposal), or switch the primary to 2 %. At 1 % the simulated power is 0.19; at 2 % 0.82 (16 tables). Tell the deciders in the brief which one is the pre-registered claim; a pass at 2 % will not satisfy a decider whose bar is 1 %.
4. Labelling: second confirmatory family (four hypotheses) as a registered extension, with the governance note of 4.10.
5. Downloads: raw tables about 150 to 250 MB in total (EST); nothing near the 5 GB line; no model downloads (pinned checkpoints already loaded). No approval needed unless the pool count shows otherwise.
6. Sign validation by two model validators (one Codex): accept, or name a human check for the first 5 tables.
7. Whether to add the optional rule variant (Section 2.4) or W5 (Section 2.6); I recommend neither before items 1 to 3 are decided.

## Appendix A. Power and precision arithmetic

Script (run once, CPU, seconds to minutes; saved outside the project at `C:/Users/Shlok/AppData/Local/Temp/claude/s/874479787052/scratchpad/power.py` and `power3.py`; the project's own `analysis/revamp/main/stats_exact.py` `hl_interval` is the interval used). Method: smoothed bootstrap: draw m values with replacement from the observed per-table values, add Gaussian noise with SD 0.3 times the sample SD, compute the exact Hodges-Lehmann interval, and score the rule. 1,500 draws per cell; seed 20261210 and 20261211 (analysis-only seeds, not the study seeds).

Inputs (all existing, outcome-seen):
- DFR of TabPFN-3.5, 13 values: `runs/C02-am15-flips/flips.json` key `A1.dfr`; median 0.0316, SD 0.0631, minimum 0, maximum 0.238 (designer's computation).
- Regret of R, 9 values: `runs/C02-am15-rule/analysis.json` `per_table[*].regret`; median 0.00827, mean 0.00990, SD 0.0119.
- VPR of TabICLv2, 14 values: `runs/C02-am17/am17.json` `estimands.G1.per_table`; median 0.289 (Walsh HL 0.293), SD 0.158, minimum 0.016.
- Paired difference, 13 values: `am17.json` `estimands.G2.per_table`; median -0.045, SD 0.0892; HL -0.0509 [-0.1087, 0.0078] (`hl_interval`).

Results (rule met = as defined in the cell):
- Harm, DFR above SEPI 1 % (lower bound of the HL interval at level 0.95 or 0.975, and above 60 % of tables above SEPI): m 12, 16, 20 = 0.69, 0.84, 0.88 (0.95) and 0.59, 0.80, 0.85 (0.975). SEPI 2 %: 0.25, 0.39, 0.43 and 0.16, 0.27, 0.35.
- TabICLv2 VPR above 0.05 under the H1 rule: 1.00 at all m, both levels.
- Rule, one-sided 95 % HL upper bound (level 0.90) below log 1.01: m 8, 10, 12, 14, 16, 20 = 0.15, 0.13, 0.18, 0.17, 0.19, 0.24; below log 1.02: 0.49, 0.70, 0.70, 0.79, 0.82, 0.89. Population shifted down by 0.002, 0.004, 0.006: at m 16, 0.42, 0.59, 0.70; at m 20, 0.48, 0.66, 0.78.
- Paired difference, mean half-width of the exact 95 % interval: m 8, 10, 12, 14, 16, 20 = 0.080, 0.066, 0.060, 0.053, 0.051, 0.044.
- Always-tree regret (not proposed): the nine seen values are 0 on 7 tables, 0.0434 and 0.0057 on two; simulated bound below 1 %: 0.59, 0.73, 0.82 at m 12, 16, 20. It is oracle-defined, not a finding.

Limits of the arithmetic: the resample population is the seen set (selection by signability, a small number of tables, two of 13 values at zero), so the power numbers are priors and likely optimistic for harm and for the rule; the signed-rank p-value is approximated by the interval criterion at level 0.975; the m = 16 exact enumeration of the Holm first step was not run (a 2^20 enumeration was too slow to complete).

# C-3, a registered extension that tests the audit, its decision harm, the value of repair and the selection rule on unchosen tables (plan and preregistration card v2, PRP4-S36, hypothesis-designer, 2026-12-10)

Status: FREEZE CANDIDATE, not frozen, not signed, nothing run. v2 replaces `research/revamp/design/CONF_PLAN_S36_DRAFT.md` (v1, kept unchanged). The only computation was stored-file arithmetic on CPU: `analysis/revamp/c3_power_v2.py` (stages noise, extract, power), output `runs/C3-plan/power_v2.json`, log `runs/C3-plan/power_v2.log`. No model was fitted and no GPU was used.

Tags: every number carries a source (file and field) or the word PROPOSAL. "EST" marks arithmetic on cited inputs. "PJ" abbreviates `runs/C3-plan/power_v2.json`. Paths are relative to the project root. Engine: opus (designer), Python on CPU.

Sign-offs needed before the freeze: statistician (re-check of this v2), red-team, and acceptance of Section 2 by the three PG10 deciders (E1, E2, Codex), D0054.

## 0. Summary

- One second confirmatory family of five hypotheses plus one child, on one frozen, rule-drawn set of 12 to 20 unseen binary-classification or regression tables (target 16), split seed 0, both foundation models at matched `n_estimators = 2`.
- Structure: graphical Holm (Bretz et al. 2009), alpha 0.05. Five primaries H-C3.1 (TabPFN-3.5 violation), H-C3.2 (TabICLv2 violation), H-C3.3 (decision reversals above 1 % of rows), H-C3.4b (rule regret below 2 %, owner decision D0054), H-C3.5 (net decision gain of repair above 1 per 100 rows), each with initial weight 1/5; child H-C3.4a (regret below 1 %) with weight 0, tested only after H-C3.4b is rejected, at the level H-C3.4b passes on (Section 6.5).
- Power at K = 16 (prior from outcome-seen tables, optimistic / pessimistic, PJ power.results): H-C3.1 1.00 / 1.00, H-C3.2 1.00 / 0.99, H-C3.3 0.84 / 0.48, H-C3.4b 0.77 / 0.47, H-C3.4a 0.18 / 0.01, H-C3.5 0.75 / 0.25.
- Compute (EST, unchanged from v1 Section 3): 15.2 GPU-h and about 6.5 CPU-h at 16 tables (11.4 and 19.0 GPU-h at 12 and 20). CPU-only is not feasible for the foundation-model arms. GPU not yet approved (D0054).
- Main risks: (1) the binary-plus-regression pool may give fewer than 16 signed tables (Section 5.1, open item 2); (2) H-C3.5 and H-C3.3 fall to about 0.25 and 0.48 power if new tables reverse fewer decisions; (3) the 1 % rung stays effectively unreachable.

## 1. What changed from v1

| Brief item | Change in v2 | Where |
|---|---|---|
| A | 2 % is the primary bar (log 1.02); 1 % is a child rung in a graphical Holm; the bound is reported at the applied local level; REFUTE arm of H-C3.4 is descriptive | 6.5, 6.6 |
| B | Standalone practical rationale for 2 % | 2 |
| C | S3 becomes H-C3.5, threshold 1 net decision per 100 rows, exact one-sided signed-rank; family k = 5; power recomputed | 6.4, 6.5, 6.12, App. A |
| D | Cut rule is the AM-15 code (`am15_flips.threshold_pair`, primary element), identical to the quantity behind the power numbers; scope binary classification plus regression; DFR worded as a grid-indexed union bound; SEPI worded as a convention | 6.2, 6.4 |
| E | Draw: eligibility list frozen and hashed, external timestamp, drand beacon round as entropy, one execution by an agent other than the list's author, rejection log; blind cost stop | 6.10, 6.11 |
| F | Registered extension with dates, what was known, no cross-family correction; new constants file, frozen `constants.py` untouched | 4 |
| G | Claims limited to the rule-drawn signable binary/regression population, matched `n_estimators = 2`, split seed 0 | 6.13 |
| H | Route map with result patterns and probabilities | 3 |
| I | Freeze manifest and order of operations | 7 |
| J | Open items for the owner | 8 |
| Statistician fixes 1a, 1b, 2, 3, 4a-e, 5, 6, 7 | Applied with the statistician's replacement text where given (`research/revamp/audits/STAT_CHECK_CONF_PLAN_S36.md`) | 6.5, 6.6, 6.9, 6.12, 4, 6.4, 6.10, 6.11 |
| Codex VERDICT conditions 1-5 (`research/debates/2026-12-10-PRP4-S36-conf-plan-c3/VERDICT.md`) | S3 confirmatory (H-C3.5); 2 % with rationale for decider acceptance; mutually exclusive classes; claim limits; H-C3.2 kept | 2, 6 |

## 2. Practical rationale for the 2 % bar

This section is standalone. It goes to E1, E2 and Codex for acceptance before the freeze (D0054).

What the bar is for. H-C3.4 asks whether a practitioner who lets inner validation choose between the repaired foundation model and a native monotone tree loses a material amount of loss against the better of the two fixed choices. The bar should mark the cost at which that practitioner would regret using the rule instead of knowing the better action.

Where 1 % came from. The 1 % bar of AM-15B was carried over from the frozen plan's exploratory E3 harm definition (relative loss rise above 1 %, `research/revamp/topic/C02_HELDOUT_PLAN.md` l.142) through `research/revamp/design/AM15_RULE_PROPOSAL.md` l.21-22, which listed 2 % and 0.5 % as sensitivities. No use case was attached; it is a round number. When the owner chose 2 % (D0054, 2026-12-10), the power gap was known: about 0.19 at 1 % against 0.82 at 2 % in the v1 simulation (`CONF_PLAN_S36_DRAFT.md`, Section 2.4). The case below does not rest on power.

Three grounds that do not depend on any C-3 outcome.

1. The frozen plan's price vocabulary. Before any held-out number (freeze of 2026-11-19), the plan read a loss price as "within +1 %" when its upper bound is at most 1 %, "above +2 %" when its lower bound exceeds 2 %, and "between" otherwise (`C02_HELDOUT_PLAN.md` l.166). Two per cent is therefore the line above which the project already called a loss cost material. H-C3.4b asks whether the rule's cost stays out of that band; H-C3.4a asks for the stricter "within +1 %".
2. Split noise of the comparison the rule makes. Over the 11 tier-A tables of the AM-15B runs, the seed-to-seed SD of the log loss ratio between the two actions has median 0.0094 and exceeds log 1.01 on 5 of 11 tables; the fold-to-fold SD of the same ratio has median 0.042 (PJ noise.summary; these runs are exploratory and seen, and the quantity used is split noise, not regret). A 1 % bar lies inside one split seed's noise on about half of the tables, while the frozen plan required that the 1 % line "must not sit below the seed noise floor" (l.166). A 2 % bar is about twice the median seed SD.
3. The stake and the costs already reported. The two actions differ by a median of 4.3 % in loss per table (absolute mean log ratio, 8 of 11 tables above 2 %; PJ noise.summary). The repair itself costs a median 1.0 % in loss, with an interval up to +9.05 % (`paper/c02_kbs/sections/results.tex` l.132), and the H2b interval between the repaired model and the best tree reaches +1.96 % (results.tex l.107). A rule cost below 2 % recovers more than half of the typical stake, and it is no larger than the resolution at which the paper already reports its system-level contrast.

What the literature offers. The project bibliography holds TabArena (`erickson2025tabarena`) and Grinsztajn et al. (`grinsztajn2022`), but no passage read in the project states a loss difference that those benchmarks treat as meaningful, so neither is cited for that purpose.

Reading. "Below 2 %" (H-C3.4b) means the rule's median cost is not material in the frozen vocabulary; it does not mean negligible. "Below 1 %" (H-C3.4a) keeps the stricter reading and is reported whenever it is reached. A decider whose bar is 1 % should read a result at 2 % alone as "not material, not shown to be negligible".

## 3. Route map: what each decider's written route needs and how likely it is

Routes are quoted from `research/revamp/audits/PG10_E1_S36.md` and `PG10_E2_S36.md` ("Path to YES") and, for Codex, from `research/debates/2026-12-10-PRP4-S36-conf-plan-c3/round-04-codex.md` item 1 and "What would change my mind", which supersede the narrower wording of `PG10_CODEX_S36.md`. "Literal" is the minimum the decider wrote; "strong" is the pattern a pass needs. Probabilities are at K = 16, optimistic / pessimistic (K = 12 in brackets), from PJ power.results; they are priors from outcome-seen tables, not promises. Monte Carlo error is about +-0.011.

| Decider and route | Exact result pattern | P at K = 16 (K = 12) |
|---|---|---|
| E1 (a): selection check on tables not used to build the rule, or a bound below 1 % | Literal: H-C3.4 evaluable (at least 7 usable tables) with any class. Strong: H-C3.4b rejected ("below 2 %"); the 1 % alternative is H-C3.4a rejected | Literal about 1.0 if at least 12 tables are accepted; H4b 0.77 / 0.47 (0.63 / 0.34); H4a 0.18 / 0.01 (0.13 / 0.01) |
| E1 (b): pre-specified smallest practically important effect read confirmatorily | Literal: H-C3.3 or H-C3.5 evaluable, any class (SEPI 1 % and delta 1 per 100 rows fixed here). Strong: H-C3.3 SUPPORT | Literal about 1.0; H3 0.84 / 0.48 (0.67 / 0.33) |
| E1 (c): multi-feature repairs at all seeds incl. the four rerun tables | Not covered by C-3 (v1 W5, not costed) | not applicable |
| E1 (d): second model in its own preregistered slot, matched estimators | H-C3.2 SUPPORT at `n_estimators = 2` for both models | 1.00 / 0.99 (1.00 / 0.94) |
| E2 (harm): decision harm at a real threshold at a materially nonzero rate | H-C3.3 SUPPORT (reversals above 1 % of rows at the frozen cut) | 0.84 / 0.48 (0.67 / 0.33) |
| E2 (rule): confirmatory unseen test of the decision rule | Literal: H-C3.4 evaluable. Strong: H-C3.4b rejected | as E1 (a) |
| E2 (model): second model on a frozen non-selected set | H-C3.2 SUPPORT | 1.00 / 0.99 (1.00 / 0.94) |
| Codex, route 1: generalisation plus a practically meaningful net decision gain of repair | H-C3.1 SUPPORT and H-C3.5 SUPPORT | 0.75 / 0.25 (0.58 / 0.18) |
| Codex, route 2: the rule validated against the 1 % bar | H-C3.4a rejected | 0.18 / 0.01 (0.13 / 0.01) |
| Codex, route 3: 2 % primary with a decider-approved rationale (round 04, "What would change my mind") | Section 2 accepted before the freeze, then H-C3.1 SUPPORT and H-C3.4b rejected | 0.77 / 0.47 (0.63 / 0.34), conditional on acceptance |
| Codex, any of routes 1 to 3 | union | 0.91 / 0.56 (0.80 / 0.42) |
| All five primaries in their strong pattern (H-C3.1, .2, .3, .5 SUPPORT and H-C3.4b rejected) | joint | 0.61 / 0.15 (0.41 / 0.09) |
| All of the above plus H-C3.4a | joint | 0.15 / 0.004 (0.11 / 0.005) |
| All three deciders, hand-selection objection | Selection by the frozen draw rule with a rejection log (6.10); residual selection by signability, stated | met by design |

Reading: E2 is satisfied with high probability through H-C3.2 alone; E1 likewise if (d) suffices for E1, which E1 does not say. Codex is the binding decider: without acceptance of Section 2 the Codex probability is that of routes 1 and 2 only, which was not simulated as a union; EST at least 0.75 / 0.25 (route 1) and at most 0.93 / 0.26 (route 1 plus route 2) at K = 16.

## 4. Labelling: C-3 is a registered extension, a second confirmatory family

Statement for the paper (statistician Section 6, all seven conditions):

1. Dates, in order. Main pre-registration freeze 2026-11-19 10:47 IST (`research/revamp/decisions/C02_FREEZE.md`); main run from 2026-11-19 (`runs/C02-main/run_meta_20261119_173509.json`); exploratory amendments AM-15 (frozen 2026-12-08 15:46 IST), AM-16 (2026-12-09 12:07 IST), AM-17 (2026-12-09 16:40 IST) (first lines of `C02_FREEZE_AM15.md5`, `_AM16.md5`, `_AM17.md5`); PG10 votes S28 to S36 (`PG10_COMBINED_S36.md`); owner decision D0054, 2026-12-10 09:45; this v2 written 2026-12-10; C-3 freeze, draw, run: dates to be recorded by the freeze files and the Zenodo timestamp (Section 7).
2. What was known at registration. The main family's verdicts (H1 SUPPORT, H1c, H2b INCONCLUSIVE), the AM-15 decision-flip rate (HL 0.0334 [0.0158, 0.0611], 13 tables, `runs/C02-am15-flips/flips.json` A1_intervals.dfr), the AM-15B regret (HL 0.0078, one-sided 95 % upper bound 0.0183, 9 tables, `runs/C02-am15-rule/analysis.json` primary), the AM-17 TabICLv2 audit (13 of 14 above 0.05, `runs/C02-am17/am17.json` G1), the repair price (results.tex l.132), and, computed by the designer on 2026-12-10 after the threshold delta = 0.01 was fixed, the S3 net gain on the 13 seen tables (HL 0.028, exact 95 % interval 0.013 to 0.052 at seed 0, PJ extract; planning only, not citable). The bars (0.05, 1 % of rows, 1 per 100 rows, log 1.02, log 1.01), the rule R, the DFR endpoint and the K floor were all fixed with this knowledge. All power figures are outcome-seen priors.
3. Error control is within each family at alpha 0.05. There is no correction across the main family (three tests) and C-3 (five primaries and one child). Reasons: the families test different hypotheses on disjoint tables, the main family is closed and its frozen verdicts may not be re-read (`paper/c02_kbs/sections/prereg.tex`, "Post-freeze records"), and C-3 is registered as its own study with its own claims. The paper says so and notes that the union bound across the two families is 0.10.
4. No table is reused: the 31 study tables and all development tables are excluded (6.10).
5. "Registered" is used only with an external timestamp of the frozen card and eligibility list (Zenodo record, Section 7) taken before the draw and before the GPU run; the local md5 lists alone are self-held.
6. The main study's verdicts are not re-read through C-3. H-C3.1 replicates H1 on new tables; it does not revise H1.
7. Class-D and class-B strata and the task split (binary against regression) are descriptive only: no subgroup claim, no interaction test.

Constants. The frozen `analysis/revamp/main/constants.py` (md5 in the base freeze list) keeps `HOLM_K = 3` and is not edited. C-3 reads its own constants from a new file `analysis/revamp/c3/c3_constants.py` (PROPOSAL; written by the lab-engineer, frozen in step 7 of Section 7) holding `HOLM_K_C3 = 5`, the graph weights and transition matrix of 6.5, `ALPHA_C3 = 0.05`, `VPR_ANCHOR = 0.05`, `SEPI_DFR = 0.01`, `DELTA_NG = 0.01`, `BAR_4B = log(1.02)`, `BAR_4A = log(1.01)`, `SHARE_SUPPORT = 0.60`, `SHARE_REFUTE = 0.40`, `K_TARGET = 16`, `K_FLOOR = 12`, `K_CAP = 20`, `GPU_CEILING_H = 20`. The analysis calls `stats_exact.family_attainable(m, k=HOLM_K_C3)` explicitly; it never relies on the default.

## 5. Work items and compute

### 5.1 W0: the frozen table set

Eligibility, as rules on OpenML metadata only (PROPOSAL): OpenML task in TabArena v0.1 (study 457), OpenML-CC18 (study 99) or OpenML-CTR23 (study 353); binary classification (exactly two classes) or regression; at most 100 features; at least 500 rows; not one of the 31 study tables; not one of the development tables 44957, 44959, 44977, 31, 37, 1067, 1487, 1489, 40983, 46941, 46963 (`C02_HELDOUT_PLAN.md` l.11; `DATA_LANDSCAPE.md` l.113); not a source shared with any study or development table (`C02_HELDOUT_PLAN.md` l.12), duplicates across suites resolved to the TabArena copy. Multi-class tables are excluded because the DFR code is defined only for binary labels (`am15_flips.threshold_pair` raises otherwise) and the sign protocol has no direction for an unordered class; this keeps one table set for all five tests.

Pool size: unknown until counted. v1 estimated 65 eligible tables with multi-class included (v1 Section 2.1). The binary share of the 79-table classification pool is not recorded in the files read (TabArena 30 binary of 38 classification tasks, CC18 35 binary of 72, `DATA_LANDSCAPE.md` l.54-55), so EST 40 to 55 eligible binary or regression tables. At the v1 planning yield of 25 % (PROPOSAL) that is 10 to 14 accepted tables, below the target of 16 and possibly below the floor of 12. See open item 2.

Draw and sign validation: Section 6.10. Downloads: raw files of the candidates, EST under 250 MB (v1 Section 2.1); nothing near the 5 GB line.

### 5.2 W1 to W4: runs (unchanged from v1 except where stated)

- W1: TabPFN-3.5 pinned, `n_estimators = 2` (`analysis/revamp/main/models.py` l.112), the frozen audit grid (21 in-support quantiles plus the own value, `constants.py` NGRID), tolerance 1e-3, 200 probe rows per outer fold, 5 outer folds, split seed 0, 3,000-row cap. The stored A1 curves feed H-C3.1, H-C3.3 and H-C3.5.
- W2: post-processing of the W1 curves for DFR and S3 (CPU minutes).
- W3: the frozen rule R of AM-15B (`AM15_RULE_PROPOSAL.md`, md5 in `C02_FREEZE_AM15.md5`), trees A4, A6, A17 at K = 16 configurations per outer fold, A2 on the TabPFN-3.5 grid, seed 0 only.
- W4: TabICLv2 pinned, `n_estimators = 2` (`models.py` l.120); new setting, one timing unit first.
- Negative controls (pipeline checks, no verdict): native monotone arms A4, A6, A17 must give VPR exactly 0 on every table, and the same arms audited with the sign flipped must give a large VPR; any failure halts the run before any hypothesis is read.

| Quantity (EST, v1 Section 3) | K = 12 | K = 16 | K = 20 |
|---|---|---|---|
| W1 TabPFN-3.5 grid, GPU-h (1,401 s per table-seed) | 4.7 | 6.2 | 7.8 |
| W4 TabICLv2, GPU-h (upper bound, 1,203 s at `n_estimators` 8) | 4.0 | 5.3 | 6.7 |
| W3 A2 inner pass, GPU-h (0.22 h per table-seed) | 2.7 | 3.6 | 4.5 |
| GPU total, GPU-h | 11.4 | 15.2 | 19.0 |
| W3 trees, CPU-h on 24 cores (0.37 h per table-seed) | 4.4 | 5.9 | 7.4 |
| W2 and other post-processing, CPU-h | 0.5 | 0.6 | 0.8 |

Sources of the per-unit costs: `runs/C02-main/results/*.json` field `wall_s`; `runs/C02-am15-rule/logs/chain.log`; CPU against GPU ratio 21.6 from `runs/P2-pilot-C02-P07/compute_plan.json`. Calendar (PROPOSAL): about 7 to 9 working days (v1 plus one day for decider acceptance, Zenodo timestamp and the beacon wait). Main text: about +1.0 pp net (v1 estimate +0.8 pp plus one hypothesis), PROPOSAL.

## 6. Preregistration card C-3 (the part that is frozen)

### 6.1 Claim, mechanism, competing explanations

Primary claim: on binary and regression tables that no author chose, unconstrained in-context foundation models violate documented feature directions, the violations reverse a measurable share of decisions at a frozen cut, grid repair removes more wrong-way decisions than the decision errors it adds, and the AM-15 selection rule costs less than a material amount of loss.

Mechanism: in-context transformers condition on the training rows without a monotonicity prior, so the output along a feature can move against the documented direction; a decision changes only where the output crosses the cut.

Competing explanations, each with the test that addresses it: (a) the first set favoured violations (new draw, H-C3.1, H-C3.2); (b) the pair rate is driven by flat regions (tolerance 1e-3 of range, flat-row and minimum-pair exclusion, frozen); (c) violations rarely cross a decision cut (H-C3.3); (d) repair removes reversals but adds as many errors (H-C3.5); (e) the rule worked only on the tables that built it (H-C3.4).

### 6.2 Population, scope and cut

- Population: the rule-drawn, signable, binary-classification or regression tables of 5.1 and 6.10. Claims extend no further (6.13).
- Unit: the table. One value per table per endpoint, split seed 0.
- Decision cut, in code terms: `c = am15_flips.threshold_pair(task, y_train_fold)[0]` (file `research/revamp/design/am15_staging/am15_flips.py`, md5 in `C02_FREEZE_AM15.md5`): for binary classification, the training prevalence of the positive (larger) label used as a probability cut on the model's positive-class output; for regression, the training median used as a cut on the predicted value. Equality counts as positive. Fixed per outer fold from that fold's training labels only. This is exactly the quantity behind the power inputs (the stage-extract recomputation reproduces `flips.json` A1.dfr on all 13 tables to the last digit, PJ extract.dfr_reproduction_check).
- Sensitivity cuts (S2, descriptive, no verdict): the second element of `threshold_pair` (0.5 or the training mean); the regression 75th percentile of the training target; a documented operating cut where the source of the table or of its sign states one (passage and number frozen with the sign file).

### 6.3 Design

Five outer folds, 200 probe rows per fold (`engine.probe_rows(seed*100 + fold, n_test, 200)`), the frozen in-support grid, tolerance 1e-3, flat-row floor from the table's `floors` file, 3,000-row cap, split seed 0, TFM `random_state` 0, the frozen `main_config.json` and `constants.py` (md5 in the base freeze list). Arms: A1 TabPFN-3.5 and A2 its grid-PAVA repair; A13 TabICLv2; A3 LightGBM unconstrained (S4); A4, A6, A17 native monotone trees at K = 16 (W3). Foundation models untuned; trained families K = 16 each. Environment `.venv-am17`, lock check not bypassed.

### 6.4 Endpoints, defined in code terms

- VPR (H-C3.1, H-C3.2): the frozen E1 endpoint (`endpoints.curve_vpr`), pooled over folds per feature, median over the table's documented features (at most four, column order).
- DFR (H-C3.3): `am15_flips.flip_counts(x, F, sign, c, 1e-3, floor)`, pooled over folds per feature as flip_rows / rows, median over features. Wording: "DFR (G = 21 grid points plus the own value) is the share of probe rows with at least one wrong-way decision change between adjacent grid points; it is an upper bound on rows with a net wrong-way change and grows with G." SEPI: "SEPI = 1 % of probe rows is a convention (one decision in a hundred), chosen before C-3 outcomes and after seeing the exploratory DFR; it is not a harm threshold." It counts decision reversals, not monetary harm; there is no loss matrix.
- S5 (descriptive): the end-to-end quantity, the share of rows whose decision at the highest in-support grid point is on the wrong side of the decision at the lowest point in the documented direction; grid-invariant, a lower bound.
- NG, net decision gain of repair (H-C3.5, S3 of v1). Per documented feature f, over the probe rows that DFR includes for f (same denominator, `rows`): reversals removed = flip_rows_f (DFR of A2 on feature f is 0 because grid PAVA leaves no wrong-way pair); extra errors = err_A2f minus err_A1, where err counts rows whose decision (output at or above c) disagrees with the truth (label equal to the positive label for binary; y at or above c for regression), A1 output = the curve value at the row's own grid node, A2f output = `repairs.grid_pava_readoff` of that curve at the own node (the frozen A2 projection on feature f alone); a row whose own value of f is missing keeps the A1 output. NG_f = (flip_rows_f minus extra errors_f) / rows_f, counts pooled over the five folds; table value = median over features. Reported per 100 rows (x 100). Note: this is the single-feature projection; it differs from the joint A2 arm used for losses in W3, and the paper says so.
- Regret (H-C3.4): as AM-15B (`analyze_am15_rule.py`, `_series_for_unit` and `estimate`), per table log(L_R / L_oracle) with the oracle fixed by lower outer loss, seed 0 only. Two biases stated: the oracle is picked on the same outer losses (regret biased upward, conservative for a "below" claim); one seed instead of three raises per-table noise (median single-seed regret SD 0.0085 over 11 tables, PJ noise.summary.regret_seed_sd).

### 6.5 Hypotheses and the testing graph

All tests are exact one-sided signed-rank tests over the m usable tables (`stats_exact.signed_rank_exact`).

- H-C3.1 (null: median VPR(A1) at most 0.05; alternative greater). Unconstrained TabPFN-3.5 violates a documented direction on the frozen set.
- H-C3.2 (same, VPR(A13)). Unconstrained TabICLv2 at `n_estimators = 2` violates a documented direction on the same set.
- H-C3.3 (null: median DFR(A1) at most 0.01; greater). Wrong-way decision reversals of TabPFN-3.5 at the frozen cut exceed one row in a hundred.
- H-C3.4b (null: median regret at least log 1.02; alternative less). The AM-15 rule costs less than 2 % in loss on the typical unseen table.
- H-C3.4a, child (null: median regret at least log 1.01; less). The rule costs less than 1 %.
- H-C3.5 (null: median NG at most 0.01; greater). Grid repair of TabPFN-3.5 removes at least one more wrong-way decision than it adds decision errors, per 100 rows.

H-C3.4 replacement text (statistician Section 2, adapted to D0054 and k = 5): "H-C3.4 enters the family as H4b (median regret at least log 1.02, one-sided exact signed-rank). If H4b is rejected at its local level t, the child H4a (median regret at least log 1.01) is tested at the same t, in a graph with weight 0 and an edge of weight 1 from H4b to H4a (Bretz et al. 2009). The verdict 'below 2 %' needs H4b only; 'below 1 %' needs both. The words describe the typical (median) table; the share of tables above 1 % and above 2 % and the largest regret are reported beside. The refutation reading (lower bound above log 1.01) is descriptive and outside the family."

Graph (Bretz et al. 2009, Algorithm 1), alpha = 0.05:

| Node | Initial weight | Outgoing edges |
|---|---|---|
| H1 | 1/5 | 1/4 each to H2, H3, H4b, H5 |
| H2 | 1/5 | 1/4 each to H1, H3, H4b, H5 |
| H3 | 1/5 | 1/4 each to H1, H2, H4b, H5 |
| H4b | 1/5 | 1 to H4a |
| H4a | 0 | 1/4 each to H1, H2, H3, H5 |
| H5 | 1/5 | 1/4 each to H1, H2, H3, H4b |

Procedure: (1) among unrejected nodes with weight above 0, reject any H_j with p_j <= w_j x alpha (if several, the one with the smallest p_j / w_j first); (2) on rejecting H_j, for every remaining node l set w_l <- w_l + w_j g_jl, and for remaining l, k (l not k) set g_lk <- (g_lk + g_lj g_jk) / (1 - g_lj g_jl), g_ll = 0; (3) repeat until no node can be rejected. Consequences, checked by the self-test in `analysis/revamp/c3_power_v2.py` (`_self_test`, 5 cases, PJ power.graph_self_test "pass"): while H4a has weight 0 it cannot be rejected, so "below 1 %" without "below 2 %" is impossible; when H4b is rejected its whole weight moves to H4a, and after that update every other node also passes 1/4 of its weight to H4a on rejection, so H4a's local level is at least the level at which H4b was rejected and grows as others are rejected (for example, H1, H2, H3, H5 rejected and H4b rejected at 0.025 gives H4a 0.05 at the end); H4b's weight returns to H1, H2, H3, H5 only if H4a is also rejected, so with H4a not rejected the graph is slightly more conservative than plain Holm for the others; with H4a rejected the five primaries meet the plain Holm thresholds 0.01, 0.0125, 0.0167, 0.025, 0.05. FWER at 0.05 holds for the whole graph. Holm order is by p-value, not by number.

Attainability (statistician fix 1a, adapted to k = 5): "A one-sided exact test reaches 0.01 only with at least 7 non-zero tables (2^-7 = 0.0078; 2^-6 = 0.0156 > 0.01); the analysis passes k = 5 to the attainability check explicitly. A test with fewer than 7 usable tables is reported 'not evaluable', counts as not rejected, and the family size stays five. K_floor = 12 is a power floor, not an attainability floor." Minimum one-sided p at m = 12, 16, 20: 2.4e-4, 1.5e-5, 9.5e-7 (PJ power.attainability).

Ties and intervals (fix 1b): "Zero differences are dropped and midranks are used; the exact sign-flip enumeration is run (m at most 20, cap 22 in `stats_exact.ENUM_MAX_M`). The Holm order is by p-value. The verdict is set by the graph test and the share-of-tables rule." The HL bound printed beside each verdict is the one-sided exact bound at the node's final local level t (`hl_interval(x, level = 1 - 2t)`, lower end for H1, H2, H3, H5, upper end for H4b and H4a), plus the two-sided 95 % interval as a descriptive beside. If tie handling makes the test and the bound disagree, the test decides and the disagreement is printed.

### 6.6 Outcome classes, mutually exclusive by construction

Each hypothesis receives exactly one class, assigned in the order listed; the first class whose condition holds is the class.

H-C3.1, H-C3.2, H-C3.3, H-C3.5 (bar b = 0.05, 0.05, 0.01, 0.01; x = VPR(A1), VPR(A13), DFR(A1), NG):
1. NOT EVALUABLE: fewer than 7 usable tables for this test.
2. SUPPORT: the node is rejected by the graph AND more than 60 % of usable tables have x above b.
3. REFUTE (interval rule, outside the error control, as H1 of the main plan): HL median of x at most b with the exact two-sided 95 % upper bound at most b, OR at most 40 % of usable tables have x above b.
4. INCONCLUSIVE: otherwise.

H-C3.4 (one class from the pair H4b, H4a):
1. NOT EVALUABLE: fewer than 7 usable tables.
2. BELOW 1 %: H4b and H4a both rejected.
3. BELOW 2 %: H4b rejected, H4a not rejected.
4. NOT SHOWN BELOW 2 %: H4b not rejected.
Beside, descriptive, no class: "lower bound above 1 %" when the exact one-sided 95 % HL lower bound exceeds log 1.01; the same at log 1.02; shares of tables above 1 % and 2 %; largest regret.

H-C3.5 also prints, descriptive: the share of tables with NG below 0 (repair adds more errors than it removes reversals), and reversals removed and extra errors separately per 100 rows.

### 6.7 How the joint result reads

| Pattern | Reading in the paper |
|---|---|
| H-C3.1, .2, .3, .5 SUPPORT; H-C3.4 BELOW 1 % | Violations generalise to unchosen tables in both models, reverse decisions above 1 %, repair yields a net decision gain, and the rule's cost is shown below 1 %. |
| as above with H-C3.4 BELOW 2 % | Same, with the rule's cost shown not material (below 2 %) but not shown negligible. |
| H-C3.1 SUPPORT, H-C3.3 SUPPORT, H-C3.5 not SUPPORT | Violations reverse decisions, but the net gain of repair is not shown above 1 per 100 rows; repair is not recommended on decision grounds alone. |
| H-C3.1 SUPPORT, H-C3.3 INCONCLUSIVE or REFUTE | Violations are common but rarely change a decision at the frozen cut; harm bounded below the SEPI by an interval. |
| H-C3.1 REFUTE | The first-set result did not carry over to unchosen tables; reported first, title and abstract narrowed. |
| H-C3.2 REFUTE with H-C3.1 SUPPORT | The violation is specific to TabPFN-3.5 among the two at matched estimators; the exploratory "not specific" sentence is withdrawn. |
| H-C3.4 NOT SHOWN BELOW 2 % | The rule's cost is not bounded on unseen tables; any recommendation based on it is withdrawn. |
| Fewer than 12 accepted tables | All five are reported with their classes if at least 7 tables are usable (power floor missed, said plainly); the paper reports the yield as a finding. |

### 6.8 Estimation only (no verdict word, exact intervals)

TabICLv2 minus TabPFN-3.5 VPR (paired HL); S1 pair flip rate PFR; S2 DFR at the sensitivity cuts; S4 DFR and VPR of LightGBM A3 and the A1 minus A3 HL difference; S5 end-to-end reversals; reversals removed and extra errors of NG separately; regret of always-A2 and always-tree (descriptive; "beats", "validates" and "optimal" are banned, as AM-15B "Not citable"); price of A2 against A1; class-D and class-B strata; binary against regression split.

### 6.9 Exclusion rules and table counts

1. A table enters a test only if every arm of that test completed seed 0 (H-C3.1: A1; H-C3.2: A13; H-C3.3 and H-C3.5: A1 curves and labels; H-C3.4: A2, A4, A6, A17 with all five folds and the rule fields). A memory-cap breach is logged, not retried and not raised; the table drops from that test only. The table count and table list per test are reported.
2. Rows with fewer than five admissible pairs and flat rows (range below 100 times the floor) are excluded as in the frozen endpoint; shares reported.
3. A table with no matched signed feature after the three mechanical matching rules is rejected before any model run and logged.
4. No table is dropped after an outcome is seen, except by the blind cost stop of 6.11. A negative-control failure halts the run; the defect is fixed as a dated amendment before any hypothesis is read.
5. Tables are never replaced; the rank order decides.

### 6.10 Table-draw rule (frozen)

1. The data-steward writes `research/revamp/c3/C3_ELIGIBILITY.csv` from OpenML metadata only (columns: OpenML id, name, source, n, p, task, suite, eligible yes or no, removal reason) by the rules of 5.1, without opening any data row. The draw script `analysis/revamp/c3/c3_draw.py` and its test are written at the same time.
2. Both are hashed by `tools/freeze_c02.py` (Section 7, label C3a), and the owner deposits the list, its md5 and the freeze file on Zenodo (external timestamp T0). Until T0 nobody may run the draw.
3. Entropy: the drand public randomness beacon, default chain (hash `8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce`, period 30 s, genesis 1595431050, reachable without an account at `https://api.drand.sh/public/<round>`; checked from this machine on 2026-12-10). The round is R* = the first round whose time, genesis + (R* - 1) x 30 s, is at least 60 minutes after T0. R* is computed and written in the draw log before it is fetched. The draw fetches round R* once and records round, randomness and signature; anyone can re-fetch and verify them.
4. Rank key per eligible table: SHA-256 of the string `<md5 of C3_ELIGIBILITY.csv>|<R*>|<drand randomness of R*>|<OpenML id>`, ascending.
5. The draw is executed once, by the lab-engineer (an agent other than the list's author), and writes the full ranking and the drand record to `research/revamp/c3/C3_DRAW_LOG.json`, which is hashed immediately (label C3b).
6. Sign validation in rank order: two validators (a sonnet validator and a Codex read-only run) receive only the table name, OpenML description, column names and the source link, never a data row or a model output; each lists features with a documented direction (class D or B of `data.tex`) with the quoted passage, plus any documented operating cut for S2. A feature enters when both give the same sign; a disagreement drops the feature. A table is accepted with at least one feature, at most four features in column order. Two validators that agree are correlated and may echo memorised dataset descriptions, so the sign file is a documented-direction filter, not independent evidence of effect size.
7. Stop at 16 accepted tables, or when the ranking is exhausted, whichever is first; there is no 100-table cap because the pool is smaller. Every examined table and the reason for each rejection go to `research/revamp/c3/C3_REJECTIONS.csv`. Accepted below 12: power floor missed, the run proceeds if at least 7 are accepted and the owner approves (open item 2); below 7: C-3 is estimation-only.

### 6.11 Stop and go

Go to the GPU run: sign file frozen with at least 7 accepted tables (12 for the target power); dry run with `StubTFM` passes the frozen tests, including the graph test on synthetic p-values (H4b rejected and H4a not; H4a never without H4b); negative-control dry run passes; owner GPU approval recorded; `python -I tools/freeze_c02.py --verify` reports 0 mismatches; free RAM above 5 GB and no other GPU compute process.

Cost stop (statistician replacement text, extended): "The projected-cost stop is computed by the launcher from wall times only; outcome files (VPR, DFR, regret) are not opened by anyone before the run finishes or stops; tables run in rank order, never cheapest first; a table dropped for cost is dropped from all five hypotheses and from all arms; a memory-cap breach is a cost event of the same kind and is logged, not retried." Ceiling (PROPOSAL): projected cumulative GPU time above 20 GPU-h after the timing unit. Tables are dropped only from the end of the rank order (the highest-ranked tables not yet started go first); completed tables stay. Any NVIDIA driver error or system fault stops all GPU work until the owner decides. Every unit is resumable.

### 6.12 Power and attainability

Prior from outcome-seen tables; optimistic. Method and inputs in Appendix A. K = number of usable tables. Values are P(class SUPPORT) for H-C3.1, .2, .3, .5 and P(rejection) for H4b and H4a, under the graph of 6.5.

| Hypothesis | K = 12 opt / pess | K = 16 opt / pess | K = 20 opt / pess |
|---|---|---|---|
| H-C3.1 VPR(A1) > 0.05 | 0.996 / 0.96 | 1.00 / 1.00 | 1.00 / 1.00 |
| H-C3.2 VPR(A13) > 0.05 | 1.00 / 0.94 | 1.00 / 0.99 | 1.00 / 1.00 |
| H-C3.3 DFR > 1 % | 0.67 / 0.33 | 0.84 / 0.48 | 0.89 / 0.58 |
| H-C3.4b regret < 2 % | 0.63 / 0.34 | 0.77 / 0.47 | 0.88 / 0.59 |
| H-C3.4a regret < 1 % (child) | 0.13 / 0.008 | 0.18 / 0.009 | 0.22 / 0.009 |
| H-C3.5 NG > 1 per 100 rows | 0.58 / 0.18 | 0.75 / 0.25 | 0.82 / 0.32 |

Source: PJ power.results (keys optimistic_K12 to pessimistic_K20). Scenarios: optimistic = the seen values; pessimistic = VPR x 0.5, DFR x 0.6 (in H-C3.3 and in the reversal part of NG, extra errors unchanged), regret + 0.003 plus extra per-table noise with SD 0.0085 (the median single-seed regret SD, PJ noise.summary). The pessimistic rows are not estimates; they show how fast power moves. The 1 % rung is not realistically reachable (at most 0.22 even optimistically); the 2 % rung is the confirmatory result to expect. The H-C3.4b figure at K = 16 (0.77) is lower than v1's 0.82 because the local Holm level and the graph now apply. Products of marginal powers are not used; joint probabilities come from the same simulated draws (Section 3).

### 6.13 Limits of the claims

1. Population: rule-drawn, signable, binary-classification or regression tables from TabArena v0.1, CC18 and CTR23 with at most 100 features and at least 500 rows, after the exclusions of 5.1. Selection by signability remains and is stated; the hand selection is gone.
2. TabICLv2 claims hold at `n_estimators = 2`, matched to TabPFN-3.5, and not for its default configuration.
3. Split seed 0 only. Seeds reshuffle the same rows and are not replicates (methods.tex, Design of the audit); the single seed adds per-table noise (6.4) and limits robustness; the paper says so.
4. DFR and NG hold at the frozen grid (G = 21 plus own value), tolerance 1e-3 and the frozen cut; they count decision reversals and decision errors, not costs.
5. Regret words describe the median table, not every table.
6. C-3 results are confirmatory for C-3 only and do not re-read the main family.

### 6.14 Sign-off record

- statistician: v1 FIX-THEN-SIGN (`STAT_CHECK_CONF_PLAN_S36.md`); v2 re-check PENDING. Items for the re-check: the graph and its self-test; NG definition and the delta; the cut identity; the pessimistic scenarios; the K-floor wording.
- red-team: PENDING.
- PG10 deciders on Section 2: E1 PENDING, E2 PENDING, Codex PENDING. If any decider rejects Section 2, D0054's fallback applies: H4a takes the slot alone (1 % primary) and 2 % becomes a descriptive bound with no verdict word; the card is then re-issued before the freeze.

## 7. Freeze manifest and order of operations

Tool facts (read from `tools/freeze_c02.py`): `--amend LABEL` writes `research/revamp/decisions/C02_FREEZE_<LABEL>.md5` and refuses to overwrite an existing label; `--add` admits files outside the base list; `--files` takes paths; `--reason` and `--who` go into the header; `--verify` checks the base list and then every amendment list in name order. Because one label is written once, each freeze step below uses its own label (C3a to C3d), which sort after AM17 in name order. Command form:

`python -I tools/freeze_c02.py --amend <LABEL> --add --files <paths> --reason "<text>" --who <session>`

Files already in the base list and unchanged (`analysis/revamp/main/constants.py`, `main_config.json`, `stats_exact.py`, the frozen endpoint and loader modules) are covered by `--verify` and are not re-listed.

| Step | Action | By | Files hashed (label) |
|---|---|---|---|
| 0 | Section 2 accepted by E1, E2, Codex; statistician and red-team sign this card (fixes applied as dated revisions before step 7) | controller | none |
| 1 | Eligibility list written from metadata; draw script and test written | data-steward; lab-engineer | none yet |
| 2 | Hash the eligibility list and draw code | controller | C3a: `research/revamp/c3/C3_ELIGIBILITY.csv`, `analysis/revamp/c3/c3_draw.py`, `analysis/revamp/c3/tests/test_c3_draw.py` |
| 3 | External timestamp T0: Zenodo deposit of the list, its md5 and `C02_FREEZE_C3a.md5` | owner | none |
| 4 | Compute R* (first drand round at least 60 min after T0), write it to the log; after R* is published, run the draw once | lab-engineer | C3b: `research/revamp/c3/C3_DRAW_LOG.json` |
| 5 | Sign validation in rank order, rejection log | two validators | none yet |
| 6 | Freeze the sign file | controller | C3c: `research/revamp/c3/C3_SIGNS.csv` (with passages and any documented cuts), `research/revamp/c3/C3_REJECTIONS.csv`, `research/revamp/c3/C3_SIGN_PROTOCOL.md` |
| 7 | Freeze the card and the analysis | controller | C3d: `research/revamp/design/CONF_PLAN_v2.md` (or its signed successor), `analysis/revamp/c3/c3_constants.py`, `analysis/revamp/c3/run_c3.py`, `analysis/revamp/c3/analyze_c3.py`, `analysis/revamp/c3/tests/test_analyze_c3.py` (graph cases), `analysis/revamp/c3_power_v2.py`, `runs/C3-plan/power_v2.json`, `requirements.lock`; Zenodo new version of the card (second external timestamp) |
| 8 | Dry run on `StubTFM` and negative controls; record output | lab-engineer | C3e: dry-run output file under `runs/C3-dryrun/` |
| 9 | `--verify` = 0 mismatches; owner GPU approval; GPU run in rank order | lab-engineer | none (outputs under `runs/C3-main/`) |

`am15_flips.py`, `run_am15_rule.py` and `analyze_am15_rule.py` are already hashed in `C02_FREEZE_AM15.md5` and are imported, not copied. File names under `analysis/revamp/c3/` and `research/revamp/c3/` are PROPOSAL; whatever names are used must be the ones listed at hashing.

## 8. Open items for the owner

1. GPU approval. About 15.2 GPU-h at 16 tables (11.4 at 12, 19.0 at 20), ceiling 20 GPU-h, plus about 6.5 CPU-h; one GPU job at a time, the AM-17 launcher pattern, laptop open and on power, keep-awake. Without the GPU, C-3 cannot run and cannot move PG10.
2. Pool size against the target. After the data-steward counts the binary-plus-regression pool (metadata only), if the count is below 64 (16 at a 25 % yield), choose before step 2 of Section 7: (a) accept a likely K between 7 and 15 (power falls to the K = 12 column or below), or (b) add a further suite to the eligibility rules, such as the Grinsztajn benchmark files (`DATA_LANDSCAPE.md` DS-06, small files only, deduplicated by source). Either choice is outcome-free because only metadata has been seen.
3. Zenodo deposits for the two external timestamps (steps 3 and 7); these need the owner's account.
4. Decider acceptance of Section 2 before the freeze; the fallback is in 6.14.
5. Seed 0 only for W3. Three seeds would remove the single-seed noise in regret (median SD 0.0085) at about +19.5 GPU-h (EST: 2 extra seeds x 16 tables x (0.39 + 0.22) h, v1 per-unit costs). Not recommended within the 20 GPU-h ceiling.
6. Sign validation by two model validators (one Codex), or name a human check for the first five accepted tables.
7. W5 (multi-feature repairs, E1 route (c)) stays out of C-3.

## Appendix A. Stored-file arithmetic

Script: `analysis/revamp/c3_power_v2.py`, run with `.venv-am17/Scripts/python.exe` on 2026-12-10; output PJ (blocks noise, extract, power); log `runs/C3-plan/power_v2.log`. CPU only; run times were not recorded.

Order of decisions: the H-C3.5 threshold delta = 0.01 and the SEPI were fixed in the script header before the extract stage was first run.

Noise block (11 tier-A tables x 3 seeds of `runs/C02-am15-rule/results/*__s*.json`, pooled as `analyze_am15_rule._series_for_unit`): median over tables of the seed SD of log L(A2) 0.018; of log L(G) 0.016; of log(L_A2 / L_G) 0.0094 (above log 1.01 on 5 of 11 tables); median fold SD of log(L_A2 / L_G) 0.042; median absolute mean log(L_A2 / L_G) 0.043 (above log 1.02 on 8 of 11); median single-seed regret SD 0.0085. The per-table pooled log(L_A2 / L_A1) in these reruns has median 0.0024; the paper's price (1.0 %, results.tex l.132) is the frozen estimate and is the one cited.

Extract block (13 tier-A tables, curves of `runs/C02-am11-overlay`): the recomputed three-seed DFR equals `flips.json` A1.dfr on all 13 tables. Seed-0 values over 13 tables: VPR(A1) HL 0.316 [0.227, 0.404]; DFR HL 0.032 [0.015, 0.057], 10 of 13 above 0.01; extra errors of the single-feature repair HL 0.0018 [0.0000, 0.0058]; NG HL 0.028 [0.013, 0.052], 10 of 13 above 0.01 (exact 95 % HL intervals, `stats_exact.hl_interval`). Median seed SD of table DFR 0.008. These are planning values from outcome-seen tables and are not citable as findings.

Power block: smoothed bootstrap (Gaussian noise with SD 0.3 times the sample SD; VPR and DFR clipped at 0); tables drawn jointly over the 13 for VPR(A1), VPR(A13) (`runs/C02-am17/am17.json` estimands.G1.per_table, `n_estimators` 8), DFR and NG; regret drawn from the 9 AM-15B values (`runs/C02-am15-rule/analysis.json` per_table) independently; exact one-sided signed-rank p by subset-sum DP on doubled midranks (exact with ties); the graph of 6.5; SUPPORT adds the share rule; 2,000 draws per cell, seed 20261210.

Limits: the resample population is the seen, hand-selected tier-A set (signability, few tables); the optimistic regret uses three-seed values while C-3 uses one seed (the pessimistic row adds single-seed noise); VPR(A13) priors are at `n_estimators` 8, not 2; extra errors are computed on probe rows of the stored curves, which is how C-3 computes them.

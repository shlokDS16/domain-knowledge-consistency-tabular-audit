# C-3 is a registered extension that tests the audit, its decision reversals and the selection rule on drawn, unseen tables (plan and preregistration card v3, PRP4-S36, hypothesis-designer, 2026-12-10)

Status: FREEZE CANDIDATE. Not frozen, not signed, nothing run. v3 replaces `research/revamp/design/CONF_PLAN_v2.md` (kept unchanged, as is v1 `CONF_PLAN_S36_DRAFT.md`). Section 2 is CHANGED and needs re-acceptance by E1, E2 and Codex (Section 2.6). The only computation was stored-file arithmetic on CPU: `analysis/revamp/c3_power_v3.py` (stages `s5` and `power`, run with `.venv-am17/Scripts/python.exe` on 2026-12-10, 54 s for `power`), output `runs/C3-plan/power_v3.json` (abbreviated P3), log `runs/C3-plan/power_v3.log`. No model was fitted and no GPU was used. `runs/C3-plan/power_v2.json` (P2) was read, not written.

Tags: every number carries a source (file and field) or the word PROPOSAL. EST marks arithmetic on cited inputs. Paths are relative to the project root. Engine: opus (designer); Python on CPU for the arithmetic.

Sign-offs needed before the freeze (Section 6.14): statistician re-check of v3, red-team re-check of v3, re-acceptance of Section 2 and of the changed routes by E1, E2 and Codex.

## 0. The summary states the family, the pool, the expected K and the power

- Population: the 51-table final eligibility list (37 binary, 14 regression), rules verbatim in Section 5.1, file `research/revamp/design/c3_eligibility_final.csv` (md5 `f7611a11ca3de1e5254b44902c8e0f79`, SHA-256 `e963616f577c94372ad0c26640edb7fdb1395cf511a8c7defd7c2595bcbde25f`, computed 2026-12-10). All 51 are examined in the drawn rank order; every table that passes sign validation is accepted, up to a cap of 20; there is no K target and no stop on K.
- Family: k = 4 primaries, graphical Holm (Bretz et al. 2009), alpha 0.05: H-C3.1 (TabPFN-3.5 violation), H-C3.2 (TabICLv2 violation at matched `n_estimators = 2`), H-C3.3 (wrong-way decision reversals above 1 % of probe rows at the reference cut), H-C3.4b (rule regret below 2 %). Two children with weight 0, tested only after H-C3.4b is rejected: H-C3.4a (regret below 1 %) and H-C3.4c (the rule beats both fixed actions, intersection-union). H-C3.5 of v2 is withdrawn from the family and becomes estimation only (Section 6.8, reasons in 6.5.3).
- Expected K = min(Binomial(51, yield), 20): 12.7 (SD 3.1) at a 25 % yield; 7.7 (SD 2.6) at 15 % (P3 power.k_distribution). P(K < 7, estimation only) 0.016 and 0.34; P(K >= 12, needed by E1 and E2) 0.65 and 0.07.
- Power averaged over K, "opt" = optimistic effects at a 25 % yield, "pess" = pessimistic effects at a 15 % yield (P3 power.expected_over_K): H-C3.1 0.97 / 0.54; H-C3.2 0.97 / 0.51; H-C3.3 0.73 / 0.17; H-C3.4b 0.69 / 0.19; H-C3.4a 0.10 / 0.003; H-C3.4c 0.00 / 0.00. Binding decider routes: E1 0.42 / 0.016; E2 0.16 / 0.004; Codex 0.69 / 0.17 (Section 3).
- Compute (EST from v2 Section 5.2 per-unit costs, 0.95 GPU-h per table): about 12 GPU-h at the expected K of 12.7, at most 19.0 GPU-h at the cap of 20. GPU not yet approved.
- Main risks: (1) at a 15 % yield C-3 has a one-in-three chance of being estimation only; (2) E2's binding route needs the grid-invariant S5 at or above 0.5 % with a positive lower bound, which the seen tables do not show (S5 HL 0.0030 [0, 0.0165] on 13 seen tables, P3 extract_s5.summary), so E2's route is reachable but improbable; (3) on the seen tables the rule does not beat always using A2 (Section 6.5.2), so H-C3.4c, and with it any sentence recommending the rule, is expected to fail.

## 1. The changes from v2 answer every review item

The full item-by-item list is the Resolution table (Section 9). In short:

| Source | Change in v3 | Where |
|---|---|---|
| Controller decision 1 | Pool = 51-table final list; examine all 51; cap 20; no K stop; K < 7 estimation only; power over the K distribution | 5.1, 6.10, 6.12 |
| Controller decision 2; RT 1, 8, 9, 10; stat F5 | Everything that defines a decision is hashed (SHA-256) and OpenTimestamps-stamped before the drand round is published; absolute future round; one deposit, one round, no re-draw | 6.10, 7 |
| Controller decision 3; RT 3; stat F1 | H-C3.5 withdrawn from the family (k = 4); the honest independent quantity (S6, change in decision errors at the realised value) is estimation only | 6.4, 6.5.3, 6.8 |
| Controller decision 4; E2 Q1 | H-C3.4c (rule versus both fixed actions) registered as a child in the graph; it gates every sentence that recommends the rule; S5 >= 0.5 % with a positive bound is part of E2's route | 6.5, 3, 8 |
| Controller decisions 5, 6; E1 Q1; Codex Q3 | Reporting rules section | 8 |
| Controller decision 7; RT 13 | Section 2 rewritten around what `C02_HELDOUT_PLAN.md` l.166 says; marked CHANGED | 2 |
| Controller decision 8; RT 4 | Cut rule stated verbatim as a rule set; chronology disclosed; "reference cut", not "real threshold" | 6.2 |
| Controller decision 9 | Route map = binding YES routes quoted from the acceptance files | 3 |
| Controller decision 10 | Freeze manifest with the real `tools/freeze_c02.py` CLI, one label per step | 7 |

## 2. The 2 % bar is a registered convention with a disclosed chronology (CHANGED - needs decider re-acceptance)

This section is standalone. It replaces v2 Section 2.

### 2.1 What the bar is for

H-C3.4 asks whether a practitioner who lets inner validation choose between the repaired foundation model (A2) and a native monotone tree loses a material amount of loss against the better of the two fixed choices on the typical unseen table. No user, cost matrix or operating context is attached to the tables, so any bar is a convention; this section says which convention and why, and what it does not show.

### 2.2 The bar moved from 1 % to 2 % after a power simulation, and the paper says so

1. The 1 % bar of AM-15B was carried over from the frozen plan's exploratory E3 harm definition ("relative loss rise of A2 over A1 ... > 1%", `research/revamp/topic/C02_HELDOUT_PLAN.md` l.142) through `research/revamp/design/AM15_RULE_PROPOSAL.md` l.21-22, which listed 2 % and 0.5 % as sensitivities. No use case was attached.
2. The owner moved the confirmatory bar to 2 % on 2026-12-10 (D0054, 09:45) after the v1 simulation showed power of about 0.19 at 1 % against 0.82 at 2 % (`CONF_PLAN_S36_DRAFT.md` Section 2.4). The choice was informed by power and by seen AM-15B outcomes; it was made before any C-3 table was drawn or opened.
3. The paper states this chronology in its methods and in its limitations (Reporting rule R12).

### 2.3 What the frozen price vocabulary of l.166 says, read correctly

`C02_HELDOUT_PLAN.md` l.166 (frozen 2026-11-19) sets verdict words for the price of repair, Pi of A2, an estimation-only quantity: "within +1%" if the upper bound is at most 1 %, "above +2%" if the lower bound exceeds 2 %, "else between". Three consequences, each a correction of v2:

- The line is about the price of a repair, not about the regret of a selection rule. Using it for regret is an analogy.
- The vocabulary has no word "not material". An upper bound of 1.9 % reads "between" in it, not "not material". v2's sentence "Two per cent is therefore the line above which the project already called a loss cost material" overstated the line: the project called a price whose lower bound exceeds 2 % "above +2%", and said nothing about costs below 2 %.
- The clause "The 1% line must not sit below the seed noise floor" in l.166 concerns the 1 % line of the price verdict and asks for the seed SD to be printed beside the verdict when it exceeds 0.5 %. It does not set or reject a bar for regret. v2 ground 2 used it as if it did.

What l.166 does support: before any held-out number, the project used 1 % and 2 % as the two lines of its loss-price vocabulary. The 2 % regret bar borrows the upper line by analogy.

### 2.4 Seen-data context, not justification

These numbers come from the outcome-seen AM-15B runs. They describe the setting; they do not justify the bar.
- Split noise: over 11 tier-A tables the seed SD of log(L_A2 / L_G) has median 0.0094 and exceeds log 1.01 on 5 of 11 tables (P2 noise.summary). C-3 uses one seed, and the single-seed regret SD (median 0.0085, P2 noise.summary.regret_seed_sd) applies at either bar; the noise argues for more seeds as much as for a higher bar.
- Stake: the two actions differ by a median 4.3 % in loss per table (P2 noise.summary.stake_abs_logratio_A2_G). Regret (distance from the better action) and stake (gap between actions) are on different scales; v2's "recovers more than half of the typical stake" is withdrawn.
- Repair price: the frozen estimate is 1.0 % (`paper/c02_kbs/sections/results.tex` l.132).

### 2.5 The reading of each result

- "Below 2 %" (H-C3.4b rejected and class BELOW 2 %, Section 6.6): on the typical unseen table (the Hodges-Lehmann pseudo-median) the rule costs less than the line the project's price vocabulary used for "above +2%". By the convention registered here (D0054) this is called "not material, not shown negligible". It does not mean "within +1%" and it does not show that the rule beats a fixed action (H-C3.4c does that).
- "Below 1 %" (H-C3.4a also rejected): the stricter reading, matching the vocabulary's "within +1%" line.
- A decider whose bar is 1 % reads a result at 2 % alone as "not material by the registered convention, not shown negligible".
- The 2 % is described in the paper as "a conventional equivalence margin taken by analogy from the project's prior price vocabulary", never as a use-derived threshold.

### 2.6 What changed in Section 2, for re-acceptance

| # | v2 text | v3 text | Effect on acceptance |
|---|---|---|---|
| 1 | Ground 1: "Two per cent is therefore the line above which the project already called a loss cost material" | 2.3: l.166 is a price vocabulary with no "not material" word; the 2 % is borrowed by analogy | Material. Codex accepted the bar as "use-grounded rather than a choice justified only by power"; v3 says it is a convention chosen with power known. E1 already read ground 1 as "an analogy, not a use case"; E2 accepted it "as a convention". |
| 2 | Ground 2 cited l.166's noise-floor clause against a 1 % regret bar | Clause read correctly (price verdict only); noise moved to context | Material for any decider who relied on ground 2 |
| 3 | Ground 3: "recovers more than half of the typical stake" | Withdrawn (scale mismatch); stake kept as context | Minor |
| 4 | No chronology | 2.2: the bar moved after a power simulation, dates given, disclosed in the paper | New disclosure (RT 13 conditions i, iv, v) |
| 5 | Reading: "not material in the frozen vocabulary" | "not material, not shown negligible" kept verbatim as E1 asked; "in the frozen vocabulary" replaced by "by the convention registered here (D0054)" | E1 asked for the last paragraph verbatim; the words E1 named are kept; the qualifier that RT 13 showed false is replaced |
| 6 | Class BELOW 2 % = H4b rejected | BELOW 2 % also needs at most 40 % of tables above 2 % (RT 5) | Stricter; the simulation shows no change in probability to three decimals (P3: H4b_rej equals H4_BELOW_2_or_1 in every cell) |

Also for re-acceptance (outside Section 2, but inside the deciders' routes): H-C3.5 is no longer a hypothesis, so E2's disjunct "H-C3.5 SUPPORT" is void and E2's route reduces to "H-C3.4 BELOW 2 % or BELOW 1 %" (Section 3); H-C3.4c is added; the cut is relabelled a reference cut (6.2). If a decider rejects the new Section 2, D0054's fallback applies: H-C3.4a takes the H-C3.4b slot alone (1 % primary), 2 % becomes a descriptive bound with no verdict word, and the card is re-issued before the freeze.

## 3. Each decider's binding YES route is quoted with its probability at the expected K

Routes are quoted verbatim from the acceptance files. Probabilities are P3 power.expected_over_K: "opt" = optimistic effects, 25 % yield; "pess" = pessimistic effects, 15 % yield; the two off-diagonal cells are in brackets (optimistic at 15 %; pessimistic at 25 %). They are priors from outcome-seen tables, not expectations, and are never printed as expectations in the paper (R11). Monte Carlo SE about 0.011 per fixed-K cell.

| Decider | Binding YES route, quoted | How v3 evaluates it | P opt / pess [opt-15 ; pess-25] |
|---|---|---|---|
| E1 (`C3_ACCEPT_E1.md` Q2) | "I will vote YES on PG10 if all hold: 1. At least 12 tables accepted and usable for H-C3.4 (7 is evaluable but I will not vote YES on 7 to 11). 2. H-C3.4 class is BELOW 2 % or BELOW 1 % (H4b rejected). 3. H-C3.3 class is SUPPORT (decision reversals above 1 % of rows at the frozen cut, my SEPI route). 4. H-C3.2 class is SUPPORT at `n_estimators = 2` for both models. H-C3.1 must not be REFUTE." | K >= 12 and H-C3.4 in {BELOW 2 %, BELOW 1 %} and H-C3.3 SUPPORT and H-C3.2 SUPPORT and H-C3.1 not REFUTE | 0.42 / 0.016 [0.040 ; 0.18] |
| E2 (`C3_ACCEPT_E2.md` Q2) | "I vote YES on PG10 if and only if all of the following hold from 6.6: - H-C3.1 SUPPORT and H-C3.2 SUPPORT, on at least 12 usable tables; - H-C3.3 SUPPORT, and the grid-invariant S5 end-to-end share (6.4) has a point estimate of at least 0.5 % of probe rows with a positive one-sided 95 % HL lower bound; - at least one of: H-C3.5 SUPPORT, or H-C3.4 class BELOW 2 % or BELOW 1 %." | K >= 12 and H-C3.1, H-C3.2, H-C3.3 SUPPORT and S5 HL >= 0.005 with one-sided 95 % HL lower bound > 0 and H-C3.4 in {BELOW 2 %, BELOW 1 %}. The H-C3.5 disjunct is void in v3 (H-C3.5 withdrawn); E2 to confirm | 0.16 / 0.004 [0.017 ; 0.035] |
| Codex (`C3_ACCEPT_CODEX.md` Q2) | "Binding pre-commitment: if Section 2 is accepted before freeze, I will vote **YES on PG10** if H-C3.1 is SUPPORT and H-C3.4b is rejected, yielding the Section 6.6 class **BELOW 2%**." | H-C3.1 SUPPORT and H-C3.4 in {BELOW 2 %, BELOW 1 %}; conditional on re-acceptance of the changed Section 2 | 0.69 / 0.17 [0.33 ; 0.42] |
| All three | joint, same draws | | 0.16 / 0.004 |
| At least one | union | | 0.69 / 0.17 |

Reading. The route conditions that bind are, in order: the S5 condition for E2 (alone 0.34 / 0.10, P3 expected_over_K.S5_E2_cond), K >= 12 for E1 and E2 (0.65 at 25 %, 0.07 at 15 %), and H-C3.4b for all three. H-C3.2 is no longer offered as E2's route (E2 rejected that reading). At fixed K = 12 the routes are E1 0.51 / 0.19, E2 0.21 / 0.05, Codex 0.68 / 0.40 (optimistic / pessimistic effects, P3 fixed_K). All three deciders' routes remain reachable; E2's is improbable on the seen priors, and the plan says so before the draw.

## 4. C-3 is a registered extension and a second confirmatory family

Statement for the paper (statistician v1 Section 6, seven conditions; Codex Q3):

1. Dates in order: main freeze 2026-11-19 10:47 IST (`research/revamp/decisions/C02_FREEZE.md`); main run from 2026-11-19 (`runs/C02-main/run_meta_20261119_173509.json`); exploratory amendments AM-15 (2026-12-08 15:46 IST), AM-16 (2026-12-09 12:07 IST), AM-17 (2026-12-09 16:40 IST) (first lines of `C02_FREEZE_AM15.md5`, `_AM16.md5`, `_AM17.md5`); PG10 votes S28 to S36; owner decision D0054 2026-12-10 09:45; v2 and v3 written 2026-12-10; C-3 commitment, OpenTimestamps attestation, drand round, draw and run: dates recorded in the files of Section 7.
2. What was known at registration: the main family's verdicts (H1 SUPPORT, H1c, H2b INCONCLUSIVE); the AM-15 decision-flip rate on 13 tables (`runs/C02-am15-flips/flips.json` A1_intervals.dfr); the AM-15B regret on 9 tables (`runs/C02-am15-rule/analysis.json` primary) and the rule-versus-fixed-action contrasts on the same 9 (same file, secondary); the AM-17 TabICLv2 audit (`runs/C02-am17/am17.json` G1); the repair price (results.tex l.132); and the designer's planning extractions on the seen tables (P2 block extract; P3 block extract_s5). The planning extractions are tagged "planning only, not citable" and are referred to by file, not quoted as findings (RT 17). The bars (0.05, 0.01, log 1.02, log 1.01), the rule R, the reference cut and the K rules were all fixed with this knowledge. All power figures are outcome-seen priors.
3. Error control: C-3 controls the familywise error rate at 0.05 within its own family (H-C3.1, H-C3.2, H-C3.3, H-C3.4b and the children H-C3.4a, H-C3.4c). The main family controls its own at 0.05. There is no correction across the two; the union bound across both families is 0.10. This sentence goes wherever C-3 results are summarised (Reporting rule R2).
4. No table is reused: every OpenML id the project has used, and every same-source copy of one, is excluded by script (Section 5.1, steps S1 and S2).
5. "Registered" is used only for items covered by the SHA-256 commitment stamped with OpenTimestamps before the drand round (Section 7); a deviation is a dated amendment that voids "registered" for the affected item.
6. The main study's verdicts are not re-read through C-3. H-C3.1 replicates H1 on new tables; it does not revise H1.
7. Class-D and class-B strata, the task split and the feature-count split are descriptive only.

Constants: the frozen `analysis/revamp/main/constants.py` keeps `HOLM_K = 3` and is not edited. C-3 reads `analysis/revamp/c3/c3_constants.py` (PROPOSAL, written by the lab-engineer, in the C3a bundle): `HOLM_K_C3 = 4`, the graph weights and transition matrix of 6.5, `ALPHA_C3 = 0.05`, `VPR_ANCHOR = 0.05`, `SEPI_DFR = 0.01`, `BAR_4B = log(1.02)`, `BAR_4A = log(1.01)`, `BAR_4C = 0.0`, `S5_REPORT_BAR = 0.005`, `SHARE_SUPPORT = 0.60`, `SHARE_REFUTE = 0.40`, `K_MIN_EVAL = 7`, `K_CAP = 20`, `POOL_N = 51`, `GPU_CEILING_H = 20`, `DRAND_ROUND = <R*>`. The analysis calls `stats_exact.family_attainable(m, k=HOLM_K_C3)` explicitly.

## 5. The work items and compute follow the 51-table pool

### 5.1 W0: the eligibility population is the 51-table final list (rules verbatim from `c3_eligibility_final.md`)

The population is fixed by the file `research/revamp/design/c3_eligibility_final.csv` (rows with an empty `removal_reason`; 51 rows: 37 binary, 14 regression), produced by `python -I analysis/revamp/c3_build_eligibility.py --c3-final` from OpenML metadata only (caches `c3_openml_cache.json`, `c3_openml_cache_v2_extra.json`, `c3_openml_cache_final_extra.json`). The rules below are quoted from `c3_eligibility_final.md` l.11-28 and are frozen with it:

> **Red-team rule (REDTEAM_C3_v2.md finding 2, exact wording):** "any OpenML id present in `data/manifest.jsonl`, in any `runs/*/config.json` or `contexts_index.csv`, or in any earlier project ledger", executed by script at list-writing time and listed in the removal column (`previously_used_by_project`). Extended by the controller to every same-source or alias duplicate of such an id (name, non-empty original_data_url, explicit alias), whatever the role. Implementation reads: manifest `openml_id`; dataset-id lists in `runs/*/config*.json`; `dataset_id` in `runs/*/contexts_index.csv`; runs file names (`<id>__...`, `dataset_<id>`). Ledgers were not scanned (not in the controller brief; the manifest and runs already cover every id found by the red-team).
>
> Controller rules: (1) exclude OpenML 531 and any table whose OpenML description flags ethical-use concerns (regex below); (2) exclude tables whose licence is missing, NA or unknown; keep public, CC (incl. NC/SA), GPL, MIT, DbCL; no data are redistributed, only ids and derived results; (3) rule A1 (suites 271 and 269; preference TabArena > CC18/CTR23 > AMLB > lowest id; binary + regression); (4) near-source clusters: keep the table first in precedence order, drop the rest, logged.
>
> Near-source test (S6) and used-id same-source test (S2): equal normalised name, or equal non-empty original_data_url unless the URL is in GENERIC_URLS (index pages covering unrelated tables), or an explicit alias (NEAR_ALIAS, ALIAS) or both in HOUSING_FAMILY. S6 is greedy in precedence order and not transitive: a dropped table drops nothing.

with the constants `EXCLUDE_IDS_ETHICS`, `ETHICS_RE = r"ethic|racis[mt]|\bmoral"`, `LICENCE_UNKNOWN`, `GENERIC_URLS`, `NEAR_ALIAS`, `HOUSING_FAMILY` as listed in `c3_eligibility_final.md` l.15-26 and in the script, and the v1/v2 rules it builds on (OpenML task in TabArena v0.1, OpenML-CC18 or OpenML-CTR23, extended by AMLB suites 271 and 269 under rule A1; binary classification or regression; at most 100 features; at least 500 rows; not a study or development table or a same-source copy of one). Step counts (l.32-40): 107 to 75 (scope) to 60 (previously used, 15 removed) to 55 (same source as a used id, 5) to 54 (OpenML 531) to 54 (ethics regex, 0) to 53 (licence unknown, 1) to 51 (near-source cluster, 2).

Rulings recorded here so no ruling is left for after the draw (RT 11): no licence filter beyond rule (2); a data deposit, if any, excludes 44987 (non-commercial), 41540 (GPL-1) and 46930 (CC BY-SA); multi-class tables carry `scope:multiclass` in the removal column; the data-steward built the list and the controller wrote the rules; 574 and 42705 stay because their shared URLs are generic index pages (GENERIC_URLS). Breast-w (OpenML 15) stays under these rules although it comes from the same Wisconsin breast-cancer repository family as the study table wdbc; the paper states the overlap (open item 4). Any change to the list after this card is signed is a re-issue of the list before C3a, never after.

Large tables (42728 with 10 M rows, 42732 with 2.2 M) need no special rule: the frozen loader caps every table at 3,000 rows by a fixed-seed uniform subsample after de-duplication (`data_loader.py` l.120-123). Raw download size is bounded by the accepted tables only (at most 20), EST well under the 5 GB line except if 42728 is accepted (the raw file is about 0.8 GB, `c3_eligibility_final.md` l.42).

### 5.2 W1 to W4: the runs repeat v2 with A2 and the trees on all signed features

- W1: TabPFN-3.5 pinned, `n_estimators = 2` (`analysis/revamp/main/models.py` l.112), frozen audit grid (21 in-support quantiles plus the own value), tolerance 1e-3, 200 probe rows per outer fold, 5 outer folds, split seed 0, 3,000-row cap. The jitter-floor pass of the frozen executor (`executors.py` l.555-587) writes each table's `floors/<id>.json` in W1, before any curve is read; nobody sets a floor by hand (RT 7e).
- W2: CPU post-processing of the W1 curves: DFR, S5, S6, reversals removed, slope-disagreement share.
- W3: the frozen rule R of AM-15B (`AM15_RULE_PROPOSAL.md`, md5 in `C02_FREEZE_AM15.md5`); A2 is the frozen joint A2 arm of the main study, repairing every signed feature of the table (at most four); A4, A6, A17 are constrained on every signed feature; 16 configurations per outer fold; seed 0 only. (Designer's reading of the main study; the lab-engineer confirms it against `executors.py` before C3a and states it in `run_c3.py`; RT 7c.) `run_c3.py` also stores the outer-fold predictions of A1 and A2 so that S6j (6.4) can be computed.
- W4: TabICLv2 pinned, `n_estimators = 2` (`models.py` l.120); one timing unit first.
- Negative controls (pipeline checks, no verdict; RT 14): exact pass condition, native monotone arms A4, A6, A17 give VPR exactly 0 on every signed feature. A failure drops the affected table from every test by rule and is listed; no amendment, no sign flip, no tolerance change. The flipped-sign audit of the native arms is descriptive and never halts the run.

| Quantity (EST, v2 Section 5.2 per-unit costs) | K = 7 | K = 12.7 (expected at 25 %) | K = 20 (cap) |
|---|---|---|---|
| GPU-h (W1 + W4 + W3 A2 pass, 0.95 per table) | 6.7 | 12.1 | 19.0 |
| CPU-h on 24 cores (W3 trees plus post-processing, about 0.41 per table) | 2.9 | 5.2 | 8.2 |

Sign validation (Section 6.10) costs 102 validator calls (51 tables x 2 validators) and one source fetch per cited passage; no GPU. Calendar (PROPOSAL): commitment to drand round at least 72 h (Section 6.10), then about 5 to 7 working days.

## 6. The preregistration card C-3 is the part that is frozen

### 6.1 Claim, mechanism and competing explanations

Primary claim: on binary and regression tables drawn by a public random beacon from a fixed list that excludes every table the project used, unconstrained in-context foundation models violate documented feature directions, the violations reverse a measurable share of decisions at a reference cut, and the AM-15 selection rule costs less than a material amount of loss on the typical table.

Mechanism: in-context transformers condition on training rows without a monotonicity prior, so the output along a feature can move against the documented direction; a decision changes only where the output crosses the cut.

Competing explanations and the test or check that addresses each: (a) the first set favoured violations (new draw; H-C3.1, H-C3.2); (b) the pair rate is driven by flat regions (tolerance 1e-3 of range, flat-row and minimum-pair exclusion, frozen); (c) violations rarely cross a decision cut (H-C3.3, with S5 beside); (d) the documented sign is wrong for the data, so a "violation" is a sign error (sign frame rule 6.10 step 6; descriptive slope-disagreement share, 6.8); (e) violation is generic to flexible learners, not to foundation models (A3 LightGBM VPR in the same sentence, R7); (f) the rule worked only on the tables that built it (H-C3.4b); (g) the rule is no better than a constant action (H-C3.4c); (h) repair trades reversals for decision errors (S6, estimation only).

### 6.2 Population, scope and the reference cut

- Population: the tables accepted from the 51-table list by the draw and sign rules of 6.10. Claims extend no further (6.13).
- Unit: the table; one value per table per endpoint; split seed 0.
- Cut rule, verbatim (controller decision 8; RT 4). The decision cut c of a table and outer fold is fixed by these four rules, which name no candidate cut and use no outcome:
  - C1. c is computed from the training labels of that outer fold only; no probe row, test row or model output enters it.
  - C2. No loss matrix and no operating point is assumed, because none is documented for most tables in the pool; c is a reference point, not an operating threshold.
  - C3. c is the base rate of the training target on the scale of the model output: for binary classification the training prevalence of the positive label (the mean of the 0/1 label), used as a cut on the model's predicted probability of the positive label; for regression the training median of the target, used as a cut on the predicted value.
  - C4. A prediction equal to c counts as positive.
  In code this is `am15_flips.threshold_pair(task, y_train_fold)[0]` (`research/revamp/design/am15_staging/am15_flips.py` l.42-51, md5 in `C02_FREEZE_AM15.md5`), whose stored values reproduce `flips.json` A1.dfr on all 13 seen tables (P2 extract.dfr_reproduction_check; P3 extract_s5.dfr_check_against_v2, 0 mismatches).
- Chronology of the cut (RT 4 close i): the base-rate cut entered the project as the AM-15 primary threshold, frozen on 2026-12-08 before the AM-15 flip rates were computed. In the S36 review the statistician listed alternatives and warned that a 75th-percentile regression cut would lower DFR (`STAT_CHECK_CONF_PLAN_S36.md` 4a); v2 kept the AM-15 cut and gave as its reason that the power inputs are then valid. That reason is outcome-informed; this card keeps the cut because rules C1 to C4 fix it without reference to the alternatives, and it discloses that the base-rate cut sits where outputs are dense, so it tends to give more crossings than a tail cut.
- Wording: H-C3.3 counts reversals "at the training base-rate reference cut, a density-central reference point, not an operating threshold". The phrase "real threshold" is not used for this cut anywhere.
- Sensitivity cuts (S2), reported with HL estimates and exact intervals in the main results table beside H-C3.3, no verdict: the second element of `threshold_pair` (0.5 for classification, the training mean for regression); the 75th percentile of the training target for regression; a documented operating cut where the table's source states one (passage and number frozen in the sign file), reported as a co-endpoint on that subset (E2 Q3.1).

### 6.3 Design

Five outer folds, 200 probe rows per fold (`engine.probe_rows(seed*100 + fold, n_test, 200)`), the frozen in-support grid, tolerance 1e-3, the W1 floor file, 3,000-row cap (fixed-seed uniform subsample, `data_loader.py` l.120-123), split seed 0, TFM `random_state` 0, frozen `main_config.json` and `constants.py`. Arms: A1 TabPFN-3.5 and A2 its grid-PAVA repair; A13 TabICLv2; A3 LightGBM unconstrained; A4, A6, A17 native monotone trees, 16 configurations each. Foundation models untuned. Environment `.venv-am17`, lock check not bypassed. Positive label of each binary table: the label fixed by the frame rule of 6.10 step 6 and written to the table metadata before validation.

### 6.4 Endpoints are defined in code terms

- VPR (H-C3.1, H-C3.2): the frozen E1 endpoint (`endpoints.curve_vpr`), pooled over folds per feature; table value = `numpy.median` over the table's signed features (with an even count, the mean of the two middle values; RT 7d).
- DFR (H-C3.3): `am15_flips.flip_counts(x, F, sign, c, 1e-3, floor)`, pooled over folds per feature as flip_rows / rows; table value = `numpy.median` over features. Wording: "DFR (G = 21 grid points plus the own value) is the share of probe rows with at least one wrong-way decision change between adjacent grid points at the reference cut; it is an upper bound on rows with a net wrong-way change and grows with G." SEPI = 1 % of probe rows is a convention (one decision in a hundred), chosen before C-3 outcomes and after seeing the exploratory DFR; it is not a harm threshold.
- S5 (estimation; required companion of H-C3.3, R4; part of E2's route): over the same included rows as DFR, the share of rows whose decision at the highest in-support grid point is on the wrong side of the decision at the lowest grid point in the documented direction, with the end-to-end change beyond the tolerance (sign x (f_high - f_low) < -1e-3 x range). Grid-invariant; a lower bound on rows with a wrong-way net change. Reported with the HL estimate and the exact one-sided 95 % HL lower bound (`hl_interval(x, level = 0.90)` lower end) and the exact two-sided 95 % interval. Implemented in `c3_power_v3.stage_s5` for planning; `analyze_c3.py` uses the same definition.
- S6 (estimation; replaces the NG of v2; stat F1, RT 3): per signed feature f, over included rows whose own value of f is not missing, S6_f = (err_A1 - err_A2f) / rows_own_f, where err counts rows whose decision (output at or above c) disagrees with the truth (label equal to the positive label; for regression y at or above c), A1 output = the curve value at the row's own grid node, A2f output = `repairs.grid_pava_readoff` of that curve at the own node. Rows with a missing own value leave the denominator. Table value = median over features; reported per 100 rows with the exact two-sided 95 % interval. Positive S6 means the single-feature repair reduces decision errors at the realised value. "Reversals removed" (= DFR of A1, since grid PAVA leaves no wrong-way pair) is printed separately; the two are never subtracted from each other.
- S6j (estimation; E2 Q3.3): the same error change for the deployed joint A2 arm against A1 on the outer test rows of W3, at the reference cut, from the stored outer predictions; table value per 100 rows with the exact interval.
- Regret (H-C3.4b, H-C3.4a): as AM-15B (`analyze_am15_rule.py`, `_series_for_unit` and `estimate`), per table log(L_R / L_oracle), oracle = the fixed action with the lower outer loss, seed 0. The located quantity is the Hodges-Lehmann pseudo-median (the location the signed-rank test controls under symmetry; RT 5); "typical table" means the pseudo-median. Two biases: the oracle is picked on the same outer losses (regret biased upward, conservative for "below"); one seed raises per-table noise (median single-seed regret SD 0.0085, P2 noise.summary).
- Rule versus fixed actions (H-C3.4c): per table d_A2 = log(L_R / L_A2) and d_G = log(L_R / L_G), with A2 = always the repaired foundation model and G = always the tree action of AM-15B (the `rule.G` field), pooled over folds as `_series_for_unit`, seed 0.

### 6.5 The hypotheses form one graph with four primaries and two children

#### 6.5.1 Hypotheses

All tests are exact one-sided signed-rank tests over the m tables with a non-zero difference (`stats_exact.signed_rank_exact`; zeros dropped, midranks, exact enumeration, m at most 20 within `ENUM_MAX_M = 22`).

- H-C3.1 (null: median VPR(A1) at most 0.05; alternative greater). The violation rate of documented directions by unconstrained TabPFN-3.5 exceeds 0.05 on the drawn set.
- H-C3.2 (same for VPR(A13)). The violation rate by unconstrained TabICLv2 at `n_estimators = 2` exceeds 0.05 on the same set.
- H-C3.3 (null: median DFR(A1) at most 0.01; greater). Wrong-way decision reversals of TabPFN-3.5 at the reference cut exceed one probe row in a hundred.
- H-C3.4b (null: median regret at least log 1.02; less). The AM-15 rule costs less than 2 % in loss on the typical unseen table.
- H-C3.4a, child (null: median regret at least log 1.01; less). The rule costs less than 1 %.
- H-C3.4c, child (null: median d_A2 at least 0 or median d_G at least 0; alternative: both less than 0). The rule has lower loss than always using A2 and lower loss than always using the tree on the typical table. Intersection-union test (Berger 1982): p_4c = max(p_A2, p_G), each the exact one-sided signed-rank p; valid at any level without adjustment. No margin.

#### 6.5.2 The graph

Graph (Bretz et al. 2009, Algorithm 1), alpha 0.05:

| Node | Initial weight | Outgoing edges |
|---|---|---|
| H1 | 1/4 | 1/3 each to H2, H3, H4b |
| H2 | 1/4 | 1/3 each to H1, H3, H4b |
| H3 | 1/4 | 1/3 each to H1, H2, H4b |
| H4b | 1/4 | 1/2 to H4a, 1/2 to H4c |
| H4a | 0 | 1/2 to H4c; 1/6 each to H1, H2, H3 |
| H4c | 0 | 1/2 to H4a; 1/6 each to H1, H2, H3 |

Procedure: (1) among unrejected nodes with weight above 0, reject any H_j with p_j <= w_j x alpha (several: smallest p_j / w_j first); (2) on rejecting H_j, w_l <- w_l + w_j g_jl for every remaining l, and g_lk <- (g_lk + g_lj g_jk) / (1 - g_lj g_jl) for remaining l not k; (3) repeat. Levels: each primary starts at 0.0125; after one rejection among H1 to H3 the others hold 1/3 (0.0167); after two, 1/2 (0.025); after H1, H2, H3, H4b alone holds 0.05. When H4b is rejected at weight w, H4a and H4c each receive w/2. The children cannot be rejected without H4b (weight 0). Parking: while H4a and H4c are unrejected, the weight H4b passed to them does not return, so a primary ranked last after H4b can be held to 0.025 instead of 0.05 (self-test case 5); the power figures include this (stat F8). FWER under the global null with nested regret bars (p_4a >= p_4b) and an independent p_4c: 0.0478 over 40,000 draws (P3 power.graph_self_test). The six-case self-test lives in `c3_power_v3._self_test` and is copied into `analysis/revamp/c3/tests/test_analyze_c3.py`.

Why H-C3.4c is in the graph and not a free-standing gate: a sentence that recommends the rule is a confirmatory claim and needs error control; a child with weight 0 costs the primaries nothing and costs H4a half of H4b's weight (H4a's optimistic power at K = 12 falls from 0.13 under the v2 graph to 0.10, P2 and P3 fixed_K). On the seen tables the rule did not beat always using A2: HL of log(L_R / L_A2) +0.0055 [-0.0128, 0.0209], 9 tables; against always-tree -0.020 [-0.046, -0.003]; intersection-union p 0.90 (`runs/C02-am15-rule/analysis.json` secondary; P3 power.seen_rule_vs_fixed). Planning power of H-C3.4c is 0.00 in every cell. It is registered because E2 asked for it and because its expected failure is the honest answer to "is the rule worth using".

#### 6.5.3 H-C3.5 is withdrawn from the family and its question becomes estimation only

Decision: demote, family k = 4. Scientific grounds:
1. The v2 quantity NG was DFR minus about 0.002 (extra errors HL 0.0018 [0.0000, 0.0058] on the seen tables, P2 extract), so H-C3.5 repeated H-C3.3 at a bar of about 0.012; it was not an independent test (stat 2.2; RT 3d).
2. The honest independent estimand is S6, the change in decision errors at the realised value. Grid PAVA changes the own-node output only when the own node sits in a violating block, and the decision changes only if that change crosses the cut, so S6 is near zero by construction: on the seen tables S6 HL -0.0018 [-0.0058, 0.0000], negative on 6 of 13 tables, zero on 6, positive on 1 (P3 extract_s5.summary and per_table). A superiority test of S6 above any useful bar has power near zero; a non-inferiority test would need a margin chosen now, after these values were seen, and would then be very likely to pass. Neither test can change our mind at K about 8 to 13.
3. Estimation answers the question without spending alpha: S6 and S6j with exact intervals, "reversals removed" beside, and a reporting rule that bars "decision gain" unless the S6 lower bound is above 0 (R5).
4. The weight freed raises the initial level of H-C3.3 and H-C3.4b from 0.01 to 0.0125; H-C3.4b's optimistic power at K = 16 rises from 0.77 (v2) to 0.81 (P3 fixed_K optimistic_K16).
5. Decider routes stay reachable: E1 allowed H-C3.5 any class; Codex's binding route does not use it; E2's route keeps its other disjunct, H-C3.4 BELOW 2 % or BELOW 1 % (Section 3).
The label H-C3.5 is not reused.

#### 6.5.4 Attainability, ties and intervals

Attainability (stat v1 fix 1a; F3): "A one-sided exact test reaches 0.0125 only with at least 7 non-zero differences (2^-7 = 0.0078; 2^-6 = 0.0156 > 0.0125); the analysis passes k = 4 to the attainability check explicitly. A test with fewer than 7 tables with a non-zero difference from its bar (m after zeros are dropped) is reported NOT EVALUABLE, counts as not rejected, and the family size stays four." The children start at w/2 >= 0.00625 and need m >= 8 to be rejectable at that level (2^-8 = 0.0039; 2^-7 = 0.0078 > 0.00625); with m = 7 they are rejectable only after their level has grown above 0.0078. Minimum one-sided p at m = 7, 12, 16, 20: 0.0078, 2.4e-4, 1.5e-5, 9.5e-7 (P3 power.attainability; `family_attainable(m, k=4)` True from m = 7).

Ties and intervals (stat v1 fix 1b; F4): "Zero differences are dropped and midranks are used; the exact sign-flip enumeration is run. The Holm order is by p-value. The verdict is set by the graph test and the share-of-tables rule." The HL bound printed beside each verdict is the one-sided exact bound at the node's final local level t (`hl_interval(x, level = 1 - 2t)`, lower end for H1, H2, H3, upper end for H4b, H4a and, per contrast, H4c), plus the two-sided 95 % interval as a descriptive. A node whose final weight is 0 (a child when H4b is not rejected) has no bound at its local level; the descriptive two-sided 95 % interval is the only interval printed. "Tested at the same t" for a child reads: tested at the weight it received from H4b when H4b was rejected, plus any weight passed on later. If tie handling makes the test and the bound disagree, the test decides and the disagreement is printed.

### 6.6 The outcome classes are mutually exclusive by construction

Each hypothesis receives exactly one class, assigned in the order listed; the first class whose condition holds is the class. "Usable" tables are those that completed every arm of the test (6.9); m is the count of usable tables with a non-zero difference from the bar.

H-C3.1, H-C3.2, H-C3.3 (bar b = 0.05, 0.05, 0.01; x = VPR(A1), VPR(A13), DFR(A1)):
1. NOT EVALUABLE: m < 7.
2. SUPPORT: the node is rejected by the graph AND more than 60 % of usable tables have x above b.
3. REFUTE (interval rule, outside the error control): HL median of x at most b AND (the exact two-sided 95 % upper bound at most b OR at most 40 % of usable tables have x above b) (stat F2).
4. INCONCLUSIVE: otherwise.

H-C3.4 (one class from H4b and H4a; RT 5):
1. NOT EVALUABLE: m < 7 for the test of log 1.02.
2. BELOW 1 %: H4b and H4a both rejected AND at most 40 % of usable tables have regret above log 1.01.
3. BELOW 2 %: H4b rejected AND at most 40 % of usable tables have regret above log 1.02.
4. NOT SHOWN BELOW 2 %: otherwise. When H4b is rejected but more than 40 % of tables exceed 2 %, the line reads "pseudo-median below 2 %, more than 40 % of tables above 2 %".
Beside, descriptive: the exact one-sided 95 % HL lower bound against log 1.01 and log 1.02; the shares of tables above 1 % and 2 %; the largest regret; the regret of always-A2 and of always-tree with the same estimate, interval and shares, in the same format (no verdict word for them).

H-C3.4c:
1. NOT EVALUABLE: m < 7 for either contrast.
2. BEATS BOTH FIXED ACTIONS: H4c rejected by the graph.
3. NOT SHOWN TO BEAT BOTH FIXED ACTIONS: otherwise; the line names the fixed action with the lower median regret.

### 6.7 The joint result reads by pattern

| Pattern | Reading in the paper |
|---|---|
| H-C3.1, .2, .3 SUPPORT; H-C3.4 BELOW 1 % | Violations of documented directions generalise to drawn tables in both models, reverse decisions above 1 % of probe rows at the reference cut, and the rule's typical cost is shown below 1 %. |
| as above with H-C3.4 BELOW 2 % | Same, with the rule's typical cost not material by the registered convention, not shown negligible (with the share above 2 % and the largest regret, R1). |
| H-C3.4c BEATS BOTH | The rule has lower loss than either fixed action on the typical table; a recommendation of the rule is allowed (R3). |
| H-C3.4c not BEATS BOTH | The rule's cost is bounded or not, as H-C3.4 says, but it was not shown to beat always choosing the better fixed action; no sentence recommends the rule. |
| H-C3.1 SUPPORT, H-C3.3 INCONCLUSIVE or REFUTE | Violations are common but rarely change a decision at the reference cut. |
| H-C3.1 REFUTE | The first-set result did not carry over to drawn tables; reported first; title and abstract narrowed. |
| H-C3.2 REFUTE with H-C3.1 SUPPORT | The violation is specific to TabPFN-3.5 among the two at matched estimators; the exploratory "not specific" sentence is withdrawn. |
| H-C3.4 NOT SHOWN BELOW 2 % | The rule's cost is not bounded on unseen tables; any recommendation based on it is withdrawn. |
| S6 lower bound not above 0 | Repair is not recommended on decision grounds; its decision effect at the realised value is reported with its interval. |
| 7 to 11 accepted tables | All hypotheses are reported with their classes; the paper states that both E1 and E2 pre-committed to PARTLY below 12 tables. |
| Fewer than 7 accepted tables | No class is assigned; C-3 is estimation only (attainability); K and the yield are reported as findings. |
| Any other pattern | Each hypothesis is reported with its own class; no joint statement is made (stat F7). |

### 6.8 Estimation only (no verdict word, exact intervals)

S5 (also a required companion of H-C3.3); S6 and S6j; reversals removed; TabICLv2 minus TabPFN-3.5 VPR (paired HL); S1 pair flip rate PFR; S2 DFR at the sensitivity cuts and at documented cuts; S4 DFR and VPR of LightGBM A3 and the A1 minus A3 HL difference; slope-disagreement share (RT 6 iii: the share of signed features whose unconstrained A1 curve, averaged over included probe rows, changes from the lowest to the highest grid point against the documented sign); price of A2 against A1; class-D and class-B strata; binary against regression split; tables per task and per number of signed features; the yield (accepted / 51) and the metadata profile (n, p, task, suite) of accepted against rejected tables. "Beats", "validates" and "optimal" are banned for estimation-only quantities.

### 6.9 Exclusion rules and table counts

1. A table enters a test only if every arm of that test completed seed 0 (H-C3.1: A1; H-C3.2: A13; H-C3.3 and S5, S6: A1 curves and labels; H-C3.4b, .4a, .4c: A2, A4, A6, A17 with all five folds and the rule fields). Per-test table counts and lists are reported; the list of tables dropped from H-C3.2 is printed beside its verdict (E1 Q3.4).
2. Crash against breach (RT 7f): a crash (process ended without an arm error: driver fault, power loss, interruption) is resumed from the last checkpoint and is never a drop; any NVIDIA driver error stops all GPU work until the owner decides. A breach (the arm raises a memory-cap error, or the same exception on two consecutive attempts) drops the table from the tests that need that arm and is written to the completion file before any analysis.
3. Rows with fewer than five admissible pairs and flat rows (range below 100 times the floor) are excluded as in the frozen endpoint; shares reported.
4. Feasibility rule for binary tables, by script from OpenML metadata before validation (in C3a): a table whose minority class would have fewer than 25 rows after the 3,000-row cap (minority share x min(n, 3,000) < 25) is rejected and logged.
5. No table is dropped after an outcome is seen, except by the blind cost stop of 6.11 or a failed negative control (5.2). Tables are never replaced; the rank order decides.

### 6.10 The draw, the commitment and the sign validation are fixed before the beacon round exists

1. Commitment content (controller decision 2; RT 1). Everything that defines a decision is in one bundle, hashed and stamped before the drand round R* is published: this card as signed; `c3_eligibility_final.csv` and `.md` with the builder script and its caches; `c3_constants.py`; the frame script and its output; the validator runner, prompt file and validator record; the sign-derivation script; the draw script; `run_c3.py`, `analyze_c3.py`, the launcher; all their tests; `c3_power_v3.py` and P3; `requirements.lock`; the commitment file. Exact list and order: Section 7.
2. Hash: SHA-256 of every bundle file (`sha256sum`, Git Bash `/usr/bin/sha256sum`), written to `research/revamp/c3/C3a_BUNDLE.sha256`; the commitment value is the SHA-256 of that manifest. md5 freeze lists (label C3a) are kept as well for `--verify`, but the commitment, the timestamp and the rank key use SHA-256 only (RT 8).
3. Beacon: drand default chain, chain hash `8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce`, period 30 s, genesis 1595431050 (2020-07-22 15:17:30 UTC), round r published at genesis + (r - 1) x 30 s (v2 Section 6.10, checked from this machine on 2026-12-10). The controller re-reads the chain info from `https://api.drand.sh/<chain hash>/info` when writing the commitment and records it.
4. Round choice: R* is an absolute round number written into `research/revamp/c3/C3_COMMITMENT.md` before hashing: the first round whose publication time is at least 72 hours after the time the controller writes the commitment file (R* = ceil((T_write + 259,200 - 1595431050) / 30) + 1). For orientation, the round current at the time of writing this card was about 6,715,306 (EST from the formula). R* never depends on the stamp time or a deposit time (RT 9b).
5. Timestamp (account-free; RT 10): `ots stamp research/revamp/c3/C3a_BUNDLE.sha256` with the OpenTimestamps client (not installed on this machine on 2026-12-10; the lab-engineer installs and pins it and records name and version in the bundle). Before R*'s publication time minus 2 hours, `ots upgrade` and `ots verify` must show a Bitcoin attestation; the block height and block time go to `research/revamp/c3/C3_OTS_RECORD.md`. The attested block time must precede R*'s time by at least 2 hours (block timestamps can drift by about two hours). Independent public copies of the manifest hash and the `.ots` file, made the same day: a public GitHub gist, an Internet Archive "save page now" copy of that gist, and an email to the supervisor and the three deciders. A Zenodo deposit is optional (owner); if made, its system "created" and "published" fields are cited, never the editable publication date, and it must be published before R*'s time.
6. Void rule written in advance: if the attestation is not verified by R*'s time minus 2 hours, the draw with R* is void and exactly one repeat is allowed, with R*' = R* + 2,880 (24 hours later), written now; if that also fails, C-3 is reported as estimation only with an unregistered draw.
7. One deposit, one round, no re-draw (RT 9a): the controller records in the decision ledger, before the bundle is written, "single commitment; any other commitment, stamp or deposit of any variant of the list, card or code voids the draw". There is no second draw under any outcome.
8. Draw execution (RT 9c, iv): after R* is published, `analysis/revamp/c3/c3_draw.py` fetches round R* from `https://api.drand.sh/public/<R*>` and from a second relay named in the commitment file (chosen from the drand project's published relay list after a test fetch), requires identical round, randomness and signature from both, checks that randomness = SHA-256(signature) (drand definition; asserted by the script), and verifies the BLS signature with a pinned verifier if one is pinned in the bundle (name and version recorded); without a pinned verifier the two-relay identity check is the gate and third-party verification remains possible from the recorded signature. A failure to fetch is a logged delay, never a choice of source. The lab-engineer runs the script; Codex runs the same script independently (read-only, output to stdout saved by the controller); the two outputs must match byte for byte, else nothing proceeds and the controller records the defect.
9. Rank key per eligible table: SHA-256 of the string `<SHA-256 hex of c3_eligibility_final.csv bytes>|<R*>|<randomness hex of R*>|<OpenML id>`, ascending over the 51 rows with an empty `removal_reason`. The full ranking and the drand record go to `research/revamp/c3/C3_DRAW_LOG.json`.
10. Frame rule, before validation and by script (RT 6, 7a, 7b; `analysis/revamp/c3/c3_label_frame.py`, run on all 51 tables before the bundle is hashed, OpenML feature and quality metadata only, cached and hashed; output `research/revamp/c3/C3_FRAMES.csv`):
    - Positive label of a binary table: the minority class by OpenML class counts (ties: the first nominal value in OpenML's order). It becomes `pos` in the table metadata, so the code's positive label and the validators' frame are the same object.
    - Eligible columns: features that are numeric in OpenML metadata with at least 6 distinct values (fewer cannot give 5 admissible grid pairs, `MIN_ADMISSIBLE_PAIRS = 5`), excluding the target and any column the loader drops as constant or as a unique integer id. Nominal columns are not eligible.
    - Feature order: OpenML feature index. "At most four features in column order" means the first four signed features by OpenML feature index.
11. Sign validation protocol (`research/revamp/c3/C3_SIGN_PROTOCOL.md`, prompt `research/revamp/c3/prompts/validator_prompt.txt`, validator record `research/revamp/c3/C3_VALIDATORS.json`, all in the bundle; RT 1, 7a, 7b):
    - Validators: V1 = Codex CLI `codex exec` in read-only mode; V2 = Claude Sonnet through the Claude Code Agent tool with `model: "sonnet"`. Never Fable, never Opus for validation. The exact model id strings and CLI versions, read from the tools at protocol writing, are recorded in `C3_VALIDATORS.json`; no id is typed from memory.
    - Determinism: neither tool exposes a fixed seed, so outputs are recorded once and hashed. One call per validator per table, no prompt edit, no retry, except a transport failure in which no output byte was received (logged, one retry). The runner `analysis/revamp/c3/c3_validate.py` writes each raw output to `research/revamp/c3/validator_raw/<rank>_<id>_<V>.json` and appends its SHA-256 and UTC time to `research/revamp/c3/validator_raw/RAW.sha256` at the moment of creation.
    - Input per table, identical for both validators: table name, OpenML description, the eligible columns with OpenML data types, the frame sentence ("positive class = <label>; give the direction of the effect of each feature on the probability of this class" or "target = <name>; give the direction of the effect on the target"), and the source link. No data row, no model output, no rank, no other table.
    - Output per eligible column: one of {+, -, none}; for + or -, a source class (D: domain literature or a clinical or technical guideline; B: a published monotone-learning paper stating the direction as domain knowledge; definitions of `paper/c02_kbs/sections/data.tex` l.55-57), a citation (authors, year, title, DOI or URL) and a verbatim quoted passage; optionally a documented operating cut with its passage.
    - Passage check, by script (`analysis/revamp/c3/c3_signs.py`): a passage passes if it is a verbatim substring, after whitespace and case normalisation, of the OpenML description or of the cited source text, fetched once by the runner and saved with its SHA-256; a failed fetch means the passage fails.
    - Disagreement rule: a feature is signed if and only if both validators give the same non-none sign in the stated frame and at least one of their passages passes the check. Every other combination (one none or missing, opposite signs, no passing passage) leaves the feature unsigned. Strength qualifiers ("mostly", "generally") do not change a sign; "non-monotone" or "U-shaped" is none. There is no third validator, no adjudication and no human override.
    - Table acceptance: at least one signed feature after the three mechanical matching rules of the main study (same name; the text before the first parenthesis; an explicit mapping taken from the table description; `paper/c02_kbs/supplement.tex` l.135) and the feasibility rule of 6.9 item 4; at most the first four signed features. Two agreeing validators are correlated and may echo memorised descriptions; the sign file is a documented-direction filter, not independent evidence (R16).
12. Examination and cap (controller decision 1): all 51 tables are validated in rank order. Every table that passes is accepted until 20 are accepted; tables after the twentieth acceptance are still validated (for the yield) but not run. K = number accepted (at most 20). The accepted list, every rejection with its reason, and the yield go to `research/revamp/c3/C3_SIGNS.csv` and `C3_REJECTIONS.csv`, derived by `c3_signs.py` from the raw outputs only. K >= 7: confirmatory run. K < 7: estimation only (attainability); the run may proceed for estimation with owner approval, and K and the yield are reported as findings.

### 6.11 Stop and go

Go to the GPU run: C3a to C3d written; `python -I tools/freeze_c02.py --verify` reports 0 mismatches; `sha256sum -c research/revamp/c3/C3a_BUNDLE.sha256` passes; dry run with `StubTFM` on synthetic data passed before C3a (graph cases, ties, k = 4 explicit, classes, share rule, intersection-union); owner GPU approval recorded in the ledger before the bundle was hashed (a later refusal is reported in the paper, RT 14 iv); free RAM above 5 GB and no other GPU compute process.

Blind run (RT 14 i): the launcher writes only wall times and per-unit completion flags to `runs/C3-main/progress.jsonl`; outcome files go to `runs/C3-main/sealed/`; `analyze_c3.py` refuses to start until `runs/C3-main/COMPLETE.json` lists every accepted table as complete, breached or dropped. Partial outcomes are opened only after a stop decision is recorded in the ledger by someone other than the person who opens them.

Cost stop (statistician replacement text, kept): "The projected-cost stop is computed by the launcher from wall times only; outcome files (VPR, DFR, regret) are not opened by anyone before the run finishes or stops; tables run in rank order, never cheapest first; a table dropped for cost is dropped from all hypotheses and from all arms; a memory-cap breach is a cost event of the same kind and is logged, not retried." Ceiling: projected cumulative GPU time above 20 GPU-h after the timing unit; tables are dropped from the end of the rank order. At the per-unit costs the cap of 20 tables needs 19.0 GPU-h, so the stop fires only if costs exceed the estimate by more than 5 %; C-3 stays confirmatory if at least 7 tables complete; if the stop leaves fewer, C-3 is reported as estimation only with the stop stated (RT 18).

### 6.12 Power depends on the yield more than on the effect

Method (P3 power.method): smoothed bootstrap (Gaussian jitter of 0.3 sample SD, VPR, DFR and S5 clipped at 0) over the 13 tier-A tables for VPR(A1), VPR(A13) (`am17.json` G1, at `n_estimators` 8), DFR and S5 drawn jointly; regret, d_A2 and d_G drawn jointly from the 9 AM-15B tables, independently of the 13; exact one-sided signed-rank p by dynamic programming; the graph of 6.5; the classes of 6.6; 2,000 draws per (scenario, K), seed 20261211; K = min(Binomial(51, yield), 20), K < 7 counted as no class. Pessimistic: VPR x 0.5, DFR and S5 x 0.6, regret and both contrasts +0.003 plus extra noise of SD 0.0085 per table.

Power at fixed K, optimistic / pessimistic effects (P3 power.fixed_K):

| Hypothesis | K = 7 | K = 10 | K = 12 | K = 16 | K = 20 |
|---|---|---|---|---|---|
| H-C3.1 SUPPORT | 0.81 / 0.60 | 0.99 / 0.93 | 1.00 / 0.97 | 1.00 / 1.00 | 1.00 / 1.00 |
| H-C3.2 SUPPORT | 0.81 / 0.54 | 0.99 / 0.89 | 1.00 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 |
| H-C3.3 SUPPORT | 0.36 / 0.14 | 0.62 / 0.33 | 0.74 / 0.39 | 0.87 / 0.56 | 0.90 / 0.62 |
| H-C3.4b rejected (= class BELOW 2 % or 1 %) | 0.45 / 0.21 | 0.64 / 0.34 | 0.68 / 0.41 | 0.81 / 0.55 | 0.90 / 0.68 |
| H-C3.4a rejected | 0.05 / 0.00 | 0.09 / 0.01 | 0.10 / 0.01 | 0.11 / 0.01 | 0.16 / 0.00 |
| H-C3.4c rejected | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| S5 condition of E2 | 0.32 / 0.15 | 0.35 / 0.16 | 0.35 / 0.15 | 0.34 / 0.13 | 0.34 / 0.12 |

Averaged over K (P3 power.expected_over_K), cells: optimistic 25 % / pessimistic 25 % / optimistic 15 % / pessimistic 15 %:

| Hypothesis | opt, 25 % | pess, 25 % | opt, 15 % | pess, 15 % |
|---|---|---|---|---|
| H-C3.1 SUPPORT | 0.973 | 0.939 | 0.614 | 0.536 |
| H-C3.2 SUPPORT | 0.973 | 0.921 | 0.614 | 0.507 |
| H-C3.3 SUPPORT | 0.729 | 0.424 | 0.351 | 0.166 |
| H-C3.4b rejected | 0.691 | 0.431 | 0.355 | 0.194 |
| H-C3.4a rejected | 0.100 | 0.005 | 0.050 | 0.003 |
| H-C3.4c rejected | 0.000 | 0.000 | 0.000 | 0.000 |

K distribution (P3 power.k_distribution): at 25 %, mean 12.7, SD 3.1, P(K < 7) 0.016, P(K < 12) 0.35, P(K >= 16) 0.19, P(K = 20) 0.018; at 15 %, mean 7.7, SD 2.6, P(K < 7) 0.34, P(K < 12) 0.93, P(K >= 16) 0.002. Both yields are planning priors (controller decision 1); neither was measured.

Statistician F8, adapted: "Expected K is about 12.7 at a 25 % yield of the 51-table pool and 7.7 at 15 %; K above 13 resamples 13 distinct seen tables, so power at K = 16 and 20 is smoother, not more informative. If H4a and H4c are not rejected, the weight parked on them holds the last-ranked primary to 0.025 instead of 0.05; the power figures include this." Further limits: the resample population is the hand-selected tier-A set; regret, d_A2 and d_G use three-seed AM-15B values while C-3 uses one seed (the pessimistic row adds single-seed noise); VPR(A13) priors are at `n_estimators` 8; S5 has many exact zeros on the seen tables (7 of 13, P3 extract_s5.per_table) and the jitter-then-clip step turns about half of resampled zeros into small positive values, so the S5 condition's probability is if anything optimistic; products of marginal powers are not used.

### 6.13 The claims stop at these limits

1. Population: tables drawn from the 51-table list of 5.1 and accepted by the sign rules; selection by signability remains and is stated; "unchosen" does not appear in the title or abstract (R10).
2. TabICLv2 claims hold at `n_estimators = 2`, matched to TabPFN-3.5, not for its default configuration.
3. Split seed 0 only; seeds reshuffle the same rows and are not replicates; one seed adds per-table noise.
4. DFR, S5 and S6 hold at the frozen grid (G = 21 plus own value), tolerance 1e-3 and the reference cut; they count decision reversals and errors, not costs.
5. Regret words describe the typical (pseudo-median) table, not every table.
6. C-3 results are confirmatory for C-3 only and do not re-read the main family.
7. S6 is the single-feature projection; S6j is the deployed joint repair; neither is a confirmatory claim (stat F1).
8. DFR is computed at the base-rate cuts, which differ by task: the training prevalence as a probability cut for classification and the training median for regression (a median cut flags about half the rows); the table median therefore mixes two quantities; the split by task is descriptive (stat F6).
9. VPR counts disagreement with a documented direction, not modelling error (RT 6 ii).

### 6.14 The sign-off record keeps each verdict

- statistician: v1 FIX-THEN-SIGN (`STAT_CHECK_CONF_PLAN_S36.md`); v2 SIGN-WITH-FIXES F1 to F9 (`research/revamp/audits/STAT_SIGNOFF_C3_v2.md`); v3 re-check PENDING. Items for the re-check: the k = 4 graph with two children and its self-test; the intersection-union child; the H-C3.4 share rule; the demotion of H-C3.5; the power over the K distribution; `analyze_c3.py` and its tests before C3a.
- red-team: v2 3 BLOCKER, 11 MAJOR, 4 MINOR (`research/revamp/audits/REDTEAM_C3_v2.md`); v3 re-check PENDING.
- deciders: v2 ACCEPT-WITH-CHANGE from E1, E2 and Codex (`C3_ACCEPT_E1.md`, `C3_ACCEPT_E2.md`, `C3_ACCEPT_CODEX.md`); v3 re-acceptance of Section 2 (CHANGED, 2.6) and of the route changes PENDING for all three.

## 7. The freeze manifest fixes the files and the order

Tool facts (read from `tools/freeze_c02.py`): `--amend LABEL` writes `research/revamp/decisions/C02_FREEZE_<LABEL>.md5` and exits if that file exists, so each label is written once; `--add` admits files outside the base list; `--files` takes paths (or a file list as the positional argument); `--reason` and `--who` go into the header; `--verify` checks the base list and then every amendment list in name order (labels C3a to C3f sort after AM17). The tool hashes with md5 only; the SHA-256 commitment is a separate manifest made with `sha256sum`. Command form:

`python -I tools/freeze_c02.py --amend <LABEL> --add --files <paths> --reason "<text>" --who <session>`

Files already under hash control and unchanged (`analysis/revamp/main/constants.py`, `main_config.json`, `stats_exact.py`, the frozen endpoint, loader and executor modules; `am15_flips.py`, `run_am15_rule.py`, `analyze_am15_rule.py` in `C02_FREEZE_AM15.md5`) are imported, not copied, and are covered by `--verify`.

| Step | Action | By | Files hashed (label) |
|---|---|---|---|
| 0 | Sign-offs on v3 (statistician, red-team) and re-acceptance of Section 2 and routes (E1, E2, Codex). Ledger rows by the controller: single-commitment rule (6.10 item 7); owner GPU approval for up to 20 GPU-h; planning-only tag of P2 extract and P3 extract_s5; breast-w ruling (open item 4) | controller, owner | none |
| 1 | Write `c3_constants.py`, `c3_label_frame.py` (fetches OpenML feature and quality metadata for the 51 ids into `research/revamp/c3/c3_openml_frames_cache.json`; writes `C3_FRAMES.csv`), `c3_validate.py`, `c3_signs.py`, `c3_draw.py`, `run_c3.py`, `analyze_c3.py`, `c3_launcher.py` and their tests; `C3_SIGN_PROTOCOL.md`, `prompts/validator_prompt.txt`, `C3_VALIDATORS.json`; dry run on `StubTFM` and synthetic data with output under `runs/C3-dryrun/` | lab-engineer | none yet |
| 2 | Statistician re-check of `analyze_c3.py` and its tests | statistician | none |
| 3 | Write `research/revamp/c3/C3_COMMITMENT.md`: chain info, R* (6.10 item 4), the repeat round R* + 2,880, both relay URLs, the single-commitment sentence, the verifier name and version if pinned, the OpenTimestamps client name and version | controller | none yet |
| 4 | SHA-256 manifest in this order, then md5 freeze C3a (list below) | controller | C3a |
| 5 | `ots stamp research/revamp/c3/C3a_BUNDLE.sha256`; public copies (gist, Internet Archive, email); optional Zenodo by the owner | controller, owner | none |
| 6 | Before R*'s time minus 2 h: `ots upgrade`, `ots verify`; write `C3_OTS_RECORD.md` | controller | C3b: `research/revamp/c3/C3a_BUNDLE.sha256.ots`, `research/revamp/c3/C3_OTS_RECORD.md` |
| 7 | After R* is published: draw by the lab-engineer and independently by Codex; byte comparison | lab-engineer, Codex | C3c: `research/revamp/c3/C3_DRAW_LOG.json`, `research/revamp/c3/C3_DRAW_LOG_codex.json` |
| 8 | Validation of all 51 in rank order (raw outputs hashed at creation); fetched source texts saved; `c3_signs.py` derives the sign file | lab-engineer (runner), V1, V2 | C3d: every file under `research/revamp/c3/validator_raw/` (incl. `RAW.sha256`) and `research/revamp/c3/sources/`, `research/revamp/c3/C3_SIGNS.csv`, `research/revamp/c3/C3_REJECTIONS.csv`, the table-metadata rows for accepted tables |
| 9 | Download accepted tables only (data-steward; manifest rows with SHA-256); `--verify` = 0; `sha256sum -c` passes; GPU run in rank order | data-steward, lab-engineer | C3e: `runs/C3-main/COMPLETE.json`, `runs/C3-main/progress.jsonl` |
| 10 | Analysis; outputs | lab-engineer | C3f: `runs/C3-main/analysis.json` and the analysis log |

C3a file list and order (the same order in `C3a_BUNDLE.sha256`, which is written last and then itself listed in the md5 freeze; file names under `analysis/revamp/c3/` and `research/revamp/c3/` are PROPOSAL and must be the names on disk at hashing):

1. `research/revamp/design/CONF_PLAN_v3.md` (as signed; if fixes are applied, the signed successor file instead, named in the commitment)
2. `research/revamp/design/c3_eligibility_final.csv`
3. `research/revamp/design/c3_eligibility_final.csv.md5`
4. `research/revamp/design/c3_eligibility_final.md`
5. `research/revamp/design/c3_eligibility_final_stats.json`
6. `analysis/revamp/c3_build_eligibility.py`
7. `research/revamp/design/c3_openml_cache.json`
8. `research/revamp/design/c3_openml_cache_v2_extra.json`
9. `research/revamp/design/c3_openml_cache_final_extra.json`
10. `analysis/revamp/c3/c3_constants.py`
11. `analysis/revamp/c3/c3_label_frame.py`
12. `research/revamp/c3/c3_openml_frames_cache.json`
13. `research/revamp/c3/C3_FRAMES.csv`
14. `research/revamp/c3/C3_SIGN_PROTOCOL.md`
15. `research/revamp/c3/prompts/validator_prompt.txt`
16. `research/revamp/c3/C3_VALIDATORS.json`
17. `analysis/revamp/c3/c3_validate.py`
18. `analysis/revamp/c3/c3_signs.py`
19. `analysis/revamp/c3/c3_draw.py`
20. `analysis/revamp/c3/run_c3.py`
21. `analysis/revamp/c3/c3_launcher.py`
22. `analysis/revamp/c3/analyze_c3.py`
23. `analysis/revamp/c3/tests/test_c3_draw.py`
24. `analysis/revamp/c3/tests/test_c3_signs.py`
25. `analysis/revamp/c3/tests/test_analyze_c3.py`
26. `runs/C3-dryrun/dryrun_output.json` (name as written by the dry run)
27. `analysis/revamp/c3_power_v3.py`
28. `runs/C3-plan/power_v3.json`
29. `requirements.lock`
30. `research/revamp/c3/C3_COMMITMENT.md`
31. `research/revamp/c3/C3a_BUNDLE.sha256` (SHA-256 of items 1 to 30; md5-listed only)

Commands for step 4 (Git Bash, project root):

```
sha256sum <items 1-30 in the order above> > research/revamp/c3/C3a_BUNDLE.sha256
sha256sum research/revamp/c3/C3a_BUNDLE.sha256          # the commitment value, copied into the public copies
python -I tools/freeze_c02.py --amend C3a --add --files <items 1-31> --reason "C-3 pre-draw bundle (card, list, code, protocol, commitment to drand round R*)" --who <session>
```

## 8. The reporting rules bind every summary of C-3

- R1 (E1 Q1): the words "below 2 %" appear in the abstract or the conclusion only with the share of tables with regret above 2 % and the largest regret in the same sentence or the next.
- R2 (Codex Q3): wherever C-3 results are summarised (abstract, conclusion, results summary, highlights, cover letter, response to reviewers) the text says: "C-3 controls its familywise error rate at 0.05; the main family controls its own at 0.05; across both families the union bound is 0.10." Any combined claim keeps this qualification.
- R3 (E2 Q1; RT 5): a sentence that recommends the rule over a fixed action requires H-C3.4c class BEATS BOTH FIXED ACTIONS and H-C3.4 class BELOW 2 % or BELOW 1 %. Otherwise the paper says that H-C3.4 bounds the rule's cost and does not show that the rule beats a constant action, and prints the regret of always-A2 and always-tree beside the H-C3.4 verdict in the same format.
- R4 (E1 Q3.2; E2 Q3.2): any sentence reporting H-C3.3 also reports S5 (HL estimate, one-sided 95 % lower bound), so the reader sees the upper and lower bound pair.
- R5 (stat F1; RT 3): "decision gain" of repair appears only if the lower bound of S6 is above 0; otherwise the repair is not recommended on decision grounds and S6 and S6j are reported with their intervals.
- R6 (RT 4): the cut is called "the training base-rate reference cut, not an operating threshold"; S2 estimates sit in the main results table; the task split is printed beside the pooled median.
- R7 (RT 15): H-C3.1 and H-C3.2 are worded "violation of documented directions exceeds 0.05", never "foundation-model specific", and the A3 LightGBM VPR is in the same sentence.
- R8 (RT 6): VPR is described as disagreement with documented direction; the slope-disagreement share is printed beside.
- R9 (E1 Q3.4): the list of tables dropped from H-C3.2 is printed beside its verdict.
- R10 (E2 Q3.4; RT 12): "unchosen" stays out of the title and abstract; K and the yield (accepted out of 51 examined) are reported as findings, with the metadata profile of accepted against rejected tables.
- R11 (E2 Q3.5): planning power figures never appear in the paper as expectations.
- R12 (RT 13): the methods and the limitations state that the confirmatory regret bar was moved from 1 % to 2 % by the owner after a power simulation (0.19 against 0.82), with the dates, and that 2 % is a convention borrowed by analogy from the project's price vocabulary.
- R13 (RT 2): the paper states the 15 previously used ids and the 5 same-source exclusions (`c3_eligibility_final.md` exclusion table).
- R14 (RT 16): the results table gives the number of tables per task and per number of signed features.
- R15 (stat F7): any pattern not listed in 6.7 is reported hypothesis by hypothesis with no joint statement.
- R16 (E1 Q3.3; RT 7a): the sign file is never called independent evidence of direction.
- R17 (RT 14 iv): the owner's GPU approval, or a refusal after the sign file is frozen, is reported.
- R18 (RT 5): regret words use "typical table (pseudo-median)".
- R19 (E1 Q2; E2 Q3.6): with 7 to 11 accepted tables the paper notes that two deciders pre-committed to PARTLY below 12 tables; with fewer than 7, C-3 is estimation only and no class word is used.

## 9. The resolution table maps every review item to its fix

Abbreviations: STAT = `STAT_SIGNOFF_C3_v2.md`; RT = `REDTEAM_C3_v2.md`; E1, E2, CX = `C3_ACCEPT_E1.md`, `C3_ACCEPT_E2.md`, `C3_ACCEPT_CODEX.md`; ELIG = `c3_eligibility_final.md/.csv`; CD = controller decision in the brief.

| Source, item | Resolution | Where |
|---|---|---|
| STAT F1 (NG is DFR minus 0.002; rename; S6; 6.13 item 7) | H-C3.5 withdrawn (k = 4); NG dropped; S6 defined at the realised value with own-value denominator; "decision gain" only if S6 lower bound > 0; 6.13 item 7 added | 6.4, 6.5.3, 6.13, R5 |
| STAT F2 (REFUTE: AND not OR) | Applied verbatim | 6.6 |
| STAT F3 (non-zero m) | Applied to all classes and the attainability text | 6.5.4, 6.6 |
| STAT F4 (no bound for weight-0 nodes; "same t") | Applied, extended to H4c | 6.5.4 |
| STAT F5 (card in the pre-draw bundle) | The whole card, constants, code and protocol are in C3a, hashed and stamped before R* | 6.10, 7 |
| STAT F6 (mixed cut types) | 6.13 item 8 verbatim | 6.13 |
| STAT F7 (catch-all row) | Added | 6.7 |
| STAT F8 (expected K, resampling, parking) | Rewritten for the 51 pool and both yields; parking stated | 6.12, 6.5.2 |
| STAT F9 (add a suite before step 2) | Done by the controller before v3: AMLB suites 271 and 269 under rule A1 (ELIG); no further suite; "accept K" kept as the fallback | 5.1 |
| STAT 6 (analyze_c3 and test to be re-checked) | Step 2 of Section 7, before C3a | 7 |
| RT 1 BLOCKER (sign protocol, card, code frozen after the ranking; unfrozen validators) | All in C3a before R*; validator ids recorded, prompt fixed, one call, no retry, raw outputs hashed at creation; sign file derived by a bundled script | 6.10 items 1, 11; 7 |
| RT 2 BLOCKER (pool not unseen) | ELIG steps S1, S2 remove 15 used ids and 5 same-source copies; paper states them | 5.1, R13 |
| RT 3 BLOCKER (NG is not a net decision gain) | H-C3.5 demoted; NG dropped; S6 at the realised value, own-value rows only, recomputed on stored curves (P3 extract_s5); delta no longer needed | 6.4, 6.5.3 |
| RT 4 MAJOR (cut) | Cut rules C1 to C4 verbatim; chronology; "reference cut"; S2 in the main table with HL; task split beside; "real threshold" removed from the routes | 6.2, R6, 3 |
| RT 5 MAJOR (zero-inflated regret, no comparator) | Pseudo-median stated; share rule in BELOW 2 % and BELOW 1 %; constants printed in the same format; H-C3.4c registered; R3 | 6.4, 6.5, 6.6, R3, R18 |
| RT 6 MAJOR (sign orientation; VPR vs model error) | Frame rule (minority class = positive, set by script before validation); validators asked in that frame; slope-disagreement share; R8 | 6.10 items 10, 11; 6.8; R8 |
| RT 7a (signed feature, documented) | Matching rules quoted; class D/B definitions; verbatim passage check by script | 6.10 item 11 |
| RT 7b (disagreement rule, column order, feature types) | Disagreement rule verbatim; OpenML feature index; numeric with >= 6 distinct values | 6.10 items 10, 11 |
| RT 7c (which feature A2 repairs) | Joint A2 and trees on all signed features (to be confirmed in code before C3a) | 5.2 |
| RT 7d (even-count median) | `numpy.median`, mean of the middle two | 6.4 |
| RT 7e (floors, cap, minority count) | Floors by the frozen jitter pass; cap rule cited; minority feasibility rule | 5.2, 6.3, 6.9 item 4 |
| RT 7f (missing arm; crash vs breach) | Defined | 6.9 item 2 |
| RT 7g (ties for regret zeros) | Zeros dropped for every test, m counts non-zero differences | 6.5.4, 6.6 |
| RT 8 MAJOR (md5) | SHA-256 for bundle, commitment, stamp and rank key; md5 kept only for `--verify` | 6.10 items 2, 9 |
| RT 9 MAJOR (steerable timestamp, single party) | Single-commitment ledger rule; absolute R*; two relays; randomness check; signature verification if pinned; second-party draw with byte match; system dates if Zenodo | 6.10 items 4 to 8 |
| RT 10 MAJOR (account-free timestamp conditions) | OpenTimestamps of the whole bundle; R* absolute and at least 72 h ahead (more than the 48 h asked); attestation verified with a 2 h margin; pre-written single repeat; public copies; Zenodo optional | 6.10 items 4 to 6 |
| RT 11 MAJOR (eligibility rulings) | Written rules in ELIG adopted verbatim; licence ruling, deposit exclusions, multiclass code, intra-pool same-source (S6), controller vs data-steward roles recorded; breast-w ruling stated, open item 4 | 5.1 |
| RT 12 MAJOR (pool and yield) | Final pool 51 (ELIG); decision recorded by the controller; K is what the draw gives; power over the K distribution at 25 % and 15 %; K < 7 estimation only (CD 1 keeps this rather than RT's "registered extension with m tables", because no test is attainable below 7) | 5.1, 6.10 item 12, 6.12 |
| RT 13 MAJOR (2 % rationale misreads l.166) | Section 2 rewritten; chronology disclosed; grounds 2 and 3 relabelled context; marked CHANGED | 2, R12 |
| RT 14 MAJOR (peeking, controls, approval) | Blind launcher and sealed outputs; exact native-arm control, drop by rule; flipped-sign descriptive; GPU approval before the draw, refusal reported | 5.2, 6.11, R17 |
| RT 15 MINOR (H1, H2 cannot fail) | Wording rule R7; A3 in the same sentence. The tests stay confirmatory because E1 and E2 routes require them | R7 |
| RT 16 MINOR (unequal units) | Counts per task and feature count | 6.8, R14 |
| RT 17 MINOR (not-citable numbers in the card) | Quoted seen S3 numbers removed from Section 4; referred to by file with a planning-only tag; the ledger row is a controller action (step 0). Partial: Section 6.5.3 and 6.12 still quote seen planning values, because the demotion and the power argument rest on them; each carries its file and the planning-only tag | 4, 6.5.3, 7 step 0 |
| RT 18 MINOR (compute estimates) | Cost at K = 7, 12.7, 20; minimum K that keeps C-3 confirmatory under the stop | 5.2, 6.11 |
| E1 Q1 (pair "below 2 %" with share and largest regret) | R1 | 8 |
| E1 Q1 (keep last paragraph verbatim) | Partly applied: "not material, not shown negligible" kept verbatim; "in the frozen vocabulary" replaced, because RT 13 showed the vocabulary has no such word; flagged for re-acceptance | 2.5, 2.6 row 5 |
| E1 Q2 (binding route) | Quoted and computed | 3 |
| E1 Q3.1 (one seed, oracle bias) | Kept as stated | 6.4 |
| E1 Q3.2 (S5 beside H-C3.3) | R4 | 8 |
| E1 Q3.3 (validators not independent) | R16 | 8 |
| E1 Q3.4 (dropped list beside H-C3.2) | R9, 6.9 item 1 | 8 |
| E2 Q1 (rule versus best fixed action, or ban recommendations) | Both: H-C3.4c in the graph, and R3 bans recommendations unless it is rejected | 6.5, R3 |
| E2 Q2 (binding route incl. S5 >= 0.5 % with positive bound) | Quoted; S5 defined and computed; route probability given; H-C3.5 disjunct void, flagged for E2 | 3, 6.4 |
| E2 Q3.1 (documented cut as co-endpoint) | S2 documented-cut co-endpoint on the subset with a documented cut, descriptive | 6.2 |
| E2 Q3.2 (S5 required companion) | R4 and E2 route | 8, 3 |
| E2 Q3.3 (NG single-feature vs joint A2) | H-C3.5 withdrawn; S6j for the joint A2 | 6.4 |
| E2 Q3.4 (yield and flat-pair share, accepted vs rejected; "unchosen") | Yield and metadata profile of accepted against rejected; "unchosen" out of title and abstract. Rejected in part: the flat-pair share of rejected tables would need model runs on tables with no signed feature, which have nothing to audit and would cost GPU time; it is reported for accepted tables only | 6.8, R10 |
| E2 Q3.5 (power not as expectations) | R11 | 8 |
| E2 Q3.6 (7 to 11 tables) | R19; routes need K >= 12 | 3, R19 |
| CX Q1 (2 % accepted as use-grounded) | Section 2 changed; Codex re-acceptance requested | 2.6 |
| CX Q2 (binding route) | Quoted and computed | 3 |
| CX Q3 (cross-family error statement) | Section 4 item 3 and R2 | 4, 8 |
| ELIG (final pool 51, rules, md5) | Adopted verbatim as the population; md5 and SHA-256 cited; in C3a | 0, 5.1, 7 |
| ELIG open issue: ledgers not scanned | Stated; the manifest and runs scan covered every id the red-team found | 5.1 (quoted rule) |
| ELIG open issue: GENERIC_URLS keeps 574 and 42705 | Ruled: kept (generic index pages) | 5.1 |
| CD 1 to CD 10 | Sections 6.10 item 12 and 6.12 (CD 1); 6.10 and 7 (CD 2); 6.5.3 (CD 3); 6.5 and 3 (CD 4); R1 (CD 5); R2 (CD 6); 2 (CD 7); 6.2 (CD 8); 3 (CD 9); 7 (CD 10) | as listed |

Rejected items, with reasons: none rejected in full. Partly rejected: E1's "keep the last paragraph verbatim" (one qualifier replaced, reason above); E2 Q3.4's flat-pair share for rejected tables (needs model runs on unsignable tables); RT 12's replacement of "estimation only below 7" (controller decision 1 and attainability keep it); RT 17's full move of seen numbers out of the card (the demotion and the power argument need them, tagged).

## 10. Open items go to the owner and the controller before step 4

1. GPU approval: about 12 GPU-h expected, at most 19.0 at K = 20, ceiling 20 GPU-h, plus about 5 to 8 CPU-h; recorded before the commitment (step 0).
2. Re-acceptance of Section 2 and of the route changes by E1, E2 and Codex (2.6).
3. E2's route is improbable on the seen priors (0.16 optimistic, 0.004 pessimistic) because of the S5 condition; E2 may wish to restate it before the freeze; any change after the freeze does not count.
4. Breast-w (OpenML 15) stays under the frozen rules although it shares the Wisconsin repository family with the study table wdbc. Keeping it is the default; excluding it requires re-issuing the eligibility list (pool 50) before step 4.
5. OpenTimestamps client install and pin (lab-engineer), a public gist (owner's GitHub account), the optional Zenodo deposit (owner).
6. Seed 0 only for W3 (three seeds would cost about +2 x K x 0.61 GPU-h, EST from v2 per-unit costs; total 2.17 x K GPU-h, so not within the 20 GPU-h ceiling at K above 9).
7. W5 (multi-feature repair at all seeds, E1 route (c) of PG10) stays out of C-3.

## Appendix A. The stored-file arithmetic is reproducible on CPU

Script `analysis/revamp/c3_power_v3.py` (SHA-256 `14d8d1823622293578804d46e8ad3055df2ce4fa972f40ffd593229a0d57aa88` at writing), adapted from `c3_power_v2.py` (not edited). Stage `s5` (needs `.venv-am17`, frozen modules, stored AM-11 overlay curves) recomputes DFR at seed 0 and matches P2's seed-0 DFR on all 13 tables (0 mismatches, P3 extract_s5.dfr_check_against_v2), then computes S5 and S6: S5 HL 0.0030 [0.0000, 0.0165], 4 of 13 tables above 0.005; S6 HL -0.0018 [-0.0058, 0.0000], 6 of 13 below 0 (P3 extract_s5.summary; planning only, not citable). Stage `power` writes P3 power (method, k_distribution, fixed_K for K = 7 to 20, expected_over_K, attainability, graph_self_test, seen_rule_vs_fixed, inputs), seed 20261211, 2,000 draws per cell, log `runs/C3-plan/power_v3.log`. P3 SHA-256 at writing `3d0f7bfe46e3c40eed2be117c2ff769bdcab86fec3477611bc072fbd4d34bd58`.

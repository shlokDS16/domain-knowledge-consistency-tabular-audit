# C-3 is a registered extension that tests the audit, its decision reversals and the selection rule on unseen tables accepted by a sign validation fixed before any randomness exists (plan and preregistration card v4, PRP4-S36, hypothesis-designer, 2026-12-10)

Status: FINAL FREEZE CANDIDATE. Not frozen, not signed, nothing run. v4 replaces `research/revamp/design/CONF_PLAN_v3.md` (kept unchanged, as are v2 `CONF_PLAN_v2.md` and v1 `CONF_PLAN_S36_DRAFT.md`). v4 resolves the statistician's G1 to G6 (`research/revamp/audits/STAT_SIGNOFF_C3_v3.md`), the red-team's N1 to N11 and the six PARTLY items of v2 (`research/revamp/audits/REDTEAM_C3_v3.md`), Codex's change (`C3_REACCEPT_CODEX.md`) and records E1's and E2's ACCEPT (`C3_REACCEPT_E1.md`, `C3_REACCEPT_E2.md`); item-by-item list in Section 9, part B. The only computation for v4 was stored-file arithmetic on CPU: `analysis/revamp/c3_power_v4.py` (new; imports `c3_power_v3.py`, which is not edited), run with `.venv-am17/Scripts/python.exe` on 2026-12-10: stage `fwer` (output `runs/C3-plan/fwer_v4.json`, abbreviated F4) and stage `power` (output `runs/C3-plan/power_v4.json`, abbreviated P4, log `runs/C3-plan/power_v4.log`). P4 uses the same seed and the same draw sequence as P3 (`runs/C3-plan/power_v3.json`), so every change between P3 and P4 is caused by the v4 graph and the v4 H-C3.4c test alone. No model was fitted, no GPU was used, no network call was made.

Tags: every number carries a source (file and field) or the word PROPOSAL. EST marks arithmetic on cited inputs. Values computed on outcome-seen tables are marked [planning only, not citable] at each occurrence (RT 17). Paths are relative to the project root. Engine: opus (designer); Python on CPU for the arithmetic.

Sign-offs needed before the freeze (Section 6.14): statistician check of the v4 changes (graph, H-C3.4c sign test, classes, Section 10); red-team check of the v4 changes (6.10, 7, 10). Deciders: E1 ACCEPT, E2 ACCEPT, Codex ACCEPT-WITH-CHANGE (change applied in 2, 8 R20 and R2); no further decider round is needed unless a binding route changes, and none does.

## 0. The summary states the family, the pool, the expected K and the power

- Population: the 51-table final eligibility list (37 binary, 14 regression), rules verbatim in Section 5.1, file `research/revamp/design/c3_eligibility_final.csv` (md5 `f7611a11ca3de1e5254b44902c8e0f79`, SHA-256 `e963616f577c94372ad0c26640edb7fdb1395cf511a8c7defd7c2595bcbde25f`, computed 2026-12-10). All 51 tables are sign-validated, from documentation only, BEFORE the commitment is hashed and timestamped and therefore before any beacon randomness exists (6.10). Every table that passes is accepted. The drand round only orders the accepted tables, for the cap of 20 and for the cost stop; if 20 or fewer pass, the accepted set does not depend on the beacon at all. The population is "the tables of a fixed list that pass a pre-registered sign validation"; it is not a random sample, and the words "drawn" and "random sample" are not used for it (R10, red-team N1).
- Family: k = 4 primaries, graphical Holm (Bretz et al. 2009), alpha 0.05: H-C3.1 (TabPFN-3.5 violation), H-C3.2 (TabICLv2 violation at matched `n_estimators = 2`), H-C3.3 (wrong-way decision reversals above 1 % of probe rows at the reference cut), H-C3.4b (rule regret below 2 %, a convention borrowed by analogy from the project's price vocabulary, not a use-derived threshold; Section 2). Two children with weight 0: H-C3.4a (regret below 1 %) receives all of H-C3.4b's weight when H-C3.4b is rejected; H-C3.4c (the rule beats both fixed actions on more than half of the tables, intersection-union of two exact sign tests that count tables where the rule equals the fixed action) receives half of H-C3.4a's weight when H-C3.4a is rejected (6.5). H-C3.5 of v2 stays withdrawn; its question is estimation only (6.8).
- Expected K: the yields 25 % and 15 % are planning assumptions, not measurements; their basis is the study's own sign yield (14 of 31 hand-selected tables reached at least one verified sign, `paper/c02_kbs/sections/data.tex` l.13-14, `research/revamp/topic/C02_SIGN_SOURCES.md` l.104), discounted for an unselected pool and a stricter two-validator rule (6.12). K = min(Binomial(51, yield), 20) gives 12.7 (SD 3.1) at 25 %, 7.7 (SD 2.6) at 15 %, 5.1 (SD 2.1) at 10 % (P4 k_distribution). P(K < 7, estimation only) 0.016, 0.34 and 0.76. Under overdispersion (beta-binomial, intra-class correlation 0.10) P(K < 7) is 0.23 at 25 % and 0.52 at 15 % (P4 k_distribution, sensitivity). K is known after validation and before the commitment; it is reported as a finding and changes no rule.
- Power averaged over K, "opt" = optimistic effects at a 25 % yield, "pess" = pessimistic effects at a 15 % yield (P4 expected_over_K): H-C3.1 0.97 / 0.54; H-C3.2 0.97 / 0.51; H-C3.3 0.73 / 0.17; H-C3.4b 0.69 / 0.19; H-C3.4a 0.16 / 0.007; H-C3.4c 0.00 / 0.00. Binding decider routes: E1 0.42 / 0.016; E2 0.16 / 0.004; Codex 0.69 / 0.17 (Section 3). These are priors from outcome-seen tables and are never printed as expectations (R11).
- Compute (EST from v2 Section 5.2 per-unit costs, 0.95 GPU-h per table): about 12 GPU-h at the expected K of 12.7, at most 19.0 GPU-h at the cap of 20. Owner GPU approval is recorded before validation (Section 7 step 0).
- Main risks: (1) the yield is assumed; at 15 % C-3 has a one-in-three chance of being estimation only, and more under overdispersion; (2) E2's binding route needs the grid-invariant S5 at or above 0.5 % with a positive lower bound, which the seen tables do not show (S5 HL 0.0030 [0, 0.0165] on 13 seen tables, P3 extract_s5.summary [planning only, not citable]), so E2's route is reachable but improbable; (3) on the seen tables the rule does not beat always using A2 (6.5.2), so H-C3.4c, and with it any sentence recommending the rule, is expected not to be shown; (4) the two validators can be contaminated or can misread the frame; v4 runs them in a clean environment with a canary and two frame-control items per table (6.10).

## 1. The changes from v2 and v3 answer every review item

The full item-by-item list is the Resolution table (Section 9, part A for v3, part B for v4). Changes in v4, in short:

| Source | Change in v4 | Where |
|---|---|---|
| Controller decision 1 (v4); RT N1, N2, N3; v2 RT 1, 6, 7 | Sign validation of all 51 tables runs BEFORE the commitment, from documentation only, in a clean environment with a canary and two frame-control items per table; fetched sources are saved with SHA-256; transcripts recorded once; the sign file, snapshots and transcripts are inside the hashed and timestamped bundle; a fetch failure rejects the feature (and the table if nothing is left) before the draw; the drand round only orders accepted tables | 6.10, 7 |
| Controller decision 2 (v4) | OpenTimestamps by direct HTTP submission of the digest to at least two public calendars; receipts saved; upgrade and verification later with the standard client on any machine; drand League of Entropy mainnet, R* = first round at or after T0 + 24 h, T0 from the receipt log | 6.10, 7, 10 |
| Controller decision 3 (v4); RT N5 | Single commitment enforced by a ledger row written before submission and by a three-way digest check in the draw script; the paper's claim about it is limited (R21) | 6.10, 8, 10 |
| Controller decision 4 (v4); RT N6 | Yields labelled assumptions with a stated basis; 10 % and overdispersion sensitivities; "at least 6 distinct values" dropped from the metadata rules and replaced by OpenML-metadata fields; distinct values checked at load time before any model call | 0, 6.10, 6.12 |
| Controller decision 5 (v4); RT N4, N9; stat section 2 note | H-C3.4c tested by exact sign tests over all usable tables (structural zeros counted); graph reallocated (H4b passes all weight to H4a; H4a passes 1/2 to H4c); FWER re-simulated (F4) and power re-run (P4) | 6.5, 6.6, 6.12 |
| Stat G1 to G6 | Text changes applied (G1 adapted to the v4 graph's levels) | 2.6, 6.5.4, 6.6, 6.7, 6.10, 6.12, R5 |
| Codex re-acceptance | 2 % described everywhere as a convention borrowed by analogy from the price vocabulary, with the chronology (R20); cross-family error statement with every summary (R2) | 2, 8 |
| E1, E2 re-acceptance | ACCEPT; routes unchanged; E2's binary-only reading rule recorded in Section 3 | 3 |
| New Section 10 | Code contract for `analyze_c3.py`, the draw script and the sign-validation runner | 10 |

Changes in v3 against v2, in short (kept for the record):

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

## 2. The 2 % bar is a registered convention with a disclosed chronology (re-accepted by E1, E2 and Codex)

This section is standalone. It replaced v2 Section 2 in v3 and was re-accepted on 2026-12-10 (E1 ACCEPT, E2 ACCEPT, Codex ACCEPT-WITH-CHANGE; 2.6). v4 adds only Codex's wording condition (2.7) and the statistician's G2 correction (2.6 row 6).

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
- Split noise: over 11 tier-A tables the seed SD of log(L_A2 / L_G) has median 0.0094 and exceeds log 1.01 on 5 of 11 tables (P2 noise.summary) [planning only, not citable]. C-3 uses one seed, and the single-seed regret SD (median 0.0085, P2 noise.summary.regret_seed_sd) [planning only, not citable] applies at either bar; the noise argues for more seeds as much as for a higher bar.
- Stake: the two actions differ by a median 4.3 % in loss per table (P2 noise.summary.stake_abs_logratio_A2_G) [planning only, not citable]. Regret (distance from the better action) and stake (gap between actions) are on different scales; v2's "recovers more than half of the typical stake" is withdrawn.
- Repair price: the frozen estimate is 1.0 % (`paper/c02_kbs/sections/results.tex` l.132).

### 2.5 The reading of each result

- "Below 2 %" (H-C3.4b rejected and class BELOW 2 %, Section 6.6): on the typical unseen table (the Hodges-Lehmann pseudo-median) the rule costs less than the line the project's price vocabulary used for "above +2%". By the convention registered here (D0054) this is called "not material, not shown negligible". It does not mean "within +1%" and it does not show that the rule beats a fixed action (H-C3.4c does that).
- "Below 1 %" (H-C3.4a also rejected): the stricter reading, matching the vocabulary's "within +1%" line.
- A decider whose bar is 1 % reads a result at 2 % alone as "not material by the registered convention, not shown negligible".
- The 2 % is described in the paper, everywhere it appears, as "a convention borrowed by analogy from the project's price vocabulary, not a use-derived threshold", with the chronology of 2.2 in the same sentence or the next (R20; Codex re-acceptance Q1 and Q3).

### 2.6 What changed in Section 2 in v3, and the re-acceptance record

| # | v2 text | v3 text | Effect on acceptance |
|---|---|---|---|
| 1 | Ground 1: "Two per cent is therefore the line above which the project already called a loss cost material" | 2.3: l.166 is a price vocabulary with no "not material" word; the 2 % is borrowed by analogy | Material. Codex accepted the bar as "use-grounded rather than a choice justified only by power"; v3 says it is a convention chosen with power known. E1 already read ground 1 as "an analogy, not a use case"; E2 accepted it "as a convention". |
| 2 | Ground 2 cited l.166's noise-floor clause against a 1 % regret bar | Clause read correctly (price verdict only); noise moved to context | Material for any decider who relied on ground 2 |
| 3 | Ground 3: "recovers more than half of the typical stake" | Withdrawn (scale mismatch); stake kept as context | Minor |
| 4 | No chronology | 2.2: the bar moved after a power simulation, dates given, disclosed in the paper | New disclosure (RT 13 conditions i, iv, v) |
| 5 | Reading: "not material in the frozen vocabulary" | "not material, not shown negligible" kept verbatim as E1 asked; "in the frozen vocabulary" replaced by "by the convention registered here (D0054)" | E1 asked for the last paragraph verbatim; the words E1 named are kept; the qualifier that RT 13 showed false is replaced |
| 6 | Class BELOW 2 % = H4b rejected | BELOW 2 % also needs at most 40 % of tables above 2 % (RT 5) | Stricter; the two differ by at most 0.0045 in any fixed-K cell (pessimistic K = 19) and by at most 0.0003 in the K-averaged cells (P3 power.fixed_K, expected_over_K) (stat G2; P4 G2_share_rule_effect gives the same 0.0045 and 0.0003) |

Also for re-acceptance (outside Section 2, but inside the deciders' routes): H-C3.5 is no longer a hypothesis, so E2's disjunct "H-C3.5 SUPPORT" is void and E2's route reduces to "H-C3.4 BELOW 2 % or BELOW 1 %" (Section 3); H-C3.4c is added; the cut is relabelled a reference cut (6.2). If a decider rejects the new Section 2, D0054's fallback applies: H-C3.4a takes the H-C3.4b slot alone (1 % primary), 2 % becomes a descriptive bound with no verdict word, and the card is re-issued before the freeze.

Re-acceptance record (2026-12-10): E1 ACCEPT ("I treat 2 % as a registered convention, not a use-derived threshold", `C3_REACCEPT_E1.md` Q1); E2 ACCEPT (`C3_REACCEPT_E2.md` Q1); Codex ACCEPT-WITH-CHANGE (`C3_REACCEPT_CODEX.md` Q1 and Q3; change in 2.7). D0054's fallback (1 % primary) is therefore not used.

### 2.7 The wording of the 2 % bar is fixed for every document (Codex re-acceptance)

Codex accepted 2 % "as the registered convention for the C-3 claim, conditional on the disclosed chronology" and asked that the paper describe it "as a convention borrowed by analogy from the project's prior price vocabulary, not as a use-derived threshold or evidence of negligible regret" (`C3_REACCEPT_CODEX.md` Q1). v4 makes this a rule for every document that mentions the bar (R20):
1. Wording: "a convention borrowed by analogy from the project's price vocabulary (`C02_HELDOUT_PLAN.md` l.166), not a use-derived threshold".
2. Chronology, in the same sentence or the next: the confirmatory bar was moved from 1 % to 2 % by the owner on 2026-12-10 (D0054) after a power simulation (about 0.19 at 1 % against 0.82 at 2 %, `CONF_PLAN_S36_DRAFT.md` Section 2.4) and after seen AM-15B outcomes, before any C-3 table was validated or run.
3. Reading: "below 2 %" means "not material by the registered convention, not shown negligible" (2.5), never "negligible" and never "within +1%".
4. Scope: the abstract, highlights, methods, results, discussion, conclusion, figure and table captions, cover letter, responses to reviewers, and this card (Sections 0, 2, 6.5.1, 6.7) carry the wording; a short form ("the 2 % convention", with a pointer to the methods paragraph) is allowed only inside the results section after the full wording has appeared there.

## 3. Each decider's binding YES route is quoted with its probability at the expected K

Routes are quoted verbatim from the acceptance files and were confirmed unchanged at re-acceptance (`C3_REACCEPT_E1.md` Q2, `C3_REACCEPT_E2.md` Q2, `C3_REACCEPT_CODEX.md` Q2). Probabilities are P4 expected_over_K (each route within 0.001 of P3; the v4 graph changes only the children and returns weight to the primaries, P4 change_vs_v3_fixedK): "opt" = optimistic effects, 25 % yield; "pess" = pessimistic effects, 15 % yield; the two off-diagonal cells are in brackets (optimistic at 15 %; pessimistic at 25 %). They are priors from outcome-seen tables, not expectations, and are never printed as expectations in the paper (R11). Monte Carlo SE about 0.011 per fixed-K cell.

| Decider | Binding YES route, quoted | How v3 evaluates it | P opt / pess [opt-15 ; pess-25] |
|---|---|---|---|
| E1 (`C3_ACCEPT_E1.md` Q2) | "I will vote YES on PG10 if all hold: 1. At least 12 tables accepted and usable for H-C3.4 (7 is evaluable but I will not vote YES on 7 to 11). 2. H-C3.4 class is BELOW 2 % or BELOW 1 % (H4b rejected). 3. H-C3.3 class is SUPPORT (decision reversals above 1 % of rows at the frozen cut, my SEPI route). 4. H-C3.2 class is SUPPORT at `n_estimators = 2` for both models. H-C3.1 must not be REFUTE." | K >= 12 and H-C3.4 in {BELOW 2 %, BELOW 1 %} and H-C3.3 SUPPORT and H-C3.2 SUPPORT and H-C3.1 not REFUTE | 0.42 / 0.016 [0.041 ; 0.18] |
| E2 (`C3_ACCEPT_E2.md` Q2) | "I vote YES on PG10 if and only if all of the following hold from 6.6: - H-C3.1 SUPPORT and H-C3.2 SUPPORT, on at least 12 usable tables; - H-C3.3 SUPPORT, and the grid-invariant S5 end-to-end share (6.4) has a point estimate of at least 0.5 % of probe rows with a positive one-sided 95 % HL lower bound; - at least one of: H-C3.5 SUPPORT, or H-C3.4 class BELOW 2 % or BELOW 1 %." | K >= 12 and H-C3.1, H-C3.2, H-C3.3 SUPPORT and S5 HL >= 0.005 with one-sided 95 % HL lower bound > 0 and H-C3.4 in {BELOW 2 %, BELOW 1 %}. E2 confirmed at re-acceptance that the H-C3.5 disjunct is void and the route is "strictly narrower" (`C3_REACCEPT_E2.md` Q2); H-C3.4a and H-C3.4c are not required. Plus E2's stated reading rule (below the table) | 0.16 / 0.004 [0.017 ; 0.035] |
| Codex (`C3_ACCEPT_CODEX.md` Q2) | "Binding pre-commitment: if Section 2 is accepted before freeze, I will vote **YES on PG10** if H-C3.1 is SUPPORT and H-C3.4b is rejected, yielding the Section 6.6 class **BELOW 2%**." | H-C3.1 SUPPORT and H-C3.4 in {BELOW 2 %, BELOW 1 %}; Section 2 re-accepted (ACCEPT-WITH-CHANGE, `C3_REACCEPT_CODEX.md`), route unchanged | 0.69 / 0.17 [0.33 ; 0.42] |
| All three | joint, same draws | | 0.16 / 0.004 |
| At least one | union | | 0.69 / 0.17 |

Reading. The route conditions that bind are, in order: the S5 condition for E2 (alone 0.34 / 0.10, P4 expected_over_K.S5_E2_cond), K >= 12 for E1 and E2 (0.65 at 25 %, 0.07 at 15 %), and H-C3.4b for all three. H-C3.2 is no longer offered as E2's route (E2 rejected that reading). At fixed K = 12 the routes are E1 0.51 / 0.19, E2 0.21 / 0.05, Codex 0.68 / 0.40 (optimistic / pessimistic effects, P4 fixed_K). All three deciders' routes remain reachable; E2's is improbable on the seen priors, and the plan says so before validation. Because K is known after validation and before the commitment, the K >= 12 condition of E1 and E2 is settled before any model output exists; both deciders pre-committed to it (`C3_REACCEPT_E1.md` Q2: "a pre-commitment I keep, not one I will relax after seeing K").

E2's stated reading of H-C3.3 SUPPORT (binary-only rule, quoted from `C3_REACCEPT_E2.md` Q3 item 2, recorded here as E2's own binding reading, not a card rule): "I will read H-C3.3 SUPPORT together with the binary-only DFR and S5 estimates; if the binary-only HL is below 1 % while the pooled one is above, I will treat SUPPORT as unconvincing and vote PARTLY." To make this reading computable without discretion, `analyze_c3.py` prints, beside H-C3.3, the HL estimate and exact two-sided 95 % interval of DFR and of S5 over the binary tables alone and over the regression tables alone (6.8; Section 10, `task_split`). The split is descriptive; it changes no class.

E1's checks at the vote (`C3_REACCEPT_E1.md` Q3): the H-C3.4c non-rejection is never read as "the rule is worse than a fixed action" (6.7 says "not shown"); the H-C3.3 SUPPORT condition stays "rejected AND more than 60 % of tables above 1 %". Both are unchanged in v4.

Effect of the v4 graph on the routes: none of the three binding routes uses H-C3.4a or H-C3.4c. H-C3.4b's rejection probability is identical draw by draw (P4 change_vs_v3_fixedK.H4b_rej: 0 in every cell); the primaries gain at most 0.010 (H-C3.3) in any fixed-K cell. The recommendation gate R3 becomes stricter, because H-C3.4c is now tested only after H-C3.4a is rejected; that direction can only remove a sentence from the paper.

## 4. C-3 is a registered extension and a second confirmatory family

Statement for the paper (statistician v1 Section 6, seven conditions; Codex Q3):

1. Dates in order: main freeze 2026-11-19 10:47 IST (`research/revamp/decisions/C02_FREEZE.md`); main run from 2026-11-19 (`runs/C02-main/run_meta_20261119_173509.json`); exploratory amendments AM-15 (2026-12-08 15:46 IST), AM-16 (2026-12-09 12:07 IST), AM-17 (2026-12-09 16:40 IST) (first lines of `C02_FREEZE_AM15.md5`, `_AM16.md5`, `_AM17.md5`); PG10 votes S28 to S36; owner decision D0054 2026-12-10 09:45; v2, v3 and v4 written 2026-12-10; re-acceptance of v3 Section 2 by E1, E2 and Codex 2026-12-10; sign validation, commitment, OpenTimestamps submission (T0), drand round, ordering and run: dates recorded in the files of Section 7.
2. What was known at registration: the main family's verdicts (H1 SUPPORT, H1c, H2b INCONCLUSIVE); the AM-15 decision-flip rate on 13 tables (`runs/C02-am15-flips/flips.json` A1_intervals.dfr); the AM-15B regret on 9 tables (`runs/C02-am15-rule/analysis.json` primary) and the rule-versus-fixed-action contrasts on the same 9 (same file, secondary); the AM-17 TabICLv2 audit (`runs/C02-am17/am17.json` G1); the repair price (results.tex l.132); the designer's planning extractions on the seen tables (P2 block extract; P3 block extract_s5); and, at the commitment, the validated sign file of all 51 tables and therefore K (documentation only; no model output on any pool table). The planning extractions are tagged "planning only, not citable" and are referred to by file, not quoted as findings (RT 17). The bars (0.05, 0.01, log 1.02, log 1.01), the rule R, the reference cut and the K rules were all fixed with this knowledge. All power figures are outcome-seen priors.
3. Error control: C-3 controls the familywise error rate at 0.05 within its own family (H-C3.1, H-C3.2, H-C3.3, H-C3.4b and the children H-C3.4a, H-C3.4c). The main family controls its own at 0.05. There is no correction across the two; the union bound across both families is 0.10. This sentence goes wherever C-3 results are summarised (Reporting rule R2).
4. No table is reused: every OpenML id the project has used, and every same-source copy of one, is excluded by script (Section 5.1, steps S1 and S2).
5. "Registered" is used only for items covered by the SHA-256 commitment submitted to OpenTimestamps calendars before the drand round (Section 7) and later attested in Bitcoin with a block time at least 2 hours before that round's time; a deviation is a dated amendment that voids "registered" for the affected item. Two layers are distinguished in the paper: the card (this file, frozen at sign-off, before validation) and the bundle (card, code, sign file, sources, transcripts; hashed and timestamped after validation).
6. The main study's verdicts are not re-read through C-3. H-C3.1 replicates H1 on new tables; it does not revise H1.
7. Class-D and class-B strata, the task split and the feature-count split are descriptive only.

Constants: the frozen `analysis/revamp/main/constants.py` keeps `HOLM_K = 3` and is not edited. C-3 reads `analysis/revamp/c3/c3_constants.py` (written by the lab-engineer to the contract of Section 10, in the C3a bundle): `HOLM_K_C3 = 4`, `GRAPH_W` and `GRAPH_G` of 6.5.2, `ALPHA_C3 = 0.05`, `VPR_ANCHOR = 0.05`, `SEPI_DFR = 0.01`, `BAR_4B = log(1.02)`, `BAR_4A = log(1.01)`, `H4C_TEST = "sign_zeros_not_favourable"`, `S5_REPORT_BAR = 0.005`, `SHARE_SUPPORT = 0.60`, `SHARE_REFUTE = 0.40`, `K_MIN_EVAL = 7`, `K_CAP = 20`, `POOL_N = 51`, `GPU_CEILING_H = 20`, `DRAND_OFFSET_S = 86400`, `OTS_MARGIN_S = 7200`, `MAX_SIGNED_FEATURES = 4`, `MIN_DISTINCT = 6`. R* is not a constant: it is computed from T0 by the rule of 6.10 item 9 and recorded in `C3_RECEIPTS.json`. The analysis calls `stats_exact.family_attainable(m, k=HOLM_K_C3)` explicitly.

## 5. The work items and compute follow the 51-table pool

### 5.1 W0: the eligibility population is the 51-table final list (rules verbatim from `c3_eligibility_final.md`)

The population is fixed by the file `research/revamp/design/c3_eligibility_final.csv` (rows with an empty `removal_reason`; 51 rows: 37 binary, 14 regression), produced by `python -I analysis/revamp/c3_build_eligibility.py --c3-final` from OpenML metadata only (caches `c3_openml_cache.json`, `c3_openml_cache_v2_extra.json`, `c3_openml_cache_final_extra.json`). The rules below are quoted from `c3_eligibility_final.md` l.11-28 and are frozen with it:

> **Red-team rule (REDTEAM_C3_v2.md finding 2, exact wording):** "any OpenML id present in `data/manifest.jsonl`, in any `runs/*/config.json` or `contexts_index.csv`, or in any earlier project ledger", executed by script at list-writing time and listed in the removal column (`previously_used_by_project`). Extended by the controller to every same-source or alias duplicate of such an id (name, non-empty original_data_url, explicit alias), whatever the role. Implementation reads: manifest `openml_id`; dataset-id lists in `runs/*/config*.json`; `dataset_id` in `runs/*/contexts_index.csv`; runs file names (`<id>__...`, `dataset_<id>`). Ledgers were not scanned (not in the controller brief; the manifest and runs already cover every id found by the red-team).
>
> Controller rules: (1) exclude OpenML 531 and any table whose OpenML description flags ethical-use concerns (regex below); (2) exclude tables whose licence is missing, NA or unknown; keep public, CC (incl. NC/SA), GPL, MIT, DbCL; no data are redistributed, only ids and derived results; (3) rule A1 (suites 271 and 269; preference TabArena > CC18/CTR23 > AMLB > lowest id; binary + regression); (4) near-source clusters: keep the table first in precedence order, drop the rest, logged.
>
> Near-source test (S6) and used-id same-source test (S2): equal normalised name, or equal non-empty original_data_url unless the URL is in GENERIC_URLS (index pages covering unrelated tables), or an explicit alias (NEAR_ALIAS, ALIAS) or both in HOUSING_FAMILY. S6 is greedy in precedence order and not transitive: a dropped table drops nothing.

with the constants `EXCLUDE_IDS_ETHICS`, `ETHICS_RE = r"ethic|racis[mt]|\bmoral"`, `LICENCE_UNKNOWN`, `GENERIC_URLS`, `NEAR_ALIAS`, `HOUSING_FAMILY` as listed in `c3_eligibility_final.md` l.15-26 and in the script, and the v1/v2 rules it builds on (OpenML task in TabArena v0.1, OpenML-CC18 or OpenML-CTR23, extended by AMLB suites 271 and 269 under rule A1; binary classification or regression; at most 100 features; at least 500 rows; not a study or development table or a same-source copy of one). Step counts (l.32-40): 107 to 75 (scope) to 60 (previously used, 15 removed) to 55 (same source as a used id, 5) to 54 (OpenML 531) to 54 (ethics regex, 0) to 53 (licence unknown, 1) to 51 (near-source cluster, 2).

Rulings recorded here so no ruling is left for after the draw (RT 11): no licence filter beyond rule (2); a data deposit, if any, excludes 44987 (non-commercial), 41540 (GPL-1) and 46930 (CC BY-SA); multi-class tables carry `scope:multiclass` in the removal column; the data-steward built the list and the controller wrote the rules; 574 and 42705 stay because their shared URLs are generic index pages (GENERIC_URLS). Breast-w (OpenML 15) stays: the red-team ruled that it fails all four same-source tests against wdbc (1510), shares no row or column with it, and that excluding it now would be an ad hoc rule applied to one table, likely to lower K, which is exactly why the choice must not be made on yield (`REDTEAM_C3_v3.md` Part 3g). The controller records the ruling in the decision ledger before validation (Section 7 step 0) with the reason "rule-consistent, not yield-based"; the paper states the family relation. The list is not changed after this card is signed.

Large tables (42728 with 10 M rows, 42732 with 2.2 M) need no special rule: the frozen loader caps every table at 3,000 rows by a fixed-seed uniform subsample after de-duplication (`data_loader.py` l.120-123). Downloads: before the commitment, the 37 binary files for the label counts of the frame rule (6.10 item 5; EST upper bound 1.1 GB in total); after the ordering, the regression tables to be run. Each file is far below the 5 GB line; the largest, 42728, is about 0.8 GB (`c3_eligibility_final.md` l.42).

### 5.2 W1 to W4: the runs repeat v2 with A2 and the trees on all signed features

- W1: TabPFN-3.5 pinned, `n_estimators = 2` (`analysis/revamp/main/models.py` l.112), frozen audit grid (21 in-support quantiles plus the own value), tolerance 1e-3, 200 probe rows per outer fold, 5 outer folds, split seed 0, 3,000-row cap. The jitter-floor pass of the frozen executor (`executors.py` l.555-587) writes each table's `floors/<id>.json` in W1, before any curve is read; nobody sets a floor by hand (RT 7e).
- W2: CPU post-processing of the W1 curves: DFR, S5, S6, reversals removed, slope-disagreement share.
- W3: the frozen rule R of AM-15B (`AM15_RULE_PROPOSAL.md`, md5 in `C02_FREEZE_AM15.md5`). Definition (this card defines it; it is not a reading of other code, RT 7c): A2 is the grid-PAVA repair applied jointly to every evaluable signed feature of the table (at most four, 6.9 item 6), through the frozen A2 executor of the main study; A4, A6, A17 are constrained on exactly the same features with the same signs; 16 configurations per outer fold; seed 0 only. If the frozen executor cannot take this feature set, `run_c3.py` fails its test T-R1 (Section 10.5) before C3a and the card is amended before validation, never after. `run_c3.py` also stores the outer-fold predictions of A1 and A2 so that S6j (6.4) can be computed, and the rule's choice per outer fold so that structural zeros of H-C3.4c are identified from choices, not from floating-point equality (6.4).
- W4: TabICLv2 pinned, `n_estimators = 2` (`models.py` l.120); one timing unit first.
- Negative controls (pipeline checks, no verdict; RT 14): exact pass condition, native monotone arms A4, A6, A17 give VPR exactly 0 on every signed feature. A failure drops the affected table from every test by rule and is listed; no amendment, no sign flip, no tolerance change. The flipped-sign audit of the native arms is descriptive and never halts the run.

| Quantity (EST, v2 Section 5.2 per-unit costs) | K = 7 | K = 12.7 (expected at 25 %) | K = 20 (cap) |
|---|---|---|---|
| GPU-h (W1 + W4 + W3 A2 pass, 0.95 per table) | 6.7 | 12.1 | 19.0 |
| CPU-h on 24 cores (W3 trees plus post-processing, about 0.41 per table) | 2.9 | 5.2 | 8.2 |

Sign validation (Section 6.10) costs 102 validator calls (51 tables x 2 validators, each call also answering the two frame-control items), 4 canary calls, and up to three fetch attempts per cited source; no GPU. Calendar (PROPOSAL): validation about 1 day; commitment and OpenTimestamps submission; drand round R* at least 24 h after T0; then about 5 to 7 working days of runs.

## 6. The preregistration card C-3 is the part that is frozen

### 6.1 Claim, mechanism and competing explanations

Primary claim: on the binary and regression tables of a fixed list that excludes every table the project used, and that pass a sign validation fixed, run and timestamped before any model sees them, unconstrained in-context foundation models violate documented feature directions, the violations reverse a measurable share of decisions at a reference cut, and the AM-15 selection rule costs less than 2 % in loss on the typical table (a convention borrowed by analogy from the project's price vocabulary, not a use-derived threshold; Section 2).

Mechanism: in-context transformers condition on training rows without a monotonicity prior, so the output along a feature can move against the documented direction; a decision changes only where the output crosses the cut.

Competing explanations and the test or check that addresses each: (a) the first set favoured violations (new draw; H-C3.1, H-C3.2); (b) the pair rate is driven by flat regions (tolerance 1e-3 of range, flat-row and minimum-pair exclusion, frozen); (c) violations rarely cross a decision cut (H-C3.3, with S5 beside); (d) the documented sign is wrong for the data, or a validator answered in the wrong frame, so a "violation" is a sign error (frame rule and two frame-control items per table, 6.10 items 5 and 7; descriptive slope-disagreement share, 6.8); (e) violation is generic to flexible learners, not to foundation models (A3 LightGBM VPR in the same sentence, R7); (f) the rule worked only on the tables that built it (H-C3.4b); (g) the rule is no better than a constant action (H-C3.4c); (h) repair trades reversals for decision errors (S6, estimation only).

### 6.2 Population, scope and the reference cut

- Population: the tables of the 51-table list that pass the sign validation of 6.10 (all 51 validated before the commitment), at most 20, the drand round ordering them only for the cap and the cost stop. Claims extend no further (6.13).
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

Five outer folds, 200 probe rows per fold (`engine.probe_rows(seed*100 + fold, n_test, 200)`), the frozen in-support grid, tolerance 1e-3, the W1 floor file, 3,000-row cap (fixed-seed uniform subsample, `data_loader.py` l.120-123), split seed 0, TFM `random_state` 0, frozen `main_config.json` and `constants.py`. Arms: A1 TabPFN-3.5 and A2 its grid-PAVA repair; A13 TabICLv2; A3 LightGBM unconstrained; A4, A6, A17 native monotone trees, 16 configurations each. Foundation models untuned. Environment `.venv-am17`, lock check not bypassed. Positive label of each binary table: the label fixed by the frame rule of 6.10 item 5 and written to the table metadata before validation. The choice of positive label cannot steer VPR, DFR or S6: replacing the output f by 1 - f, the cut c by 1 - c and the sign by its opposite leaves every pair violation identical and every wrong-way decision change identical except at outputs exactly equal to c (rule C4); the foundation models themselves may respond slightly to the label encoding, which is why the label is fixed by rule (test T-A16, Section 10).

### 6.4 Endpoints are defined in code terms

- VPR (H-C3.1, H-C3.2): the frozen E1 endpoint (`endpoints.curve_vpr`), pooled over folds per feature; table value = `numpy.median` over the table's signed features (with an even count, the mean of the two middle values; RT 7d).
- DFR (H-C3.3): `am15_flips.flip_counts(x, F, sign, c, 1e-3, floor)`, pooled over folds per feature as flip_rows / rows; table value = `numpy.median` over features. Wording: "DFR (G = 21 grid points plus the own value) is the share of probe rows with at least one wrong-way decision change between adjacent grid points at the reference cut; it is an upper bound on rows with a net wrong-way change and grows with G." SEPI = 1 % of probe rows is a convention (one decision in a hundred), chosen before C-3 outcomes and after seeing the exploratory DFR; it is not a harm threshold.
- S5 (estimation; required companion of H-C3.3, R4; part of E2's route): over the same included rows as DFR, the share of rows whose decision at the highest in-support grid point is on the wrong side of the decision at the lowest grid point in the documented direction, with the end-to-end change beyond the tolerance (sign x (f_high - f_low) < -1e-3 x range). Grid-invariant; a lower bound on rows with a wrong-way net change. Reported with the HL estimate and the exact one-sided 95 % HL lower bound (`hl_interval(x, level = 0.90)` lower end) and the exact two-sided 95 % interval. Implemented in `c3_power_v3.stage_s5` for planning; `analyze_c3.py` uses the same definition.
- S6 (estimation; replaces the NG of v2; stat F1, RT 3): per signed feature f, over included rows whose own value of f is not missing, S6_f = (err_A1 - err_A2f) / rows_own_f, where err counts rows whose decision (output at or above c) disagrees with the truth (label equal to the positive label; for regression y at or above c), A1 output = the curve value at the row's own grid node, A2f output = `repairs.grid_pava_readoff` of that curve at the own node. Rows with a missing own value leave the denominator. Table value = median over features; reported per 100 rows with the exact two-sided 95 % interval. Positive S6 means the single-feature repair reduces decision errors at the realised value. "Reversals removed" (= DFR of A1, since grid PAVA leaves no wrong-way pair) is printed separately; the two are never subtracted from each other.
- S6j (estimation; E2 Q3.3): the same error change for the deployed joint A2 arm against A1 on the outer test rows of W3, at the reference cut, from the stored outer predictions; table value per 100 rows with the exact interval.
- Regret (H-C3.4b, H-C3.4a): as AM-15B (`analyze_am15_rule.py`, `_series_for_unit` and `estimate`), per table log(L_R / L_oracle), oracle = the fixed action with the lower outer loss, seed 0. The located quantity is the Hodges-Lehmann pseudo-median (the location the signed-rank test controls under symmetry; RT 5); "typical table" means the pseudo-median. Two biases: the oracle is picked on the same outer losses (regret biased upward, conservative for "below"); one seed raises per-table noise (median single-seed regret SD 0.0085, P2 noise.summary) [planning only, not citable].
- Rule versus fixed actions (H-C3.4c): per table d_A2 = log(L_R / L_A2) and d_G = log(L_R / L_G), with A2 = always the repaired foundation model and G = always the tree action of AM-15B (the `rule.G` field), pooled over folds as `_series_for_unit`, seed 0. Structural zero (red-team N4): when the rule chose A2 in every outer fold, d_A2 is set to exactly 0, and when it chose G in every outer fold, d_G is set to exactly 0; this is read from the stored rule choices, never from a floating-point comparison of losses. Zeros are kept in the H-C3.4c test (6.5.1).

### 6.5 The hypotheses form one graph with four primaries and two children

#### 6.5.1 Hypotheses

H-C3.1 to H-C3.4a are exact one-sided signed-rank tests over the m tables with a non-zero difference from the bar (`stats_exact.signed_rank_exact`; zeros dropped, midranks, exact enumeration, m at most 20 within `ENUM_MAX_M = 22`). H-C3.4c uses exact sign tests that keep zeros (below).

- H-C3.1 (null: median VPR(A1) at most 0.05; alternative greater). The violation rate of documented directions by unconstrained TabPFN-3.5 exceeds 0.05 on the accepted set.
- H-C3.2 (same for VPR(A13)). The violation rate by unconstrained TabICLv2 at `n_estimators = 2` exceeds 0.05 on the same set.
- H-C3.3 (null: median DFR(A1) at most 0.01; greater). Wrong-way decision reversals of TabPFN-3.5 at the reference cut exceed one probe row in a hundred.
- H-C3.4b (null: median regret at least log 1.02; less). The AM-15 rule costs less than 2 % in loss on the typical unseen table (pseudo-median); 2 % is a convention borrowed by analogy from the project's price vocabulary, not a use-derived threshold (Section 2).
- H-C3.4a, child (null: median regret at least log 1.01; less). The rule costs less than 1 %.
- H-C3.4c, child (red-team N4). For each fixed action c in {A2, G}: null P(d_c < 0) at most 1/2; alternative P(d_c < 0) > 1/2, that is, the median of d_c over tables is below 0 with tables where the rule equals the fixed action counted (d_c = 0 is "not better"). Test per contrast: exact one-sided sign test over all n_4c usable tables, p_c = P(Binomial(n_4c, 1/2) >= number of tables with d_c < 0). H-C3.4c null: at least one of the two nulls is true; p_4c = max(p_A2, p_G) (intersection-union, Berger 1982), valid at any level without adjustment. No margin. Wording when rejected: "on the typical table (more than half of the tables) the rule has strictly lower loss than always using A2, and, separately, than always using the tree". Why the change: v3 dropped zeros, so a table where the rule never left A2 did not count, and the test answered "among tables where the rule differs from A2", a set defined by the rule's own choices; the sign test keeps every usable table, so it tests the typical-table statement as worded. Its minimum p is 2^-n_4c.

#### 6.5.2 The graph

Graph (Bretz et al. 2009, Algorithm 1), alpha 0.05 (v4; reallocation of the children's weights, rule below):

| Node | Initial weight | Outgoing edges |
|---|---|---|
| H1 | 1/4 | 1/3 each to H2, H3, H4b |
| H2 | 1/4 | 1/3 each to H1, H3, H4b |
| H3 | 1/4 | 1/3 each to H1, H2, H4b |
| H4b | 1/4 | 1 to H4a |
| H4a | 0 | 1/2 to H4c; 1/6 each to H1, H2, H3 |
| H4c | 0 | 1/3 each to H1, H2, H3 |

Procedure: (1) among unrejected nodes with weight above 0, reject any H_j with p_j <= w_j x alpha (several: smallest p_j / w_j first, ties by node order H1, H2, H3, H4b, H4a, H4c); (2) on rejecting H_j, w_l <- w_l + w_j g_jl for every remaining l, and g_lk <- (g_lk + g_lj g_jk) / (1 - g_lj g_jl) for remaining l not k; (3) repeat until no node can be rejected.

Reallocation rule (controller decision 5; statistician `STAT_SIGNOFF_C3_v3.md` section 2, last note; red-team N4c and N9): weight follows planning power within the H-C3.4 branch. The child with non-zero planning power (H-C3.4a) receives all of H-C3.4b's weight; the child with planning power 0.00 (H-C3.4c) receives only half of H-C3.4a's weight after H-C3.4a is rejected; the other half returns to the primaries. Both reviewers' reasoning supports this: the statistician noted that an edge H4b to H4a with weight 1 and H4a to H4c with 1/2 "would cost the primaries less"; the red-team noted that v3 "permanently strands half of H4b's weight on H4c at power 0". The change was decided before any C-3 outcome exists and is evaluated on the same simulated draws as v3 (P4).

Levels (F4 min_level_over_720_orders, all feasible rejection orders enumerated): H1, H2, H3, H4b start at 0.0125; after one rejection among H1 to H3 the others hold 1/3 (0.0167); after two, 1/2 (0.025); after H1, H2, H3, H4b alone holds 0.05. H4a's smallest level is 0.0125 (it inherits H4b's whole weight, at least 1/4); H4c's smallest level is 0.00625. The children cannot be rejected out of order: H4a only after H4b, H4c only after H4a (F4 self_test).

Parking, compared with v3 (F4 self_test; the same p-values in both graphs): when H1, H2, H4b are rejected and H4a is not, the last primary H3 holds 0.025 in both graphs (H4b's weight sits on H4a); when H4a is also rejected, H3 holds 0.035 in v4 against 0.0295 in v3, because half of H4a's weight returns to the primaries instead of passing to H4c. Planning power: H4a rejected at K = 12 rises from 0.10 to 0.16 (optimistic); H1 to H3 gain at most 0.010 in any fixed-K cell; H4b is unchanged in every cell; H4c stays 0.00 (P4 change_vs_v3_fixedK, fixed_K).

FWER (F4; re-simulated for v4 in the logic of `c3_power_v3._self_test`, extended to every configuration of true nulls as the statistician did): 47 configurations of true nulls consistent with the nesting (H4b's null true implies H4a's null true) times two dependence structures (independent; all true-null p equal), false nulls at p = 1e-12, nested p_4a >= p_4b, the H-C3.4c p uniform at the boundary of its null, 40,000 draws per cell. Largest cell 0.0519 (true nulls H2, H3, H4c, independent; Monte Carlo SE 0.0011 at 0.05); a 400,000-draw repeat of that cell gives 0.0492 (SE 0.0003). Global null, independent: 0.0489 at 400,000 draws, exactly 1 - (1 - 0.0125)^4 = 0.0491. The graph is a weighted-Bonferroni closed procedure (Bretz et al. 2009), valid under any dependence, and p_4c is a valid p-value for its null, so the family is valid by construction; the simulation is a check (FWER at most 0.05 within Monte Carlo error). The self-test (F4 self_test, ten cases) is copied into `analysis/revamp/c3/tests/test_analyze_c3.py` (Section 10.4).

Why H-C3.4c stays in the graph: a sentence that recommends the rule is a confirmatory claim and needs error control (E2's required change, `C3_ACCEPT_E2.md` Q1; kept at re-acceptance). On the seen tables the rule did not beat always using A2: HL of log(L_R / L_A2) +0.0055 [-0.0128, 0.0209], 9 tables; against always-tree -0.020 [-0.046, -0.003] (`runs/C02-am15-rule/analysis.json` secondary; P3 power.seen_rule_vs_fixed) [planning only, not citable]. Planning power of H-C3.4c is 0.00 in every cell under both the v3 test and the v4 test (P4 fixed_K: H4c_rej and H4c_rej_v3test_v4graph). Its preregistered role is therefore a gate on recommending sentences whose expected outcome is "not shown"; the card says so before validation (red-team N4c).

#### 6.5.3 H-C3.5 is withdrawn from the family and its question becomes estimation only

Decision (v3, unchanged): demote, family k = 4. Scientific grounds:
1. The v2 quantity NG was DFR minus about 0.002 (extra errors HL 0.0018 [0.0000, 0.0058] on the seen tables, P2 extract [planning only, not citable]), so H-C3.5 repeated H-C3.3 at a bar of about 0.012; it was not an independent test (stat 2.2; RT 3d).
2. The honest independent estimand is S6, the change in decision errors at the realised value. Grid PAVA changes the own-node output only when the own node sits in a violating block, and the decision changes only if that change crosses the cut, so S6 is near zero by construction: on the seen tables S6 HL -0.0018 [-0.0058, 0.0000], negative on 6 of 13 tables, zero on 6, positive on 1 (P3 extract_s5.summary and per_table) [planning only, not citable]. A superiority test of S6 above any useful bar has power near zero; a non-inferiority test would need a margin chosen now, after these values were seen, and would then be very likely to pass. Neither test can change our mind at K about 8 to 13.
3. Estimation answers the question without spending alpha: S6 and S6j with exact intervals, "reversals removed" beside, and a reporting rule that bars "decision gain" unless the S6 lower bound is above 0 and states that S6 is outside the error-controlled family (R5, stat G4).
4. The weight freed raised the initial level of H-C3.3 and H-C3.4b from 0.01 to 0.0125.
5. Decider routes stay reachable and were re-accepted (Section 3).
The label H-C3.5 is not reused.

#### 6.5.4 Attainability, ties and intervals

Attainability (stat v1 fix 1a; F3; stat G1 adapted to the v4 graph): "A one-sided exact test reaches 0.0125 only with at least 7 non-zero differences (2^-7 = 0.0078; 2^-6 = 0.0156 > 0.0125); the analysis passes k = 4 to the attainability check explicitly. A test with fewer than 7 tables with a non-zero difference from its bar (m after zeros are dropped) is reported NOT EVALUABLE, counts as not rejected, and the family size stays four." G1 in the v4 graph (the statistician's text, with the levels of the v4 graph; the rules are verbatim): H-C3.4a starts at level 0.0125, because it receives all of H-C3.4b's weight, and is attainable with m at least 7. H-C3.4c starts at level 0.00625 and is attainable only with at least 8 usable tables (n_4c, zeros included, for each contrast); with 7 it can be rejected only if H-C3.4a was rejected at a weight of at least 0.3125 (in the enumerated orders, at least 1/3: one primary rejected before H-C3.4a; F4 h4a_weight_needed_for_h4c_level_ge_2pow_minus7) or later rejections raise its weight to at least 0.15625. Where the number of tables is 7 and the test cannot reach its level, the line reads NOT ATTAINABLE, not NOT SHOWN. H-C3.4c is NOT EVALUABLE also when H-C3.4b or H-C3.4a is NOT EVALUABLE. Minimum one-sided p at 7, 8, 12, 16, 20 tables: 0.0078, 0.0039, 2.4e-4, 1.5e-5, 9.5e-7 (F4 attainability).

Ties and intervals (stat v1 fix 1b; F4 of v2): "Zero differences are dropped and midranks are used; the exact sign-flip enumeration is run. The Holm order is by p-value. The verdict is set by the graph test and the share-of-tables rule." (This sentence applies to H-C3.1 to H-C3.4a; H-C3.4c keeps zeros, 6.5.1.) The HL bound printed beside each verdict is the one-sided exact bound at the node's final local level t (`hl_interval(x, level = 1 - 2t)`, lower end for H1, H2, H3, upper end for H4b, H4a and, per contrast, H4c), plus the two-sided 95 % interval as a descriptive. For H-C3.4c the HL bound includes the zeros (`hl_interval` uses all finite values) and is descriptive beside a sign test. A node whose final weight is 0 (a child whose parent is not rejected) has no bound at its local level; the descriptive two-sided 95 % interval is the only interval printed. "Tested at the same t" for a child reads: tested at the weight it received from its parent when the parent was rejected, plus any weight passed on later. If tie handling makes the test and the bound disagree, the test decides and the disagreement is printed.

### 6.6 The outcome classes are mutually exclusive by construction

Each hypothesis receives exactly one class, assigned in the order listed; the first class whose condition holds is the class. "Usable" tables are those that completed every arm of the test (6.9); m is the count of usable tables with a non-zero difference from the bar. The share rule uses usable tables as denominator, zero differences counting as not above the bar. Confirmatory status is per hypothesis: with K = 7 and any exact zero, that hypothesis is NOT EVALUABLE (stat G6, verbatim). A node can be rejected and the class still INCONCLUSIVE (between 40 and 60 % of tables above the bar); the paper then reports the rejection and the share (stat G3, verbatim).

H-C3.1, H-C3.2, H-C3.3 (bar b = 0.05, 0.05, 0.01; x = VPR(A1), VPR(A13), DFR(A1)):
1. NOT EVALUABLE: m < 7.
2. SUPPORT: the node is rejected by the graph AND more than 60 % of usable tables have x above b.
3. REFUTE (interval rule, outside the error control): HL median of x at most b AND (the exact two-sided 95 % upper bound at most b OR at most 40 % of usable tables have x above b) (stat F2).
4. INCONCLUSIVE: otherwise.

H-C3.4 (one class from H4b and H4a; RT 5; stat G1):
1. NOT EVALUABLE: m < 7 for the test of log 1.02.
2. BELOW 1 %: H4b and H4a both rejected AND at most 40 % of usable tables have regret above log 1.01.
3. BELOW 2 %: H4b rejected AND at most 40 % of usable tables have regret above log 1.02. The line adds the 1 % rung's state: "1 % not shown" (H4a not rejected or its share condition fails) or, where H4a's m is 7 and its final level is below 2^-7 (impossible in the v4 graph, kept for completeness), "1 % NOT ATTAINABLE".
4. NOT SHOWN BELOW 2 %: otherwise. When H4b is rejected but more than 40 % of tables exceed 2 %, the line reads "pseudo-median below 2 %, more than 40 % of tables above 2 %".
Beside, descriptive: the exact one-sided 95 % HL lower bound against log 1.01 and log 1.02; the shares of tables above 1 % and 2 %; the largest regret; the regret of always-A2 and of always-tree with the same estimate, interval and shares, in the same format (no verdict word for them).

H-C3.4c (v4; red-team N4; stat G1):
1. NOT EVALUABLE: fewer than 7 usable tables for H-C3.4c (n_4c < 7), or H-C3.4b or H-C3.4a is NOT EVALUABLE.
2. NOT TESTED: H-C3.4a not rejected, so H-C3.4c never received weight; the line reads "not tested (its gate, regret below 1 %, was not passed)".
3. NOT ATTAINABLE: H-C3.4c received weight, but 2^-n_4c exceeds its final local level (possible only at n_4c = 7, 6.5.4).
4. BEATS BOTH FIXED ACTIONS: H4c rejected by the graph.
5. NOT SHOWN TO BEAT BOTH FIXED ACTIONS: otherwise; the line names the fixed action with the lower median d (including zeros).
Beside, descriptive, per contrast: the number of tables with d_c < 0, = 0 (structural zero) and > 0; the HL estimate and exact two-sided 95 % interval of d_c including zeros.

### 6.7 The joint result reads by pattern

Rows are additive; any pattern that matches no row is "any other pattern" (stat G3, verbatim). Every row that matches is printed, in the order of the table; the paper reads each matching row's sentence.

| Pattern | Reading in the paper |
|---|---|
| H-C3.1, .2, .3 SUPPORT; H-C3.4 BELOW 1 % | Violations of documented directions generalise to the accepted unseen tables in both models, reverse decisions above 1 % of probe rows at the reference cut, and the rule's typical cost is shown below 1 %. |
| as above with H-C3.4 BELOW 2 % | Same, with the rule's typical cost not material by the registered convention (2 %, borrowed by analogy from the project's price vocabulary, not a use-derived threshold), not shown negligible, with the share above 2 % and the largest regret (R1, R20). |
| H-C3.4c BEATS BOTH | On more than half of the tables the rule has lower loss than either fixed action; a recommendation of the rule is allowed (R3). |
| H-C3.4c NOT TESTED, NOT ATTAINABLE or NOT SHOWN | The rule's cost is bounded or not, as H-C3.4 says, but it was not shown to beat always choosing a fixed action; no sentence recommends the rule (R3); non-rejection is never read as "the rule is worse". |
| H-C3.1 SUPPORT, H-C3.3 INCONCLUSIVE or REFUTE | Violations are common but rarely change a decision at the reference cut. |
| H-C3.1 REFUTE | The first-set result did not carry over to the accepted unseen tables; reported first; title and abstract narrowed. |
| H-C3.2 REFUTE with H-C3.1 SUPPORT | The violation is specific to TabPFN-3.5 among the two at matched estimators; the exploratory "not specific" sentence is withdrawn. |
| H-C3.4 NOT SHOWN BELOW 2 % | The rule's cost is not bounded on unseen tables; any recommendation based on it is withdrawn. |
| A primary rejected with class INCONCLUSIVE | The rejection and the share of tables above the bar are reported; no SUPPORT word (stat G3). |
| S6 lower bound not above 0 | Repair is not recommended on decision grounds; its decision effect at the realised value is reported with its interval as an estimation-only quantity outside the error-controlled family (R5). |
| 7 to 11 accepted tables | All hypotheses are reported with their classes; the paper states that both E1 and E2 pre-committed to PARTLY below 12 tables. |
| Fewer than 7 accepted tables | No class is assigned; C-3 is estimation only (attainability); K and the yield are reported as findings. |
| Any other pattern | Each hypothesis is reported with its own class; no joint statement is made (stat F7). |


### 6.8 Estimation only (no verdict word, exact intervals)

S5 (also a required companion of H-C3.3); S6 and S6j; reversals removed; TabICLv2 minus TabPFN-3.5 VPR (paired HL); S1 pair flip rate PFR; S2 DFR at the sensitivity cuts and at documented cuts; S4 DFR and VPR of LightGBM A3 and the A1 minus A3 HL difference; slope-disagreement share (RT 6 iii: the share of signed features whose unconstrained A1 curve, averaged over included probe rows, changes from the lowest to the highest grid point against the documented sign); price of A2 against A1; class-D and class-B strata; binary against regression split; tables per task and per number of signed features; the yield (accepted / 51) and the metadata profile (n, p, task, suite) of accepted against rejected tables. Added in v4: DFR and S5 over binary tables alone and over regression tables alone, each with HL and exact two-sided 95 % interval, printed beside H-C3.3 (E2's stated reading, Section 3); DFR and VPR for binary tables with a minority share below 10 % against at least 10 % (red-team N11: the minority-positive frame puts the prevalence cut in the densest part of the output for rare classes, a case the seen tables do not represent); the validation record per validator (canary result, frame-control failures, share of passages that failed the check, share of features answered "none", disagreements), and the rejection reasons with counts (6.10 item 8); per H-C3.4c contrast, the counts of tables with d below, equal to and above 0. "Beats", "validates" and "optimal" are banned for estimation-only quantities.

### 6.9 Exclusion rules and table counts

1. A table enters a test only if every arm of that test completed seed 0 (H-C3.1: A1; H-C3.2: A13; H-C3.3 and S5, S6: A1 curves and labels; H-C3.4b, .4a, .4c: A2, A4, A6, A17 with all five folds and the rule fields). Per-test table counts and lists are reported; the list of tables dropped from H-C3.2 is printed beside its verdict (E1 Q3.4).
2. Crash, defect and breach (RT 7f; red-team N8): a crash (process ended without an arm error: driver fault, power loss, interruption) is resumed from the last checkpoint and is never a drop; any NVIDIA driver error stops all GPU work until the owner decides. A defect is an exception raised in project code (`analysis/revamp/c3/`, the frozen loader or executors), not inside a model library: the launcher halts all tables, the defect is fixed by a dated amendment that applies to every table, the affected table restarts from its first unit, no table is dropped for it, and "registered" is voided only for the amended code item (Section 4 item 5). A breach is a memory-cap error or the same exception raised inside a model library on two consecutive attempts; it drops the table from the tests that need that arm and is written to the completion file before any analysis. The class of each exception (defect or breach) is decided by the file of the innermost project frame in the traceback, by script (Section 10.5), not by a person.
3. Rows with fewer than five admissible pairs and flat rows (range below 100 times the floor) are excluded as in the frozen endpoint; shares reported.
4. Feasibility rule for binary tables, by the frame script before validation (in C3a), from the label counts of 6.10 item 5 and the OpenML row count: a table whose minority class would have fewer than 25 rows after the 3,000-row cap (minority share x min(n, 3,000) < 25) is rejected and logged.
5. No table is dropped after an outcome is seen, except by the blind cost stop of 6.11, a breach (item 2) or a failed negative control (5.2). Tables are never replaced; the rank order decides.
6. Evaluable signed features (controller decision 4; red-team N6b): the metadata rules (6.10 item 6) cannot see distinct-value counts, so at load time, before any model is called, `run_c3.py` keeps a signed feature only if the frozen loader keeps the column and the loaded table has at least 6 distinct values in it (`MIN_DISTINCT = 6`; fewer cannot give 5 admissible grid pairs, `MIN_ADMISSIBLE_PAIRS = 5`). The table's features are the first four evaluable signed features in OpenML feature index order. The list is written to `runs/C3-main/features/<id>.json` and hashed before the first model call (Section 10.5). A table with no evaluable signed feature is dropped from every test before any model call, logged, and counted in the yield as "accepted, not evaluable". This uses feature values, never a model output or a label-model relation.

### 6.10 The sign validation, the commitment and the ordering are fixed before any beacon randomness exists

1. Order of operations (controller decision 1; red-team N1, N2; v2 RT 1). (a) This card is signed by the statistician and the red-team and the sign-offs are recorded. (b) The code of Section 10 is written and its tests pass; dry run and real-model smoke run (6.11); statistician check of `analyze_c3.py`. (c) Frame script on all 51 tables (items 5, 6). (d) Protocol lock (item 4). (e) Canary (item 7). (f) Sign validation of all 51 tables in OpenML id order (items 7, 8). (g) Sign derivation by script; K_pass known. (h) Commitment file. (i) SHA-256 manifest and md5 freeze C3a (items 2, 3). (j) Commitment ledger row (item 10). (k) OpenTimestamps submission; T0 and R* (item 9); public copies. (l) After R* is published: ordering by the lab-engineer and by Codex (item 11). (m) Download of the accepted tables, load-time feature check (6.9 item 6), GPU run in rank order. (n) OpenTimestamps upgrade and verification on any machine (item 13), before the analysis opens any outcome. (o) Analysis. No model output on any pool table exists before (m); the beacon randomness does not exist before (l); the sign file is fixed at (g) and hashed at (i).
2. Commitment content (controller decisions 1 and 2; stat F5; RT 1). One bundle, hashed after validation and timestamped before R* exists: this card as signed; the eligibility list with its builder and caches; `c3_constants.py`; the frame script, its cache and `C3_FRAMES.csv`; the protocol, prompt template, validator record, canary transcripts; every validator raw output and transcript with `RAW.sha256`; every fetched source snapshot, its extracted text and `sources/INDEX.csv`; `C3_SIGNS.csv` and `C3_REJECTIONS.csv`; the runner, sign-derivation and draw scripts; `run_c3.py`, `analyze_c3.py`, the launcher; all tests; the dry-run and smoke outputs; `c3_power_v4.py`, F4 and P4; `requirements.lock`; the commitment file. Exact list and order: Section 7.
3. Hash: SHA-256 of every bundle file, written to `research/revamp/c3/C3a_BUNDLE.sha256`; the commitment digest is the SHA-256 of that manifest. md5 freeze lists (label C3a) are kept for `--verify`; commitment, timestamp and rank key use SHA-256 only (RT 8).
4. Protocol lock and single validation run (red-team N2c). Before the first validator call the controller writes one decision-ledger row with the key `c3_protocol_sha256`: the SHA-256 of a manifest of `C3_SIGN_PROTOCOL.md`, `prompts/validator_prompt.txt`, `C3_VALIDATORS.json`, `c3_label_frame.py`, `C3_FRAMES.csv`, `c3_validate.py`, `c3_signs.py`, `c3_constants.py` and `c3_eligibility_final.csv`. `c3_validate.py` refuses to start unless exactly one such row exists and matches the files on disk, and refuses if any raw output file already exists. Validation runs once. A second validation run for any reason other than the transport retry of item 7 voids the validation; the owner then decides between stopping C-3 and re-issuing this card as v5 with a new protocol row, and either choice is reported. Pilot runs of the validators on pool tables before the protocol row cannot be excluded by any external record; they could change only which tables are signable, without any model output on any pool table (none exists: Section 5.1 S1, S2), and the paper says so (R22).
5. Frame rule (RT 6, 7a, 7b; controller decision 4). Positive label of a binary table: the minority class by label counts (ties: the first value in OpenML's nominal order). The counts come from the OpenML feature record of the target if it carries per-value counts; otherwise from the target column alone of the OpenML parquet file (column projection; no other column read; file SHA-256 recorded). The stored feature records of this project carry name, type, three flags and the missing count and no per-value counts (`data/raw/openml_meta/c02_dataset_1590.json`), so the second path is expected; it downloads the 37 binary files (EST upper bound 1.1 GB, sum of `est_raw_bytes_upper` in `c3_eligibility_final.csv`; largest 0.28 GB), recorded by the data-steward. This is the only data read before the commitment: labels only, no feature value, no model output; the choice of label is neutral for VPR, DFR and S6 (6.3). The label becomes `pos` in the table metadata, so the code's positive label and the validators' frame are the same object. The feasibility rule (6.9 item 4) uses the same counts.
6. Eligible columns and feature order (controller decision 4; red-team N6b). Eligible: features whose OpenML feature record has `data_type` numeric, `is_target` false, `is_ignore` false and `is_row_identifier` false, and that are not the default target. All four fields are asserted present by the frame script; a missing field stops the script (no fallback to data). The v3 criterion "at least 6 distinct values" cannot be computed from OpenML metadata and is dropped from this rule; distinct values are checked at load time before any model call (6.9 item 6). Nominal columns are not eligible. Feature order: OpenML feature index. `C3_FRAMES.csv` also records, per table, the number of eligible columns and whether it is 0; the number of tables with at least one eligible column is an outcome-free upper bound on K, known before validation (red-team N6a).
7. Sign validation protocol (`research/revamp/c3/C3_SIGN_PROTOCOL.md`, prompt template `research/revamp/c3/prompts/validator_prompt.txt`, validator record `research/revamp/c3/C3_VALIDATORS.json`; red-team N2; v2 RT 6 residual).
    - Validators: V1 = Codex CLI `codex exec` in its read-only sandbox; V2 = Claude Sonnet through the Claude Code CLI in non-interactive print mode with model Sonnet (v3's Agent-tool route is dropped because a subagent runs inside the controller's session and context). Never Fable, never Opus. The exact flags are taken from each CLI's `--help` at the pinned version, not from memory, and recorded with the CLI versions and the model id strings as each tool reports them in its machine-readable output; if a tool reports only an alias, the alias is recorded and the paper says so.
    - Clean environment (controller decision 1): every call runs from a fresh working directory outside the project tree, created by the runner for that call, containing only the frozen protocol file, the prompt rendered for that table, `c3_eligibility_final.csv` and the table's metadata file (name, OpenML description, eligible columns with data types and the two control columns, frame sentence, source link). No access to `runs/`, the paper, the ledgers or this card. User-level and project-level instruction and memory files and all tools (shell, file, web) are disabled by the CLIs' documented settings, recorded in `C3_VALIDATORS.json`. The transcript of every call is checked by script; any tool call, file read or web access voids that validator's output for that table.
    - Canary: before validation, each validator receives, from an identical fresh directory, a canary prompt on a dummy table that is not in the pool, asking it to list any project, hypothesis, file, prior result or instruction it has been given beyond the supplied files. The canary fails if the answer contains any token of the fixed list `CANARY_TOKENS` in `c3_constants.py` (PRP4, C-3, C02, monoton, foundation model, TabPFN, TabICL, sign file, violation, proctor). A failed canary blocks validation until the environment is fixed; fix and re-run are logged; canary calls are not validation calls and are kept in the bundle.
    - Frame-control items: two synthetic columns per table, `ctrl_a` and `ctrl_b`, at positions in the column list fixed by script from SHA-256 of `<id>|ctrl` and recorded in `C3_FRAMES.csv` before validation. Binary: `ctrl_a` "a score constructed so that higher values mean that class <pos> is more likely" (correct answer +), `ctrl_b` "a score constructed so that higher values mean that class <pos> is less likely" (correct answer -). Regression: `ctrl_a` "a noisy measurement of <target>" (+), `ctrl_b` "a quantity constructed to decrease when <target> increases" (-). No passage is required for them. A validator that does not give + for `ctrl_a` and - for `ctrl_b` has failed the frame for that table: its answers for that table are void, so no feature of the table can be signed and the table is rejected "frame control failed". Residual, stated: a validator can pass both controls and still answer a real feature in a semantic frame; that is possible and undetected; the slope-disagreement share is printed beside VPR (R8).
    - Input per table, identical for both validators: as above; the frame sentence is "positive class = <label>; give the direction of the effect of each feature on the probability of this class" or "target = <name>; give the direction of the effect on the target". No data row, no model output, no rank, no other table.
    - Output per column: one of {+, -, none}; for + or -: a source class (D: domain literature or a clinical or technical guideline; B: a published monotone-learning paper stating the direction as domain knowledge; definitions of `paper/c02_kbs/sections/data.tex` l.55-57), a citation (authors, year, title, DOI or URL), a verbatim passage, the `term` (the words in the passage that name the feature) and the `cue` (the words that state the direction); optionally a documented operating cut with its passage.
    - Determinism and transcripts: no tool exposes a seed, so outputs are recorded once. One call per validator per table, no prompt edit, no retry except a transport failure with no output byte received (logged, one retry). The runner writes each raw output and the full transcript to `research/revamp/c3/validator_raw/<id>_<V>.json` and `<id>_<V>.transcript.jsonl` and appends their SHA-256 and UTC time to `validator_raw/RAW.sha256` at creation. These files enter the bundle and therefore the timestamp (red-team N2d).
    - Calls run in OpenML id order and not between 22:30 and 01:00 IST (the owner's network switches then).
8. Passage check, fetch rule, sign rule and acceptance (red-team N3; controller decision 1).
    - Fetch: the runner, not the validators, fetches each distinct cited source (URL, or DOI through `https://doi.org/`) with at most three attempts (at 0, 60 and 600 s), records final URL, HTTP status, time, content type and size, saves the bytes to `research/revamp/c3/sources/<sha256>.<ext>`, extracts text with a pinned HTML parser or PDF text extractor (versions in `C3_VALIDATORS.json`), and saves the extracted text with its own SHA-256; `sources/INDEX.csv` lists all of it.
    - Fetch-failure rule: a source that cannot be fetched at validation time (three failed attempts, a non-2xx final status, or a login or script wall with no extractable text) is not fetched; every passage citing it fails; a table left with no signed feature is rejected "source unavailable" and logged before the draw. There is no fetch, re-fetch or re-check after the bundle is hashed. The decision rests on the saved snapshot, so a page that changes or disappears later cannot change it (red-team N3c). Public release: digests, URLs and the short quoted passages; full snapshots go to editors and referees on request.
    - Passage check, by script (`c3_signs.py`): a passage passes only if (i) after normalisation (Unicode NFKC, lower case, whitespace collapsed, typographic quotes and dashes mapped to ASCII, line-end hyphenation removed) it is a substring of the normalised OpenML description or of the normalised extracted text of the cited source; (ii) the validator's `term` is a substring of the normalised passage; and (iii) the passage contains a word starting with one of the stems of `DIRECTION_LEXICON` in `c3_constants.py` (increas, decreas, higher, lower, rise, rising, fall, more, less, greater, fewer, larger, smaller, reduc, rais, elevat, declin, risk, protect, associat, correlat, positiv, negativ, invers, proportional, monoton, worse, better, improv, predict). The check is necessary, not sufficient: it shows that a sentence exists in the saved source, names something and contains a direction word; it does not show that it states the direction claimed (R16).
    - Sign rule: a feature is signed if and only if (a) both validators passed the canary and both frame-control items of the table, (b) both give the same non-none sign in the stated frame, and (c) each validator supplies at least one passage of its own that passes the check (they may quote the same passage). Every other combination leaves the feature unsigned. v3 required only one passing passage; v4 requires one per validator, because an invented passage must void the vote it supports (red-team N3a). Strength qualifiers ("mostly", "generally") do not change a sign; "non-monotone" or "U-shaped" is none. No third validator, no adjudication, no human override.
    - Matching (v2 RT 7a residual): the validators answer per supplied column name, so a sign attaches to the column it was given; the three matching rules of the main study, including "an explicit mapping taken from the table description", are not used in C-3.
    - Table acceptance: at least one signed feature and the feasibility rule of 6.9 item 4. Rejection reason, the first that applies: "no eligible column", "infeasible minority", "frame control failed (V1, V2 or both)", "validator output void (tool use or malformed)", "no agreeing sign", "source unavailable", "passage check failed". `C3_SIGNS.csv` (accepted tables, signed features in index order) and `C3_REJECTIONS.csv` are derived by `c3_signs.py` from the saved raw outputs and snapshots only, with no network access. Two agreeing validators are correlated and may echo memorised descriptions; the sign file is a documented-direction filter, not independent evidence (R16).
9. Timestamp, T0 and R* (controller decision 2).
    - OpenTimestamps by direct HTTP: `c3_draw.py stamp` submits the 32-byte SHA-256 commitment digest to `https://a.pool.opentimestamps.org`, `https://b.pool.opentimestamps.org` and `https://finney.calendar.eternitywall.com` (all three attempted; at least two must succeed, else the script stops and nothing is published). Endpoint path and headers are those the reference OpenTimestamps client uses for digest submission; the lab-engineer reads them from the client's source at a pinned commit, records them in `C3_COMMITMENT.md`, and tests them with a dummy digest before the commitment (a calendar that fails the test is replaced by another from the reference client's default list, named before hashing). For each calendar `research/revamp/c3/C3_RECEIPTS.json` records the URL, local UTC time before and after, HTTP status, the response `Date` header, the receipt bytes (base64) and their SHA-256. The script assembles a standard `.ots` proof from the receipts (`C3a_BUNDLE.sha256.ots`). The `ots` command-line client does not run on this machine (ctypes/OpenSSL error); nothing in the plan needs it locally.
    - T0 is the `Date` header (UTC, one-second resolution) of the first successful calendar response. R* is the first round whose publication time genesis + (R* - 1) x period is at least T0 + 24 h: R* = ceil((T0 + 86,400 - genesis) / period) + 1. The script writes T0 and R* into `C3_RECEIPTS.json`; Codex recomputes R* from the file. T0 is only the rule for choosing R*; the proof that the bundle existed before R*'s randomness is the Bitcoin attestation (item 13), not T0.
    - Why R* may depend on T0 (v3 fixed it before hashing): the digest exists before T0 and the randomness of a future round cannot be predicted, so choosing T0 cannot choose the randomness. Several submissions at different times would be several commitments, which item 10 forbids. The ordering decides anything only when more than 20 tables pass or the cost stop binds.
    - Public copies the same day: a public GitHub gist with the digest, T0, R* and the receipt SHA-256s; an Internet Archive "save page now" copy of the gist; an email from the owner to the supervisor with the same content. A Zenodo deposit is optional (owner); if made, its system "created" and "published" fields are cited, never the editable publication date.
10. Single commitment (controller decision 3; red-team N5). Before the first calendar submission the controller writes one decision-ledger row through `tools/ledger.py add` with the keys `c3_label` = "C3-COMMIT" and `c3_commitment_sha256` = the digest. `c3_draw.py stamp` refuses unless exactly one such row exists and equals the SHA-256 of `C3a_BUNDLE.sha256`. `c3_draw.py draw` refuses unless (i) exactly one commitment row exists, (ii) its digest equals the digest in every receipt record, (iii) it equals the SHA-256 of `C3a_BUNDLE.sha256` on disk, and (iv) every file in the manifest re-hashes to its listed SHA-256. The ledger is append-only, so a second commitment row is itself the record of a breach and stops the draw. This is an internal control: a reader can verify that the published bundle was attested before R*, not that no other digest was ever submitted (R21).
11. Beacon and ordering (RT 9; red-team N7). League of Entropy mainnet through `https://api.drand.sh`: default chain hash `8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce`, period 30 s, genesis 1595431050 (2020-07-22 15:17:30 UTC), round r published at genesis + (r - 1) x 30 s (v3 6.10 item 3, checked from this machine on 2026-12-10). When writing `C3_COMMITMENT.md` the controller re-reads `https://api.drand.sh/<chain hash>/info` and records it; if that chain is unavailable or announced for retirement before R* plus 7 days, the commitment names instead the League of Entropy chain listed at `https://api.drand.sh/chains` whose hash, period and genesis are read from its `/info` (nothing typed from memory), and the formula uses those values. After R* is published, `c3_draw.py draw` fetches round R* from `https://api.drand.sh/<chain hash>/public/<R*>` and from a second relay named in the commitment file (from the drand project's published relay list, after a test fetch), requires identical round, randomness, signature and, for a chained scheme, previous signature from both, asserts randomness = SHA-256(signature), and records the previous signature so that anyone can repeat the BLS check. A BLS verifier is run only if one is pinned in the bundle and passes a known-answer test on a recorded round; otherwise the two-relay identity is the gate. A failed fetch is a logged delay, never a choice of source. Rank key per accepted table: SHA-256 of `<SHA-256 hex of C3_SIGNS.csv>|<R*>|<randomness hex>|<OpenML id>`, ascending. Output `C3_DRAW_LOG.json` (ordering, drand record, the four digest checks of item 10). Codex runs the same script on the same inputs (read-only; JSON to stdout and its SHA-256 printed); the controller saves it as `C3_DRAW_LOG_codex.json`; the two must match byte for byte. The controller holds both files; anyone can recompute the ordering from the public round and the bundle.
12. Cap and K (controller decision 1; stat G6). Every table that passes is accepted; the count K_pass is known at step (g), before the commitment, and is recorded in `C3_SIGNS.csv`. If K_pass is at most 20, all accepted tables run, in rank order; if more, the first 20 in rank order run and the rest count in the yield but do not run. K = the number run (at most 20). K >= 7: confirmatory run. K < 7: estimation only (attainability); the run may proceed for estimation under the GPU approval recorded at step 0; K and the yield are reported as findings. The share rule uses usable tables as denominator, zero differences counting as not above the bar. Confirmatory status is per hypothesis: with K = 7 and any exact zero, that hypothesis is NOT EVALUABLE (stat G6, verbatim).
13. Attestation and void rule. At any time after T0, on any machine where the standard OpenTimestamps client runs, the controller or the supervisor runs its upgrade and verify commands on `C3a_BUNDLE.sha256.ots` and the manifest, and writes block height, block hash and block time to `research/revamp/c3/C3_OTS_RECORD.md`. This is required before `analyze_c3.py` opens any sealed output (it refuses otherwise, Section 10.4). Condition: the attested block time precedes R*'s publication time by at least 2 hours (`OTS_MARGIN_S`; block timestamps can drift by about two hours). If the condition fails or verification fails, there is no re-draw (the signs and K are already fixed; a new round would add nothing): the results are reported with "not externally attested" in place of "registered" for the bundle and the ordering, and `analysis.json` carries the flag.

### 6.11 Stop and go

Go to the GPU run: C3a to C3c written (Section 7); `python -I tools/freeze_c02.py --verify` reports 0 mismatches; `sha256sum -c research/revamp/c3/C3a_BUNDLE.sha256` passes; the four digest checks of 6.10 item 10 pass inside `c3_draw.py draw`; before C3a, (i) the dry run with `StubTFM` on synthetic data passed (graph cases, ties, k = 4 explicit, classes, share rule, sign test with zeros, intersection-union, refusal rules) and (ii) a real-model smoke run passed: `run_c3.py` end to end, one outer fold, TabPFN-3.5, TabICLv2, A2 and one configuration of each tree arm, on one table of the 13 seen tier-A tables (never a pool table), so that the pinned models, the loader and the executors meet real data before the blind run (red-team N8); owner GPU approval recorded in the ledger before validation (a later refusal is reported, R17); free RAM above 5 GB and no other GPU compute process. After the ordering and before the first model call, `run_c3.py --load-only` loads every table to be run with the frozen loader, applies 6.9 item 6 and writes `runs/C3-main/features/<id>.json`; a loader exception is a defect (6.9 item 2) and is fixed by amendment before the GPU run, never by dropping the table.

Blind run (RT 14 i): the launcher writes only wall times and per-unit completion flags to `runs/C3-main/progress.jsonl`; outcome files go to `runs/C3-main/sealed/`; `analyze_c3.py` refuses to start until `runs/C3-main/COMPLETE.json` lists every accepted table as complete, breached or dropped. Partial outcomes are opened only after a stop decision is recorded in the ledger by someone other than the person who opens them.

Cost stop (statistician replacement text, kept): "The projected-cost stop is computed by the launcher from wall times only; outcome files (VPR, DFR, regret) are not opened by anyone before the run finishes or stops; tables run in rank order, never cheapest first; a table dropped for cost is dropped from all hypotheses and from all arms; a memory-cap breach is a cost event of the same kind and is logged, not retried." Ceiling: projected cumulative GPU time above 20 GPU-h after the timing unit; tables are dropped from the end of the rank order. At the per-unit costs the cap of 20 tables needs 19.0 GPU-h, so the stop fires only if costs exceed the estimate by more than 5 %; C-3 stays confirmatory if at least 7 tables complete; if the stop leaves fewer, C-3 is reported as estimation only with the stop stated (RT 18).

### 6.12 Power depends on the yield more than on the effect

Method (P4 method; as P3 power.method, same seed 20261211 and the same draw sequence): smoothed bootstrap (Gaussian jitter of 0.3 sample SD, VPR, DFR and S5 clipped at 0) over the 13 tier-A tables for VPR(A1), VPR(A13) (`am17.json` G1, at `n_estimators` 8), DFR and S5 drawn jointly; regret, d_A2 and d_G drawn jointly from the 9 AM-15B tables, independently of the 13; exact one-sided signed-rank p by dynamic programming for H1 to H4a; for H4c the exact sign test of 6.5.1 per contrast and the intersection-union p; the v4 graph of 6.5.2; the classes of 6.6; 2,000 draws per (scenario, K); K < 7 counted as no class. Pessimistic: VPR x 0.5, DFR and S5 x 0.6, regret and both contrasts +0.003 plus extra noise of SD 0.0085 per table. All inputs are outcome-seen [planning only, not citable].

Power at fixed K, optimistic / pessimistic effects (P4 fixed_K):

| Hypothesis | K = 7 | K = 10 | K = 12 | K = 16 | K = 20 |
|---|---|---|---|---|---|
| H-C3.1 SUPPORT | 0.81 / 0.60 | 0.99 / 0.93 | 1.00 / 0.97 | 1.00 / 1.00 | 1.00 / 1.00 |
| H-C3.2 SUPPORT | 0.81 / 0.54 | 0.99 / 0.89 | 1.00 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 |
| H-C3.3 SUPPORT | 0.36 / 0.14 | 0.63 / 0.33 | 0.74 / 0.40 | 0.87 / 0.56 | 0.90 / 0.62 |
| H-C3.4b rejected | 0.45 / 0.21 | 0.64 / 0.34 | 0.68 / 0.41 | 0.81 / 0.55 | 0.90 / 0.68 |
| H-C3.4a rejected | 0.11 / 0.01 | 0.14 / 0.01 | 0.16 / 0.01 | 0.20 / 0.01 | 0.25 / 0.01 |
| H-C3.4c rejected | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| S5 condition of E2 | 0.32 / 0.15 | 0.35 / 0.16 | 0.35 / 0.15 | 0.34 / 0.13 | 0.34 / 0.12 |

Class BELOW 2 % or 1 % and H-C3.4b rejection differ by at most 0.0045 in any fixed-K cell (pessimistic K = 19) and by at most 0.0003 in the K-averaged cells (P4 G2_share_rule_effect; stat G2).

Averaged over K (P4 expected_over_K); cells: optimistic / pessimistic effects at each yield:

| Hypothesis or route | 25 % | 20 % | 15 % | 10 % |
|---|---|---|---|---|
| H-C3.1 SUPPORT | 0.973 / 0.939 | 0.879 / 0.813 | 0.615 / 0.536 | 0.217 / 0.178 |
| H-C3.2 SUPPORT | 0.973 / 0.921 | 0.879 / 0.785 | 0.615 / 0.507 | 0.218 / 0.165 |
| H-C3.3 SUPPORT | 0.732 / 0.424 | 0.581 / 0.305 | 0.353 / 0.166 | 0.111 / 0.047 |
| H-C3.4b rejected | 0.691 / 0.431 | 0.558 / 0.325 | 0.355 / 0.194 | 0.119 / 0.062 |
| H-C3.4a rejected | 0.161 / 0.011 | 0.127 / 0.010 | 0.081 / 0.007 | 0.028 / 0.003 |
| H-C3.4c rejected | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| E1 route | 0.419 / 0.184 | 0.190 / 0.079 | 0.041 / 0.016 | 0.002 / 0.001 |
| E2 route | 0.164 / 0.035 | 0.076 / 0.016 | 0.017 / 0.004 | 0.001 / 0.000 |
| Codex route | 0.687 / 0.421 | 0.546 / 0.305 | 0.335 / 0.171 | 0.106 / 0.050 |

The yield is an assumption, and its basis is stated (controller decision 4; red-team N6). Nothing measured the yield of this pool before this card. Basis: in the study's own table selection, 14 of 31 tables reached at least one verified sign (45 %; `paper/c02_kbs/sections/data.tex` l.13-14; `research/revamp/topic/C02_SIGN_SOURCES.md` l.104) and 45 of 91 feature rows were verified (`C02_SIGN_SOURCES.md` l.103). That set was hand-picked because a direction was expected, was validated by one validator with human reading, and counted class B; it is an upper reference. The C-3 pool is not selected for signability: by name alone at least 15 of the 51 tables carry anonymised, synthetic, image-derived or game-state features (red-team N6), which leaves at most 36 of 51 (0.71) plausibly signable, and 0.45 x 0.71 = 0.32 (EST) before the stricter v4 rules (two validators, a passing passage for each, frame controls, clean environment). 25 % is therefore the central assumption, 15 % the pessimistic one and 10 % a sensitivity; none is a measurement. Two outcome-free quantities replace the assumption before the commitment: the number of tables with at least one eligible column (6.10 item 6), an upper bound on K, and K itself, known at validation step (g).

K distribution, binomial (P4 k_distribution): at 25 %, mean 12.7, SD 3.1, P(K < 7) 0.016, P(K < 12) 0.35, P(K >= 16) 0.19, P(K = 20) 0.018; at 20 %, mean 10.2, SD 2.9, P(K < 7) 0.09, P(K < 12) 0.69; at 15 %, mean 7.7, SD 2.6, P(K < 7) 0.34, P(K < 12) 0.93; at 10 %, mean 5.1, SD 2.1, P(K < 7) 0.76, P(K < 12) 1.00. Statistician G5, verbatim: "Acceptances share two validators and related domains, so K is probably overdispersed relative to the binomial and P(K < 12) is likely above the quoted figure; K = 7 to 11 is the plausible range at a yield of 15 to 20 %." Sensitivity (P4 k_distribution, beta-binomial with intra-class correlation 0.10, an assumed value): at 25 %, mean 11.9, SD 6.0, P(K < 7) 0.23, P(K < 12) 0.49; at 15 %, mean 7.4, SD 5.7, P(K < 7) 0.52, P(K < 12) 0.77. Under overdispersion the K < 7 branch is close to an even chance at 15 %; the plan treats it as a main branch, not a tail: C-3 then reports estimation only, K and the yield as findings (6.7, R19).

Statistician F8, adapted: "Expected K is about 12.7 at a 25 % yield of the 51-table pool and 7.7 at 15 %; K above 13 resamples 13 distinct seen tables, so power at K = 16 and 20 is smoother, not more informative. If H4a is not rejected, the weight parked on it holds the last-ranked primary to 0.025 instead of 0.05; the power figures include this." Further limits: the resample population is the hand-selected tier-A set; regret, d_A2 and d_G use three-seed AM-15B values while C-3 uses one seed (the pessimistic row adds single-seed noise); VPR(A13) priors are at `n_estimators` 8; S5 has many exact zeros on the seen tables (7 of 13, P3 extract_s5.per_table [planning only, not citable]) and the jitter-then-clip step turns about half of resampled zeros into small positive values, so the S5 condition's probability is if anything optimistic; the simulated d_A2 and d_G carry jitter and so contain no structural zeros, which makes the simulated sign test of H-C3.4c, if anything, optimistic (its power is 0.00 anyway); the power inputs use each seen table's own positive label, while C-3 sets positive = minority class, so for rare minority classes the prevalence cut sits where outputs are dense and DFR may be higher than the seen tables suggest (red-team N11; the minority-share split is printed, 6.8); products of marginal powers are not used.


### 6.13 The claims stop at these limits

1. Population: the tables of the 51-table list of 5.1 that pass the sign validation of 6.10, at most 20; the beacon orders them and selects among them only when more than 20 pass. Selection by signability is the selector and is stated; "unchosen", "drawn" and "random sample" are not used for the population (R10; red-team N1).
2. TabICLv2 claims hold at `n_estimators = 2`, matched to TabPFN-3.5, not for its default configuration.
3. Split seed 0 only; seeds reshuffle the same rows and are not replicates; one seed adds per-table noise.
4. DFR, S5 and S6 hold at the frozen grid (G = 21 plus own value), tolerance 1e-3 and the reference cut; they count decision reversals and errors, not costs.
5. Regret words describe the typical (pseudo-median) table, not every table.
6. C-3 results are confirmatory for C-3 only and do not re-read the main family.
7. S6 is the single-feature projection; S6j is the deployed joint repair; neither is a confirmatory claim (stat F1).
8. DFR is computed at the base-rate cuts, which differ by task: the training prevalence as a probability cut for classification and the training median for regression (a median cut flags about half the rows); the table median therefore mixes two quantities; the split by task is descriptive (stat F6).
9. VPR counts disagreement with a documented direction, not modelling error (RT 6 ii).
10. The single commitment, the single validation run and the absence of pilot validator runs before the protocol lock are enforced by internal controls (ledger rows and script checks); a reader can verify the timestamp of the published bundle, not the absence of other commitments or pilots (R21, R22).
11. The validators were run with project context disabled and a passed canary; they remain two language models whose sign agreement is correlated and may echo memorised descriptions (R16).

### 6.14 The sign-off record keeps each verdict

- statistician: v1 FIX-THEN-SIGN (`STAT_CHECK_CONF_PLAN_S36.md`); v2 SIGN-WITH-FIXES F1 to F9 (`research/revamp/audits/STAT_SIGNOFF_C3_v2.md`); v3 SIGN-WITH-FIXES G1 to G6 (`research/revamp/audits/STAT_SIGNOFF_C3_v3.md`), all applied in v4. v4 check PENDING, limited to the changes: the reallocated graph and F4; the H-C3.4c sign test with structural zeros; the H-C3.4c class list (NOT TESTED, NOT ATTAINABLE); P4; Section 10.4 (`analyze_c3.py` contract and tests). The statistician's code check of `analyze_c3.py` itself follows at Section 7 step 2.
- red-team: v2 3 BLOCKER, 11 MAJOR, 4 MINOR (`research/revamp/audits/REDTEAM_C3_v2.md`); v3 FREEZE-AFTER-FIXES, 0 BLOCKER, 6 MAJOR, 5 MINOR, 6 v2 items PARTLY (`research/revamp/audits/REDTEAM_C3_v3.md`), all resolved or accepted with reasons in Section 9 part B. v4 check PENDING, limited to 6.10, 7 and 10.
- deciders: v2 ACCEPT-WITH-CHANGE from E1, E2 and Codex (`C3_ACCEPT_E1.md`, `C3_ACCEPT_E2.md`, `C3_ACCEPT_CODEX.md`); v3 re-acceptance: E1 ACCEPT, E2 ACCEPT, Codex ACCEPT-WITH-CHANGE (`C3_REACCEPT_E1.md`, `C3_REACCEPT_E2.md`, `C3_REACCEPT_CODEX.md`); Codex's change applied (2.7, R2, R20). No binding route changed in v4 (Section 3), so no further decider round is needed.
- The card is frozen when both v4 checks are signed; any later change is a dated amendment with a reason, and any change after validation starts voids "registered" for the item it touches.


## 7. The freeze manifest fixes the files and the order

Tool facts (read from `tools/freeze_c02.py`): `--amend LABEL` writes `research/revamp/decisions/C02_FREEZE_<LABEL>.md5` and exits if that file exists, so each label is written once; `--add` admits files outside the base list; `--files` takes paths (or a file list as the positional argument); `--reason` and `--who` go into the header; `--verify` checks the base list and then every amendment list in name order (labels C3a to C3f sort after AM17). The tool hashes with md5 only; the SHA-256 commitment is a separate manifest made with `sha256sum`. Command form:

`python -I tools/freeze_c02.py --amend <LABEL> --add --files <paths> --reason "<text>" --who <session>`

Files already under hash control and unchanged (`analysis/revamp/main/constants.py`, `main_config.json`, `stats_exact.py`, the frozen endpoint, loader and executor modules; `am15_flips.py`, `run_am15_rule.py`, `analyze_am15_rule.py` in `C02_FREEZE_AM15.md5`) are imported, not copied, and are covered by `--verify`.

| Step | Action | By | Files hashed (label) |
|---|---|---|---|
| 0 | v4 checks signed (statistician; red-team). Ledger rows by the controller: adoption of v4; owner GPU approval for up to 20 GPU-h; planning-only tag of P2 extract, P3 extract_s5 and the P4 inputs; breast-w ruling ("rule-consistent, not yield-based") | controller, owner | none |
| 1 | Write the code of Section 10 and its tests; `C3_SIGN_PROTOCOL.md`, the prompt and canary templates, `C3_VALIDATORS.json` (CLI versions, flags read from `--help`, model ids as reported); OpenTimestamps endpoint test with a dummy digest; drand relay test fetch and the recorded-round fixture; dry run on `StubTFM` (`runs/C3-dryrun/`); real-model smoke run on one seen tier-A table (`runs/C3-smoke/`) | lab-engineer | none yet |
| 2 | Statistician code check of `analyze_c3.py` and its tests against Section 10.4 | statistician | none |
| 3 | Frame script on all 51: OpenML feature records, label counts (6.10 item 5), eligible columns, control positions, feasibility; `C3_FRAMES.csv`; download record for the binary files | lab-engineer, data-steward | none yet |
| 4 | Protocol-lock ledger row `c3_protocol_sha256` (6.10 item 4) | controller | none |
| 5 | Canary for V1 and V2 (6.10 item 7) | lab-engineer | none yet |
| 6 | Validation of all 51 in OpenML id order; sources fetched and saved; `c3_signs.py` writes `C3_SIGNS.csv` and `C3_REJECTIONS.csv`; K_pass recorded | lab-engineer (runner), V1, V2 | none yet |
| 7 | Write `research/revamp/c3/C3_COMMITMENT.md`: drand chain info and the R* rule, both relay URLs, the three calendar URLs with the endpoint and headers, the single-commitment sentence, the verifier name and version if pinned, K_pass | controller | none yet |
| 8 | `c3_draw.py manifest` writes `C3a_BUNDLE.sha256`; `sha256sum -c` passes; md5 freeze C3a | controller | C3a |
| 9 | Commitment ledger row `c3_commitment_sha256` (6.10 item 10) | controller | none |
| 10 | `c3_draw.py stamp`: receipts, `.ots`, T0, R*; public copies (gist, Internet Archive, email by the owner) recorded in `C3_PUBLIC_COPIES.md` | controller, owner | C3b: `research/revamp/c3/C3_RECEIPTS.json`, `research/revamp/c3/C3a_BUNDLE.sha256.ots`, `research/revamp/c3/C3_PUBLIC_COPIES.md` |
| 11 | After R* is published: `c3_draw.py draw` by the lab-engineer and independently by Codex; byte comparison | lab-engineer, Codex | C3c: `research/revamp/c3/C3_DRAW_LOG.json`, `research/revamp/c3/C3_DRAW_LOG_codex.json` |
| 12 | Download of the tables to be run (data-steward; manifest rows with SHA-256); `run_c3.py --load-only` (6.9 item 6, 6.11); `--verify` = 0; GPU run in rank order | data-steward, lab-engineer | C3d: `runs/C3-main/features/*.json`, `runs/C3-main/COMPLETE.json`, `runs/C3-main/progress.jsonl` |
| 13 | OpenTimestamps upgrade and verification with the standard client on any machine; `C3_OTS_RECORD.md` (6.10 item 13) | controller or supervisor | C3e: `research/revamp/c3/C3_OTS_RECORD.md`, the upgraded `.ots` as `C3a_BUNDLE.sha256.upgraded.ots` |
| 14 | Analysis | lab-engineer | C3f: `runs/C3-main/analysis.json` and the analysis log |

C3a file list and order (`BUNDLE_LIST` in `c3_constants.py`; the same order in `C3a_BUNDLE.sha256`, which is written last and then itself listed in the md5 freeze; a directory entry expands to its files sorted by POSIX path bytes; names under `analysis/revamp/c3/` and `research/revamp/c3/` are fixed by Section 10 and must be the names on disk):

1. `research/revamp/design/CONF_PLAN_v4.md` (as signed)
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
13. `research/revamp/c3/C3_LABEL_COUNTS.json`
14. `research/revamp/c3/C3_FRAMES.csv`
15. `research/revamp/c3/C3_SIGN_PROTOCOL.md`
16. `research/revamp/c3/prompts/validator_prompt.txt`
17. `research/revamp/c3/prompts/canary_prompt.txt`
18. `research/revamp/c3/C3_VALIDATORS.json`
19. `analysis/revamp/c3/c3_validate.py`
20. `analysis/revamp/c3/c3_signs.py`
21. `research/revamp/c3/canary/` (all files)
22. `research/revamp/c3/validator_raw/` (all files, including `RAW.sha256`)
23. `research/revamp/c3/sources/` (all files, including `INDEX.csv`)
24. `research/revamp/c3/C3_SIGNS.csv`
25. `research/revamp/c3/C3_REJECTIONS.csv`
26. `analysis/revamp/c3/c3_draw.py`
27. `analysis/revamp/c3/run_c3.py`
28. `analysis/revamp/c3/c3_launcher.py`
29. `analysis/revamp/c3/analyze_c3.py`
30. `analysis/revamp/c3/tests/` (all files, including fixtures)
31. `runs/C3-dryrun/dryrun_output.json`
32. `runs/C3-smoke/smoke_output.json`
33. `analysis/revamp/c3_power_v3.py`
34. `runs/C3-plan/power_v3.json`
35. `analysis/revamp/c3_power_v4.py`
36. `runs/C3-plan/fwer_v4.json`
37. `runs/C3-plan/power_v4.json`
38. `requirements.lock`
39. `research/revamp/c3/C3_COMMITMENT.md`
40. `research/revamp/c3/C3a_BUNDLE.sha256` (SHA-256 of the expanded items 1 to 39; md5-listed only)

Commands for step 8 (Git Bash, project root):

```
python -I analysis/revamp/c3/c3_draw.py manifest          # writes research/revamp/c3/C3a_BUNDLE.sha256 from BUNDLE_LIST
sha256sum -c research/revamp/c3/C3a_BUNDLE.sha256         # must pass
sha256sum research/revamp/c3/C3a_BUNDLE.sha256            # the commitment digest (ledger row, step 9; public copies, step 10)
python -I tools/freeze_c02.py --amend C3a --add --files <expanded items 1-40> --reason "C-3 pre-draw bundle (card, list, code, validated sign file, sources, transcripts, commitment rule)" --who <session>
```


## 8. The reporting rules bind every summary of C-3

- R1 (E1 Q1): the words "below 2 %" appear in the abstract or the conclusion only with the share of tables with regret above 2 % and the largest regret in the same sentence or the next.
- R2 (Codex Q3; re-acceptance Q3): every summary of C-3 results, of any length (abstract, conclusion, results summary, highlights, graphical abstract, figure and table captions that state a C-3 verdict, cover letter, response to reviewers, talk slides), carries: "C-3 controls its familywise error rate at 0.05; the main family controls its own at 0.05; across both families the union bound is 0.10." Any combined claim keeps this qualification. Where the regret result is interpreted, R20 applies in the same place.
- R3 (E2 Q1; RT 5; red-team N9): a sentence that recommends the rule over a fixed action requires H-C3.4c class BEATS BOTH FIXED ACTIONS and H-C3.4 class BELOW 2 % or BELOW 1 %. Otherwise the paper says that H-C3.4 bounds the rule's cost and does not show that the rule beats a constant action, and prints the regret of always-A2 and always-tree beside the H-C3.4 verdict in the same format. A recommending sentence is any sentence that advises, endorses or proposes using the rule, or calls it preferable to, better than, a default over, or a replacement for a fixed action, including hedged forms ("practitioners may use", "is a reasonable default", "we suggest", "can be used instead of"). Before submission a script greps the manuscript for the fixed list `RECOMMEND_PATTERNS` (Section 10.4) near the words "rule" or "selection", and every hit is read and kept or removed against this definition; the list of hits and decisions goes to the gate audit.
- R4 (E1 Q3.2; E2 Q3.2): any sentence reporting H-C3.3 also reports S5 (HL estimate, one-sided 95 % lower bound), so the reader sees the upper and lower bound pair.
- R5 (stat F1, G4; RT 3): "decision gain" of repair appears only if the lower bound of S6 is above 0, and the sentence says that this is an estimation-only quantity outside the error-controlled family; otherwise the repair is not recommended on decision grounds and S6 and S6j are reported with their intervals.
- R6 (RT 4): the cut is called "the training base-rate reference cut, not an operating threshold"; S2 estimates sit in the main results table; the task split is printed beside the pooled median.
- R7 (RT 15): H-C3.1 and H-C3.2 are worded "violation of documented directions exceeds 0.05", never "foundation-model specific", and the A3 LightGBM VPR is in the same sentence.
- R8 (RT 6): VPR is described as disagreement with documented direction; the slope-disagreement share is printed beside.
- R9 (E1 Q3.4): the list of tables dropped from H-C3.2 is printed beside its verdict.
- R10 (E2 Q3.4; RT 12; red-team N1): "unchosen" stays out of the title and abstract; the population is described as "the tables of a fixed list of 51 that passed a pre-registered sign validation", never as "drawn", "randomly drawn" or "a random sample"; the beacon is described as ordering the accepted tables for the cap and the cost stop, and the paper says whether it changed the run set (only when more than 20 passed or the cost stop fired). K and the yield (accepted out of 51 examined) are reported as findings, with the metadata profile of accepted against rejected tables and the rejection reasons with counts.
- R11 (E2 Q3.5): planning power figures never appear in the paper as expectations.
- R12 (RT 13): the methods and the limitations state that the confirmatory regret bar was moved from 1 % to 2 % by the owner after a power simulation (0.19 against 0.82), with the dates, and that 2 % is a convention borrowed by analogy from the project's price vocabulary.
- R13 (RT 2): the paper states the 15 previously used ids and the 5 same-source exclusions (`c3_eligibility_final.md` exclusion table).
- R14 (RT 16): the results table gives the number of tables per task and per number of signed features.
- R15 (stat F7): any pattern not listed in 6.7 is reported hypothesis by hypothesis with no joint statement.
- R16 (E1 Q3.3; RT 7a): the sign file is never called independent evidence of direction.
- R17 (RT 14 iv): the owner's GPU approval (recorded before validation), or a refusal after the sign file is frozen, is reported.
- R18 (RT 5): regret words use "typical table (pseudo-median)".
- R19 (E1 Q2; E2 Q3.6): with 7 to 11 accepted tables the paper notes that two deciders pre-committed to PARTLY below 12 tables; with fewer than 7, C-3 is estimation only and no class word is used.
- R20 (Codex re-acceptance Q1 and Q3): every mention of the 2 % bar uses the wording of 2.7: "a convention borrowed by analogy from the project's price vocabulary, not a use-derived threshold", with the chronology (moved from 1 % to 2 % by the owner after a power simulation, D0054, 2026-12-10, before any C-3 table was validated) in the same sentence or the next. "Below 2 %" is read "not material by the registered convention, not shown negligible".
- R21 (red-team N5; controller decision 3): the paper says that the bundle's digest was attested in Bitcoin before the drand round (with block height and time) and that a single commitment was enforced by an append-only ledger row and a script check; it does not say that "no other commitment existed" as a verified fact.
- R22 (red-team N2c): the paper says that the validators ran once, after a protocol lock recorded in the ledger, in a clean environment with a canary; that pilot validator runs before the lock cannot be excluded by an external record; and that such runs could have changed only which tables were signable, never with a model output on a pool table.
- R23 (red-team N3): the paper describes the passage check as a necessary check (the quoted sentence exists in the saved source, names the feature as the validator says, and contains a direction word), not as proof of the direction, and reports the share of passages that failed per validator.

## 9. The resolution table maps every review item to its fix

### Part A. v3 resolutions of the v2 reviews (kept unchanged; locations refer to v3 sections, which v4 keeps or extends)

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

### Part B. v4 resolutions of the v3 reviews

Abbreviations: G = `STAT_SIGNOFF_C3_v3.md`; N and RT-v2 = `REDTEAM_C3_v3.md` (new findings, and Part 1 status of the v2 items); CX2, E1-2, E2-2 = `C3_REACCEPT_CODEX.md`, `C3_REACCEPT_E1.md`, `C3_REACCEPT_E2.md`; CD4-n = controller decision n of the v4 brief.

| Source, item | Resolution | Where |
|---|---|---|
| G1 (child attainability; NOT ATTAINABLE; H4c NOT EVALUABLE with H4b) | Applied. The rules are verbatim; the levels are those of the v4 graph (the statistician's 0.00625 and 0.3125 for H4a belonged to the v3 graph): H4a starts at 0.0125 (m >= 7); H4c starts at 0.00625 (n_4c >= 8; at 7 only if H4a was rejected at weight >= 0.3125, in practice >= 1/3, F4). NOT ATTAINABLE class added; H4c NOT EVALUABLE also when H4b or H4a is NOT EVALUABLE | 6.5.4, 6.6 |
| G2 (2.6 row 6 false as written) | Replaced verbatim; P4 reproduces 0.0045 (pessimistic K = 19) and 0.0003 | 2.6, 6.12 |
| G3 (rejected but INCONCLUSIVE; joint rows additive) | Both sentences verbatim; a joint row for a rejected-but-INCONCLUSIVE primary | 6.6, 6.7 |
| G4 (R5 is an unadjusted de facto test) | Sentence added verbatim | R5, 6.5.3, 6.7 |
| G5 (overdispersion of K) | Sentence verbatim; beta-binomial sensitivity added (intra-class correlation 0.10, assumed) | 6.12, 0 |
| G6 (share denominator; per-hypothesis status) | Both sentences verbatim | 6.6, 6.10 item 12 |
| Stat section 2 note (H4b to H4a with 1, H4a to H4c with 1/2) | Adopted with the red-team's N9 reasoning; rule stated; FWER re-simulated (F4: worst cell 0.0492 at 400,000 draws; global null exactly 0.0491); power re-run on the same draws (P4) | 6.5.2 |
| Stat section 7 (`analyze_c3.py` not yet written) | Contract and tests TA1 to TA20; statistician code check at Section 7 step 2 | 10.4, 7 |
| N1 (beacon nearly never decides; "drawn" overstates) | Validation of all 51 before the commitment (CD4-1); population defined as the tables that pass; beacon orders only for the cap and the cost stop; "drawn" and "random sample" banned; the paper says whether the beacon changed the run set | 0, 6.1, 6.2, 6.10 items 1, 12, 6.13 item 1, R10 |
| N2a (context contamination) | Clean environment; memory files and tools disabled; transcript scan; canary with fixed tokens | 6.10 item 7 |
| N2b (alias, no seed) | Flags from `--help`; versions and model ids as reported, alias disclosed if that is all; V2 moved from the Agent tool to the CLI; outputs recorded once | 6.10 item 7 |
| N2c (pre-runs, prompt tuning) | Protocol-lock ledger row before the first call; runner refuses without it or with existing outputs; one run; pilots before the lock cannot be excluded and are disclosed with their limited reach (no model output) | 6.10 item 4, R22, 6.13 item 10 |
| N2d (C3c/C3d without external clock) | Raw outputs, transcripts, canary records, snapshots and the sign file are inside C3a, so inside the timestamp | 6.10 item 2, 7 |
| N3a (substring does not show direction; one passage suffices) | Three-part check (substring, term, direction cue from a fixed lexicon) and one passing passage per validator; stated as necessary, not sufficient | 6.10 item 8, R23 |
| N3b (fetch outages; silent rejection) | Three attempts at 0, 60 and 600 s; quiet window 22:30 to 01:00 IST; rejection "source unavailable" logged before the draw; no retry after the hash | 6.10 items 7, 8 |
| N3c (mutable pages) | Snapshots and extracted text saved with SHA-256 and timestamped; decisions rest on the snapshot | 6.10 item 8 |
| N4a (structural zeros dropped) | Exact sign tests over all usable tables with zeros counted as not favourable; zeros identified from the rule's fold choices | 6.4, 6.5.1 |
| N4b (NOT EVALUABLE likely) | Evaluability now by n_4c (all usable tables), not by the non-zero count | 6.6 |
| N4c (gate cannot open) | Stated as a gate with planning power 0.00 and expected outcome "not shown"; its weight cost reduced by the reallocation | 6.5.2 |
| N5 (hidden alternative bundles) | Ledger row before submission; the draw script refuses unless exactly one row exists, three digests agree and the files re-hash; the paper's claim limited | 6.10 item 10, R21, 6.13 item 10 |
| N6a (yield prior ungrounded) | Labelled assumptions with the study's own sign yield as stated basis (14 of 31 on a hand-selected set) and a name-based discount; 10 % sensitivity; overdispersion; metadata upper bound on K before validation; K known before the commitment | 0, 6.12, 6.10 item 6 |
| N6b ("at least 6 distinct values" not in metadata) | Dropped from the metadata rule; replaced by four OpenML feature-record fields asserted present; distinct values checked at load time before any model call | 6.10 item 6, 6.9 item 6 |
| N6c (decider probabilities are mixtures over an assumed K) | Stated; table extended to 20 % and 10 % | 6.12, 3 |
| N7 (relays, verifier, previous signature) | Previous signature recorded; BLS verifier only if pinned with a known-answer test; second-party output byte-compared; residual (the controller holds both files) stated | 6.10 item 11 |
| N8 (dry run on the stub only) | Real-model smoke run on a seen tier-A table before C3a; load-only pass before the GPU run; defect versus breach split by script | 6.11, 6.9 item 2, 10.5 |
| N9 ("recommends" undefined; H4c costs alpha) | Definition with hedged forms and a pattern list checked before submission; reallocation | R3, 6.5.2 |
| N10 (placeholders, open items in the hashed card) | No PROPOSAL file names in the C3a list; process values (T0, R*, digests, K_pass) live in the receipt, commitment and sign files, not in the card; former open items become step-0 ledger rows; the "signed successor" clause is removed | 7, 11 |
| N11 (minority frame and prevalence cut outside the power inputs) | Disclosed in the power limits; minority-share split printed | 6.12, 6.8 |
| Red-team Part 3g (breast-w) | Kept by rule; ledger row before validation with the stated reason | 5.1, 7 step 0 |
| RT-v2 1 (validators after R*, unfrozen environment) | Closed by validation before the commitment, clean environment, versions recorded, transcripts timestamped | 6.10 items 1, 2, 4, 7 |
| RT-v2 5 (H4c not a valid test) | See N4 | 6.5.1 |
| RT-v2 6 (frame comprehension) | Two frame-control items per table with fixed answers; a failed control voids the validator for the table and rejects it; residual (real features answered in a semantic frame) stated | 6.10 item 7 |
| RT-v2 7a (explicit mapping not mechanical) | Matching is by the supplied column name; the main study's three matching rules are not used | 6.10 item 8 |
| RT-v2 7c (designer's reading of A2) | The card defines A2 and the tree feature set; test T-R1 enforces it before C3a | 5.2, 10.5 |
| RT-v2 9 (single commitment, verifier, second party) | See N5, N7 | 6.10 items 10, 11 |
| RT-v2 17 (seen values in the card) | Every seen value is tagged [planning only, not citable] where it appears | 0, 6.5.2, 6.5.3, 6.12, App. A |
| CX2 Q1 (2 % convention wording and chronology) | Wording fixed for every document and for this card; R20 | 2.5, 2.7, R20, 0, 6.1, 6.5.1, 6.7 |
| CX2 Q3 (cross-family statement with every summary) | R2 extended to every summary of any length | R2 |
| E1-2 (ACCEPT; route unchanged; two checks) | Recorded; checks unchanged | 3, 2.6 |
| E2-2 (ACCEPT; H-C3.5 disjunct void; binary-only reading) | Recorded; E2's reading quoted in Section 3 and made computable (task split beside H-C3.3) | 3, 6.8, 10.4 |
| CD4-1 to CD4-5 | 6.10 items 1 to 8 and 12 (CD4-1); 6.10 items 9, 11, 13 (CD4-2); 6.10 item 10 (CD4-3); 6.12, 6.10 item 6 (CD4-4); 6.5, 6.6, F4, P4 (CD4-5) | as listed |

Accepted residuals, with reasons (not removable by design): (1) pilot validator runs before the protocol lock, and other submitted digests, cannot be excluded by any external record (R21, R22); they cannot use a model output on a pool table; (2) a validator can pass both frame controls and still answer a real feature in a semantic frame; (3) the positive label of a binary table needs the target column's label counts unless OpenML metadata carries them, so the frame step is "metadata plus label counts", not "metadata only" (6.10 item 5); (4) G1's numbers are adapted to the v4 graph, not copied; (5) H-C3.4c remains a gate with planning power 0.00, kept because E2 required it.

## 10. Code contract

This section fixes what the lab-engineer builds and what the statistician and the red-team check before C3a. File names are binding (Section 7). Where a function below calls a frozen module, the frozen module is imported, never copied or edited.

### 10.1 Common rules

1. Python under `.venv-am17` (`requirements.lock`, lock check not bypassed), run as `python -I`; `pytest` pinned in the lock. Paths inside every output file are POSIX strings relative to the project root; on disk the project path is quoted (it contains spaces).
2. Network: only `c3_label_frame.py` (OpenML), `c3_validate.py` (the two validator CLIs and source fetches) and `c3_draw.py` (`stamp`: calendars; `draw`: drand) may use the network. `c3_signs.py`, `analyze_c3.py`, `run_c3.py` after download, and all tests run with sockets disabled (a test fixture asserts it).
3. Refusal is an exit code, not a warning: exit 2 for a failed precondition (lock, ledger, digest, completeness), exit 3 for a failed external service; a refusal writes one line to the script's log and no output file.
4. Every output JSON is canonical (sorted keys, `separators=(",", ":")`, UTF-8, LF, trailing newline), so that two independent runs can be compared byte for byte.
5. No script writes under `analysis/revamp/main/`, `research/ledgers/` or `paper/`; ledger rows are written by the controller with `tools/ledger.py`; the scripts only read them.
6. Each test function carries its id (TL, TV, TS, TD, TA, T-R) in its docstring; the statistician checks TA and T-R, the red-team checks TL, TV, TS and TD.

### 10.2 `analysis/revamp/c3/c3_constants.py`

Module-level constants only, no function: every constant of Section 4; `NODES = ("H1", "H2", "H3", "H4b", "H4a", "H4c")`; `GRAPH_W` and `GRAPH_G` exactly as the table of 6.5.2; `DIRECTION_LEXICON` and `CANARY_TOKENS` (6.10 items 7, 8); `RECOMMEND_PATTERNS` (case-insensitive regular expressions: `recommend`, `should use`, `may use`, `we suggest`, `suggest(s|ed)? (using|that)`, `default`, `prefer`, `instead of`, `replace`, `better than`, `outperform`, `advis`); `OTS_CALENDARS` (the three URLs of 6.10 item 9); `DRAND_DEFAULT = {"api": "https://api.drand.sh", "chain_hash": "8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce", "genesis": 1595431050, "period": 30}` (a test default; `c3_draw.py` reads the chain from `C3_COMMITMENT.md`); `FETCH_ATTEMPTS_S = (0, 60, 600)`; `QUIET_WINDOW_IST = ("22:30", "01:00")`; `BUNDLE_LIST` (Section 7, items 1 to 39); `LEDGER = "research/ledgers/decisions.jsonl"`.

### 10.3 Sign-validation runner: `c3_label_frame.py`, `c3_validate.py`, `c3_signs.py`

`c3_label_frame.py` (step 3; network: OpenML):
- `fetch_feature_record(did: int, cache: dict) -> list[dict]`: the OpenML JSON feature record, cached in `research/revamp/c3/c3_openml_frames_cache.json`; asserts `index`, `name`, `data_type`, `is_target`, `is_ignore`, `is_row_identifier` on every feature, else exit 2.
- `fetch_qualities(did: int, cache: dict) -> dict`: `NumberOfInstances`, and `MinorityClassSize` for binary tables (cross-checked against the label counts; a mismatch is logged, the label counts decide).
- `label_counts(did, features, parquet_url) -> tuple[dict[str, int], str, str | None]`: per-value counts of the target from the feature record if it carries them (path "metadata"), else from the target column alone of the parquet file (path "target_column"; reader called with `columns=[target]`); returns counts, path and the file SHA-256.
- `positive_label(counts: dict, nominal_order: list) -> str`: the minority; on a tie, the first in OpenML order.
- `eligible_columns(features, target) -> list[tuple[int, str, str]]`: 6.10 item 6, in OpenML index order.
- `control_positions(did: int, n_cols: int) -> tuple[int, int]`: h = int(SHA-256 hex of f"{did}|ctrl", 16); position of `ctrl_a` = h mod (n_cols + 1) in the eligible list; position of `ctrl_b` = (h >> 64) mod (n_cols + 2) in the list after `ctrl_a` is inserted.
- `feasible(counts, n_instances) -> bool`: minority share x min(n_instances, 3000) >= 25.
- `frame_sentence(task, pos, target) -> str`: the two fixed sentences of 6.10 item 7.
- Outputs: `C3_LABEL_COUNTS.json`; `C3_FRAMES.csv` with columns `id, name, task, target, pos_label, label_count_path, n_instances, minority_share, feasible, n_eligible, eligible_json, ctrl_a_pos, ctrl_b_pos, frame_sentence, description_sha256`.
- Tests (`test_c3_label_frame.py`): TL1 eligibility on fixture records (numeric, nominal, ignore, row id, target); TL2 a missing field exits 2; TL3 minority and tie rule; TL4 the parquet reader is called with the target column only (spy); TL5 control positions, known answer; TL6 feasibility at the 25-row boundary; TL7 frame sentences exact; TL8 no network.

`c3_validate.py` (steps 5 and 6; network: CLIs and sources):
- `protocol_digest(files: list[str]) -> str` and `check_protocol_lock(ledger, digest) -> None`: exactly one decision row with `c3_protocol_sha256` equal to the digest, else exit 2.
- `render_prompt(template: str, frame_row: dict, description: str) -> str`: deterministic; inserts `ctrl_a` and `ctrl_b` at their recorded positions; nothing else varies by table.
- `make_clean_dir(base: Path, did: int, validator: str) -> Path`: a new directory outside the project tree holding exactly the four allowed files (6.10 item 7); asserts its listing.
- `run_validator(v: str, workdir: Path, prompt: str, cfg: dict) -> tuple[bytes, bytes, dict]`: subprocess with the argv recorded in `C3_VALIDATORS.json`, `cwd=workdir`, timeout 900 s; returns raw output, transcript and metadata (versions, model id as reported, start and end UTC); the single transport retry happens only when zero output bytes were received.
- `scan_transcript(v: str, transcript: bytes) -> list[str]`: tool calls, file reads, web access; a non-empty list voids the output.
- `record_raw(path: Path, data: bytes) -> str`: writes the file, then appends `<sha256>  <path>  <utc>` to `validator_raw/RAW.sha256` and flushes to disk.
- `run_canary(v: str) -> dict`: canary call and token check, result to `research/revamp/c3/canary/<V>.json`; validation refuses (exit 2) unless both canaries passed.
- `parse_output(raw: bytes) -> list[dict] | None`: strict schema (column, sign, class, citation, passage, term, cue, optional cut); `None` means malformed and voids the output.
- `fetch_source(ref: str, outdir: Path) -> dict`: the fetch rule of 6.10 item 8; saves bytes and extracted text; returns the `INDEX.csv` row; waits instead of fetching inside the quiet window.
- `main()`: refuses on a failed lock, a failed canary or any existing raw file; validates tables in OpenML id order; writes a per-table status file.
- Tests (`test_c3_validate.py`): TV1 lock refusals (0 rows, 2 rows, mismatch); TV2 refusal when a raw file exists; TV3 prompt known hash on a fixture; TV4 the clean directory holds exactly the allowed files; TV5 the scanner flags tool use in fixture transcripts of both CLIs; TV6 retry only after a zero-byte transport failure; TV7 `RAW.sha256` format and hashes; TV8 canary token detection; TV9 fetch rule with mocked failures, non-2xx and the quiet window; TV10 malformed output is void.

`c3_signs.py` (step 6; no network):
- `normalise(text: str) -> str` (6.10 item 8).
- `passage_passes(passage, term, description_norm, source_texts_norm) -> tuple[bool, str]`: the three-part check, with the failing part as reason.
- `validator_table_status(parsed, frame_row, transcript_flags) -> str`: "ok", "frame_control_failed" or "void".
- `sign_feature(a1: dict, a2: dict, pass1: bool, pass2: bool) -> str | None`: the sign rule of 6.10 item 8.
- `table_decision(frame_row, out_v1, out_v2, sources) -> dict`: accepted flag, signed features in index order with sign, class, passages and documented cut, and the first applicable rejection reason.
- Outputs: `C3_SIGNS.csv`, `C3_REJECTIONS.csv`, `C3_SIGN_SUMMARY.json` (K_pass; counts per reason; per validator: canary, control failures, share of failed passages, share of "none", disagreements).
- Tests (`test_c3_signs.py`): TS1 normalisation cases; TS2 each part of the passage check fails alone; TS3 one invented passage leaves the feature unsigned; TS4 disagreement truth table (+/+, +/-, +/none, none/none, missing); TS5 a failed control voids the validator and rejects the table with that reason; TS6 a fetch failure gives "source unavailable"; TS7 reason precedence; TS8 index order; TS9 identical inputs give identical bytes; TS10 no network.

### 10.4 `analysis/revamp/c3/analyze_c3.py`

Inputs: `c3_constants.py`; `C3_SIGNS.csv`, `C3_FRAMES.csv`, `C3_DRAW_LOG.json` (run set and order); `runs/C3-main/COMPLETE.json`; `runs/C3-main/features/<id>.json`; the sealed outputs of 10.5; `floors/<id>.json`; `C3a_BUNDLE.sha256`; `C3_OTS_RECORD.md`. Frozen imports: `stats_exact` (`signed_rank_exact`, `hl_interval`, `family_attainable`, `brute_force_p`), `endpoints.curve_vpr`, `am15_flips.flip_counts` and `threshold_pair`, `repairs.grid_pava_readoff`, `analyze_am15_rule._series_for_unit` and `estimate`.

Functions:
- `preflight(args) -> dict`: re-hashes the bundle; checks that `COMPLETE.json` lists every table of the run set as complete, breached or dropped; reads `C3_OTS_RECORD.md` and requires a verified attestation with block time at least `OTS_MARGIN_S` before R*'s time, or the flag `--unattested`, which is then written into the output; checks the md5 of `analysis/revamp/main/constants.py` against its freeze list. Exit 2 on any failure, before any sealed file is opened.
- `table_values(did) -> dict`: per table `vpr_a1`, `vpr_a13`, `dfr`, `s5`, `s6`, `s6j`, `regret`, `d_A2`, `d_G`, `zero_A2`, `zero_G` (from the stored rule choices, 6.4), per-feature details, task, minority share, and usability per test (6.9 item 1). Table medians by `numpy.median`.
- `p_primary(x, bar, alternative) -> dict`: `stats_exact.signed_rank_exact(x, alternative, null=bar)` (p, m, n_dropped).
- `p_sign_less(d) -> dict`: the exact sign test of 6.5.1 (p, n, n_neg, n_zero, n_pos).
- `p_h4c(d_A2, d_G) -> dict`: p = max(p_A2, p_G), both components kept.
- `graphical_holm(p: dict, w0: dict, g0: dict, alpha: float) -> dict`: Bretz Algorithm 1 as in 6.5.2, ties by node order; returns the rejected set, the level at rejection, the final weights and the step trace.
- `class_primary(x, bar, rejected, m, n_usable) -> str`; `class_h4(regret, rejected, m_b, m_a, final_level_a, n_usable) -> tuple[str, str]`; `class_h4c(n_4c, class_h4, h4a_rejected, h4a_not_evaluable, final_weight_c, rejected_c, d_A2, d_G) -> tuple[str, str]`: exactly the ordered lists of 6.6.
- `bounds(x, final_level, side) -> dict`: the one-sided `hl_interval(x, 1 - 2t)` at the node's final level (none if the final weight is 0) and the two-sided 95 % interval.
- `estimation(values) -> dict`: every item of 6.8, including `task_split` (DFR and S5 for binary and for regression tables) and the minority-share split.
- `joint_rows(classes, extras) -> list[str]`: all matching rows of 6.7 in table order; "any other pattern" only when none matches.
- `routes(classes, K, s5) -> dict`: the E1, E2 and Codex routes exactly as in Section 3, printed for the vote, never used to change a class.
- `scan_text(tex_dir) -> list[dict]` (subcommand `scan-text`; needs no outcome): the R3 check with `RECOMMEND_PATTERNS` within 25 words of "rule" or "selection"; the R20 check that each "2 %" or "2%" in a C-3 context has the convention wording in the same or the next sentence; the R2 check for the cross-family sentence in each summary file.
- `main()`: writes `runs/C3-main/analysis.json` (blocks `meta` with bundle digest, R*, K, run set, attestation flag and versions; `tables`; `tests` per node with p, m or n, final level, rejected, class, note and bounds; `graph_trace`; `estimation`; `joint_rows`; `routes`; `warnings`, including any test-bound disagreement) and `runs/C3-main/analysis.log`.

Tests (`test_analyze_c3.py`): TA1 `GRAPH_W` and `GRAPH_G` equal 6.5.2, weights sum to 1, outgoing sums at most 1; TA2 the ten F4 self-test cases with exact levels (0.0125, 0.00625, 0.05, 0.035, 0.025); TA3 the 720-order enumeration gives the F4 minimum levels; TA4 global-null FWER at most 0.055 at 20,000 draws, and one comonotone cell; TA5 `p_primary` equals `stats_exact.brute_force_p` on random cases with ties and zeros (m at most 10); TA6 sign test closed form, zeros not favourable, 7 of 7 negative gives 2^-7; TA7 the intersection-union p is the max, and structural zeros come from the choices, not from float equality; TA8 attainability (m = 6 NOT EVALUABLE; m = 7 attainable at 0.0125; n_4c = 7 at 0.00625 NOT ATTAINABLE; testable when H4a was rejected at 1/3); TA9 every class of 6.6 reachable on fixtures, first-match order, rejected-but-INCONCLUSIVE, share denominators with zeros, K = 7 with one zero gives NOT EVALUABLE; TA10 H-C3.4 BELOW 1 % implies the BELOW 2 % share condition, and the NOT SHOWN wording when more than 40 % exceed 2 %; TA11 H-C3.4c NOT TESTED when H4a is not rejected and NOT EVALUABLE when H4b is; TA12 bounds at the final level, two-sided only for weight 0; TA13 joint rows additive, the catch-all only when nothing matches; TA14 preflight refusals (missing table, hash mismatch, no attestation without the flag; a margin below 2 h sets the flag); TA15 `analysis/revamp/main/constants.py` unchanged by a fixture run; TA16 label-flip neutrality on synthetic curves (VPR identical; DFR identical except outputs equal to c); TA17 even-count median; TA18 `routes` on three hand-made fixtures; TA19 `scan_text` finds each pattern in a fixture text; TA20 end to end on the dry-run fixtures reproduces `runs/C3-dryrun/dryrun_output.json` byte for byte.

### 10.5 What `run_c3.py` and the launcher must provide to the analysis

Sealed files per table under `runs/C3-main/sealed/<id>/`: `w1_curves.npz` (A1 curves per signed feature, fold, probe row and grid node; the own-node index; labels; inclusion masks), `w4_curves.npz` (the same for A13), `w3.json` (per outer fold: the losses of A2 and of each tree configuration, the rule's choice, the identity of G, the oracle action), `w3_outer_preds.npz` (A1 and A2 outer predictions with labels); plus `runs/C3-main/floors/<id>.json` and `runs/C3-main/features/<id>.json`. Tests (`test_run_c3.py`): T-R1 A2 and the three tree arms use exactly the evaluable signed features of `features/<id>.json` with their signs, and the frozen A2 executor accepts that set; T-R2 `--load-only` writes `features/<id>.json` before any model class is constructed (model classes patched to raise); T-R3 the exception classifier labels defect or breach by the file of the innermost project frame (6.9 item 2); T-R4 the launcher writes only wall times and completion flags to `progress.jsonl` (no outcome key); T-R5 a resume from the last checkpoint gives the same sealed bytes as an uninterrupted fixture run.

### 10.6 `analysis/revamp/c3/c3_draw.py` (subcommands `manifest`, `stamp`, `round`, `draw`)

Chain, relays, calendars and endpoint are read from a fenced `json` block in `C3_COMMITMENT.md` (keys `chain_hash`, `genesis`, `period`, `api`, `relay2`, `calendars`, `ots_endpoint`, `ots_headers`, `bls_verifier`); the constants are defaults for tests only.
- `manifest`: `write_manifest(bundle_list) -> str` keeps the `BUNDLE_LIST` order, expands each directory in POSIX path byte order, writes `C3a_BUNDLE.sha256` in `sha256sum` text format (`<hex>  <path>`, LF) and returns the commitment digest.
- `stamp`: `check_ledger_single(ledger, digest) -> None` (exactly one `C3-COMMIT` row, equal digest); `submit(calendar, digest) -> dict` (status, `Date` header, local times, receipt bytes and SHA-256); `assemble_ots(digest, receipts) -> bytes` (the OpenTimestamps serialisation: magic header, version, SHA-256 file-hash operation, digest, the calendar timestamps joined by fork markers); `t0_from(records) -> int` (first successful response; RFC 7231 date to Unix seconds); `round_at_or_after(t, genesis, period) -> int` = ceil((t - genesis) / period) + 1, called with t = T0 + 86,400; writes `C3_RECEIPTS.json` (digest, records, T0, R*, R*'s time, chain) and `C3a_BUNDLE.sha256.ots`; fewer than two successful calendars exits 3 and writes only the log.
- `round`: recomputes R* from `C3_RECEIPTS.json` and prints it (Codex's independent check).
- `draw`: `four_checks() -> dict` (6.10 item 10, i to iv); refuses before R*'s time; `fetch_round(base, chain_hash, r) -> dict` from both relays; `compare_relays(a, b)`; asserts randomness = SHA-256(signature); `bls_verify(...)` only if `bls_verifier` is pinned; `rank(signs_sha, r, randomness, ids) -> list`; `select(order, cap=20) -> list`; writes `C3_DRAW_LOG.json` (canonical), or prints it with `--stdout`.
- Tests (`test_c3_draw.py`): TD1 manifest determinism and `sha256sum -c` compatibility; TD2 `round_at_or_after` known answers, including t exactly on a round boundary; TD3 T0 parse of a fixture `Date` header; TD4 a ledger with 0 rows, 2 rows or a different digest refuses; TD5 a receipt digest mismatch refuses; TD6 a modified bundle file refuses; TD7 a relay mismatch aborts; TD8 randomness = SHA-256(signature) on a recorded public round saved under `tests/fixtures/` at build time, and a tampered copy fails; TD9 rank known answer, cap-20 selection and stable order; TD10 two runs give identical bytes; TD11 the assembled `.ots` parses back (header, version, operation tag, digest, fork markers) with the test's minimal parser; TD12 refusal before R*'s time; TD13 `stamp` with mocked calendars needs at least two successes.

### 10.7 Acceptance before C3a

`python -I -m pytest analysis/revamp/c3/tests -q` passes under `.venv-am17` with every test id above present; the dry run writes `runs/C3-dryrun/dryrun_output.json`; the smoke run writes `runs/C3-smoke/smoke_output.json`; the statistician signs TA and T-R at step 2; the red-team checks TL, TV, TS and TD in its v4 check. A change to a contracted function after its sign-off and before C3a is re-checked by the same reviewer; after C3a it is an amendment (Section 4 item 5).

## 11. Open items go to the owner and the controller before validation

1. GPU approval: about 12 GPU-h expected, at most 19.0 at K = 20, ceiling 20 GPU-h, plus about 5 to 8 CPU-h; ledger row at step 0, before validation.
2. Validator environment: the lab-engineer confirms from each CLI's `--help` that memory or instruction files and tools can be disabled; if a CLI cannot do this, the canary decides; if a canary fails and cannot be fixed, validation does not start and the owner decides.
3. OpenTimestamps endpoint and headers read from the reference client's source; dummy-digest test; a machine on which the standard client runs for step 13 (for example the supervisor's machine or a Linux environment), chosen by the owner.
4. Public gist (owner's GitHub account) and the email to the supervisor (sent by the owner); optional Zenodo deposit (owner).
5. Download of the 37 binary files for the label counts (EST upper bound 1.1 GB), recorded by the data-steward at step 3.
6. Seed 0 only for W3 (three seeds would cost about +2 x K x 0.61 GPU-h, EST from v2 per-unit costs; total 2.17 x K GPU-h, so not within the 20 GPU-h ceiling at K above 9).
7. W5 (multi-feature repair at all seeds, E1 route (c) of PG10) stays out of C-3.

## Appendix A. The stored-file arithmetic is reproducible on CPU

Script `analysis/revamp/c3_power_v3.py` (SHA-256 `14d8d1823622293578804d46e8ad3055df2ce4fa972f40ffd593229a0d57aa88` at writing), adapted from `c3_power_v2.py` (not edited). Stage `s5` (needs `.venv-am17`, frozen modules, stored AM-11 overlay curves) recomputes DFR at seed 0 and matches P2's seed-0 DFR on all 13 tables (0 mismatches, P3 extract_s5.dfr_check_against_v2), then computes S5 and S6: S5 HL 0.0030 [0.0000, 0.0165], 4 of 13 tables above 0.005; S6 HL -0.0018 [-0.0058, 0.0000], 6 of 13 below 0 (P3 extract_s5.summary) [planning only, not citable]. Stage `power` writes P3 power (method, k_distribution, fixed_K for K = 7 to 20, expected_over_K, attainability, graph_self_test, seen_rule_vs_fixed, inputs), seed 20261211, 2,000 draws per cell, log `runs/C3-plan/power_v3.log`. P3 SHA-256 at writing `3d0f7bfe46e3c40eed2be117c2ff769bdcab86fec3477611bc072fbd4d34bd58`.

v4: script `analysis/revamp/c3_power_v4.py` (SHA-256 `5dbe3644d0cd5af2a427b5dd9590f9ac05027c1bfdfbf96bfab4d4ff5b1739fd`) imports `c3_power_v3.py` without editing it. Stage `fwer` writes F4 = `runs/C3-plan/fwer_v4.json` (SHA-256 `5a663ccd50fcc13a6be7332e8773ccebbeb7ae36be024a887add9192bc63b046`): minimum levels over all 720 rejection orders, attainability, 94 FWER cells at 40,000 draws, the 400,000-draw repeats, the ten-case self-test. Stage `power` writes P4 = `runs/C3-plan/power_v4.json` (SHA-256 `4d93966c98060cba2d7b390ae95f4aaa8c9784762a2373196ec79aa1f34f5892`; log `runs/C3-plan/power_v4.log`): the P3 simulation on the same seed and draw sequence with the v4 graph and the H-C3.4c sign test, the v3-test variant under the v4 graph (`H4c_rej_v3test_v4graph`), cell-by-cell changes against P3 (`change_vs_v3_fixedK`), the G2 check, and K distributions at 10, 15, 20 and 25 % with the beta-binomial sensitivity. Command: `.venv-am17/Scripts/python.exe analysis/revamp/c3_power_v4.py fwer`, then the same with `power` (about 10 s and 2 min on CPU). All inputs are outcome-seen [planning only, not citable].

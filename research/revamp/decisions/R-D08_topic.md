# R-D08: topic for the KBS revamp (decision card)

- Date (IST): 2026-11-16 19:35 (opened by PRP4-S09; `date` 19:29 at boot)
- Raised by: E0 controller (PRP4-S09 revamp), with the E2 role for scoring
- Question: which P2 candidate becomes the topic of the Knowledge-Based Systems paper?
- Needs the owner? yes, for approval of the chosen topic and the provisional title (OI-003); the scoring itself is council work.

## Criteria and weights (fixed before scoring)
Fixed by skill reference 05 section 5 and restated in research/revamp/HANDOFF_S09.md step 2 (written by PRP4-S08 at 15:45, before any
score existed). Anchors 0-5. Weighted total = sum(score x weight) / 5 (max 100).

| criterion | weight | anchor note |
|---|---|---|
| novelty for KBS (overlap score, new to the journal, concurrency) | 20 | 5 = overlap < 0.2 and new to KBS; 0 = overlap >= 0.5 |
| expected result strength and honesty (effect vs noise; both outcomes publishable) | 20 | 5 = large expected effect over strong baselines, negative still a finding |
| journal fit (lane cluster, scope evidence, desk risk) | 20 | 5 = core cluster, >= 5 matching papers, low desk risk |
| data availability and quality (public, licence-clear, scale vs exemplars) | 15 | 5 = public, citable, larger and more diverse than exemplars |
| feasibility on this laptop, CPU first (GPU shared) | 15 | 5 = fits with 30 % slack |
| revolutionary potential | 10 | 5 = would change practice or the benchmark |

Vetoes: desk risk high; overlap >= 0.5; no data route; no publishable outcome either way; needs components the machine cannot run.
Floor: novelty or fit below 3 cannot be chosen.

## Options and scores (round 1, controller as E2; before pilots)
Evidence: N = research/revamp/topic/NOVELTY_AUDIT.md; D = research/revamp/topic/DATA_LANDSCAPE.md; cards = research/revamp/topic/candidates/.

| option | novelty (20) | result (20) | fit (20) | data (15) | feasib. (15) | revol. (10) | total | veto / floor |
|---|---|---|---|---|---|---|---|---|
| A C02 MonoGuard | 3.5 (N:46 overlap 0.25 (stacked 0.375); isotonic projection old, two adapter neighbours, MEDIUM concurrency N:48) | 3.5 (defect already measured 28.9-50 % in neighbours, so H1 informative; H3 trust test is the risk; card C02:12) | 4.5 (domain knowledge entering a learner, KBS monotonicity papers exist N:47, IFX cluster) | 3.5 (CTR23 + documented-sign sets; pseudo-expert signs are a stated limit D:99) | 4.5 (~8 CPU h, card C02:33) | 3 | **76.0** | none |
| B C01 XFAM-Defer | 3.5 (N:31 overlap 0.25; HIGH concurrency, 2605.18696 names TFM+GBDT hybrids as future work N:33) | 3.0 (unknown whether disagreement beats own confidence; negative plan publishable, card C01:30; D:106) | 4.0 (decision-support cluster, 3 in-window DOIs, card C01:48) | 4.5 (79-table pool, 30-40 tables, D:98) | 4.5 (~10 CPU h, card C01:33) | 3 | **75.0** | none |
| C C03 RuleCtx | 3.0 (N:61 overlap 0.25, but arXiv 2611.09400 read at abstract only and HIGH concurrency N:63) | 2.5 (decisive effect prior 0.5; mined rules weaken knowledge claim, CANDIDATES:45) | 4.5 (clearest knowledge-entering story) | 3.0 (real-rule arm not yet sourced, D:100) | 3.5 (~12 CPU h, rows needed n >= 1000) | 4 | **67.5** | none; 2611.09400 must be read in full before C03 can be chosen |
| D C07 NoiseDiff | 2.0 (overlap 0.35 REVISE; crowded, TICDA 2610.07996 N:76-78) | 2.5 (injected noise only; CL parity is the live null) | 3.5 | 2.5 (no real label-error table, D:101) | 4.5 | 2 | **57.0** | FLOOR: novelty < 3, cannot be chosen |

Held, not scored (no novelty audit; SHORTLIST.md gives reasons): C04 SchemaProbe, C05 CertEval, C06 ReuseBudget, C08 LabelBudget.
Arithmetic: A = (3.5x20 + 3.5x20 + 4.5x20 + 3.5x15 + 4.5x15 + 3x10)/5 = 380/5; B = 375/5; C = 337.5/5; D = 285/5.

Round-1 reading: A and B are within one point, inside scoring noise. Both go to kill pilots (05 s6); the pilot verdicts decide round 2.
C03 is parked as the reserve (read 2611.09400 first if A and B both fail). C07 is out (floor).

## Pilots (05 s6) -- filled after the pilots
| pilot | candidate | verdict line | log |
|---|---|---|---|
| P01 | C02 MonoGuard | `PILOT C02: REDESIGN` - projection gives 0 violations and beats native-constrained LightGBM by 1.6-37.6 % loss on 6/6 tables; TabPFN violates documented signs on 8-37 % of probe pairs (6/6); trust statistic = Spearman sign check (AUC 1.0 both), Spearman(V, harm) 0.48; unconstrained LightGBM also violates (2-30 %), so the defect is not TFM-specific; predict cost 8.3x | research/revamp/topic/pilots/P01.md:21-58; runs/P2-pilot-C02/main/summary.json, checks.json |
| P03 (phase A) | C02 trust test | `PILOT C02-P03: KILL (trust-test angle)` - V Spearman with harm 0.52 vs held-out loss 0.84 and Spearman-agreement 0.53 pooled (384 units); T1 wins 0 of 6 tables; C02 survives only as audit-plus-remedy with a CV admission rule | research/revamp/topic/pilots/P03.md; runs/P2-pilot-P03/summary.json, per_table.csv |
| P02 | C01 XFAM-Defer | `PILOT C01: KILL` - XFAM gate AURC below best single confidence on 0/7 dev tables (mean 0.1078 vs msp 0.0855); worse than a plain 2-model ensemble on 7/7; disagreement alone worst (0.1341); stop rule met; 1489 not run (RAM) | research/revamp/topic/pilots/P02.md:13-35; runs/P2-pilot-C01/summary.json, per_table.csv |

### Round-2 state after pilots (PRP4-S09, 2026-11-16 21:05 IST; not yet a decision)
- C01 is KILLED: veto "no publishable outcome as an artifact" -- the negative leaves no rule distinguishable from max-softmax or a
  plain ensemble (P02.md:34). Registered as killed in research/revamp/TOPIC_REGISTRY.md.
- C02 is REDESIGN, the only live candidate with substance: the projection itself works and beats native GBDT constraints on accuracy
  (P01.md:39). Open question for a redesign pilot P03: can a trust statistic predict HARM (loss change of imposing the constraint) better
  than the Spearman-sign and held-out-loss baselines, on a stress arm with weak and non-monotone features (P01.md:52)? If not, the
  fallback is an audit-plus-remedy paper (P01.md:44), which needs an E1 desk check against desk question 1 (artifact first).
  Framing issue to settle: unconstrained LightGBM also violates (P01.md:40), so the artifact is model-agnostic, not "a TFM fix".
- C03 RuleCtx stays the reserve; arXiv 2611.09400 must be read in full before any C03 pilot (NOVELTY_AUDIT.md:62).
- GATE P2 cannot pass yet: no pilot GO (05 s11 check f). Council positions are deferred until P03 (and, if run, a C03 pilot) report.

### Round-2 plan (PRP4-S10, 2026-11-16 21:40 IST; written BEFORE any P03 number was computed)
Budget at boot 21:32: 5-hour window 84 % (resets 00:30 IST), weekly 80 % (resets 22:30 IST), Fable 10 % (none from PRP4); free RAM 6.6 GB.
With about 6 points left before the 90 % stop, the round uses no new TabPFN process tonight.
- (a) P03 phase A, C02 harm prediction from the P01 cache (`runs/P2-pilot-C02/{main,lite_s12}/fold_rows.csv`), controller-run script
  `analysis/revamp/pilots/p03_c02_harm.py`, output `runs/P2-pilot-P03/`. Unit = (table, seed, feature, sign_case, fold).
  Target h = relative loss change of the TabPFN prediction after projection on that fold's test rows, (loss_proj - loss) / loss.
  Predictors (fixed list, none uses fold k's test labels):
  B1 Spearman agreement = -claimed_sign x pseudo_rho (expert partition; higher = more agreement, expect negative correlation with h);
  B2 held-out loss = mean h over the other folds of the same (table, seed, feature, sign_case) (leave-one-fold-out; approximates an inner
  CV; caveat: fold k's labels trained those models);
  T1 trust statistic V = mass_tabpfn / tv_tabpfn on fold k's probe rows (label-free);
  T2 projection displacement = mass_tabpfn / (B2-table output scale) is NOT computed (no output scale in cache; not added post hoc).
  Metric: Spearman(predictor oriented so that higher = more harm, h), pooled over all units, plus per-table on documented + pseudo features.
  GO for the trust-test angle only if T1 beats BOTH B1 and B2 by >= 0.10 pooled AND on >= 4 of 6 tables. Otherwise the trust-test angle
  is KILLED and C02 can survive only as audit-plus-remedy with a CV admission rule (B2 as the decision rule), which goes to the E1 desk check.
  Stress arm with new non-monotone features and synthetic flips needs TabPFN runs: deferred to tomorrow and run only if phase A is a GO.
- (b) C03: paper-reader (Sonnet) reads arXiv 2611.09400 in full -> research/revamp/topic/READ_2611.09400.md with an overlap score against
  the C03 claims (NOVELTY_AUDIT.md:56-59). C03 pilot only if overlap < 0.35, and not before the TKDE overnight block ends.

### Round-2 result (PRP4-S10, 2026-11-16 21:58 IST; decision on direction waits for the owner)
- (a) P03 phase A: `PILOT C02-P03: KILL (trust-test angle)` (P03.md). C02 is reduced to audit-plus-remedy with a CV admission rule
  (held-out loss as the rule: recall 0.97, precision 0.71 for harmful units). Controller view: high desk risk on KBS desk question 1
  (the remedy is isotonic post-processing plus standard CV; the audit is partly done by 2605.26559 / 2606.26432).
- (b) `READ 2611.09400: OVERLAP 0.375` (research/revamp/topic/READ_2611.09400.md:48; paper-reader Sonnet, full text except the fusion
  theory and supplement tables S9-S30). Carrier differs (attention-logit bias, not context rows: claim 1 not delivered), but the strength
  selector with abstain (claim 2), the graph-fraction sweep (claim 3, weak) and lambda-as-prior-weight (claim 4) are partly delivered.
  0.375 >= 0.35, so by the round-2 rule no C03 pilot without an owner waiver. Points for a waiver: their steering gain is null at
  deployable settings and does not transfer to TabPFN v2.5 (READ file), which a rows-based method could contrast. Unread: Reuter,
  arXiv 2602.14972 (learnable attention biases from partial graphs), their ref 33.
- State: no candidate has a pilot GO. GATE P2 is NOT READY (05 s11 check f), so no council, title or gate-auditor run tonight.
  Next options (owner): A second candidate round after the 00:30 IST reset (novelty audit of held C04, C05, C06, C08 plus a breakthrough
  round avoiding deferral, disagreement and trust-statistic ideas), pilots tomorrow after the TKDE overnight block; B waive the C03
  threshold and pilot C03 tomorrow, framed against 2611.09400; C take C02 as audit-plus-remedy to the E1 desk check.

### Round 2b: second breakthrough round (OI-019, PRP4-S10, 2026-11-16 22:05 IST)
- breakthrough-P2A2 (Sonnet, brief research/revamp/briefs/P2_A2_breakthrough_round2.md): `VERDICT IDEAS R2: 13 raw ideas, 5 cards, top C09 (40)`
  (research/revamp/topic/CANDIDATES_R2.md; cards C09-C13). C09 NoiseMarg (per-row noise marginalisation for GBDT, conf 40, hostile
  citation arXiv 2603.07409, pilot about 2 CPU h, no TabPFN); C10 ChurnAnchor conf 30 (nearest arXiv 2403.19871); C11-C13 conf 20-22.
- Controller view (not a decision): C09 is the only card above 30; its weak spots are simulated noise and "sigma known per row".
  Round 2 is thin; a round 3 in another lane may be needed if C09 fails its novelty audit or pilot.
- Stopped at 22:05 IST: 5-hour window 90 % (stop rule). Resume after the 00:30 IST reset: novelty audit of C09, C10 plus the held
  C04, C05, C06, C08 (one novelty-auditor, Sonnet); C09 kill pilot (LightGBM only) when RAM allows, never alongside the TKDE AutoGluon block.

### Round 2c: overnight (owner via TKDE-TFM-S03 at 02:30 IST: continue planned work; decisions tomorrow)
- novelty-P2C2 (Sonnet): `VERDICT NOVELTY R2: C09=0.30/PASS; C10=0.45/REVISE; C04=0.20/REVISE; C05=0.55/KILL; C06=0.45/REVISE; C08=0.50/KILL`
  (research/revamp/topic/NOVELTY_AUDIT_R2.md). Limits: Exa not authorised, OpenAlex 429, no KBS-scoped Crossref query; residual risk moderate
  to high. C09: meBART 2603.07409 read in full (Bayesian, one known sigma, trained on noisy inputs); the closer pair is Uncertain Trees
  (arXiv 1810.11698) and Nunes (arXiv 1907.11325), abstract only; Nunes reports no benefit from prediction-time soft routing under noise,
  a risk to H2. C04 desk-question-6 weakness and C06 overtuning overlap confirmed.
- pilot-P04 (C09 NoiseMarg, LightGBM CPU, 152 s wall): `PILOT C09: REDESIGN` on the card's literal kill rule (missed by one table), but
  the artifact D is dominated by simpler baselines: median gap recovery D 0.48 / 0.55 (s = 0.25 / 0.5) vs MC-jitter averaging B 0.70 / 0.62 and
  noise-augmented training E 0.63 / 0.73; D beats E on 3 of 8 tables, is worse than plain on 1487, and costs 100-390x plain inference (card
  limit 20x) (research/revamp/topic/pilots/P04.md; runs/P2-pilot-C09/verdict.json, summary_per_table.csv).
- Controller verdict (PRP4-S10, 02:45 IST): C09 KILLED in substance. The named component does not beat the two cheap remedies a referee
  would name first, and the cost limit fails; a "non-Gaussian prior or hybrid with E" redesign would be tuning toward a win. Same pattern as
  C01 and C02: simple baselines (own confidence, held-out loss, jitter averaging, augmentation) win. C10, C04, C06 are REVISE, C05 and C08 KILL.
- Next: round 3 in a different lane (brief research/revamp/briefs/P2_A3_breakthrough_round3.md), with a literature "simple-baseline
  gauntlet" per card before any pilot.

### Round 3 (PRP4-S10, 2026-11-17 02:50 IST)
- breakthrough-P2A3 (Sonnet, briefs/P2_A3_breakthrough_round3.md, simple-baseline gauntlet): `VERDICT IDEAS R3: 14 raw ideas, 3 cards, top C14 (30)`
  (topic/CANDIDATES_R3.md): C14 RuleKeep (patch a vetted rule base with an exception layer after GBDT retraining), C15 BoxCert 22, C16 18.
- pilot-P05: `PILOT C14: KILL` (topic/pilots/P05.md; runs/P2-pilot-C14/summary.json): the old rule base decays little after retraining
  (agreement drop >= 2 points on 0/6 native binary tables); re-distillation churn is CART instability; RuleKeep beats the best cheap
  remedy on 2/9 tables (mean about +0.3 point, below the seed SD 2.2); a size-matched re-distillation beats RuleKeep by > 1 point on 6/9.
- Pattern now holds for C01, C02 (trust), C09, C14: the proposed component loses to the cheapest remedy.

### Round 3 close and owner question (PRP4-S10, 2026-11-17 03:00 IST)
- novelty-P2C3: `VERDICT NOVELTY R3: C14=0.30/PASS; C15=0.45/REVISE` (topic/NOVELTY_AUDIT_R3.md; C15 near VERITAS arXiv 2010.13880).
- E1-desk-S10 (Sonnet): `VERDICT DESK FALLBACKS: best A (60); A=medium; B=medium; C=high` (reports/DESK_FALLBACKS_E1.md); a fourth round
  is not recommended unless A's held-out run and a C03 pilot both fail.
- TabPFN native monotone option: none in the installed .venv tabpfn 9.2.0 constructor signature (controller check, 03:00 IST).
- No pilot GO, so GATE P2 and GATE TITLE: PROVISIONAL are NOT RUN (05 s11 check f). Owner question written:
  research/revamp/OWNER_QUESTION_R-D08.md (recommended: A, C02 audit-plus-remedy, with a same-day C03 tie-break pilot).

### OI-020 plan (PRP4-S10, 2026-11-17 06:45 IST, written before any C03 number exists)
Owner chose option 1 (OI-020): C02 audit-plus-remedy is the direction; a same-day C03 RuleCtx kill pilot is the tie-break (overlap 0.375
waived for this pilot only). TKDE-TFM-S03 cleared the CPU run (06:40): at most 8 threads, at most 6 GB RAM, finished by 10:45 IST.

P06 C03 pilot design (development tables only, classification): 31, 37, 1067, 1487, 1489, 40983. Each (table, resample r = 0..9): 50/50 split
into an expert partition (depth-2 CART fitted with labels = the oracle rule; its rows' features, labels discarded, form the unlabeled pool) and a
working partition (n_train = 60 stratified context rows; test = up to 2,000 other working rows). Arms, all TabPFN on CPU unless named:
- A0 plain TabPFN on the 60 rows; A1 RuleCtx: m in {10, 20, 40} pool rows labelled by the rule's leaf; A1g gated RuleCtx (m in {0, 10, 20, 40}
  chosen by 5-fold CV log loss on the 60 real rows, rule rows always in context);
- gauntlet baselines: B1 rule-indicator columns (leaf one-hot) appended to the 60 rows; B2 the rule alone (leaf class frequencies from the
  expert partition), the headroom bound; B3 CV-weighted blend of A0 and B2 probabilities (weight in {0, 0.1, ..., 1} by CV log loss on the 60
  rows); B4 self-pseudo-label control: the same m pool rows labelled by A0's own predictions; B5 logistic regression and LightGBM (small grid)
  on the 60 rows;
- stress arm: rule leaves corrupted by flipping the label of half the leaves (50 %), gated RuleCtx vs A0.
Metric: test log loss (primary), AUC (secondary); relative change vs A0 per (table, r), then median over r per table.
GO (all three): (i) A1g lowers log loss vs A0 by >= 2 % on >= 3 of 6 tables, with the median gain above the SD over resamples;
(ii) A1g beats the better of B1 and B3 by >= 1 % relative on >= 3 of 6 tables and in the pooled median; (iii) under 50 % corruption A1g stays
within +1 % of A0 on >= 4 of 6 tables. KILL if (i) fails or A1g loses to B3 on >= 4 of 6 tables; REDESIGN if only (iii) fails.
Tie-break: C03 replaces C02 as the topic only with a GO and a council ranking above C02; otherwise C02 goes ahead and C03 is recorded.

C02 held-out plan: written in parallel by a planning agent (topic/C02_HELDOUT_PLAN.md), frozen (md5) before any held-out table is opened.

### C02 held-out plan: parity ruling (PRP4-S10, 2026-11-17 06:55 IST)
planner-C02H wrote topic/C02_HELDOUT_PLAN.md (25 even-id tables; 1 [V], 12 [V-ref], 12 [NV] sign sources; about 12 h at 8 threads).
Ruling on the two odd-id candidates 46929 (GiveMeSomeCredit) and 46919 (credit_card_clients_default): ADMITTED as held-out tables, as a logged
exception to the id-parity rule. Reason: the parity rule exists so that no final table is inspected during development; neither was downloaded,
opened or used in P01-P06 (data/raw/openml/ listing, 06:45 IST). Condition: every confirmatory test is also reported without these two
(sensitivity line), and GiveMeSomeCredit enters only if its Kaggle terms allow research use (validator to check). Next: citation-validator reads
each sign-source passage, then statistician and red-team sign-off, then md5 freeze.

### C02 sign sources (PRP4-S10, 2026-11-17 07:01 IST)
validator-C02S (topic/C02_SIGN_SOURCES.md, logs #143-144): tier A = 9 tables (46932, 1480, 1510, 1590, 42192, UCI-304, 196, 982; exception 46929),
no WRONG direction; one source conflict (HELOC MaxDelq increasing in arXiv 2301.07060, unconstrained in arXiv 2406.13427). Below the plan's
floor of 15, so plan 1.3 applies: confirmatory claims say "documented in 9 tables"; tier B is a separate stratum. Rulings: UCI-only
BlogFeedback (CC BY 4.0) admitted with a SHA-256 checksum in the manifest; COMPAS 42192 and GiveMeSomeCredit 46929 admitted for aggregate
results only (no row redistribution) until Shlok reads the Kaggle Rules tab and the ProPublica terms; Lending Club out (no open copy).

### Red-team E8 on C02 (PRP4-S10, 2026-11-17 07:10 IST)
reports/REDTEAM_C02_E8.md: `VERDICT E8 C02: medium desk risk; FATAL=2`. Controller check of FATAL 1 (arxiv.org/abs/1805.06439, read 07:09 IST):
Bonakdarpour, Chatterjee, Barber and Lafferty, "Prediction Rule Reshaping" (arXiv 2018) state that their first method "can be applied to any
pre-trained prediction rule" to enforce monotonicity. CONFIRMED: retraining-free projection of a black-box predictor is not new, so MonoGuard
is not a method contribution and the provisional title ("Retraining-free monotone projection restores ...") is withdrawn. FATAL 2 (admission
rule = plain held-out-loss check, P03) is also accepted. What C02 keeps: the documented-sign audit of TFMs (9 tier-A tables) and a benchmark of
remedies (reshaping, rearrangement, native GBDT constraints, EBM). The C02 held-out plan is NOT frozen. The owner approved option 1 under the
old framing, so the topic goes back to Shlok after the P06 C03 result.

### P06 C03 result and second owner question (PRP4-S10, 2026-11-17 07:30 IST)
topic/pilots/P06.md, runs/P2-pilot-C03/main/go_criteria.json (controller read): `PILOT C03-P06: KILL`. Gated RuleCtx gains >= 2 % on 1 of 6
tables (40983), none above the resample SD; loses to the CV blend B3 on 5 of 6; pooled median vs best of B1/B3 +1.7 % (worse); the rule
alone beats plain TabPFN on 1 of 6 (no headroom). Same pattern as C01, C02-trust, C09, C14: the cheapest remedy wins.
State: C02 survives only as a documented-sign audit plus a benchmark of existing repairs (E8 FATAL 1 and 2). The owner approved option 1
under the withdrawn framing, so a new question goes to Shlok: research/revamp/OWNER_QUESTION_R-D08.md, section "Second question (07:30 IST)".

### OI-022/OI-023 roster and the distillation component (PRP4-S10, 2026-11-17 11:00 IST)
Trained experts (02 s3; SCORES.md: E3-lead Opus 8/8, DL-scout Sonnet 7/8) replaced the default roster (reports/E3_ROSTER_C02_opus.md,
reports/DL_MONOTONE_LANDSCAPE.md). Constrained distillation checks (OI-023): `VERDICT NOVELTY HD: 0.25/PASS` (stacked 0.375) (topic/NOVELTY_AUDIT_HD.md;
stress 0.375); debate research/debates/2026-11-17-PRP4-S10-monotone-distillation: Codex not run (free RAM 4.2 GB), Opus fallback
`REVISE`. The auditor missed GEAR (arXiv 2608.18849, TFM -> GBDT distillation with synthetic queries; verified 11:00 IST), so the stress
overlap 0.375 is the honest figure: REVISE band, adopted only in the revised form. Decision: the component is the measured price of
monotonicity in teacher-labelled students: 2x2 factorial (raw vs TFM-teacher labels x constraint off vs on) plus a non-TFM teacher;
confirmatory claims are the interaction and S (fallback s3); HD3 dropped as a hypothesis. Claim language: "a certified-monotone deployable
student and its measured price", never "new distillation method". GPU arms: after a CPU timing run, ask Shlok per job (OI-023).

### P07 timing and kill pilot: plan and GO rule (PRP4-S11, 2026-11-17 13:45 IST; written BEFORE any P07 number exists)
Purpose: replace the [E] compute figures of C02_HELDOUT_PLAN.md s6/s6.1 with measurements, fix the E1 tolerance from the jitter run, and run
three kill checks before the freeze. Development tables only (odd ids already used in P01; no held-out or even-id table is opened or downloaded):
44977 california (R, n capped 3,000), 31 credit-g (C, n 1,000), 37 diabetes (C, n 768), and 44977p = 44977 plus random N(0,1) noise columns up
to 280 features (timing only). Constrained features: the P01 documented ones (44977 medianIncome; 31 duration; 37 plas, mass) plus P01 pseudo
signs to reach 3 per table (44977 totalRooms; 31 checking_status; 37 age) for timing; kill checks K1-K2 use the documented features only.
Pinned: tabpfn 10.0.0, checkpoint `C:/Users/Shlok/AppData/Roaming/tabpfn/tabpfn-v3.5-20260909.safetensors` sha256
ECE4D67EADFEA42EB0E610DF5189BEA60CB7F31073D81E9C7A019B76EACF0BE3 (876,027,932 B); tabicl 2.2.0, classifier v2 sha256
bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0, regressor v2 sha256 0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a.
Interpreter: venv C:/Users/Shlok/envs/prp4-p07 (system Python 3.14.3 site-packages plus interpret-core 0.7.8, pygam 0.12.0, pytabkit 1.8.0,
monotonenorm 1.0.0; OI-025). CPU only (CUDA hidden), 6 threads and <= 2.5 GB RAM (TKDE-TFM-S03 cap, 13:55 IST; amended before any run), one process, batched prediction, gc between folds, checkpoint per (table, item).
Lattice A11b is not timed: pytorch-lattice has no Python 3.14 wheel (a Python 3.12 venv would need a CPU torch download; owner question later).
Design: seed 0, outer 5-fold split as in plan s5; items (1)-(8) of plan s6 measured on ONE outer fold per table (fold 0), except K2 (all 5 folds of
the factorial on 44977, 31, 37) and the jitter run. Tuning per E3_ROSTER s4 (K = 16, inner 80/20 hold-out); if the `tabarena` search spaces are not
importable, the spaces are written by hand from the TabArena v0.1 documentation and flagged [NV] (timing is unaffected).
Kill and decision checks (each decided by the rule as written; any case not covered = INCONCLUSIVE, which the council resolves before the freeze):
- K0 harness unit test: E1 VPR and E1b(a) are exactly 0 for A4, A6, A17, A10 and A22 on every table. FAIL = fix the harness and rerun P07; no freeze.
- K1 H1 headroom (documented features, in-support kNN grid, primary tolerance max(1e-3, 10 x jitter floor) from item (4)): per table, VPR of
  A1 TabPFN-3.5 = median over its documented features. GO-K1 if VPR(A1) > 0.05 on at least 2 of 3 tables. KILL if VPR(A1) <= 0.02 on all 3
  (no headroom: H1 would refute; topic back to the council per plan s7). Otherwise INCONCLUSIVE. TabICLv2 (A13) VPR is reported; it decides only
  wording (if VPR(A13) <= 0.05 on all 3 tables the provisional title may not say "tabular foundation models"), never the GO.
  (stat-C02H-3b) The tolerance floor in item (4) is the NUMERIC-only floor (same random_state, permuted batch order); the random_state spread is reported as model-variance context, never pooled into the tolerance (plan s3 E3 (ii)). Ruled before any K1 number existed.
  (stat-C02H-3) K1 definitions. VPR is read on fold 0; the tolerance and grid are frozen from item (4) BEFORE any K1 VPR exists and are never
  changed afterwards. A table with more than 20% of probe rows excluded (fewer than 5 admissible pairs) is not evaluable: it is neither above 0.05
  nor at or below 0.02. K1 INCONCLUSIVE (any mix not covered, e.g. one table above 0.05 and the other two at or below 0.02) -> rerun K1 once on
  the same 3 tables over all 5 folds of seed 0 with the same thresholds; if still INCONCLUSIVE the council rules on the topic only. The 0.05 and
  0.02 lines are never revised once a K1 number exists. If K0 FAILS, K1 is void (the harness is suspect) and is rerun after the fix.
- K2 HDI visibility (decides only HDI's slot, never the topic): per table, I_f = [log L(T1) - log L(T0)] - [log L(R1) - log L(R0)] for each of the
  5 outer folds of seed 0; visible if |mean_f I_f| >= 2 x SD_f(I_f)/sqrt(5) on at least 2 of 3 tables (sign-agnostic, so the rule cannot select
  a direction). Not visible = HDI moves to estimation only and the confirmatory family becomes {H1, H1c, H2b} (Holm over three); stated as a dated
  amendment before the freeze.
  (stat-C02H-3) K2 definitions. I_f per fold uses each cell's loss on that fold's probe rows; SD_f is the sample SD over the 5 folds (folds share
  training rows, so SD/sqrt(5) understates the error and 2 SE is only a visibility screen, not a test). SD = 0 with mean != 0 counts as visible.
  Visibility never reads the sign of I: whichever way it points, HDI keeps the pre-stated one-sided direction I < 0 and the thresholds of plan s4.
  K2 NOT EVALUABLE (any of A3, A4, A21-A24 missing for a fold or table, e.g. cut by the K4 ladder) -> HDI is estimation only (no run, no
  confirmatory claim). Visible on exactly 1 of 3 tables = not visible. The outcome affects only the Holm family size on held-out tables
  disjoint from these development tables, so it cannot inflate type I error.
- K3 baseline parity: tuned LightGBM (A3, K = 16) must not be worse than LightGBM at defaults by more than 1 % relative loss on any table, and
  must be within 3 % of the P01 tuned LightGBM loss (runs/P2-pilot-C02/main/baseline_parity.csv) on 31, 37 and 44977; XGBoost and CatBoost
  (A6u, A17u) must not be worse than their defaults by more than 1 %. FAIL = REDESIGN of the tuning harness and rerun of the failing family.
  (stat-C02H-3) K3 binding reading. Loss = the price metric (RMSE or log loss) pooled over all 5 outer folds of seed 0 on the same outer-test rows
  for both arms, on each of the 3 development tables ("any table" = any of the 3); only a tuned arm WORSE than its defaults counts. The 3%-of-P01
  sub-check applies only if baseline_parity.csv has the same metric, pooling and rows; otherwise it is not evaluable, is reported, and K3 is
  decided by the defaults comparison alone (council note). A redesign must change the search procedure for all families alike (never one arm,
  never informed by A1, A2 or any held-out table) and is allowed at most twice; after that the council decides.
- K4 compute: from items (1)-(8), recompute s6 and s6.1 for the full roster; if the CPU total exceeds 36 h wall at 8 threads, apply the s6 cut
  ladder and the roster cut order (A11c, RealMLP seeds, tier-B A13) before the freeze. Never a kill.
GO = K0 PASS and K1 GO-K1 and K3 PASS. KILL = K1 KILL. Anything else = REDESIGN (fix and rerun the failing item) or council for INCONCLUSIVE.
  (stat-C02H-3) Precedence and guard. K0 FAIL voids K1 (REDESIGN first). K1 KILL stands even if K3 fails (A1 is untuned). No K-rule outcome may
  select a hypothesis direction or change a confirmatory threshold, margin, tolerance formula, anchor (0.05, 0.03, 0.01) or tier rule; the only
  confirmatory consequence of P07 is the HDI slot (K2), the tolerance value (jitter rule fixed in advance) and the arm roster order (K4).
With GO: K2 and K4 amendments are written into the plan, the plan is frozen (md5), then gate-auditor GATE P2 and GATE TITLE: PROVISIONAL.
Outputs: runs/P2-pilot-C02-P07/ (per item JSON, timing.csv, jitter.csv, k_checks.json), code analysis/revamp/pilots/p07_*.py, note
research/revamp/topic/pilots/P07.md with the verdict line `PILOT C02-P07: GO|KILL|REDESIGN`. Wall estimate about 2-3 h at 8 threads with
contention; stop and checkpoint if free RAM falls below 1.5 GB.

### P07 result (PRP4-S12, 2026-11-17 21:40 IST; research/revamp/topic/pilots/P07.md; runs/P2-pilot-C02-P07/k_checks.json)
`PILOT C02-P07: REDESIGN`. K0 PASS. K1 GO-K1: VPR(A1) on 44977, 31 and 37 = 0.116, 0.309 and 0.138 at the numeric-only tolerance
1e-3. K2 NOT_VISIBLE (1 of 3 tables), so HDI is estimation only and the family is {H1, H1c, H2b}, Holm over three. K3 FAIL: tuned
CatBoost is worse than its defaults by 1.10 % (44977) and 2.88 % (31), with hand-written [NV] spaces. K4: 136 s per G against the
planned 8.3 s; coarse total about 230 h at 8 threads against the 36 h ceiling [cycle-0 total; 241.47 h after K3-C3, k_checks.json K4; PRP4-S14 fix F4, 2026-11-18]. Next: a K3 tuning-harness fix (all families, at most
two cycles), and a council/owner decision on compute (GPU for the TFM arms, design cuts before the freeze, or both). The topic is not
in question (K1).

#### Amendment K3-C2: tuning-harness redesign, cycle 1 of 2 (PRP4-S13, 2026-11-17 ~23:20 IST, OI-030; written BEFORE any rerun number exists)
- Diagnosis (from the existing raw records, runs/P2-pilot-C02-P07/raw/*_gbdt_k3_f*.json): the library-default fit was already slot 0 of
  every K = 16 search, so the literal reading "the spaces lacked the defaults" is not what happened. The asymmetry is the protocol: slot 0
  was fitted with the library's fixed n_estimators and no early stopping, while the 15 Sobol draws were early-stopped (ES 50) on the same
  hold-out that ranks them, which gives every draw an optimistic hold-out loss that slot 0 never gets. CatBoost picked a Sobol draw in all
  15 table-folds (best_k > 0), and the gain on the hold-out did not carry to the outer test rows.
- Change (all families alike: LightGBM, XGBoost, CatBoost, constrained and unconstrained, every caller of search() in p07_run.py): slot 1
  is now the family's default configuration fitted under the search protocol (up to 1000 trees, ES 50 on the same hold-out), so the default
  competes on equal terms with the draws. Slot 0 (library defaults, no ES) stays. Slots 2..15 are the first 14 Sobol draws of the same
  scrambled sequence (seed 0); the 15th draw is dropped so n_configs stays K = 16 as planned. For CatBoost the automatic learning rate
  resolved in the slot-1 fit is stored in the selected config, because CatBoost recomputes it from the iteration count and the refit would
  otherwise train a different model. Code: analysis/revamp/pilots/p07_run.py, search() and fit_gbdt(info=...). Synthetic test passed.
- Not done: the TabArena search spaces were not installed (a package install needs owner approval); the spaces stay hand-written [NV].
- The change was informed only by A3/A6u/A17u and their defaults on the 3 development tables; never by A1, A2 or a held-out table.
- Rerun scope: the gbdt_k3 items and the fact items that consume them (5 folds x 3 tables). Their earlier raw records were moved, not
  deleted, to runs/P2-pilot-C02-P07/raw_superseded_K3C1/. The fold-0 native3 records (K0 harness, item 6 timing) were produced by the
  earlier search and are kept: K0 rests on monotone-by-construction arms, which the change does not touch; the main study uses the amended
  search everywhere. Then p07_kchecks.py is rerun and the K3 line below is filled in. If K3 still fails, one further cycle is allowed, then
  the council decides.
- K3 after cycle 1 (PRP4-S13, 2026-11-18 01:10 IST; runs/P2-pilot-C02-P07/k_checks.json; rerun 23:26-01:05 IST, 0 errors): FAIL.
  Tuned CatBoost is worse than its defaults by 1.35 % on 44977 and 2.88 % on 31 (limit 1 %); on 37 it is 1.07 % better.
  LightGBM and XGBoost pass: rel = -0.75 / -11.27 / -27.56 % (A3) and -5.12 / -23.15 / -33.98 % (A6u) on 44977 / 31 / 37.
  CatBoost chose a Sobol draw (slot >= 2) in all 15 table-folds, never slot 0 or the new slot 1, so on 31 the selected models
  match cycle 0. The early-stopping optimism on the shared hold-out still favours the draws. K0 PASS, K1 GO-K1 and K2
  NOT_VISIBLE are unchanged. Verdict stays `PILOT C02-P07: REDESIGN`. One cycle is left (cycle 2 of 2), then the council decides.
  A candidate for cycle 2, not decided: rank the candidates on a selection split that early stopping never sees (or by inner CV),
  for all families alike. Choosing it is the next controller's job.

#### Amendment K3-C3: tuning-harness redesign, cycle 2 of 2 (PRP4-S12, 2026-11-18 ~20:40 IST, OI-031; written BEFORE any cycle-2 number exists)
- Diagnosis, from the cycle-1 raw records (runs/P2-pilot-C02-P07/raw/*_gbdt_k3_f*.json, A17u_sel only):
  - The selected CatBoost draw beat both default slots on the single 20 % hold-out in all 15 table-folds, by about 1-5 % of loss.
  - The outer-test order often reversed.
  - On 31 and 37 the hold-out is 160 and 123 rows, and the selected draws stopped at 15-165 trees.
  - So one small hold-out serves both early stopping and ranking: the gain is selection noise plus early-stopping optimism, not a
    better model.
- Change, all families alike (LightGBM, XGBoost and CatBoost), for every fit on raw labels: gbdt_k3 (A3, A6u, A17u), native3
  (A4, A6, A17) and the factorial's R1 (A4 on documented features):
  - Candidates are ranked by inner 5-fold CV on the outer-training rows (stratified for classification, seed 0).
  - In each inner fold, every slot is fitted on 90 % of the fold's training part. Early-stopping slots stop on the remaining 10 %,
    which never scores, and every slot is scored on the fold's held-out part.
  - The CV loss is the mean over the 5 folds.
  - Slot 0 is the library defaults with no early stopping. Slot 1 is the defaults under early stopping (ES 50, up to 1000 trees;
    for CatBoost the resolved learning rate is carried, as the mean over folds). Slots 2-15 are the same 14 Sobol draws as in cycle 1.
  - The refit uses all outer-training rows: the mean best iteration over the 5 folds (rounded, not rescaled) for slots 1-15, the
    library defaults for slot 0.
- Distillation students (T0, T1, G0, G1) keep the real-row 80/20 hold-out selection: CV would need relabelling per fold, about 5x the
  labelling cost, which already exceeds the memory cap for the nested labels.
  - So that the factorial stays symmetric, its R0 and R1 cells are now fitted inside the fact item under that same hold-out protocol.
    R0 is a local A3 search; it no longer reuses the gbdt_k3 prediction.
  - The interaction I therefore compares cells tuned by one protocol.
  - The G teacher still uses CatBoost's CV-selected configuration from gbdt_k3.
- The change was informed only by A3/A6u/A17u and their defaults on the 3 development tables, never by A1, A2 or a held-out table. The
  K3 thresholds (1 % against defaults) are not changed.
- Rerun scope: native3 (fold 0, 3 tables), gbdt_k3 and fact (5 folds x 3 tables). Their cycle-1 raw records move, not deleted, to
  runs/P2-pilot-C02-P07/raw_superseded_K3C2/. Then p07_kchecks.py is rerun; K0 is recomputed because native3 changes.
- Main study: the same CV protocol is the tuning protocol for all raw-label GBDT arms (dated amendment to C02_HELDOUT_PLAN.md s2.1 at
  the freeze). Compute: the GBDT search cost rises about 5x on CPU, from the measured gbdt_k3 cost of 8-31 s per table-fold.
- If K3 still fails after cycle 2, the council decides (R-D08 rule); no further tuning cycle.

- K3 after cycle 2 (PRP4-S12, 2026-11-18 22:50 IST; runs/P2-pilot-C02-P07/k_checks.json): PASS. A17u vs A17d is +0.69 / -1.01 / +0.02 % on
  44977 / 31 / 37. K0 PASS, K1 GO-K1, K2 NOT_VISIBLE. Verdict: `PILOT C02-P07: GO` (GO = K0 and K1 and K3).
  - K2 consequence (as pre-set): HDI is estimation only and the confirmatory family is {H1, H1c, H2b}, Holm over three.
  - K4: GT1 GPU timing and compute_plan.json (P07.md). Owner OI-029: GPU plus small cuts. The cuts are written as plan s10 and the
    statistician signs them before the freeze.

## Independent positions (each expert writes without seeing the others) -- after the pilots
| expert | position | confidence |
|---|---|---|

## Cross-critique

## Codex round (or Opus fallback per skill 03)

## Red-team attack (E8, hostile KBS referee)

## Synthesis (controller)
- Decision (PRP4-S12, 2026-11-18 23:00 IST; owner approval OI-032): topic C02, an audit plus a repair benchmark with constrained
  distillation, for Knowledge-Based Systems. Provisional title: "Monotone repairs and distilled students enforce documented feature
  directions for tabular foundation models".
- Reason: pilot GO (P07); novelty overlap 0.25 single-paper and 0.375 stacked (REVISE band for the distillation component, so it is
  claimed only as a measured price); 14 tier-A tables after SIGN-C02; compute feasible with GPU plus small cuts (OI-029).
- Gate lines: `GATE P2: PASS-WITH-FIXES` and `GATE TITLE: PROVISIONAL` (research/revamp/audits/GATE_P2_C02.md). The 7 FIXABLE items are
  due before GATE PREREG.
- WAIVER (PRP4-S14 fix F1, 2026-11-18): separate independent-positions / cross-critique / Codex round for the final pick. Reason: owner decided
  direction (OI-020..023, OI-032); positions captured in E3/E8/desk reports; Codex round folded into the P4 publishability review.
  Earlier rounds are recorded above (fallback debates of 2026-11-17). Owner decision trail: OI-020 (C02 as audit plus remedy), OI-021 (audit plus
  repair benchmark, no new-method claim), OI-022 (trained experts, merge of distillation), OI-023 (constrained distillation conditional on a novelty
  audit), OI-032 (approval of topic and provisional title); research/revamp/OWNER_INSTRUCTIONS.md.
- Closest prior work (both named in the card, topic/candidates/C02_monoguard.md and NOVELTY_AUDIT_C02R.md): Bonakdarpour, Chatterjee, Barber and
  Lafferty, "Prediction Rule Reshaping" (ICML 2018, arXiv 1805.06439; black-box monotone reshaping of any predictor, no TFM, no documented-sign audit);
  Overman et al. (NeurIPS 2024, arXiv 2406.18777; post-hoc monotone alignment against native XGBoost on 4 UCI tables, one feature each, no TFM).
  Overlap 0.25 single-paper, 0.375 stacked (REVISE band) (PRP4-S14 fix F1, 2026-11-18).
- Alternatives rejected and why: C01 XFAM-Defer (pilot KILL, P02), C03 RuleCtx (overlap 0.35 and not piloted to GO), see scored table and pilots above.
- Dissent (recorded in the earlier sections of this card and in research/revamp/reports/REDTEAM_C02_E8.md, not re-argued) (PRP4-S14 fix F1, 2026-11-18):
  E8 hostile KBS referee: "as planned, no" enough for KBS (isotonic post-processing is classical, zero violations is mechanical); the headline that TFMs
  violate is also true of LightGBM (P01: 2-30 %), so "foundation models" in a title is unsupported; Prediction Rule Reshaping pre-empts a "generic
  projection is new" claim (FATAL as the card then stood; resolved by the OI-021 reframe to an audit plus benchmark with PRR as an arm); tier-A signs
  from benchmark papers may be circular. GATE_P2_C02 title assessment: "break" and "restores" overclaim; desk risk medium.
- Confidence:
- Mitigations to research/revamp/RISK_REGISTER.md:
- Logged in research/revamp/decisions/DECISIONS.md as: R-D08

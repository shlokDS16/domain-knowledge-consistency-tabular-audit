# C-4 is the last confirmatory family on the C-3 pool, and its signs need explicit primary-source quotes from two tool-using readers, a ban on same-table data and models, and an owner veto (preregistration card v3, PRP4-S36, hypothesis-designer, 2026-12-11)

Status: v3 DRAFT. Not signed, not frozen. v3 replaces `research/revamp/design/C4_CARD_v2.md` (SHA-256 92f7fc46...04e4), which is kept
unchanged, as is v1. It takes in the two re-checks of v2 appended to `research/revamp/audits/C4_REDTEAM_v1.md` ("Re-check v2": R-1 to
R-4 adopted verbatim, conditions P1 to P6, minors n1 to n4) and to `research/revamp/audits/C4_STAT_v1.md` ("Re-check v2": R1 to R5).
The planning basis moves to pilot 2b (`runs/C4-pilot2b/PILOT2B_PROTOCOL.md`). Pilot 2b's outputs were not in when v3 was written, and the
designer opened no pilot-2b reader output or source. Its figures sit in one marked block, PILOT2B_BASIS (Section 0), which the controller
fills by lookup only. Every dependent cell in Sections 0, 3 and 6 is a token of the form `[[2B.<field>]]` defined in that block. Every
review item maps to its fix in Section 9.

Computation: none new in v3. Inputs:
- `runs/C4-plan/pilot2b_grid.json` (statistician, from `c4_pilot2b_grid.py`, written before any pilot-2b output was read; SHA-256
  `1f8dbe4595dded6f2630417ef3c181d54056fd819f6295018a8650752be4401d`). It holds all 36 stratified pilot-2b outcomes; its cells (1,1) and
  (0,0) equal `v2_numbers.json` with difference 0.0 (`self_check_vs_v2`).
- `runs/C4-plan/v2_numbers.json` (SHA-256 `2add9dcf16d636ca0f100e9b61d59898d632748e94b0dfa8c528db72488c4228`, from `c4_v2_numbers.py`;
  re-run byte-identically by the statistician).
- `runs/C4-plan/pilot2_lookup.json` (pooled rows) and `runs/C4-plan/power_c4.json` (PROPOSAL scenarios).

Engine: opus (designer).

How to read this card. As in v1: C-4 inherits `research/revamp/design/CONF_PLAN_FINAL.md` (C-3 FINAL; "C3F") by section. Text appears
only where C-4 differs, and where the two conflict this card governs C-4. Tags as in C3F: every number carries a file and field, EST
(arithmetic on cited inputs) or PROPOSAL (planning estimate, no file). Outcome-seen priors stay [planning only, not citable]. Route and
power figures carry a Monte Carlo SE of about 0.011 per fixed-K cell (C3F Section 3), so they are printed to 2 decimals.

## 0. The summary states the delta, the yield evidence and the bias direction

- What C-4 is. It re-registers the C-3 family (k = 4, graphical Holm, same endpoints, bars, classes, exclusions, runs, cap 20, blind run,
  commitments) as H-C4.1 to H-C4.4c on the same 51-table pool. C-3's tool-less validators signed 0 of 51. C-4 replaces them (C3F 6.10
  items 7 and 8) with: two tool-using readers (A = Claude Sonnet, B = Claude Opus); a data ban with a content check; explicit `[V]`
  quotes from primary sources, verbatim in a saved source; a ban on directions read off a model or analysis of the same data; one
  library-only round for paywalled sources; a Codex shadow check; and an owner veto (Section 4).
- The bias direction is stated. A wrong documented sign raises VPR and DFR, so sign errors favour H-C4.1 to H-C4.3. C-4's gate differs
  from C-3's and is looser in two places: the alias rule is reported rather than gated, and the owner is the only person who checks
  meaning. It is stricter in others: explicit quotes only, primary sources only, data and model bans. ("Two places" stays true because
  R-3 removed v2's Kaggle exception; red-team n1.) The paper states the direction of this bias (R16, Section 11 item 24).
- Relation to C-3. C-3 stays committed and is reported as estimation only (K_pass 0). C-4 is the last confirmatory family on this pool
  (Section 2 item 6). Across the main family, C-3 and C-4 the union bound is 0.10, under the two conditions of Section 2.
- Expected K (statistician M1 and re-check R1; red-team M5, R-4 and P1 to P6).
  - Pilot 1, under C-4's rules (numeric columns, no model-derived directions), signed 1 of 10 tables with wine kept and 0 of 10 with wine
    void. By pilot 1's own pre-fixed rule (`runs/C4-pilot/PILOT_PROTOCOL.md`, Go / no-go) that is NO-GO. The GO in `PILOT_RESULT.md`
    rested on nominal columns and on a model-derived direction that C-4 bans.
  - Pilot 2 as first run stays reported (R33): 4 of 10 as run, 2 of 10 under the `[V]` clause, 0 of 10 under the full class rule,
    because reader A's passing rows cited Wikipedia (`runs/C4-pilot2/PILOT2_RESULT.md`, `reader_A.csv`).
  - Planning basis: pilot 2b (`runs/C4-pilot2b/PILOT2B_PROTOCOL.md`, fixed before reading). Two fresh readers, given this card's reader
    rules (4.2 to 4.6, 4.8: explicit `[V]` quotes, primary sources only, data and model bans), re-read all 10 pilot-2 tables. It signed
    1 of 10: binary 1 of 5, regression 0 of 5. Reweighted to the pool's 37 binary and 14 regression tables by
    the task-stratified Jeffreys posterior predictive (`runs/C4-plan/pilot2b_grid.json`, key `b1of5_r0of5`), it gives
    mean K 10.0 (SD 5.9), P(K >= 12) 0.39, P(K < 7) 0.33 and P(7 <= K <= 11)
    0.28. Pilot 2b has no library round (which would raise the yield) and no owner veto (which would lower it). Its tables
    carry pilot 2's frame enrichment (red-team M5), so it is an upper-side estimate. The binary stratum carries 37 of 51 weights, so
    while each stratum has 0 to 2 signs, one more binary table moves P(K >= 12) by 0.23 to 0.40 (`pilot2b_grid.json`). The count is the
    one defined in PILOT2B_BASIS below.
  - Sensitivities (each row's three probabilities sum to 1 up to rounding; statistician R4):

    | Reading | P(K >= 12) | P(7 to 11) | P(K < 7) |
    |---|---|---|---|
    | **Planning basis: pilot 2b, stratified (binary 1 of 5, regression 0 of 5)** | 0.39 | 0.28 | 0.33 |
    | Pilot 2b pooled with pilot 1 counted 1 of 10 (1 + 1 of 20, unstratified) | 0.11 | 0.28 | 0.61 |
    | Pilot 2b pooled with pilot 1 counted 0 of 10 (1 of 20, unstratified) | 0.03 | 0.14 | 0.83 |
    | Pilot 2, `[V]` clause only, stratified (1 of 5, 1 of 5) | 0.51 | 0.28 | 0.20 |
    | Pilot 2 under the full class rule as run, stratified (0 of 5, 0 of 5) | 0.08 | 0.15 | 0.77 |
    | Pilot 2, `[V]` clause only, alone, 2 of 10 | 0.45 | 0.29 | 0.26 |
    | Pilot 2 `[V]` clause pooled with pilot 1, 3 of 20 | 0.24 | 0.37 | 0.39 |
    | Pilot 2 `[V]` clause pooled with pilot 1, 2 of 20 | 0.11 | 0.28 | 0.61 |
    | Pilot 1 alone under C-4 rules, 1 of 10 | 0.19 | 0.25 | 0.56 |
    | Pilot 1 alone under C-4 rules, 0 of 10 | 0.03 | 0.08 | 0.89 |
    | Lenient pilot 2, as run 4 of 10, stratified | 0.95 | 0.04 | 0.01 |

    Sources: PILOT2B_BASIS; `v2_numbers.json` rows `P2_strict_stratified_b1of5_r1of5`, `P2_fullB3_asrun_stratified_b0of5_r0of5`,
    `P2_strict_alone_2of10`, `pooled_strict_P2_2_plus_P1_1_of20`, `pooled_strict_P2_2_plus_P1_0_of20`, `P1_alone_Crules_1of10`,
    `P1_alone_Crules_0of10`, `P2_lenient_stratified_b3of5_r1of5`. The 20 % and 30 % rows of v1 (P(K >= 12) 0.31 and 0.88,
    `power_c4.json`) are PROPOSAL scenarios from pilot 1's lenient reading. C-4's rules do not support them, and they are not
    expectations.
- Plain statement. On the planning basis (pilot 2b), the chance of reaching 12 tables is 0.39 and the chance of ending as
  estimation only is 0.33. Across all readings that apply C-4's rules (pilot 2b alone or pooled with pilot 1; pilot 2 under
  the full class rule; pilot 1 alone), P(K >= 12) lies between 0.03 and 0.39 and P(K < 7) between
  0.33 and 0.89. Pilot 2b's frame is the enriched pilot-2 frame, so its figure is an upper-side estimate. The owner
  decided to continue (D0071) on v2's figures. Pilot 2b's figure goes to the owner with this card before stage A.
- Neither pilot frame is exchangeable with the pool (red-team M5). Pilot 2 was drawn from tables the project used: 11 of its 26 frame
  tables appear in the main study's sign search, so its frame is enriched for documented directions relative to the pool, which
  excluded such tables. Pilot 2b re-reads the same 10 tables and carries the same enrichment. Pilot 1 was drawn from multiclass tables
  with many nominal columns.
- Compute. Expected GPU time is 0.95 x E[K 1{K >= 7}] (statistician m7, EST): 8.4 GPU-h on the planning basis
  (`pilot2b_grid.json` field `expected_gpu_h`; statistician R5), 10.6 on pilot 2's `[V]`-clause reading and 2.4 under the full class rule
  as run (`v2_numbers.json`). The run takes at most 19.0 GPU-h at the cap. No GPU is used below K_pass 7 (Section 7).
- Calendar (Section 10, PROPOSAL): about 5.5 to 7.5 working days to K_pass and stage B, then 4 to 7 more to an analysed confirmatory
  result. Owner time is about 4 to 5 h expected and at most 8.5 h.

### PILOT2B_BASIS is filled by lookup only, under rules fixed before any pilot-2b output was read

> **PILOT2B_BASIS (placeholder block).** Status: FILLED 2026-12-11, strict count 1 (1, 0), protocol count 1 (controller PRP4-S36; scorer hashes re-verified; SPAWN_BRIEFS.md, rule 6 not triggered). The controller fills every `[[2B.*]]` token in this card from the files named
> below, with no computation other than rounding (probabilities to 2 decimals; mean K, SD and GPU-h to 1 decimal), and changes this
> status line to "FILLED <date>, strict count <s> (<s_b>, <s_r>), protocol count <s_protocol>". After filling,
> `grep -n "\[\[2B\." research/revamp/design/C4_CARD_v3.md` returns nothing except this block's fill table, and the statistician checks
> each filled cell against its source file only (statistician re-check, sign-off status).

Basis rules (coordinator; statistician R1 (a) to (f); red-team R-4 and P1 to P6):
1. The basis is the SIGNED count of `runs/C4-pilot2b/score_pilot2b_strict.py` (SHA-256 `5bf00ad1...ea56`, stamped
   2026-12-11T09:04:55Z in `runs/C4-pilot2b/PROTOCOL.sha256`). It adds red-team P2 (Q2 on the scorer's own extraction of `raw_file`; the
   reader's `text_file` is not used; an unreadable `raw_file` fails), P3 (FLAG-M (a1)/(a2) with R-2's `MODEL_TERMS` and the class-B
   enforcement) and P4 (the data-ban patterns of 4.3 with R-1, and R-1's content check on every saved raw file). The protocol scorer
   `score_pilot2b.py` (SHA-256 `67e2e5c6...314e`, stamped 08:56:58Z) is also run, and its count is reported beside the basis, never used
   as the basis. The strict count with FLAG-M switched off is reported too (P3).
2. Before scoring, the controller confirms that both scorers still have their recorded hashes and that every pilot-2b reader file was
   created after the later stamp (statistician R1 (f); P1). Both stamps go into the stage-A bundle (5.2 item 10). If either scorer is
   changed after a reader file is opened, the change, its reason and both counts are reported, and the basis is the lower count.
3. The count is split by the protocol's strata (binary 31, 1067, 1487, 40983, 46941; regression 44958, 44959, 44978, 44981, 45402) and
   read from `pilot2b_grid.json` key `b{s_b}of5_r{s_r}of5`. No other reweighting, prior or table subset (statistician R1 (b)).
4. The figure is an upper-side planning estimate, never an expected K (red-team P5). Omissions that bias it upward: no frame-control
   items, no owner veto, no Codex shadow, a term check by whole-word presence only, and the enriched frame (M5). One omission biases it
   downward: no library round.
5. Pilots 2 and 2b re-read the same 10 tables and are never pooled. Pilot 2b is pooled with pilot 1 only as a sensitivity, unstratified,
   from `pilot2_lookup.json` (statistician R1 (e)).
6. Contamination (red-team P6). The controller saves each pilot-2b reader's spawn brief verbatim under `runs/C4-pilot2b/`. If a brief
   named a pilot-2 source, table outcome or citation, pilot 2b's count is reported but is not the basis. Every `[[2B.*]]` cell is then
   filled from `v2_numbers.json` row `P2_fullB3_asrun_stratified_b0of5_r0of5` (the full-class-rule row; statistician's minimum change),
   the pooled tokens from `pilot2_lookup.json` at s = 0, and the row labels say so.
7. Once the count is seen, no reader rule of 4.2 to 4.8 is loosened (Section 2 item 4b).

Fill table:

| Token | Meaning | Source |
|---|---|---|
| `[[2B.s]]`, `[[2B.s_b]]`, `[[2B.s_r]]` | strict SIGNED count: total, binary stratum, regression stratum | output of `score_pilot2b_strict.py` |
| `[[2B.s_noflagm]]` | strict count with FLAG-M off (reported, P3) | same |
| `[[2B.s_protocol]]` | protocol scorer count (reported) | output of `score_pilot2b.py` |
| `[[2B.<field>]]` for `mean_K`, `sd_K`, `P_K_lt_7`, `P_K_7_to_11`, `P_K_ge_12`, `P_K_eq_20`, `expected_gpu_h`, `E1_opti`, `E1_pess`, `E2_opti`, `E2_pess`, `Codex_opti`, `Codex_pess`, `H1_opti`, `H1_pess`, `H3_opti`, `H3_pess`, `H4b_opti`, `H4b_pess` | planning basis | `pilot2b_grid.json` `grid["b{s_b}of5_r{s_r}of5"]`, field of the same name |
| `[[2B.pool1.<field>]]` for `mean_K`, `P_K_lt_7`, `P_K_7_to_11`, `P_K_ge_12`, `E1_opti`, `E1_pess`, `E2_opti`, `E2_pess`, `Codex_opti`, `Codex_pess` | pilot 2b pooled with pilot 1 counted 1 of 10 (s + 1 of 20) | `pilot2_lookup.json` `pooled_with_p1num1["{s}"]` |
| `[[2B.pool0.<field>]]`, same fields | pooled with pilot 1 counted 0 of 10 (s of 20) | `pilot2_lookup.json` `pooled_with_p1num0["{s}"]` |
| `[[2B.min_ge12]]`, `[[2B.max_ge12]]`, `[[2B.min_lt7]]`, `[[2B.max_lt7]]` | smallest and largest P(K >= 12) and P(K < 7) over set R | set R below |

Set R (the readings that apply C-4's rules): the planning basis; the two pooled rows; pilot 2 under the full class rule as run (P(K >= 12)
0.079, P(K < 7) 0.769); pilot 1 alone under C-4 rules, 1 of 10 (0.189, 0.556) and 0 of 10 (0.028, 0.895) (`v2_numbers.json`, unrounded
before taking min and max). Because pilot 1 at 0 of 10 is in R, `0.03` is at most 0.03 and `0.89` is at least
0.89 whatever pilot 2b returns.

## 1. C-4 inherits C3F by section, relabelled

### 1.1 The label map is mechanical

Unchanged from v1. H-C3.x -> H-C4.x. The label H-C4.5 is not used. File names `C3_*` -> `C4_*`. Directories `research/revamp/c3/` ->
`research/revamp/c4/` and `runs/C3-<x>` -> `runs/C4-<x>`. Scripts `analysis/revamp/c3/c3_*.py` -> `analysis/revamp/c4/c4_*.py`, and
`run_c3.py`, `analyze_c3.py`, `launch_c3.ps1` -> `run_c4.py`, `analyze_c4.py`, `launch_c4.ps1`. Ledger labels and keys `C3-*`/`c3_*`
-> `C4-*`/`c4_*`. Claim `c3-ledger` -> `c4-ledger`. Amendments `C3-AM-n` -> `C4-AM-n`. md5 freeze labels `C3a`..`C3g` -> `C4a`..`C4g`.
Constants `HOLM_K_C3`, `ALPHA_C3` -> `HOLM_K_C4`, `ALPHA_C4`. In inherited text, "validator V1/V2" reads "reader A/B" and
"validation" reads "sign acquisition".

### 1.2 The section map says what is inherited, adapted or replaced

| C3F section | C-4 status | C-4 text |
|---|---|---|
| 0, 1, 9 | not inherited; replaced by Sections 0 and 9 of this card | 0, 9 |
| 2 (the 2 % bar, wording 2.7) | inherited verbatim. In 2.7 item 2 and R20, "before any C-3 table was validated or run" reads "before any C-3 or C-4 table was validated, read or run" | none |
| 3 (decider routes) | inherited verbatim with C-4 labels; probabilities replaced; re-acceptance required | 3 |
| 4 (registered extension) | items 1 to 3 adapted (three families, conditions); items 4 to 7 inherited | 2 |
| 5.1 (pool, rules, rulings) | inherited verbatim; the list is not rebuilt | 1.3 |
| 5.2 (W1 to W4, compute) | inherited; calendar replaced | 10 |
| 6.1 to 6.9 | inherited verbatim. In 6.1 (d) and 6.8, "validator" reads "reader". 6.8's validation record reads the reader record of 4.12. The slope-disagreement share of 6.8 is also printed per table beside VPR and DFR (B3) | 4.12, 12 |
| 6.10 items 1 to 4 | adapted | 4.10, 5 |
| 6.10 items 5, 6 | inherited verbatim; frames reused from the frozen C-3 files | 1.3 |
| 6.10 items 7, 8 | replaced, except the frame-control items and the named network, which are kept | 4 |
| 6.10 items 9 to 13 | inherited verbatim with C-4 labels | 5 |
| 6.11 | inherited; the C-3 smoke and X3 GPU byte-check outputs are reused by hash | 5.4 |
| 6.12 (power) | replaced | 6 |
| 6.13 (limits) | inherited with changes and new items | 11 |
| 6.14 (sign-offs) | replaced | 13 |
| 7 (freeze manifest) | adapted (bundle lists) | 5.2, 5.3 |
| 8 (R1 to R27) | inherited with C-4 labels; R2, R10, R16, R22, R23 adapted; R27 kept; R28 to R35 new | 12 |
| 10 (code contract) | inherited for every copied file; changes listed | 8 |
| 11 to 16 (rulings) | inherited with C-4 labels. Exception: 13.2 to 13.4 concern tool-less validators and are replaced by 4.1 and 4.11. 14.1 and 15.2 (privacy) apply to reader outputs. 16.2 applies unchanged | 4 |

### 1.3 The pool and the frames are the frozen C-3 files, reused by hash

Unchanged from v1. C3F list A items 2 to 9 and 13 to 17 (eligibility list, builder, caches, `C3_FRAMES.csv`, label counts,
`C3_ALIASES.csv`, `data/c3/`) are read only. They are listed in C-4's stage A under their C-3 paths. `c4_draw.py manifest --stage A`
checks each against its row in `research/revamp/c3/C3_STAGE_A.sha256`, and any difference stops stage A. 45 of 51 tables have at least
one eligible column (`C3_FRAMES.csv` n_eligible): this is the outcome-free upper bound on K_pass.

## 2. C-4 is the last confirmatory family on the pool and spends no alpha of C-3

1. C-3 is committed (stage A D0063) and reports K_pass 0 (`runs/C3-plan/C3_OUTCOME_MEMO.md` section 1). H-C3.1 to H-C3.4c are NOT
   EVALUABLE, enter with p = 1.0 (C3F 6.5.2) and are not rejected. K_pass 0 was fixed from documentation before any model output existed
   on a pool table. Conditional on this outcome-free event, C-3's probability of any rejection is 0 (statistician m1). C-3 is reported as
   an estimation-only, pre-registered yield result about its protocol (R28).
2. C-4 controls its familywise error rate at 0.05 within its own family, with the C3F graph and k = 4. The main family controls its own
   at 0.05. No correction is made across families. Across the three, the union bound is 0.05 + 0 + 0.05 = 0.10 (R2).
   The bound holds because C-3's K_pass = 0 and the decision to register C-4 depend on documentation only, never on a model output on a
   pool table. Two commitments keep it.
   - (i) C-3 is final at K_pass 0. No C-3 amendment, re-validation or run follows, and its stage B records this.
   - (ii) C-4 is the last confirmatory family on these hypotheses on this pool (item 6).
   (Statistician M2, verbatim in substance.)
3. No double-dipping (unchanged from v1).
   - No model output exists on any of the 51 tables. C-3 scheduled no table and made no GPU run (memo section 3).
   - The K_pass = 0 path check used scratch copies and synthetic or fixture worlds only (`runs/C3-plan/KPASS0_PATH_REPORT.md`).
   - `runs/C3-main/` does not exist.
   - The smoke runs and the X3 GPU byte-check used table 1480, which is not in the pool (`runs/C3-smoke/command.txt`,
     `gpu_rep1/unit_once.json`). The dry run used synthetic ids 9101 and 9102.
   - C-3's validator records (including the 11 rejected V2 passages on 42733, 44967 and 46947) are not model outcomes. C-4 readers never
     see them (4.11).
   - Both pilots' tables are outside the pool and can never enter it.
4. Chronology (R31). C-3 stage A; C-3 K_pass 0; pilot 1 (3 of 10 as run; 1 or 0 of 10 under C-4's rules; NO-GO by its own rule); C-4
   card v1; pilot 2 (4 of 10 as run; 2 of 10 under the explicit-quote clause); C-4 card v2; pilot 2b (the 10 pilot-2 tables re-read by
   two fresh readers under v2's reader rules; its count as scored by the frozen `score_pilot2b.py`, and by `score_pilot2b_strict.py`
   (red-team P2 to P4), both hashed before any output was read); red-team re-check changes R-1 to R-3, written before any pilot-2b
   output was read; C-4 card v3 (written before any pilot-2b output was read; its PILOT2B_BASIS block filled afterwards by lookup);
   C-4 stage A; sign acquisition. The C-4 rules that differ from C-3, with the yield seen before each was adopted, are in the table
   below. No model outcome on a pool table was seen at any point.

   | Rule change against C-3 | Yield seen before it was adopted | Effect on yield |
   |---|---|---|
   | Tools on, full text, saved sources | C-3 K_pass 0 | raises |
   | Alias rule reported, not gated | pilot 1 (2 of 24 rows pass it) | raises |
   | Library round, owner veto | pilot 1 | raises (library), lowers (veto) |
   | Data ban, extended FLAG-M, primary sources only (class X), explicit `[V]` only | pilot 1 and pilot 2 (adopted in v2 after pilot 2's counts; written by the red-team before it read them) | lowers |
   | Further data-ban patterns and content check; closed MODEL_TERMS with plurals and statistical words; Kaggle overview class rule | pilot 1 and pilot 2 counts; not pilot 2b | lowers |
4b. The reader rules of 4.3 to 4.8, with R-1 to R-3, are frozen before any pilot-2b output is read. No rule of 4.3 to 4.8 changes
   because of pilot 2b's count; a later change is a dated amendment that states the pilot-2b count already seen. (Red-team R-4 (b),
   verbatim.) Pilot 2b's readers worked from v2 4.2 to 4.6 and 4.8 (SHA-256 92f7fc46...04e4). v3 changes those subsections only by
   tightening (R-1 to R-3, and the definition of "first heading" in 4.6, red-team n2). A loosening of any reader rule would void pilot 2b
   as the basis. A tightening adopted after pilot 2b's count is listed in the table above as "adopted after pilot 2b's count", and a
   loosening after it is listed as "raises" with pilot 2b no longer the basis (statistician R1 (c) and (d)).
5. C-3 stage B comes before C-4 stage A (owner default, Section 14). C-4's stage-A bundle holds `C3_STAGE_B.sha256` and
   `C3_SIGN_SUMMARY.json`.
6. C-4 is the last confirmatory family on the 51-table pool. If C-4 ends with K < 7, or with any hypothesis NOT EVALUABLE, no further
   sign acquisition, card or family is registered on these tables, and the paper says so. Whatever C-4's K_pass or classes, a later study
   on these tables is estimation only and is reported as such. (Red-team M4 and statistician M2, verbatim in substance.)

## 3. The deciders' YES routes carry over verbatim with C-4 labels

The binding routes of C3F Section 3 (E1, E2, Codex) apply with H-C3.x read as H-C4.x, including E2's binary-only reading rule and E1's
checks at the vote. "At least 12 tables" refers to K (C3F 6.10 item 12). The deciders re-accept for the population "the tables of the
fixed list of 51 that pass the C-4 sign acquisition".

The table gives route probabilities averaged over K, as optimistic / pessimistic effects. Sources: PILOT2B_BASIS, `v2_numbers.json` rows, and
`power_c4.json` expected_over_K for the PROPOSAL scenarios. All are priors from outcome-seen tables, are never printed as expectations
(R11) and carry a Monte Carlo SE of about 0.011 per fixed-K cell.

| Yield reading | E1 | E2 | Codex | P(K >= 12) |
|---|---|---|---|---|
| **Planning basis: pilot 2b, stratified (binary 1 of 5, regression 0 of 5)** | 0.27 / 0.13 | 0.10 / 0.02 | 0.46 / 0.29 | 0.39 |
| Pilot 2b pooled with pilot 1, 1 + 1 of 20 (unstratified) | 0.07 / 0.03 | 0.03 / 0.01 | 0.22 / 0.12 | 0.11 |
| Pilot 2b pooled with pilot 1, 1 of 20 (unstratified) | 0.02 / 0.01 | 0.01 / 0.00 | 0.09 / 0.05 | 0.03 |
| Pilot 2, `[V]` clause only, stratified (1 of 5, 1 of 5) | 0.37 / 0.18 | 0.14 / 0.03 | 0.57 / 0.37 | 0.51 |
| Pilot 2, `[V]` clause only, alone, 2 of 10 | 0.32 / 0.16 | 0.12 / 0.03 | 0.52 / 0.33 | 0.45 |
| Pilot 2 `[V]` clause pooled with pilot 1, 3 of 20 | 0.16 / 0.07 | 0.06 / 0.01 | 0.37 / 0.22 | 0.24 |
| Pilot 2 `[V]` clause pooled with pilot 1, 2 of 20 | 0.07 / 0.03 | 0.03 / 0.01 | 0.22 / 0.12 | 0.11 |
| Pilot 2 under the full class rule as run, stratified (0 of 5, 0 of 5) | 0.05 / 0.02 | 0.02 / 0.00 | 0.14 / 0.08 | 0.08 |
| Pilot 1 alone under C-4 rules, 1 of 10 | 0.13 / 0.06 | 0.05 / 0.01 | 0.28 / 0.16 | 0.19 |
| Pilot 1 alone under C-4 rules, 0 of 10 | 0.02 / 0.01 | 0.01 / 0.00 | 0.06 / 0.03 | 0.03 |
| Lenient pilot 2, stratified (3 of 5, 1 of 5) | 0.75 / 0.40 | 0.27 / 0.06 | 0.86 / 0.63 | 0.95 |
| PROPOSAL scenario 20 %, binomial (pilot 1 lenient) | 0.19 / 0.08 | 0.08 / 0.02 | 0.55 / 0.31 | 0.31 |
| PROPOSAL scenario 30 %, binomial (pilot 1 lenient) | 0.62 / 0.29 | 0.23 / 0.05 | 0.78 / 0.51 | 0.88 |
| PROPOSAL scenarios, beta-binomial ICC 0.10, 20 % / 30 % | 0.26 / 0.13 and 0.47 / 0.24 | 0.10 / 0.02 and 0.17 / 0.04 | 0.44 / 0.28 and 0.65 / 0.44 | 0.37 and 0.64 |

The Codex route needs no K >= 12, so it carries most of the probability. E2's route stays at or below 0.29 in every reading, including every cell of `pilot2b_grid.json` (largest
`E2_opti` 0.29; statistician R1).

## 4. The sign acquisition replaces C3F 6.10 items 7 and 8

Basis: pilot 1 (`runs/C4-pilot/`) and pilot 2 (`runs/C4-pilot2/`). Protocol: `research/revamp/c4/C4_SIGN_PROTOCOL.md`. Prompt:
`research/revamp/c4/prompts/reader_prompt.txt`. Reader record: `research/revamp/c4/C4_READERS.json`. All three are written from this
section before stage A. The prompt states verbatim the data ban (4.3), the source classes (4.4), the `[V]` rule (4.8) and the
model-derived ban (4.6).

### 4.1 Two language-model readers with tools work in separate environments

- Reader A is Claude Sonnet and reader B is Claude Opus (owner default, Section 14). Each runs through the Claude Code CLI in
  non-interactive mode with the tools of 4.3. Never Fable.
- Flags (model, allowed tools, permission rules, output format with full transcript, configuration home) are read from `claude --help`
  and the settings documentation at the pinned CLI version. They are recorded in `C4_READERS.json` with the CLI version, the model ids
  as reported, and the loaded-context record of the CLI's system event (red-team m10). Automatic updates are off.
- Model ids (red-team M7). Each reader is requested by the full model id string that the CLI reports, not by an alias. Before stage A
  the controller records the vendor's stated retirement date for both ids. If either falls within 21 days of stage A, the card is
  amended before stage A. A version or model-id difference at a call voids the commitment (C3F 6.10 item 7).
- The readers are two language models from one vendor. They probably share training data and the server-side search backend, they
  start from the same OpenML description, and the designer (also a Claude model) wrote the prompt both answer. Their agreement is not
  independent confirmation: where both cite one source, the sign rests on that source alone (red-team M3; R32).
- Separate environments. Each call runs in a fresh unit directory outside the project tree. A's and B's directories are separate, and
  neither reader receives the other's files, answers or sources, except the shared library files of 4.7. C-3 V2's environment controls
  are inherited (`research/revamp/c3/C3_VALIDATORS.json`). Only the tools of 4.3 are on.
- Units and time.
  - One unit per table per round holds both readers' calls (C3F 6.10 item 4). Tables run in OpenML id order.
  - The prompt says to stop at 25 minutes per table. The harness ends a call at 40 minutes. A call ended this way is void for that
    reader and table and is not retried.

### 4.2 Each reader sees the frozen frame and the eligible columns only

Unchanged from v1. Inline, identical for both readers:
- the OpenML name, id and description (frozen `c3_openml_frames_cache.json`);
- the task;
- the frame sentence of `C3_FRAMES.csv`;
- the eligible columns (`eligible_json`) in index order, with `ctrl_a` and `ctrl_b` at their frozen positions and with the 13.1
  wording;
- the OpenML source link.

No data row, label count, model output, rank or other table is given. Rows for non-eligible columns are ignored.

Binary frame (pilot-2 lesson). A reader names the class label it signs for. The scorer maps the row to the frozen positive label
(`pos_label`) by sign flip. A row naming a label that is not a target value is void. Pilot 2's scorer compared rows in the frame of the
first nominal value, not the minority class its protocol named. Agreement does not depend on that choice, but C-4 fixes `pos_label`.

### 4.3 Tools are limited, every source is saved with provenance, and the table's data is banned

- Allowed tools.
  - Web search, to find sources. Its snippets are never a source.
  - Web fetch, to navigate. Its processed output is never a source.
  - A shell restricted by permission rules to two commands:
    - `curl`, with an http(s) URL, output into `sources/raw/`, the default user agent, no impersonation, no proxy and no paywall
      circumvention;
    - the pinned extractor in the unit directory, writing into `sources/text/`.
  - One answer file, `answer.json`.
- Data ban (red-team B1, verbatim).
  > "A reader does not fetch, open or read any copy of this table's data or of the data it was drawn from, or any page that reports
  > statistics, plots, correlations or model results computed on that data. The reader prompt states this rule verbatim. Before stage
  > A, `FORBIDDEN_URL_PATTERNS` in `c4_constants.py` adds: `openml.org/data/v1/download`, `openml.org/data/get_csv`,
  > `openml.org/api/v1/json/run`, `openml.org/api/v1/json/evaluation`, `openml.org/r/`, `openml.org/t/`, `openml.org/search?type=run`,
  > `kaggle.com/code`, `kaggle.com/datasets/*/data`, `kaggle.com/competitions/*/data`, `kaggle.com/competitions/*/code`,
  > `kaggle.com/discussions`, `colab.research.google.com`, `nbviewer`, `github.com/*/*.ipynb`, `raw.githubusercontent.com/*.ipynb`,
  > and any URL whose path ends in `.csv`, `.arff`, `.parquet`, `.data`, `.xlsx`, `.zip` or `.gz`. A fetch (WebFetch or curl) of a
  > matching URL voids that reader's output for that table, reason 'reader output void (protocol)'. TR adds one positive fixture per
  > pattern family."
- Further patterns and content check (red-team re-check R-1, verbatim):
  > "- Further patterns (red-team re-check). `FORBIDDEN_URL_PATTERNS` also holds: `openml.org/d/`, `openml.org/api/v1/json/data/qualities`,
  > `openml.org/api/v1/data/qualities`, `openml.org/data/download`, `data.openml.org/datasets`, `openml1.win.tue.nl`, `kaggle.com/c/`,
  > `kaggle.com/kernels`, `kaggle.com/api/`, `kaggle.com/datasets/*/*/discussion`, `kaggle.com/datasets/*/*/code`,
  > `kaggle.com/datasets/*/*/download`, `kaggle.com/competitions/*/discussion`, `storage.googleapis.com/kaggle`,
  > `huggingface.co/datasets/*/resolve`, `huggingface.co/datasets/*/viewer`, `huggingface.co/datasets/*/blob`,
  > `datasets-server.huggingface.co`, `paperswithcode.com/dataset`, `paperswithcode.com/sota`; any URL whose path ends in `.pq`, `.xls`,
  > `.tsv`, `.dat`, `.feather`, `.sav`, `.dta`, `.rds`, `.rdata`, `.mat`, `.npy`, `.npz`, `.h5`, `.hdf5`, `.tar`, `.tgz`, `.bz2`, `.xz` or
  > `.7z`; and any URL under `archive.ics.uci.edu/ml/machine-learning-databases/` except one whose path ends in `.names`, `.pdf`, `.doc`,
  > `.docx`, `.html` or `.htm`, or whose last segment begins with `README` or `Index`. In each pattern `*` stands for exactly one path
  > segment.
  > - Content check. The transcript check also reads every file saved under `sources/raw/` and voids that reader's output for the table,
  > reason 'reader output void (protocol)', when the file begins with an ARFF `@relation` line, the parquet signature `PAR1`, a GZIP
  > signature, an XLS (OLE2) signature, or a ZIP signature other than a DOCX package, or when it holds 20 or more consecutive lines that
  > split into the same number (3 or more) of comma-, tab- or semicolon-separated fields. TR adds one positive fixture per pattern family
  > above and one per content signature."
- Kaggle (red-team question 1; red-team re-check R-3, verbatim, replacing v2's exception):
  > "- Kaggle (red-team question 1). Of a Kaggle dataset's overview page (`kaggle.com/datasets/<owner>/<name>` with no further path), only
  > the owner-written description may be quoted. A row quoting it is class D (donor documentation) only when the page states that the
  > uploader collected the data or is the originating organisation; otherwise it is class X and never signs (4.4). The data preview,
  > column statistics and charts on that page fall under the data ban, and a quote taken from them fails Q4. The page's data, code and
  > discussion paths are banned (4.3 patterns). The owner applies this rule under V6, and 4.12 reports Kaggle-overview rows separately.
  > For a Kaggle-only table the yield cost is accepted."
- Paths (pilot-2 lesson). `raw_file` is a path relative to the unit root that starts `sources/raw/`, a library file id, or
  "openml_description". Any other form fails Q1, and there is no resolver heuristic. Pilot 2 needed a scorer path fix for reader A's
  bare names (`PILOT2_RESULT.md`, "Scoring deviation"). TR includes a bare-name fixture.
- Transcript check, by script, at unit completion. Any of the following voids that reader's output for the table, with reason "reader
  output void (protocol)":
  - a tool outside the list;
  - a path outside the unit directory;
  - a `file:` or non-http(s) URL;
  - a write to `sources/raw/` other than by `curl -o`;
  - a fetch matching `FORBIDDEN_URL_PATTERNS`, which covers the data ban plus the project's public GitHub, gist, Zenodo and Internet
    Archive copies.

  Search results from forbidden URLs are not detected (red-team m5, residual in 11).
- Named network: kept for every call and fetch. C-3's custom user agent is dropped. A quote counts only if it is found in a saved
  source (4.5).

### 4.4 Each answer row is structured, classed and points at its own words

`answer.json` holds one array.

- Sign row fields:
  - `column`.
  - `direction` (+ or -).
  - `class_label` (binary only).
  - `source_basis`:
    - D. Red-team B3, verbatim: "D = peer-reviewed domain literature, a government, clinical or technical guideline, the dataset's
      own paper, or donor documentation, stating a domain relation. Forums, Q&A sites, blogs, course notes, tertiary summaries and
      encyclopaedias, and pages with no named author or organisation are class X; a class-X row never signs."
    - B. A published monotone-learning or constrained-model paper that declares the constraint (4.6).
    - M. Model-derived.
    - X. As defined under D.
  - `citation`, `url`, `raw_file`.
  - `quote`, verbatim, 5 to 60 words.
  - `term`, the words naming the feature.
  - `cue`, the words stating the direction.
  - `tag`: `[V]` explicit or `[V-weak]` implicit.
  - `reading`.
- Access row: citation, DOI or URL, likely columns, and the failure.
- `ctrl_a` and `ctrl_b`: + and -, with no quote.
- Parser: C3F 13.3. Anything other than exactly one array is void.

### 4.5 The quote check is mechanical; the C-3 alias rule is reported, not gated

A sign row passes when all of Q1 to Q4 hold. `c4_signs.py` checks them with no network.
- Q1, provenance. The `raw_file` has a SHA-256 recorded at unit completion, and the transcript shows the `curl` call that wrote it
  from the cited URL or a redirect of it. A library file passes Q1 if it is in `LIBRARY.csv` with a matching SHA-256 and was supplied
  to the readers (4.7).
- Q2, verbatim. After the C3F normalisation (`c3_signs.normalise`), the quote is a substring of the text the scorer extracts from the
  raw bytes with the pinned extractor, or of the normalised OpenML description. Text extracted by the reader is never used.
- Q3, pointing. `term` and `cue` occur whole-word in the quote (`c3_signs.has_word`), and the quote has 5 to 60 words. Red-team B3,
  verbatim: "`term` must name the column in words: by its name, by an A1-A4 alias of `C3_ALIASES.csv`, or by the words that the OpenML
  description attaches to the column. A match that rests only on the column's position in a list fails Q3." The script checks the
  first two forms. The owner checks the third (veto code V6).
- Q4, not model-derived and not class X (4.6).

The C3F alias and lexicon rule (`c3_signs.passage_passes`) is computed for every passing row and reported as a share (R23). It decides
no sign. On the 24 pilot-1 sign rows it passes 2 and fails 22, all as `no_alias` (`runs/C4-plan/alias_rule_on_pilot.json`). On C-3
all 11 V2 passages failed as `not_in_source`; 9 of them would have failed `no_alias` under a perfect fetch (memo section 6; red-team
m1).

### 4.6 A direction read off a model or analysis of the same data is banned

- Definition. A direction is model-derived when its only support is a model or a data analysis fitted to or computed on this table's
  data or the data it was drawn from. This covers a sensitivity analysis, feature importance, SHAP, partial dependence, coefficients or
  odds ratios, correlations, and exploratory plots. A model that generated the table (for example a DEX decision model) is not fitted
  to it.
- Class B, red-team B2, verbatim: "Class B passes FLAG-M only if the quoted passage, or the paper's text within two sentences of it,
  states that the direction was set from domain knowledge or from a source other than the data; a class-B direction chosen from a
  correlation or a fit on this table's data is model-derived."
- Detection layers:
  - Reader declaration `M` (never signs).
  - Script flag FLAG-M (below).
  - Codex shadow check (4.9, report only).
  - Owner veto V3.
- Script flag FLAG-M. Red-team B2, verbatim, with two additions fixed now and marked [added]:
  > "A row is void when (a) its source analyses data of this table: (a1) its URL or DOI matches one in the table's OpenML
  > description, `original_data_url` or `citation`, or its title matches the OpenML citation title; or (a2) the scorer-extracted text
  > contains, as a whole-word match after normalisation, any entry of the table's `DATASET_NAMES` (frozen in stage A from the OpenML
  > name with `_` and `-` read as spaces, the first heading of the OpenML description, the citation title and the `original_data_url`
  > path's last segment; entries shorter than 5 characters dropped) [added: and each entry with a final 's' added or removed]; and (b)
  > the quote, or the two sentences before or after it, contains an entry of `MODEL_TERMS`."

  `MODEL_TERMS`, class-B enforcement (red-team re-check R-2, verbatim; it replaces v2's list):
  > "`MODEL_TERMS` is fixed now, before TS-M's first run and before any pilot-2b output is read. It is exactly this list, matched after
  > normalisation as whole words or phrases (`c3_signs.has_word`), with two extensions applied by `flag_m`: every entry also matches with
  > 's' or 'es' added to its last word, and an entry ending in `*` matches any word that begins with the part before the `*`. Also
  > matched is the regular expression `(?<![a-z])p ?[<=>≤] ?0?\.[0-9]` on the normalised text.
  > - Model words: sensitivity analysis, sensitivit*, feature importance, importance, relevance, relevant factor, shap, shapley, partial
  >   dependence, coefficient, odds ratio, hazard ratio, relative risk, regression, logistic regression, linear regression, regression
  >   model, random forest, gradient boosting, boosting, xgboost, lightgbm, lasso, naive bayes, nearest neighbo*, neural network, deep
  >   learning, machine learning, support vector, svm, decision tree, classifier, predictive model, our model, the model, fit, fitted,
  >   fitting, trained, training.
  > - Analysis words: correlat*, eda, exploratory, scatter*, univariate, multivariate, multivariable, anova, chi-square, chi-squared,
  >   t-test, significant, significantly, statistically, associated with, association between, we observe, we observed, we found, we find,
  >   the data show, the data shows, the data showed, our results, the results show, the results showed, in this dataset, in this data
  >   set, in our data.
  > - Class-B enforcement. `flag_m` voids a class-B row unless the quote, or the two sentences before or after it, contains one of:
  >   domain knowledge, prior knowledge, expert, expertise, literature, theory, physical, guideline, well known, known to. The owner
  >   applies the rest of the class-B rule under V3.
  > The (a1) condition makes these words void same-data results in a dataset's own paper; domain sentences in that paper that sit next to
  > one of them are voided as well, which only lowers K_pass and is counted (4.12)."

  Disclosure (red-team re-check, B2 addition 2). v2's closed list was fixed by the designer after reading pilot-2 result files; R-2's
  list was written by the red-team without sight of any pilot-2 quote, before any pilot-2b output was read.
- "First heading of the OpenML description" in (a2) is defined now (red-team n2): the first line of the description that is a markdown
  heading (it begins with `#`); failing that, the first line written wholly in bold (`**...**` or `__...__`); failing that, none. Any
  other choice made at coding time is a dated amendment under this subsection.
  A false flag can only lower K_pass, and flags are counted (4.12).
- TS-M, the acceptance test (red-team B2 and question 2). It runs on pilot-1 fixtures only.
  - It must void the wine rows of both readers (40498) and B's steel row (40982).
  - It must leave the car rows (40975) and the cmc rows (23) unflagged.
  - `MODEL_TERMS`, the class-B words and the `DATASET_NAMES` rule are fixed by this text before TS-M first runs and before any
    pilot-2b output is read.
  - Neither list changes after TS-M first runs. A TS-M failure and any change it forces are logged as a dated amendment before
    stage A.
  - The (a2) rule and the plural rule were written with the TS-M fixtures in view, so a TS-M pass is reported as a fixture check, not
    as a detection rate of FLAG-M (red-team n4; 11 item 27).

### 4.7 One library-only round brings in paywalled sources

1. After round 1 (all 51 tables `.done`), the harness writes every access row of both readers, de-duplicated by DOI or URL, to
   `library/REQUESTS.csv`. Rows are ordered by SHA-256 of `<table id>|<DOI or URL>`, fixed now (red-team m3: the order is pseudo-random,
   not by table id). The owner sees only table, citation and DOI or URL.
2. Obtaining the files.
   - The owner tries each request in that order through the VIT library, once and for at most 10 minutes, and stops at 30 requests.
     Requests beyond the cap are logged "not attempted (cap)".
   - Each file obtained is saved unedited as `library/<id>/<n>.<ext>`. `LIBRARY.csv` records the status, SHA-256, time and owner minutes.
   - Licence (red-team M6, verbatim): "Before stage A the owner records, per publisher likely to appear (Elsevier, Springer Nature,
     Wiley, Taylor & Francis, IEEE, ACM, SAGE), whether VIT's licence permits supplying the full text to a third-party AI service. A
     file from a publisher not recorded as permitted is logged 'obtained, not supplied (licence)' and is not given to the readers."
   - Licensed files are hashed and never published.
3. Round 2 runs once, under the resume rule, for every table with at least one supplied file.
   - Inputs. Both readers of that table receive the same file set, which is every supplied file for the table. Each reader also
     receives its own round-1 `answer.json`.
   - Tools (red-team M2, verbatim): "In round 2 the reader's tools are limited to reading the supplied library files (the pinned
     extractor on files in `library/`); web search, web fetch and curl are off, and the transcript check voids any other tool call.
     Round-1 rows stand unchanged; round 2 may only add sign rows whose `raw_file` is a library file. A round-2 row may not withdraw or
     contradict a round-1 row: an added row with the opposite direction for a column makes that reader's answer 'none' for it (4.8)."
   - Merge (statistician M3). Round 1 and round 2 are merged by `c4_signs.py`, never by the reader. A round-2 row that does not cite a
     library file of this table is recorded and ignored. The counts of ignored round-2 rows and of columns made 'none' are reported
     (4.12).
   - Timing. A table's round 2 may start as soon as every request for that table has a status (Section 10).
4. Disclosed dependence (R29): in round 2 a reader may see a file that only the other reader named.

### 4.8 A feature is signed when both readers agree on explicit primary-source quotes and the owner keeps it

- Candidate. A column is a candidate when:
  - both readers passed both frame-control items for the table;
  - both give the same non-none direction in the frozen frame; and
  - each has at least one row for it that passes Q1 to Q4 and is tagged `[V]`. Red-team B3, verbatim: "a `[V-weak]` row is recorded
    and reported (4.12) but never counts toward a candidate."

  The readers may quote the same passage. Opposite directions from one reader make that reader 'none'. Strength words do not change
  a sign, and non-monotone or U-shaped means none. There is no third reader, no adjudication and no human addition.
- Red-team question 3. A reader whose only rows for a column are class X has no passing row, so the column is not a candidate. A reader
  with one class-X and one class-D row passes on the D row alone.
- Signed. A candidate is signed when the owner records KEEP (4.9).
- Table acceptance. A table is accepted when it has at least one signed feature and meets the feasibility rule. At most four features
  are kept at load time (C3F 6.9 item 6).
- Rejection reasons, the first that applies:
  1. "no eligible column"
  2. "infeasible minority"
  3. "frame control failed (A, B or both)"
  4. "reader output void (protocol, timeout or malformed)"
  5. "no agreeing sign"
  6. "quote check failed"
  7. "model-derived or class X only"
  8. "implicit only"
  9. "vetoed by owner"
- Outputs.
  - `c4_signs.py candidates` writes `C4_CANDIDATES.csv` and `C4_REVIEW.md`.
  - `c4_signs.py shadow` writes `C4_SHADOW.csv` (4.9).
  - `c4_signs.py finalize` writes `C4_SIGNS.csv` (the column set of `c3_signs.SIGN_COLUMNS`, `_v1`/`_v2` = readers A/B, so the run
    code does not change), `C4_REJECTIONS.csv` and `C4_SIGN_SUMMARY.json`.

### 4.9 The owner may only veto; a Codex shadow check measures the veto; both are fixed before stage B

- Review sheet (statistician M4, verbatim in substance). "`C4_REVIEW.md` lists candidates by table id and column, with no table count,
  running K_pass or threshold."
- Shadow check (red-team M1, verbatim): "Before the owner reads `C4_REVIEW.md`, Codex CLI with no tools and the C-3 V1 environment
  receives each candidate's two quotes, terms, cues and the column's OpenML description, and returns KEEP or one of V1-V6 per candidate.
  Its file is hashed into stage B. The paper reports owner-Codex agreement and the owner's KEEP share. It decides nothing."
- Veto file. The owner writes one row per candidate in `C4_VETO.csv`: KEEP, or VETO with one of these codes and an optional note.
  - V1: the quote does not state a direction for this feature in this frame.
  - V2: the term does not refer to this column.
  - V3: the direction rests on a model or analysis of this table's data.
  - V4: the column's coding cannot be matched to the quote.
  - V5: the source concerns a different quantity or population.
  - V6 (red-team B3): "the source is class X, or the column was matched to the quote by position only."
- Limits. The owner may not add a feature, flip a direction, change a frame, edit a quote or reopen a reader. The script checks
  completeness and refuses anything else.
- Sign-off (red-team M1). `C4_OWNER_SIGNOFF.md` records the date, the minutes, and the KEEP and VETO counts by code, and the owner signs
  this sentence: "I added no feature, flipped no direction, opened no data file, data page, notebook, plot or summary statistic of any
  pool table, and saw no output of any model run by this project on any pool table." The controller appends a chained ledger row with the
  SHA-256 of `C4_VETO.csv`, `C4_OWNER_SIGNOFF.md` and `C4_SHADOW.csv` before `finalize` runs.
- Scope of the shadow check and of the sign-off sentence (red-team n3). The shadow check sees quotes, terms, cues and the OpenML
  description only, not the citation, URL or neighbouring sentences, so its agreement with the owner covers codes V1, V2, V4 and V5, not
  V3 or V6, and it is reported that way (4.12, R30). `C4_REVIEW.md` will show quotes that state same-data results, which is what V3
  vetoes. The signed sentence is therefore read with this clause, which `C4_OWNER_SIGNOFF.md` prints after it: "Summary statistics I saw
  were only those stated inside the quotes and sources that `C4_REVIEW.md` showed me for vetting." The number of V3 vetoes is reported
  beside it.
- Veto effect (statistician M4). "`c4_signs.py finalize` computes K_pass before the veto (every candidate KEEP) and after it, and writes
  both, the tables lost by veto, and whether the veto moved K_pass across 7 or 12, into `C4_SIGN_SUMMARY.json`."
- What the owner knows (R30). C-3's yield; V2's proposals on 42733, 44967 and 46947; both pilots' results; and the main-family results
  on the 13 tier-A tables. The owner has no model output on any pool table. Every incentive points to KEEP (red-team M1). The shadow
  agreement and the KEEP share are the only measures of veto quality, and both are reported.
- Owner time (PROPOSAL).
  - Library: at most 30 x 10 min = 5 h, expected 2 to 3 h. Pilot 1 had 5 access rows over 10 tables and pilot 2 had 5 (A 3, B 2;
    `runs/C4-pilot2/reader_*.csv` kind access).
  - Licence record before stage A: 0.5 h.
  - Veto: about 1 minute per candidate, with all agreed columns counted (about 1 to 4 per accepted table; statistician m6). That is
    about 0.5 to 1 h, at most 2 h.
  - Public copies for two stages: about 1 h.
  - Total: about 4 to 5 h expected, at most 8.5 h.

### 4.10 The resume rule is inherited per round, and there is no stop of any kind

- C3F 6.10 item 4 applies per (table, round) unit: staging, `.done` last, `RAW.sha256`, `_interrupted/`, no reading of `_staging/`, and
  no kill used to resample.
- Transport failures are retried at 60 s, 600 s and then every 3,600 s, without limit. Usage-window stops count as transport failures.
- A transport-failed tool-using call restarts from scratch. That is a new reading, not a re-sent prompt, so restarted calls are counted
  separately from interrupted units (red-team m9).
- There is no discretionary stop, and there is no calendar stop (statistician m5). Round 1 runs until all 51 tables have `.done`. The
  library round follows 4.7. Round 2 runs until every listed table has `.done`.
- The quiet window (22:30 to 01:00 IST) and the named-network wait are inherited.

### 4.11 A canary and a firewall check for contamination, and no pool table is read before stage A

- Canary. Each reader gets the full tool environment and a dummy table outside the pool and both pilots. The canary fails on any token
  of `CANARY_TOKENS`, or on a wrong frame control. The list is C-3's plus project-specific strings only (red-team m4): "C-4", "C-3",
  "K_pass", "C3_", "C4_", "sign acquisition", "PRP4". The ordinary words "pilot" and "validator" from v1 are dropped. The canary runs
  pre-lock, with fixes logged, and post-lock once per reader. Acquisition starts only if both pass.
- Firewall. No prompt names the project, C-3 or the pilots. The transcript check voids access to any of these:
  - the C-3 sign records (`research/revamp/c3/validator_raw/`, `sources/`, `C3_SIGNS.csv`, `C3_REJECTIONS.csv`, `C3_SIGN_SUMMARY.json`);
  - the pilot directories;
  - this card;
  - the paper.
- No pool table before stage A (red-team M4, verbatim): "No reader call, prompt trial or harness test before stage A uses a pool table;
  tests use the canary table and pilot-1 and pilot-2 tables only. `c4_read.py` refuses a pool id unless the stage-A row and the post-lock
  canary exist (TR test). Any pre-lock transcript naming a pool id is a void-log entry."
- Residual. A reader may hold a memorised answer or find third-party text repeating one. The canary detects only context the reader
  repeats.

### 4.12 The reader record is reported as estimation

C3F 6.8's validation record is replaced by the following, reported by reader and round and descriptive only (statistician m4: no
subgroup claim and no interaction test):
- canary results;
- frame-control failures;
- void outputs by cause, including data-ban fetches by pattern family;
- rows by `source_basis` and by tag;
- Kaggle-overview rows, separately (R-3);
- data-ban content-check voids by signature (R-1);
- Q1 to Q4 failures by part;
- FLAG-M count, split into (a1) and (a2);
- the share of passing rows that also pass the C3F alias rule;
- disagreements;
- for signed features, the share where both readers' passing rows cite the same source (same URL after redirects or same SHA-256), and
  the share where they cite the same passage (red-team M3);
- library counts by table: requested, obtained, supplied, not supplied (licence), and not attempted (cap);
- ignored round-2 rows and columns made 'none';
- Codex shadow agreement (codes V1, V2, V4 and V5 only; red-team n3) and the owner's KEEP share;
- vetoes by code;
- K_pass before and after the veto;
- interruptions, restarted calls, and reruns that differ from the discarded ones;
- minutes per table.

## 5. The commitments follow C3F 6.10 with the C-4 bundles

### 5.1 The order of operations is C3F 6.10 item 1 with the reader steps

- (a) Card v3 signed with PILOT2B_BASIS filled, and the deciders' re-acceptance. Step-0 ledger rows: adoption; the owner's confirmation of the defaults of
  Section 14, including GPU approval up to 20 GPU-h and the named network; the licence record (4.7); the model ids and retirement dates
  (4.1); the planning-only tags.
- (b) Code of Section 8 with tests, including:
  - the rename check TK1;
  - the dry run;
  - TS-M on pilot-1 fixtures and TS-P on pilot-1 and pilot-2 fixtures;
  - the statistician's check of the `analyze_c4.py` delta;
  - the red-team's check of the reader harness, `c4_signs.py` and `prompts/reader_prompt.txt` (red-team m6).

  No pool table is used (4.11).
- (c) C-3 stage B is complete (2.5).
- (d) Pre-lock canary.
- (e) Stage A.
- (f) Post-lock canary.
- (g) Round 1.
- (g2) Library requests.
- (g3) Round 2.
- (h1) Candidates.
- (h1b) Codex shadow check.
- (h2) Owner veto and sign-off, then the chained ledger row.
- (h3) Finalize: K_pass.
- (i) Stage B, and from there C3F items (i) to (n), subject to Section 7.

The commitment file names the same drand chain, fallback, relays and calendars as `C3_COMMITMENT.md`, re-read at writing. The TD15
OpenTimestamps fixture of C-3 is reused by hash.

### 5.2 List A, the C-4 stage-A bundle

1. This card as signed, `C4_CARD_v1.md` and `C4_CARD_v2.md`.
2. `CONF_PLAN_FINAL.md`.
3. The C-3 files of 1.3 under their C-3 paths, plus `C3_STAGE_A.sha256`, `C3_STAGE_B.sha256`, `C3_RECEIPTS_A.json`,
   `C3_RECEIPTS_B.json` and `C3_SIGN_SUMMARY.json`.
4. `analysis/revamp/c4/` (all files).
5. `tools/ledger.py` and `tools/freeze_c02.py`.
6. `C4_SIGN_PROTOCOL.md`, `prompts/reader_prompt.txt`, `prompts/canary_prompt.txt`, `prompts/canary_table.json`, `C4_READERS.json` (with
   model ids, retirement dates and the loaded-context record), `C4_PROTOCOL_LOCK.sha256`, and `C4_LICENCE.md` (the owner's licence
   record).
7. `canary/pre_lock/`.
8. `runs/C4-dryrun/` with `SEALED.sha256`, and the TS-M and TS-P outputs.
9. `runs/C3-smoke/smoke_output.json` and the X3 GPU byte-check record.
10. `runs/C4-pilot/`, `runs/C4-pilot2/` and `runs/C4-pilot2b/` (all files, including the readers' spawn briefs verbatim and the
    scorer's hash record) (red-team R-4 (d), verbatim). The hash record is `runs/C4-pilot2b/PROTOCOL.sha256` with both scorer stamps
    (statistician R1 (f)).
11. `runs/C4-plan/` (all files, including `c4_power.py`, `power_c4.json`, `c4_alias_rule_on_pilot.py`, `alias_rule_on_pilot.json`,
    `c4_pilot2_lookup.py`, `pilot2_lookup.json`, `pilot2_lookup.log`, `c4_v2_numbers.py`, `v2_numbers.json`, `v2_numbers.log`,
    `c4_pilot2b_grid.py`, `pilot2b_grid.json`, `pilot2b_grid.log`, and the briefs).
12. The C-3 power inputs (C3F list A items 26 to 30).
13. `requirements.lock`.
14. `C4_COMMITMENT.md`.
15. `ledger_snapshot_A.jsonl`.
16. `C4_STAGE_A.sha256`.

The protocol lock covers item 6, `c4_read.py`, `c4_signs.py`, `c4_constants.py` (with `FORBIDDEN_URL_PATTERNS`, `MODEL_TERMS`,
`CANARY_TOKENS` and the `DATASET_NAMES` rule) and the frame files of item 3.

### 5.3 List B, the C-4 stage-B bundle

1. `C4_STAGE_A.sha256`, receipts A, `.ots` A, and `C4_PUBLIC_COPIES_A.md`.
2. `canary/post_lock/`.
3. `reader_raw/` for both rounds.
4. `sources/`.
5. `library/` (`REQUESTS.csv`, `LIBRARY.csv` and the files).
6. `C4_CANDIDATES.csv`, `C4_REVIEW.md` and `C4_SHADOW.csv`.
7. `C4_VETO.csv` and `C4_OWNER_SIGNOFF.md`.
8. `C4_SIGNS.csv`, `C4_REJECTIONS.csv` and `C4_SIGN_SUMMARY.json`.
9. `ledger_snapshot_B.jsonl`.
10. `C4_STAGE_B.sha256`.

Public copies are redacted as in C3F 14.1 and 15.2. The library files are hashed and not published.

### 5.4 Stop and go are C3F 6.11 with C-4 paths

Unchanged from v1. The smoke run and the X3 byte-check are not repeated, because TK1 proves that `run_c4.py` differs from `run_c3.py`
only by the rename map. Their outputs enter list A item 9, and the dry run is repeated under `runs/C4-dryrun/`.

One adaptation saves calendar time. When K_pass <= 20, the run set is known at (h3), so the regression tables to be run may be
downloaded into `data/c4_run/` (with a manifest) during the 24 h wait for R*. Downloading touches no model. The load-only check stays
after the draw.

## 6. Expected K and power come from the stored P4 cells and the pilot counts

- Method. Every row is read from a file; v3 computes nothing.
  - Pilot 2b: `runs/C4-plan/pilot2b_grid.json` (statistician, `c4_pilot2b_grid.py`, written before any pilot-2b output was read).
    Jeffreys prior Beta(s + 1/2, n - s + 1/2) per stratum, beta-binomial predictive, BetaBin(37 binary) convolved with BetaBin(14
    regression), K = min(K_pass, 20), routes and power from P4's fixed-K cells (`runs/C3-plan/power_v4.json`, which do not depend on the
    yield).
  - Pilot 2b pooled with pilot 1: `pilot2_lookup.json`, unstratified, at s = pilot 2b's count. This file holds no SD, P(K = 20) or GPU-h,
    so those cells read n/a.
  - Pilot 1 and pilot 2 rows: `v2_numbers.json` (same arithmetic; within 4e-5 of `pilot2_lookup.json` and the `--strat` print, and
    equal to the grid's cells (1,1) and (0,0)).
  - PROPOSAL scenarios: `power_c4.json` (v1's `c4_power.py`).

| Reading | mean K | SD | P(K < 7) | P(7 to 11) | P(K >= 12) | P(K = 20) | expected GPU-h (EST) |
|---|---|---|---|---|---|---|---|
| **Planning basis: pilot 2b, stratified (binary 1 of 5, regression 0 of 5)** | 10.0 | 5.9 | 0.33 | 0.28 | 0.39 | 0.11 | 8.4 |
| Pilot 2b pooled with pilot 1, 1 + 1 of 20 (unstratified) | 6.1 | n/a | 0.61 | 0.28 | 0.11 | n/a | n/a |
| Pilot 2b pooled with pilot 1, 1 of 20 (unstratified) | 3.6 | n/a | 0.83 | 0.14 | 0.03 | n/a | n/a |
| Pilot 2, `[V]` clause only, stratified (1 of 5, 1 of 5) | 12.0 | 5.7 | 0.20 | 0.28 | 0.51 | 0.17 | 10.6 |
| Pilot 2, `[V]` clause only, alone, 2 of 10 | 11.1 | 5.7 | 0.26 | 0.29 | 0.45 | 0.13 | 9.6 |
| Pilot 2 `[V]` clause pooled with pilot 1, 3 of 20 | 8.4 | 4.7 | 0.39 | 0.37 | 0.24 | 0.03 | 6.6 |
| Pilot 2 `[V]` clause pooled with pilot 1, 2 of 20 | 6.1 | 4.1 | 0.61 | 0.28 | 0.11 | 0.01 | 3.8 |
| Pilot 2 under the full class rule as run, stratified | 4.2 | 4.4 | 0.77 | 0.15 | 0.08 | 0.01 | 2.4 |
| Pilot 1 alone under C-4 rules, 1 of 10 | 6.8 | 5.2 | 0.56 | 0.25 | 0.19 | 0.03 | 4.9 |
| Pilot 1 alone under C-4 rules, 0 of 10 | 2.3 | 3.3 | 0.89 | 0.08 | 0.03 | 0.00 | 1.0 |
| Lenient pilot 2, stratified | 18.7 | 3.0 | 0.01 | 0.04 | 0.95 | 0.75 | 17.7 |
| Lenient pilot 2 pooled with pilot 1, 5 of 20 | 12.9 | 4.9 | 0.11 | 0.30 | 0.60 | 0.15 | 11.8 |
| PROPOSAL 20 %, binomial / beta-binomial ICC 0.10 | 10.2 / 9.7 | 2.9 / 6.0 | 0.09 / 0.36 | 0.59 / 0.27 | 0.31 / 0.37 | 0.00 / 0.11 | not computed |
| PROPOSAL 30 %, binomial / beta-binomial ICC 0.10 | 15.2 / 13.7 | 3.0 / 5.7 | 0.00 / 0.14 | 0.12 / 0.22 | 0.88 / 0.64 | 0.10 / 0.29 | not computed |

- Power of single hypotheses on the planning basis, optimistic / pessimistic (`pilot2b_grid.json`): H-C4.1 SUPPORT 0.65 /
  0.61; H-C4.3 SUPPORT 0.48 / 0.28; H-C4.4b rejected 0.46 / 0.30; H-C4.4c rejected
  0.00 (EST: no P4 fixed-K cell exceeds 1.3e-4, `power_v4.json`, so no mixture does; statistician R3). On pilot 2's `[V]`-clause
  reading they were 0.78 / 0.74, 0.59 / 0.36 and 0.58 / 0.38 (`v2_numbers.json`). Fixed-K power is C3F 6.12's table.
- Limits. All of C3F 6.12's limits hold.
  - K omits load-time losses, breaches and the cost stop, so the true K can only be lower.
  - The beta-binomial ICC is assumed.
  - With ten tables per pilot the posterior SD is about 4 to 6 tables, and that spread is the main message.
  - Neither pilot frame is exchangeable with the pool (Section 0). Red-team M5 text: "Pilot 2 was drawn from tables the project used,
    11 of whose 26 frame tables appear in the main study's sign search; its frame is enriched for documented directions relative to
    the pool, which excluded such tables. Its yield is an upper-side estimate." Pilot 2b re-reads the same tables.
  - The basis is pilot 2b, scored under this card's reader rules by a script hashed before reading (statistician M1 and re-check R1).
    Pilot 2 and pilot 2b re-read the same 10 tables and are never pooled. Pilot 2b omits the library round and the owner veto. Section
    0's plain statement gives the planning figure and the lowest figure together. (Statistician R1, verbatim.)
  - Pilot 2b's other omissions (red-team P5): no frame-control items, no Codex shadow, and a term check by whole-word presence only. All
    bias its count upward. It is an upper-side planning estimate, never an expected K.
  - Pilot 2b's contamination routes (red-team P6). Its readers read card v2 4.6, which names "the kc1 and concrete rows" of pilot 2, so
    they knew which two tables had signed. They ran inside the project tree with its session hooks (m8). PILOT2B_BASIS rule 6 states
    what follows if a spawn brief named a pilot-2 source, outcome or citation.
  - Pilot 2's and 2b's binary stratum includes maternal_health_risk, a 3-class table (`pilot2_tables.json`).

## 7. The stop rule follows K_pass and spends no GPU below 7

K_pass is fixed at (h3), before stage B and before any beacon or model output.
- K_pass >= 12: stage B, draw and GPU run as in C3F 6.10 items (i) to (n). The run is confirmatory and all decider routes are
  reachable.
- 7 <= K_pass <= 11: stage B, draw and GPU run proceed by the default the owner confirms at step 0 (Section 14 item 2), at about 6.7 to
  10.5 GPU-h (EST, 0.95 per table). The family is tested. E1 and E2 vote PARTLY by their own pre-commitments (C3F R19). The Codex route
  stays reachable, optimistic / pessimistic: 0.36 / 0.15 at K = 7, 0.52 / 0.26 at K = 9 and 0.63 / 0.35 at K = 11 (P4 fixed_K,
  CODEX_route_class). The default cannot be changed after stage A.
- K_pass < 7: estimation only. Stage B is still made and stamped as the record of the yield. No draw is fetched and no GPU run is made.
  The paper reports the C-3 and C-4 yields side by side (R28, R33). No further confirmatory family follows (Section 2 item 6). PG10 goes
  back to the owner, who may waive it or retarget the paper.
- K < K_pass is handled by C3F 6.10 item 12. E1's and E2's "at least 12" refers to K.
- Persons acting after reader answers exist (red-team m2). Two acts involve a person, and neither sees an outcome:
  - the owner's library fetching, bounded by 4.7 (fixed order, one attempt, 10-minute and 30-request caps, the request list only);
  - the owner veto, bounded by 4.9 (it can only remove; the shadow check and the before-and-after K_pass are reported).

## 8. The code is a copy of `analysis/revamp/c3/` with listed changes

The C-3 tree is frozen in `C3_STAGE_A.sha256` and is never edited. The lab-engineer copies it to `analysis/revamp/c4/` and applies the
rename map by script. `c4_rename_check.py` prints every hunk where the C-4 file differs from the renamed C-3 file. TK1 asserts that the
hunks fall only in the files and functions marked as changed below, and none falls in `graphical_holm`, `family_attainable`,
`signed_rank_exact`, `p_sign_less` or `hl_interval` (statistician v1 Section 3).

| C-3 file | C-4 file | Change | Why |
|---|---|---|---|
| `c3_constants.py` | `c4_constants.py` | Rename. Adds: `READERS` (full model ids), `READER_SOFT_MIN = 25`, `READER_HARD_MIN = 40`, `QUOTE_WORDS = (5, 60)`, `SOURCE_BASIS = ("D", "B", "M", "X")`, `MODEL_TERMS` (4.6, exact list), the `DATASET_NAMES` builder rule, `FORBIDDEN_URL_PATTERNS` (4.3), `CANARY_TOKENS` (4.11), `LIBRARY_CAP = 30`, `LIBRARY_MIN_PER_REQUEST = 10`, `VETO_CODES` (V1 to V6), `C3_REUSED`, `BUNDLE_A`, `BUNDLE_B`. Removes the validator CLI constants | 4, 5 |
| `c3_label_frame.py` | not copied | C-4 reads the frozen frame files | 1.3 |
| `c3_validate.py` | `c4_read.py` | Copies the unit, resume, staging, quarantine, transport and lock machinery. Replaces the call: tool-enabled readers, unit layout, the 40-minute cap, round 1 and the library-only round 2, the transcript check (tools, paths, schemes, forbidden URLs, curl provenance log), the pool-id refusal before stage A, and the restarted-call counter. New subcommands `requests` and `round2` | 4.1 to 4.4, 4.7, 4.10, 4.11 |
| `c3_signs.py` | `c4_signs.py` | `normalise`, `has_word`, `sentences` and `passage_passes` unchanged. New: `quote_check` (Q1 to Q3, no path heuristics), `flag_m` (Q4, a1 and a2), class-X and `[V]` filters, the binary sign-flip frame map, the round merge, `candidates`, `shadow` (Codex call in the C-3 V1 environment, code copied from `c3_validate.py`), and `finalize` (veto checks, K_pass before and after the veto) | 4.5 to 4.9 |
| `c3_canary_plan.py` | `c4_canary_plan.py` | Reader environment; tokens of 4.11 | 4.11 |
| `c3_draw.py` | `c4_draw.py` | Rename, plus the 1.3 reuse check and the 2.5 inclusion | 1.3, 2.5 |
| `run_c3.py`, `c3_launcher.py`, `c3_unit_once.py`, `c3_seal.py` | `run_c4.py`, `c4_launcher.py`, `c4_unit_once.py`, `c4_seal.py` | Rename only | 1.1 |
| `analyze_c3.py` | `analyze_c4.py` | Rename, plus: the R2 sentence (2.2); the reader-record block (4.12); `C4_SIGN_SUMMARY.json` fields; the slope-disagreement share printed per table beside VPR and DFR in the main results table (B3). No change to tests, graph, classes or intervals | 2, 4.12, 12 |
| `c3_dryrun_fixtures.py` | `c4_dryrun_fixtures.py` | Rename, plus the `TABLES = []` fix (`KPASS0_PATH_REPORT.md` defect 1) | 7 |
| `launch_c3.ps1` | `launch_c4.ps1` | Rename, plus `-Ids` not mandatory (defect 2) | 7 |
| `tests/` | `tests/` | Renamed copies, plus new tests. TR: transcript check, one positive fixture per forbidden pattern family, bare-name path, provenance, caps, the library-only round 2, the pool-id refusal, resume. TQ: Q1 to Q4, `[V]` and class X, the sign-flip frame, the merge, the veto checks, rejection order. TS-M, TS-P and TK1 | 4, 8 |

TS-P is a test with a reported count.
- On pilot-1 fixtures, `c4_signs.py` with FLAG-M, eligibility, `[V]` and class X switched off must reproduce `pilot_score.json`
  (signed 3).
- On pilot-2 fixtures with the same switches off, it must reproduce `pilot2_score.json` (signed 4).
- With all rules on, the counts are reported beside Section 0's figures. A difference is explained in the build report, never tuned
  away.

## 9. Every review item maps to a fix

Status: A = adopted (verbatim or tighter), F = fixed with new text, R = accepted residual with a reason.

### 9.1 The v1 reviews (statuses as confirmed or corrected by the v2 re-checks)

| Item | Source | Status | Where |
|---|---|---|---|
| B1 data ban | red-team | A (verbatim); detection completed by R-1 | 4.3; 11 item 23 |
| B2 FLAG-M (a2), class B rule | red-team | A (verbatim); class-B rule given an enforcer by R-2 | 4.6 |
| B2 addition 1: `DATASET_NAMES` with a final 's' added or removed | designer (v2) | A (confirmed by the red-team re-check) | 4.6 |
| B2 addition 2: closed `MODEL_TERMS` list | designer (v2) | F (red-team re-check R-2): v2's list replaced by R-2's | 4.6 |
| B2 TS-M cannot pass as written | red-team | F: the (a2) rule makes the steel row detectable; lists fixed before TS-M first runs and before any pilot-2b output is read; failure logged as an amendment | 4.6 |
| B3 explicit `[V]` only, class X, term in words, V6, bias statement | red-team | A (verbatim); v2's Kaggle exception removed by R-3 | 0, 4.3, 4.4, 4.5, 4.8, 4.9, 11 item 24, R16 |
| M1 owner incentive, attestation, shadow check, tier-A knowledge | red-team | A (verbatim); scope of the shadow and of the sentence fixed by n3 | 4.9, 4.12, R30 |
| M2 round 2 as a second draw | red-team | A (verbatim), merged with statistician M3 | 4.7 item 3 |
| M3 independence wording, same-source share | red-team | A | 4.1, 4.12, 11 item 11 |
| M4 last family, no pool table before stage A, chronology | red-team | A (verbatim); chronology completed with pilot 2b by R-4 | 2 items 4, 4b and 6, 4.11, R31 |
| M5 pilot-2 frame enrichment | red-team | F (relabelled from A by the re-check): the limit's last sentence is replaced by "gives both"; Section 0's plain statement prints the lowest figure beside the planning figure | 0, 6 |
| M6 licence for AI ingestion | red-team | A (verbatim) | 4.7 item 2 |
| M7 model aliases | red-team | A (verbatim) | 4.1 |
| m1, m2, m3, m4, m6, m7, m8, m9, m10 | red-team | F (confirmed) | 4.5, 7, 4.7, 4.11, 5.1 (b), R10, R33, 4.10, 4.1 |
| m5 search results not voided; backend not pinned | red-team | R (confirmed): a server-side search cannot be pinned or filtered by the harness | 11 item 25 |
| Q1 Kaggle sources | red-team | F (red-team re-check R-3) | 4.3 |
| Q2 TS-M timing; Q3 class X plus D | red-team | F (confirmed) | 4.6; 4.8 |
| M1 to M5, m1 to m7 | statistician | as in v2 (confirmed by the re-check; M1's basis replaced under R1) | 0, 2, 3, 4.7, 4.9, 4.10, 4.12, 6, R2, R30, R31, R33, 5.2 |
| Pilot 2 result and scorer path fix; lessons (paths, sign-flip frame) | coordinator | F | 0, 4.2, 4.3, 6, 8, R33 |
| Owner defaults; overlapping steps | coordinator | F | 14; 10 |

### 9.2 The v2 re-checks

| Item | Source | Status | Where |
|---|---|---|---|
| R-1 further data-ban patterns, content check, item 23 | red-team re-check | A (verbatim) | 4.3; 11 item 23 |
| R-2 closed `MODEL_TERMS` with plurals, prefixes and the p-value pattern; class-B enforcement | red-team re-check | A (verbatim) | 4.6 |
| R-3 Kaggle overview rule | red-team re-check | A (verbatim) | 4.3; 4.12 |
| R-4 (a) chronology and rule-change row | red-team re-check | A (verbatim, extended with the strict scorer and card v3) | 2 item 4; R31 |
| R-4 (b) reader rules frozen before pilot 2b | red-team re-check | A (verbatim) | 2 item 4b |
| R-4 (c) basis = pilot 2b by lookup; lowest figure in the same sentence; upper-side; Section 14 item 9 deleted | red-team re-check | A | 0, PILOT2B_BASIS, 6, 14 |
| R-4 (d) list A item 10; R33 | red-team re-check | A (verbatim) | 5.2; R33 |
| P1 scorer hashed before reading; both counts if changed | red-team re-check | F: both scorers hashed and stamped (`PROTOCOL.sha256`); if changed, both counts reported and the lower is the basis | PILOT2B_BASIS rules 1 and 2 |
| P2 Q2 on the scorer's own extraction | red-team re-check | F: the strict scorer, which does this, gives the basis | PILOT2B_BASIS rule 1 |
| P3 FLAG-M with R-2; count with and without | red-team re-check | F | PILOT2B_BASIS rule 1; token `s_noflagm` |
| P4 data ban on every fetched URL and on saved content | red-team re-check | F: the strict scorer applies R-1's patterns and content check. The pilot-2b result must state whether reader transcripts exist, and so whether every fetched URL, not only cited URLs, was checked | PILOT2B_BASIS rule 1; R33 |
| P5 omissions disclosed; upper-side estimate | red-team re-check | A | PILOT2B_BASIS rule 4; 0; 6 |
| P6 contamination routes; spawn briefs saved; fallback | red-team re-check | A | PILOT2B_BASIS rule 6; 6; 5.2 item 10; R33 |
| n1 "looser in two places" | red-team re-check | F (stays true after R-3) | 0 |
| n2 "first heading" undefined | red-team re-check | F | 4.6 |
| n3 shadow-check scope; sign-off sentence against V3 quotes | red-team re-check | F | 4.9, 4.12, R30 |
| n4 TS-M is a fixture check | red-team re-check | F | 4.6; 11 item 27 |
| R1 planning basis on C-4's rules, conditions (a) to (f) | statistician re-check | F (exact text, with tokens; (a) v3 is a text change before sign-off; (b) PILOT2B_BASIS rule 3; (c), (d) 2 item 4b; (e) rule 5; (f) rule 2) | 0, PILOT2B_BASIS, 2 item 4b, 3, 6, 14 |
| R2 two cells of the pooled 3 of 20 row | statistician re-check | F (8.4; 0.03) | 6 |
| R3 H-C4.4c source | statistician re-check | F | 6 |
| R4 P(7 to 11) column | statistician re-check | F | 0 |
| R5 GPU-h from the grid key | statistician re-check | F | 0, 6 |
| Placeholder block; strict count is the basis; pilots 2 and 2b never pooled | coordinator | F | PILOT2B_BASIS; 0, 3, 6 |

## 10. The timeline is about two to three weeks, with overlaps that keep every review

PROPOSAL durations. File-based paces: C-3's card went from v1 to FINAL in one day (`CONF_PLAN_FINAL.md` status). Pilot 1 readers took
about 8 and 10 minutes per 10 tables. Pilot 2 reader A took about 62 minutes per 10 tables (`runs/C4-pilot2/reader_A.md`). GPU time is
from C3F 5.2.

| Step | Overlaps with | Duration (PROPOSAL) |
|---|---|---|
| C-3 stage B and public copies A and B (owner) | everything below up to C-4 stage A | 0.5 day |
| Pilot 2b scoring (both scorers, hashes confirmed first) and filling of PILOT2B_BASIS by lookup (controller); red-team diff check of R-1 to R-4; statistician check of the filled cells; decider re-acceptance on the filled Section 3 table (E1, E2, Codex in parallel); owner sees the filled figure | code | 0.5 to 1 day |
| Code: copy and rename, `c4_read.py`, `c4_signs.py`, tests, TS-M, TS-P, dry run; statistician and red-team code and prompt checks; owner licence record and model-id record | reviews, for the parts the reviews do not change | 2 days |
| Pre-lock canary, stage A, OpenTimestamps, public copies A | none | 0.5 day |
| Round 1: 102 calls. Pilot 2 pace is up to about 6 minutes per table per reader, plus startup; the 25-minute cap; usage-window and night waits | none | 1 to 2 days |
| Library requests (owner, at most 5 h) and round 2, table by table as each table's requests get a status | each other | 0.5 to 1 day |
| Candidates, Codex shadow, owner veto (at most 2 h), finalize: K_pass | none | 0.5 day |
| Stage B, OpenTimestamps, public copies B; at least 24 h until R*; download of regression tables during the wait (5.4) | the write-up of C-3 and of the yield (methods) | 1 to 1.5 days |
| If K_pass < 7: finish the estimation-only write-up | none | 1 day |
| Confirmation, draw (lab-engineer and Codex), load-only check | none | 0.5 day |
| GPU run at 0.95 GPU-h per table: about 11.4 GPU-h at K = 12 and 19.0 at K = 20 (EST); one job at a time on the shared GPU | owner OpenTimestamps verification (step 16); statistician dry check of `analyze_c4.py` outputs on the stub; drafting of methods, C-3 and limitations | 2 to 4 days |
| Analysis and statistician check | none | 0.5 day |
| Results, discussion, PG10 re-vote | none | 1 to 2 days |

Total (PROPOSAL): about 5.5 to 7.5 working days to K_pass and stage B. If K_pass < 7, about 1 more day finishes the write-up. Otherwise
about 4 to 7.5 more days give an analysed, written confirmatory result, for about 10 to 15 working days in all. v1's estimate was 12 to
16. The saving comes from running reviews, code and C-3 stage B in parallel, overlapping round 2 with the library work, downloading
during the R* wait, and drafting during the GPU run. No review is dropped.

## 11. The claims stop at C3F's limits with these changes

C3F 6.13 items 1 to 10, 13, 14, 16 and 19 apply with C-4 labels.

11. The readers ran in recorded environments with tools and passed a canary. They are two language models from one vendor, so their
    agreement is correlated. Agreement between them is not independent confirmation, and where both cite one source the sign rests on
    that source alone.
12. "Documented direction" in C-4 means all of the following hold:
    - both readers gave the same direction in the frozen frame;
    - each supplied an explicit (`[V]`) verbatim quote from a class-D or class-B source whose bytes it fetched and saved, or that the
      owner supplied;
    - each quote names the feature in words and states the direction by words the reader marked;
    - no direction rests on this table's data or a model or analysis of it, by the reader's declaration, the script flag and the owner
      veto;
    - the owner, who is not a domain expert for most tables, did not veto it.

    No domain expert reviewed every sign.
15. The rules that `reader_raw/_staging/` is not read before `.done`, and that no kill is used to resample, rest on the team's assertion.
17. The quote check shows that the marked words exist in a saved source. It does not show that they state the signed direction. The
    owner is the only semantic check, and the shadow check measures that check but does not replace it.
18. C3F 13.4 and 14.1 apply to both readers.
20. In round 2 the readers share library files, and library coverage is limited by VIT licences (including permission to supply files
    to an AI service) and by the caps.
21. C-4 was registered after C-3 returned K_pass 0. Its acquisition differs from C-3's in at least five ways, so the yield difference is
    not attributed to any one of them.
22. C-4 keeps the numeric-column rule. Directions on nominal columns are outside its population.
23. Readers could not open the table's data by the fetch rules and the content check of 4.3. Not detected: a search-result snippet
    that shows data or a notebook; a WebFetch of a page outside the patterns that displays data or statistics, whose processed output is
    not saved; a statistic quoted inside a paper. (Red-team R-1, verbatim.)
24. Red-team B3, verbatim: "A wrong documented sign raises VPR and DFR, so sign errors favour H-C4.1 to H-C4.3. C-4's sign rule is looser
    than C-3's in ways that can raise the sign-error rate (alias rule reported, not gated; owner as the only semantic check). The slope-
    disagreement share of C3F 6.8 is printed per table beside VPR and DFR in the main results table, and the paper states this direction
    of bias in the limitations."
25. The search backend is server-side and cannot be pinned. Search results from forbidden URLs are not voided; only fetches are.
26. FLAG-M is a word rule. It can miss model-derived directions phrased without its terms, and it can void domain sentences in sources
    that name the dataset or sit next to a statistical word. The second error only lowers K_pass.
27. TS-M is a fixture check written with its fixtures in view. Its pass is not a detection rate of FLAG-M (red-team n4).
28. The planning yield comes from pilot 2b, an upper-side estimate on an enriched frame whose readers knew which pilot-2 tables had
    signed (Section 6).

## 12. The reporting rules are C3F R1 to R27 with C-4 labels and these changes

- R2 (adapted). "C-4 controls its familywise error rate at 0.05; the main family controls its own at 0.05; C-3 had no evaluable
  hypothesis (K_pass 0) and rejects nothing; across the three families the union bound is 0.10." Second sentence: "The bound holds
  because C-3's K_pass 0 and the decision to register C-4 rest on documentation only, C-3 is final, and C-4 is the last confirmatory
  family on these hypotheses and tables."
- R10 (adapted). The population is "the tables of a fixed list of 51 that passed a pre-registered sign acquisition by two language-model
  readers with a mechanical quote check and an owner veto". The paper says that the main family's signs came from human reading, so C-4
  does not replicate the main family's population directly (red-team m7).
- R16 and R23 (adapted). "Documented direction" is defined as in Section 11 item 12, with item 24's bias sentence in the methods and the
  limitations. The paper also reports the share of passing quotes that pass the C-3 alias rule.
- R22 (adapted). The resume rule, interruptions, restarted calls, reruns, and the assertion of 4.10.
- R27 (kept).
- R28. C-3 is reported as a pre-registered yield result about its protocol, never as a failed search.
- R29. The library round: requests, obtained, supplied and not-supplied files, caps, owner minutes, and the shared files.
- R30. The owner's role.
  - Veto only, with vetoes by code.
  - The sign-off sentence.
  - What the owner knew, including the main-family results on the 13 tier-A tables.
  - The owner-Codex agreement and the KEEP share.
  - K_pass before and after the veto, the tables lost by veto with their codes, and any crossing of 7 or 12.
  - That the shadow check's agreement covers codes V1, V2, V4 and V5 only, the clause printed after the sign-off sentence, and the
    number of V3 vetoes (red-team n3).
- R31. The chronology and the rule-change table of Section 2 item 4, including pilot 2b and the re-check changes R-1 to R-3, and
  rule 4b.
- R32. The readers are two Claude models (Sonnet and Opus) with web tools. They are not independent experts.
- R33 (statistician M5, verbatim in substance). "The two pilots are reported as the yield basis. Pilot 1: its tables and counts (3 and 2
  of 10 as run; 1 and 0 of 10 under C-4's rules, NO-GO by its own pre-fixed rule). Pilot 2: its tables, counts (4 of 10 as run, 2 of 10 under the `[V]` clause,
  0 of 10 under the full class rule), pre-fixed decision and the stratified analysis. Neither pilot was confirmatory, and neither
  touched the pool." Also disclosed:
  - Both pilots' readers wrote inside the project tree, where session hooks print project state, so they were less firewalled than C-4's
    readers (red-team m8).
  - Pilot 2's scorer path fix and its first-nominal-value frame.
- R33 addition (red-team R-4 (d), verbatim). "Pilot 2b: its tables, its count, the conditions under which it was scored, and that its
  readers read card v2 4.6, which names the kc1 and concrete rows of pilot 2, and ran inside the project tree." Also reported: the
  protocol scorer's count beside the strict count, the strict count without FLAG-M, whether reader transcripts existed (P4), the
  spawn-brief check of PILOT2B_BASIS rule 6, and that pilots 2 and 2b were never pooled.
- R34. The slope-disagreement share appears per table beside VPR and DFR (B3).
- R35. Results by reader, round, source class or library status are descriptive only (statistician m4).

## 13. Sign-offs are pending

- Red-team: SIGN-WITH-CHANGES on v2; signs v3 on a diff check that R-1 to R-4 are adopted verbatim (PENDING). P1 to P6 are controller
  conditions checked when pilot 2b is scored.
- Statistician: Sections 2 and 7 SIGNED (re-check of v2). Sections 0, 3 and 6 sign once the PILOT2B_BASIS cells are filled and checked
  against `pilot2b_grid.json` and `pilot2_lookup.json` only (PENDING). The `analyze_c4.py` delta: binding check at step (b) on the TK1
  hunks.
- Deciders E1, E2 and Codex: re-acceptance PENDING, on the filled Section 3 table.
- Owner: sees the filled planning figure with this card before stage A, and confirms the defaults of Section 14 at step 0.
- The card is frozen when PILOT2B_BASIS is filled and both sign-offs are recorded. After that, any change is a dated amendment before
  stage A, and C3F 6.10 item 2 applies after stage A.

## 14. The owner confirms these defaults at step 0

Each item is a default taken from v1's recommendations (coordinator, D0071). The owner confirms it in a step-0 ledger row. Changing any
item at step 0 is a dated amendment before stage A, and none can change after stage A.
1. Numeric columns only (C3F 6.10 item 6). Ordered nominal columns are not admitted.
2. At 7 <= K_pass <= 11 the GPU run proceeds (Section 7).
3. One library round, capped at 30 requests and 10 minutes each, in the order of 4.7. The licence record per publisher is made before
   stage A.
4. Reader A is Claude Sonnet and reader B is Claude Opus, each requested by full model id. Fable is never used. The owner confirms the
   weekly budget for about 102 or more tool-using calls, half on Opus, plus round 2, canaries and the Codex shadow check.
5. C-3 stage B, with its public copies A and B, is made before C-4 stage A.
6. GPU approval up to 20 GPU-h.
7. The named network is the one recorded for C-3, by a ledger row. Its name is not printed in any public document (C3F 15.2).
8. No calendar stop (4.10).
9. Superseded by pilot 2b (all 10 tables, fixed protocol). A re-run on two tables chosen after their scores were seen would select on
   the outcome. (Statistician re-check R1; red-team R-4 (c).)

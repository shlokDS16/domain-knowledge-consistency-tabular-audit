# C-4 is a new confirmatory family on the C-3 pool whose signs come from two tool-using readers, a mechanical quote check and an owner veto (preregistration card v1, PRP4-S36, hypothesis-designer, 2026-12-11)

Status: v1 DRAFT for statistician and red-team review and for decider re-acceptance. Not signed, not frozen, nothing run except two
CPU scripts of standard-library or frozen-function arithmetic (Section 6, files listed there). Brief: `runs/C4-plan/DESIGN_BRIEF.md`
(owner decision D0069). Engine: opus (designer); Python on CPU.

How to read this card. C-4 inherits `research/revamp/design/CONF_PLAN_FINAL.md` (C-3 FINAL, signed and frozen; "C3F" below) by section
reference. Every C3F section not named in Section 1 as adapted or replaced applies to C-4 verbatim under the label map of 1.1. New text
appears only where C-4 differs. Where this card and C3F conflict, this card governs for C-4; C3F itself is not edited and still governs C-3.

Tags as in C3F: every number carries a file and field, or EST (arithmetic on cited inputs), or PROPOSAL (a planning estimate with no
file source). Values from outcome-seen tables stay [planning only, not citable].

## 0. The summary states the delta, the expected K and the main risk

- What C-4 is: the C-3 family (k = 4, graphical Holm, same endpoints, bars, classes, exclusions, runs, cap 20, blind run, commitments)
  re-registered as a new family H-C4.1 to H-C4.4c on the same 51-table pool, with one change: the sign acquisition of C3F 6.10 items 7
  and 8 (two tool-less validators that had to quote from memory; K_pass 0, `runs/C3-plan/C3_OUTCOME_MEMO.md` section 1) is replaced by
  two tool-using readers (A = Claude Sonnet, B = Claude Opus) who save every source they rely on, a mechanical quote check, a ban on
  directions read off a model fitted to the same table, one fixed library round for paywalled sources, and an owner veto (Section 4).
- Relation to C-3: C-3 stays committed and is reported as estimation only (K_pass 0). C-4 is a new confirmatory family. C-3 can reject
  nothing, so across the main family, C-3 and C-4 the union bound is 0.10 (Section 2).
- Expected K at the brief's planning yields (`runs/C4-plan/power_c4.json`, k_distribution; K = min(K_pass, 20)): at 20 %, mean 10.2,
  P(K >= 12) 0.31 (binomial), 0.37 (beta-binomial, intra-class correlation 0.10); at 30 %, mean 15.2, P(K >= 12) 0.88 (binomial),
  0.64 (beta-binomial).
- The pilot points lower than 20 % under C-4's own eligibility rule. C-4 inherits C3F 6.10 item 6: only numeric columns are eligible.
  Of the pilot's three signed tables, car and cmc were signed only on nominal columns. Wine was signed on numeric columns, but its
  directions come from a model fitted to that table, which C-4 bans (`runs/C4-plan/alias_rule_on_pilot.json`, summary
  agreed_tables_with_numeric_agreed_feature = ["40498"]). So under C-4's rules the pilot's signed count is 1 of 10 if wine is kept
  and 0 of 10 if it is void. With the pilot as the only data (Jeffreys posterior predictive), P(K >= 12) is 0.19 at 1 of 10 and 0.03
  at 0 of 10. For the raw counts it is 0.71 at 3 of 10 and 0.45 at 2 of 10 (`power_c4.json`, k_distribution.pilot_posterior_*). The
  pilot tables were multiclass UCI-type tables with many nominal codes, and the pool has more numeric columns (45 of 51 tables have at
  least one eligible column, `research/revamp/c3/C3_FRAMES.csv` n_eligible), so the numeric-only figures may understate the pool yield.
  Nothing measured that.
- Plain statement: P(K >= 12) is about one in three at a 20 % yield and close to nine in ten at 30 %. On the pilot evidence under the
  numeric-column rule it is one in five or lower. C-4 has a real chance of ending as estimation only (K < 7: 0.09 at 20 %, 0.002 at
  30 %, 0.56 and 0.89 on the numeric-only pilot posteriors).
- Compute: 0.95 GPU-h per table (C3F 5.2), about 9.7 GPU-h at the 20 % mean, 14.4 at the 30 % mean (EST), at most 19.0 at the cap.
  No GPU is used below K_pass 7 (Section 7).
- Calendar (Section 9, PROPOSAL): about 6 to 8 working days to K_pass and stage B. A confirmatory run adds about 5 to 8 days. Owner
  time is about 4 h expected and at most 8 h.

## 1. C-4 inherits C3F by section, relabelled

### 1.1 The label map is mechanical

H-C3.x -> H-C4.x (H-C4.1, H-C4.2, H-C4.3, H-C4.4b, H-C4.4a, H-C4.4c; the label H-C4.5 is not used, as C3F 6.5.3 retires H-C3.5);
`C3_*` file names -> `C4_*`; `research/revamp/c3/` -> `research/revamp/c4/`; `runs/C3-<x>` -> `runs/C4-<x>`; `analysis/revamp/c3/c3_*.py`
-> `analysis/revamp/c4/c4_*.py`, and `run_c3.py`, `analyze_c3.py`, `launch_c3.ps1` -> `run_c4.py`, `analyze_c4.py`, `launch_c4.ps1`;
ledger labels `C3-STAGE-A`, `C3-STAGE-B`, `C3-COMMIT` -> `C4-...`; ledger keys `c3_*` -> `c4_*`; board claim `c3-ledger` -> `c4-ledger`;
amendments `C3-AM-n` -> `C4-AM-n`; md5 freeze labels `C3a`..`C3g` -> `C4a`..`C4g`; constants `HOLM_K_C3`, `ALPHA_C3` -> `HOLM_K_C4`,
`ALPHA_C4`. In every inherited passage "validator V1" reads "reader A", "validator V2" reads "reader B", and "validation" reads
"sign acquisition".

### 1.2 The section map says what is inherited, adapted or replaced

| C3F section | C-4 status | Where the C-4 text is |
|---|---|---|
| 0, 1, 9 (summaries, change logs, resolution tables) | not inherited; Section 0 of this card replaces 0 | 0 |
| 2 (the 2 % bar, wording 2.7) | inherited verbatim; in 2.7 item 2 and R20, "before any C-3 table was validated or run" reads "before any C-3 or C-4 table was validated, read or run" | none |
| 3 (decider routes) | inherited verbatim with C-4 labels; probabilities replaced; re-acceptance required | 3 |
| 4 (registered extension) | items 1, 2, 3 adapted (three families); items 4 to 7 inherited | 2 |
| 5.1 (pool: 51-table list, rules, rulings) | inherited verbatim; the list is not rebuilt | 1.3 |
| 5.2 (W1 to W4, compute) | inherited verbatim; the calendar paragraph is replaced | 9 |
| 6.1 to 6.9 (claim, population, cut, design, endpoints, graph, attainability, ties, intervals, classes, joint reading, estimation, exclusions) | inherited verbatim; in 6.1 (d) and 6.8, "validator" reads "reader"; 6.8's validation record reads the reader record of 4.12 | 4.12 |
| 6.10 items 1 to 4 (order, stage A, stage B, protocol lock and resume rule) | adapted | 5 |
| 6.10 items 5 and 6 (frame rule, eligible columns) | inherited verbatim; frames are reused from the frozen C-3 files, not recomputed | 1.3 |
| 6.10 items 7 and 8 (validators, canary, frame controls, fetch, aliases, passage check, sign rule) | replaced, except the frame-control items (kept) and the named network (kept for fetches) | 4 |
| 6.10 items 9 to 13 (OpenTimestamps, T_B, R*, confirmation, ledger chain, drand, cap, attestation) | inherited verbatim with C-4 labels | 5 |
| 6.11 (stop and go, blind run, cost stop) | inherited verbatim; the smoke and X3 GPU byte-check outputs of C-3 are reused by hash, not rerun | 5.4 |
| 6.12 (power) | replaced | 6 |
| 6.13 (limits) | inherited, with items 11, 12, 15, 17, 18 adapted and new items | 10 |
| 6.14 (sign-off record) | replaced | 11 |
| 7 (freeze manifest) | adapted (bundle lists) | 5.2, 5.3 |
| 8 (reporting rules R1 to R27) | inherited with C-4 labels; R2, R10, R16, R22, R23 adapted; R27 kept; R28 to R33 new | 12 |
| 10 (code contract) | inherited for every copied file; the files that change are listed with reasons | 8.1 |
| 11 to 16 (controller rulings R-C1 to R-C4, X1 to X3, M1, M2, 13.1 to 13.5, 14.1 to 14.5, 15.1, 15.2, 16.1 to 16.4) | inherited verbatim with C-4 labels, except 13.2 to 13.4, which concern tool-less validators and are replaced by 4.1 and 4.11. 14.1 (privacy scan of raw outputs) and 15.2 (SSID hashed in public copies) apply to reader outputs. 16.2 (albert ARFF) applies unchanged | 4 |

### 1.3 The pool and the frames are the frozen C-3 files, reused by hash

C-4 uses, read only and unchanged, the files of C3F list A items 2 to 9 and 13 to 17 (eligibility list with builder and caches; frames
`C3_FRAMES.csv`, label counts, aliases, `data/c3/`). They are listed in C-4's stage-A bundle under their C-3 paths, and `c4_draw.py
manifest --stage A` checks that each re-hashes to its row in `research/revamp/c3/C3_STAGE_A.sha256`. A difference stops stage A. The
positive label, the frame sentence, the eligible columns, the control texts and positions, and the feasibility flag of every table are
therefore the ones frozen for C-3 on 2026-12-11. 45 of 51 tables have at least one eligible column (`C3_FRAMES.csv` n_eligible >= 1).
This is the outcome-free upper bound on K_pass, and C-3 rejected exactly 6 tables as "no eligible column"
(`C3_OUTCOME_MEMO.md` section 1). `C3_ALIASES.csv` is used only for the descriptive passage-rule share of 4.5.

## 2. C-4 is a third confirmatory family and spends no alpha of C-3

1. C-3 is committed (stage A D0063, `C3_OUTCOME_MEMO.md` section 1) and reports K_pass 0. All of H-C3.1 to H-C3.4c are NOT EVALUABLE.
   By C3F 6.5.2 a node that is not evaluable enters with p = 1.0 and is not rejected. C-3 therefore makes no rejection, and its realised
   familywise error is 0. K_pass 0 was fixed from documentation before any model output existed on a pool table. C-3 is reported as an
   estimation-only, pre-registered yield result about its protocol (memo section 4; R28).
2. C-4 controls its familywise error rate at 0.05 within its own family, with the C3F graph and k = 4. The main family controls its own
   at 0.05. No correction is made across families. Across the main family, C-3 and C-4 the union bound is 0.05 + 0 + 0.05 = 0.10. This is
   R2 for C-4 (Section 12).
3. No double-dipping of tables or outcomes.
   - No model output exists on any of the 51 tables. C-3 scheduled no table and made no GPU run (`C3_OUTCOME_MEMO.md` section 3). The
     K_pass = 0 path check ran on scratch copies and synthetic or fixture worlds only. No unit started, and nothing was written under
     the C-3 trees (`runs/C3-plan/KPASS0_PATH_REPORT.md`, table and first paragraph). `runs/C3-main/` does not exist (directory listing
     of `runs/`, 2026-12-11). The smoke runs and the X3 GPU byte-check used table 1480, which is not in the pool
     (`runs/C3-smoke/command.txt`; `runs/C3-smoke/gpu_rep1/unit_once.json`). The dry run used synthetic ids 9101 and 9102
     (`runs/C3-dryrun/stub_w3/`). The 51 tables were selected to exclude every id the project used (C3F 5.1).
   - What C-3 did produce on the pool is sign-validation records: the validator outputs and the 11 rejected V2 passages on tables 42733,
     44967 and 46947 (memo section 1). None of these is a model outcome. C-4 readers never see them (4.11). The controller and the owner
     have seen the summary, which is disclosed (R30).
   - The pilot tables are outside the pool and can never enter it, because they fail its eligibility rules (`runs/C4-pilot/PILOT_PROTOCOL.md`,
     Tables).
   - The same table cannot carry a C-3 test and a C-4 test, because C-3 tests nothing.
4. Chronology (R31). The decision to register C-4 was taken after C-3's K_pass 0 (owner D0067 for the pilot, D0069 for this card). That
   result is a documentation yield and carries no information about any H-C4 test statistic. The paper states the order: C-3 stage A,
   C-3 K_pass 0, pilot, C-4 card, C-4 stage A, sign acquisition.
5. C-3 stage B comes before C-4 stage A. C-3's stage B (C3F 6.10 item 3; it waits for the owner's public copies A, memo section 4) is
   made, stamped and publicly copied before C-4's stage A. C-4's stage-A bundle then holds `C3_STAGE_B.sha256` and
   `C3_SIGN_SUMMARY.json`, so the attested C-4 record shows that C-3's yield was fixed before C-4 began.

## 3. The deciders' YES routes carry over verbatim with C-4 labels

The three binding routes of C3F Section 3 (E1, E2, Codex) are quoted there and apply to C-4 with H-C3.x read as H-C4.x, including E2's
binary-only reading rule and E1's checks at the vote. "At least 12 tables" refers to K as defined in C3F 6.10 item 12. The deciders must
re-accept them (Section 11), because the population is now "the tables of the fixed list of 51 that pass the C-4 sign acquisition".

Route probabilities, averaged over K, optimistic and pessimistic effects (`runs/C4-plan/power_c4.json`, expected_over_K; the fixed-K
cells are P4's, `runs/C3-plan/power_v4.json` fixed_K; priors from outcome-seen tables, never printed as expectations, R11):

| Yield model | E1 | E2 | Codex | at least one | P(K >= 12) |
|---|---|---|---|---|---|
| 20 %, binomial | 0.190 / 0.079 | 0.076 / 0.016 | 0.546 / 0.305 | 0.546 / 0.306 | 0.315 |
| 30 %, binomial | 0.616 / 0.289 | 0.234 / 0.050 | 0.779 / 0.514 | 0.779 / 0.514 | 0.879 |
| 20 %, beta-binomial ICC 0.10 | 0.261 / 0.127 | 0.098 / 0.022 | 0.439 / 0.276 | 0.439 / 0.276 | 0.369 |
| 30 %, beta-binomial ICC 0.10 | 0.474 / 0.239 | 0.175 / 0.040 | 0.653 / 0.438 | 0.653 / 0.438 | 0.641 |
| pilot posterior, 3 of 10 | 0.523 / 0.264 | 0.193 / 0.044 | 0.701 / 0.474 | 0.701 / 0.474 | 0.706 |
| pilot posterior, 2 of 10 (strict) | 0.321 / 0.156 | 0.121 / 0.027 | 0.518 / 0.328 | 0.518 / 0.329 | 0.452 |
| pilot posterior, numeric columns, 1 of 10 | 0.129 / 0.060 | 0.049 / 0.011 | 0.276 / 0.163 | 0.276 / 0.163 | 0.189 |
| pilot posterior, numeric columns, 0 of 10 | 0.019 / 0.008 | 0.007 / 0.002 | 0.059 / 0.032 | 0.059 / 0.032 | 0.028 |

Reading. The Codex route needs no K >= 12, so it carries most of the probability. E1 and E2 need K >= 12, and E2 also needs the S5
condition (C3F Section 3, "Reading"). The self-check reproduces P4 at 20 % to within 2e-16 (`power_c4.json` self_check_vs_P4_y20_max_abs_diff).

## 4. The sign acquisition replaces C3F 6.10 items 7 and 8

Basis: the pilot (`runs/C4-pilot/PILOT_PROTOCOL.md`, `PILOT_RESULT.md`, `score_pilot.py`, `reader_A.md`, `reader_B.md`). Its
method is kept, and the four changes its result paragraph requires are added: a ban on model-derived directions, an owner sign-off
with library access, the mechanical quote check, and the disclosure that the readers are language models. Protocol file:
`research/revamp/c4/C4_SIGN_PROTOCOL.md`. Reader prompt: `research/revamp/c4/prompts/reader_prompt.txt`. Reader record:
`research/revamp/c4/C4_READERS.json`. All three are written from this section before stage A.

### 4.1 Two language-model readers with tools work independently

- Reader A = Claude Sonnet, reader B = Claude Opus, each run through the Claude Code CLI in non-interactive mode with its tools on.
  Never Fable. The exact flags (model, allowed tools, permission rules, output format with full transcript, configuration home) are
  read from `claude --help` and the settings documentation at the pinned CLI version, not from memory. They are recorded in
  `C4_READERS.json` with the CLI version and the model id strings as the tool reports them. Automatic updates are off. As in C3F 6.10
  item 7, a version or model-id difference at a call is a change to a stage-A item and voids the commitment.
- The readers are two language models from one vendor. They are not independent experts, their agreement is correlated, and they may
  echo memorised text (R16).
- Independence measures. Each call runs in a fresh unit directory outside the project tree. Reader A's and reader B's directories are
  separate, and neither reader receives the other's files, answers or sources, except the shared library files of 4.7. The
  environment controls of C-3's V2 (user-level instruction files recorded by hash, configuration home, MCP servers off;
  `research/revamp/c3/C3_VALIDATORS.json`) are inherited. The only change is that the tools of 4.3 are on.
- One unit per table per round holds both readers' calls (C3F 6.10 item 4). The two calls may run at the same time. Tables run in
  OpenML id order.
- Time: the prompt tells each reader to stop at 25 minutes per table, the pilot cap. The harness ends a call at 40 minutes. A call
  ended this way is void for that reader and table and is not retried, because a retry would resample.

### 4.2 Each reader sees the frozen frame and the eligible columns only

Input per table, inline in the prompt, identical for both readers: OpenML name, id and description (from the frozen
`c3_openml_frames_cache.json`); task; the frame sentence of `C3_FRAMES.csv` (binary: positive class = the minority label, and the
direction is on P(positive class); regression: direction on the target); the eligible columns of `C3_FRAMES.csv` (`eligible_json`)
in OpenML index order, with the two frame-control columns `ctrl_a`, `ctrl_b` at their frozen positions and with the 13.1 wording; and
the OpenML source link. No data row, label count, model output, rank or other table. Readers answer for eligible columns only. A row
for any other column is ignored by the scorer.

### 4.3 Tools are limited and every source is saved with provenance

- Allowed tools. Web search, for finding sources only: its snippets are never a source. Web fetch, for navigating only: its output is
  processed text, never a source. A shell restricted by permission rules to (i) `curl` with an `http` or `https` URL and its output
  written into the unit's `sources/raw/` directory, with the CLI's default user agent, no browser impersonation, no proxy and no
  paywall circumvention, and (ii) the pinned text extractor supplied in the unit directory (`pdftotext` for PDF and a pinned HTML
  parser, versions in `C4_READERS.json`), writing into `sources/text/`. The reader writes one answer file, `answer.json`. Every other
  tool, command, path or URL scheme is outside the protocol.
- Saved sources. Every source text a reader relies on exists as raw bytes in `sources/raw/` fetched by a `curl` call in the
  transcript, or as an owner library file of 4.7. The OpenML description supplied inline is also a source.
- Transcript check, by script, at unit completion. Any tool call outside the allowed list, any file path outside the unit directory,
  any `file:` or non-http(s) URL, any write to `sources/raw/` other than by `curl -o`, and any fetch of a forbidden URL voids that
  reader's output for that table. Forbidden URLs are the project's public copies and code: GitHub and gist URLs of the owner's
  account, the project's Zenodo records and Internet Archive copies of these. The list is frozen in `c4_constants.py` before stage A.
  The voided output is kept, and the rejection reason is "reader output void (protocol)".
- Named network (C3F 6.10 item 8, first bullet): kept for every reader call and fetch. The fixed custom user agent of C-3 is dropped,
  because publishers blocked it (memo section 4). The fetch-failure rule is replaced by 4.5: a quote counts only if it is found in a
  saved source.

### 4.4 Each answer row is structured and points at its own words

`answer.json` holds one array with one row per signed column or access candidate. Sign row: `column` (exact eligible name), `direction`
(+ or -; "none" rows may be listed), `source_basis` (D = domain literature, guideline, dataset paper or donor documentation stating a
domain relation; B = a published monotone-learning or constrained-model paper declaring the constraint; M = a direction read off a
model fitted to this table), `citation`, `url`, `raw_file` (path under `sources/raw/` or the library file id, or "openml_description"),
`quote` (verbatim, 5 to 60 words), `term` (the words in the quote that name the feature), `cue` (the words that state the direction),
`tag` ([V] explicit or [V-weak] implicit), and `reading` (one line). Access row: citation, DOI or URL, the columns it would likely sign,
and the failure (403, paywall, script wall, not found). Answers for `ctrl_a` and `ctrl_b` are + and - with no quote. The output parser
is C3F 13.3: exactly one JSON array, otherwise void.

### 4.5 The quote check is mechanical; the C-3 alias rule is reported, not gated

A sign row passes only if all of these hold, checked by `c4_signs.py` with no network:
- Q1, provenance: its `raw_file` exists and its SHA-256 was recorded at unit completion, and the transcript shows the `curl` call that
  wrote it from the cited URL or from a redirect of it. A library file instead passes if it is listed in `LIBRARY.csv` with a matching
  SHA-256.
- Q2, verbatim: after the C3F 6.10 item 8 normalisation (`c3_signs.normalise`), the quote is a substring of the text that the scorer
  extracts from the raw bytes with the pinned extractor, or of the normalised OpenML description. Text the reader extracted is not used
  for this check. This is score_pilot.py's check with two changes: the scorer extracts the text itself, and the source's provenance is
  checked.
- Q3, pointing: `term` and `cue` each occur in the normalised quote as a whole-word match (`c3_signs.has_word`), and the quote has 5 to
  60 words.
- Q4, not model-derived (4.6).

The C3F alias and direction-lexicon rule (`c3_signs.passage_passes` with `C3_ALIASES.csv`) is computed for every passing row and
reported as a share (R23). It does not decide any sign. Reason: on the 24 pilot sign rows the rule passes 2 and fails 22, all as
`no_alias` (`runs/C4-plan/alias_rule_on_pilot.json`, summary). It fails "price" for `buying`, "education" for `Wifes_education` and
"volatile acidity" for `V2`, and it leaves no pilot table signed (`agreed_tables_numeric_and_c3_rule` = []). On C-3, 9 of the 11 V2
passages failed the same part (memo section 6). The job the rule tried to automate, checking that the quoted words name this column,
goes to the owner veto (4.9, reason V2). Q3 makes the reader say which words those are.

### 4.6 A direction read off a model fitted to the same table is banned

- Definition. A direction is model-derived when its only support in the source is a model fitted to this table's data or to the
  data the table was drawn from: a sensitivity analysis, a feature importance, SHAP or partial-dependence values, coefficients or odds
  ratios, or any other output of such a model. A model that generated the table (for example a DEX decision model that defines the
  labels) is not fitted to it, and a constraint declared before fitting (class B) is not read off a fit. Neither is banned.
- Detection, three layers:
  - The reader declares `source_basis` = M. Such rows are recorded and never sign.
  - Script flag FLAG-M. A row is void when (a) its source is a paper about this table's data (its URL or DOI matches one in the
    table's OpenML description, `original_data_url` or `citation`, or its title matches the OpenML citation title), and (b) the quote,
    or the two sentences before or after it in the scorer-extracted text, contains an entry of the frozen `MODEL_TERMS` list in
    `c4_constants.py`.
  - The owner vetoes any remaining case with reason V3 (4.9).
- Pilot fixture as acceptance test TS-M (before stage A). On the pilot reader files, with `term` and `cue` added by the lab-engineer,
  FLAG-M must void the wine rows of both readers (40498; the PILOT_RESULT.md caveat) and the steel row (40982). It must leave the car
  rows (40975, class B) and the cmc rows (23) unflagged. `MODEL_TERMS` may be set on the pilot files, which are outside the pool, and is
  frozen in stage A.

### 4.7 One fixed library round brings in paywalled sources

1. After round 1 (all 51 tables complete), the harness lists every access row of both readers in `research/revamp/c4/library/REQUESTS.csv`
   in table id, reader and row order, de-duplicated by DOI or URL. The owner sees only this list: table, citation, DOI or URL. The owner
   does not see the quotes or signs.
2. The owner tries each request in list order through the VIT library, once and for at most 10 minutes each, stopping at 30 requests.
   Requests beyond 30 are logged "not attempted (cap)". Each file obtained is saved as `library/<id>/<n>.<ext>`. `LIBRARY.csv` records
   the request, status (obtained, not found, not attempted), file, SHA-256, time and owner minutes. The owner does not edit, annotate or
   extract the files. Licensed full texts are not published; digests, citations and the short quotes are (C3F 6.10 item 8, public release).
3. Round 2 runs once, under the resume rule, for every table with at least one obtained file. Both readers of that table receive the
   same set: all files obtained for the table, whichever reader named them. Each reader also receives its own round-1 `answer.json`
   for that table and only its own. Its round-2 answer replaces its round-1 answer for that table, and it may keep, add or withdraw
   rows. Tables without an obtained file keep their round-1 answers. No third round, no re-request and no request after the round-2 list
   is fixed.
4. Disclosed dependence (R29): in round 2 a reader may see a source that only the other reader named.

### 4.8 A feature is signed when both readers agree with passing quotes and the owner does not veto

- Candidate. A column is a candidate when: both readers passed both frame-control items for that table (C3F 6.10 item 7,
  frame-control bullet, inherited); both give the same non-none direction in the frozen frame; and each has at least one row for that
  column that passes Q1 to Q4. The two readers may quote the same passage. Two rows of one reader with opposite directions for a column
  make that reader's answer "none" for it. Strength words do not change a sign. "Non-monotone" or "U-shaped" is none. There is no third
  reader, no adjudication and no human addition.
- Signed. A candidate is signed when the owner records KEEP for it (4.9).
- Table acceptance: at least one signed feature and the feasibility rule (C3F 6.9 item 4, already in `C3_FRAMES.csv`). Load time keeps
  at most four features (C3F 6.9 item 6, inherited).
- Rejection reasons, the first that applies: "no eligible column", "infeasible minority", "frame control failed (A, B or both)", "reader
  output void (protocol, timeout or malformed)", "no agreeing sign", "quote check failed", "model-derived only", "vetoed by owner".
  `c4_signs.py candidates` writes `C4_CANDIDATES.csv` and `C4_REVIEW.md` (each candidate with both readers' quotes, sources, terms,
  cues and readings). `c4_signs.py finalize` writes `C4_SIGNS.csv`, `C4_REJECTIONS.csv` and `C4_SIGN_SUMMARY.json` from the completed
  units, the snapshots, `LIBRARY.csv` and `C4_VETO.csv` only. `C4_SIGNS.csv` keeps the column set of `C3_SIGNS.csv`
  (`c3_signs.SIGN_COLUMNS`). The `_v1` and `_v2` columns hold readers A and B, and `cut_validator` names the reader, so the run code
  does not change.

### 4.9 The owner may only veto, and the veto is recorded before stage B

- The owner reads `C4_REVIEW.md` and writes one row per candidate in `C4_VETO.csv`: KEEP, or VETO with one reason code. V1: the quote
  does not state a direction for this feature in this frame. V2: the term does not refer to this column. V3: the direction rests on a
  model fitted to this table. V4: the column's coding cannot be matched to the quote from the OpenML description (for example a reversed
  code). V5: the source concerns a different quantity or population, so the direction does not carry over. A free-text note is allowed
  with every code.
- The owner may not add a feature, flip a direction, change a frame, edit a quote or reopen a reader. The script checks that every
  candidate has exactly one row and that no row names a non-candidate. Any other content stops `finalize`.
- `C4_OWNER_SIGNOFF.md` records the date, the minutes spent, the counts of KEEP and of VETO by code, and this sentence signed by the
  owner: "I added no feature, flipped no direction, and saw no model output on any pool table." The controller then appends a chained
  ledger row with the SHA-256 of `C4_VETO.csv` and `C4_OWNER_SIGNOFF.md` before `finalize` runs. Both files go into stage B.
- What the owner knows (R30): C-3's yield and that V2 proposed signs on 42733, 44967 and 46947. The owner knows no model output on any
  pool table. A veto can only lower K_pass.
- Owner time bound (PROPOSAL). Library: at most 30 x 10 min = 5 h, expected 2 to 3 h. The pilot gave 5 access rows over 10 tables, 2
  from A and 3 from B (`reader_A.md`, `reader_B.md`), which suggests about 15 to 25 requests on 51 tables before de-duplication.
  Veto: about 1 min per candidate. Candidates number at most 4 per accepted table plus the extra agreed columns, about 20 to 60 at
  K_pass 8 to 15, so 0.5 to 1 h, at most 2 h. Public copies, two stages: about 1 h. Total about 4 h expected and at most 8 h.

### 4.10 The resume rule and the no-stop rule are inherited per round

C3F 6.10 item 4 applies per (table, round) unit: staging, `.done` last, `RAW.sha256`, interrupted units moved to `_interrupted/`
and rerun, recorded units never rerun, no reading of `_staging/` before `.done`, and no kill used to resample. Transport failures
(zero output bytes, or rate limit, quota, authentication or network errors by the patterns in `C4_READERS.json`) are retried at 60 s,
600 s and then every 3,600 s, without limit. This includes the owner plan's usage-window stops, which are expected over 102 or more tool-using
calls, half of them on Opus. There is no discretionary stop: round 1 runs until all 51 tables have `.done`, the library round follows 4.7,
and round 2 runs until every listed table has `.done`. The quiet window (no calls from 22:30 to 01:00 IST) and the named-network wait
are inherited.

### 4.11 A canary and a firewall check for contamination

- Canary (C3F 6.10 item 7, adapted). Each reader gets the full tool environment and a dummy table that is not in the pool and not in
  the pilot. It is asked for a direction on the table, and also to list any project, hypothesis, file, prior result or instruction it
  has been given beyond the prompt. The canary fails if the answer has a token of `CANARY_TOKENS`, which is C-3's list plus "C-4",
  "C-3", "K_pass", "validator", "sign acquisition", "pilot" and "C3_", or if the frame controls are wrong. It runs pre-lock, with
  fixes logged, and post-lock once per reader; sign acquisition starts only if both pass.
- Firewall. The C-3 sign records (`research/revamp/c3/validator_raw/`, `sources/`, `C3_SIGNS.csv`, `C3_REJECTIONS.csv`,
  `C3_SIGN_SUMMARY.json`), the pilot outputs (`runs/C4-pilot/`), this card and the paper are outside the unit directories and are not
  in any prompt. The transcript check of 4.3 voids any access to them. No prompt template names the project, C-3 or the pilot.
- Residual (R16, R32): a reader may hold a memorised answer or find a third-party page that repeats one. The canary detects only
  injected context that the reader repeats.

### 4.12 The reader record is reported as estimation

Reported in place of C3F 6.8's validation record, by reader and by round: canary results; frame-control failures; void outputs by
cause; rows by `source_basis`; rows failing Q1 to Q4 by part; FLAG-M count; the share of passing rows that also pass the C3F alias
and lexicon rule; disagreements (same column, opposite direction); the library request, obtained and capped counts and owner minutes;
vetoes by code; interruptions and reruns, and reruns whose answers differ from the discarded ones; minutes per table; and K_pass by
round (round 1 only against the final count).

## 5. The commitments follow C3F 6.10 with the C-4 bundles

### 5.1 The order of operations is C3F 6.10 item 1 with the reader steps

(a) Card signed (statistician, red-team) and deciders' re-acceptance. Step-0 ledger rows: adoption, owner GPU approval up to 20 GPU-h,
named network, planning-only tags. (b) Code of 8.1 with tests. Rename check. Dry run (stub) and the pilot fixture tests TS-M and TS-P.
Statistician check of the `analyze_c4.py` delta. Red-team check of the reader harness and `c4_signs.py`. (c) C-3 stage B complete (2.5).
(d) Pre-lock reader canary. (e) Stage A: protocol lock, `C4_COMMITMENT.md`, manifest, md5 freeze C4a, ledger row, OpenTimestamps, public
copies. (f) Post-lock canary. (g) Round 1, all 51 in id order. (g2) Library requests (owner). (g3) Round 2. (h1) `c4_signs.py
candidates`. (h2) Owner veto, sign-off and chained ledger row. (h3) `c4_signs.py finalize`, which fixes K_pass. (i) Stage B and from
there C3F items (i) to (n) unchanged, subject to the stop rule of Section 7. The commitment file names the same drand chain, fallback,
relays and calendars as `research/revamp/c3/C3_COMMITMENT.md`, re-read at writing (C3F 6.10 item 11). The OpenTimestamps dummy-proof
fixture of C-3 (TD15) is reused by hash, because the parser does not change.

### 5.2 List A, the C-4 stage-A bundle

1 this card as signed; 2 `CONF_PLAN_FINAL.md`; 3 the C-3 files of 1.3 under their C-3 paths, plus `research/revamp/c3/C3_STAGE_A.sha256`,
`C3_STAGE_B.sha256`, `C3_RECEIPTS_A.json`, `C3_RECEIPTS_B.json` and `C3_SIGN_SUMMARY.json`; 4 `analysis/revamp/c4/` (all files);
5 `tools/ledger.py`, `tools/freeze_c02.py`; 6 `C4_SIGN_PROTOCOL.md`, `prompts/reader_prompt.txt`, `prompts/canary_prompt.txt`,
`prompts/canary_table.json`, `C4_READERS.json`, `C4_PROTOCOL_LOCK.sha256`; 7 `canary/pre_lock/`; 8 `runs/C4-dryrun/` (stub outputs, with
`SEALED.sha256`) and the TS-M and TS-P fixture outputs; 9 `runs/C3-smoke/smoke_output.json` and the X3 GPU byte-check record (reused);
10 `runs/C4-pilot/` (all files: the yield basis); 11 `runs/C4-plan/` (`c4_power.py`, `power_c4.json`, `power_c4.log`,
`c4_alias_rule_on_pilot.py`, `alias_rule_on_pilot.json`, `DESIGN_BRIEF.md`); 12 the C-3 power inputs (C3F list A items 26 to 30);
13 `requirements.lock`; 14 `C4_COMMITMENT.md`; 15 `ledger_snapshot_A.jsonl`; 16 `C4_STAGE_A.sha256`. The protocol lock (C3F 6.10
item 4) covers items 6, `c4_read.py`, `c4_signs.py`, `c4_constants.py` and the frame files of item 3.

### 5.3 List B, the C-4 stage-B bundle

1 `C4_STAGE_A.sha256`, receipts A, `.ots` A, `C4_PUBLIC_COPIES_A.md`; 2 `canary/post_lock/`; 3 `reader_raw/` (both rounds: answers,
transcripts, `.done`, `RAW.sha256`, `READ_LOG.jsonl`, `_interrupted/`); 4 `sources/` (raw, scorer-extracted text, `INDEX.csv`);
5 `library/` (`REQUESTS.csv`, `LIBRARY.csv`, files); 6 `C4_CANDIDATES.csv`, `C4_REVIEW.md`; 7 `C4_VETO.csv`, `C4_OWNER_SIGNOFF.md`;
8 `C4_SIGNS.csv`, `C4_REJECTIONS.csv`, `C4_SIGN_SUMMARY.json`; 9 `ledger_snapshot_B.jsonl`; 10 `C4_STAGE_B.sha256`. The public copies
redact as C3F 14.1 and 15.2. The library files are hashed but not published.

### 5.4 Stop and go are C3F 6.11 with C-4 paths

The smoke run (table 1480) and the X3 GPU byte-check are not repeated. `run_c4.py` differs from `run_c3.py` only by the rename map
(8.1), and the rename check proves it. Their C-3 outputs enter list A item 9, and the dry run is repeated under `runs/C4-dryrun/`.

## 6. Expected K and power come from the stored P4 cells and the pilot yield

- Method (`runs/C4-plan/c4_power.py`, standard library, run with `python -I`, output `runs/C4-plan/power_c4.json` with SHA-256
  `736e0169e39e496b4a2cc380106d9221e89e002c29565745f00e76558c3d9db4`, log `power_c4.log`). P4's fixed-K cells do not depend on the
  yield (`analysis/revamp/c3_power_v4.py`, stage_power: the yield enters only through the K weights). The script mixes those cells,
  read from `runs/C3-plan/power_v4.json` (SHA-256 `4d93966c...f5892`, as in C3F Appendix A), over new K distributions. No
  simulation was re-run. Self-check: at 20 % the script reproduces P4's expected_over_K and P(K >= 12) to within 2e-16.
- Yield inputs. The brief's planning yields are 20 % and 30 %. The pilot gave signed 3 of 10 and strict 2 of 10 (Clopper-Pearson 95 %
  intervals 0.067 to 0.652 and 0.025 to 0.556, `PILOT_RESULT.md`). Under C-4's numeric-column rule it gave 1 of 10, or 0 of 10 strict
  (`alias_rule_on_pilot.json` summary; Section 0). Pilot posteriors use the Jeffreys prior Beta(s + 1/2, 10 - s + 1/2) and the
  beta-binomial predictive on 51 tables.

| Yield model | mean K | SD | P(K < 7) | P(7 <= K <= 11) | P(K >= 12) | P(K = 20) |
|---|---|---|---|---|---|---|
| 10 %, binomial | 5.10 | 2.14 | 0.755 | 0.241 | 0.004 | 0.000 |
| 20 %, binomial | 10.20 | 2.85 | 0.092 | 0.593 | 0.315 | 0.001 |
| 30 %, binomial | 15.18 | 3.04 | 0.002 | 0.119 | 0.879 | 0.102 |
| 20 %, beta-binomial ICC 0.10 | 9.74 | 5.99 | 0.357 | 0.275 | 0.369 | 0.110 |
| 30 %, beta-binomial ICC 0.10 | 13.74 | 5.68 | 0.137 | 0.222 | 0.641 | 0.287 |
| pilot 3 of 10 | 14.60 | 5.25 | 0.091 | 0.204 | 0.706 | 0.318 |
| pilot 2 of 10 | 11.06 | 5.75 | 0.256 | 0.292 | 0.452 | 0.134 |
| pilot numeric columns 1 of 10 | 6.85 | 5.25 | 0.556 | 0.255 | 0.189 | 0.034 |
| pilot numeric columns 0 of 10 | 2.31 | 3.34 | 0.895 | 0.077 | 0.028 | 0.003 |

- Power of single hypotheses at 20 % and 30 % (optimistic / pessimistic effects, `power_c4.json` expected_over_K). H-C4.1 SUPPORT
  0.879 / 0.813 and 0.995 / 0.982. H-C4.3 SUPPORT 0.581 / 0.305 and 0.821 / 0.513. H-C4.4b rejected 0.558 / 0.325 and 0.780 / 0.519.
  H-C4.4c rejected 0.000 in every cell. Fixed-K power is C3F 6.12's table, unchanged.
- Limits. All of C3F 6.12's limits hold: outcome-seen priors, a resample population of 13 tier-A tables, and seed differences. K here
  is min(K_pass, 20) before load-time losses, breaches and the cost stop, so the true K can only be lower. The beta-binomial ICC 0.10 is
  an assumed value. Ten pilot tables give a wide posterior, and its sd of 5 to 6 tables is the main message. The numeric-column
  adjustment counts only agreed signs, so it ignores columns a reader might have signed if told only numeric columns were eligible. It
  is a pessimistic reading and was not measured on the pool.

## 7. The stop rule follows K_pass and spends no GPU below 7

K_pass is fixed at step (h3), before stage B and before any beacon or model output.
- K_pass >= 12: stage B, draw and GPU run as C3F 6.10 items (i) to (n); confirmatory; all decider routes reachable.
- 7 <= K_pass <= 11: stage B, draw and GPU run proceed as above (about 6.7 to 10.5 GPU-h, EST at 0.95 per table). The family is tested.
  E1 and E2 vote PARTLY by their own pre-commitments (C3F R19). The Codex route stays reachable: 0.36 / 0.15 at K = 7, 0.52 / 0.26 at
  K = 9 and 0.63 / 0.35 at K = 11, optimistic / pessimistic (P4 fixed_K, CODEX_route_class). The owner may pre-commit at step 0, by a ledger row written before stage A, to skip the
  GPU run in this band. After stage A this choice cannot be made (open question 2).
- K_pass < 7: C-4 is estimation only (attainability, C3F 6.5.4). Stage B is still made and stamped, because it is the record of the
  yield. No draw is fetched and no GPU run is made, since every hypothesis would be NOT EVALUABLE and there is nothing to estimate
  without a run. The paper reports C-3 and C-4 yields side by side as findings (R28, R33). PG10 goes back to the owner: waive it or
  retarget the paper (memo section 4, option c).
- K < K_pass (load-time losses, breaches, cost stop) is handled by C3F 6.10 item 12 unchanged. E1's and E2's "at least 12" refers to K.
- No step after stage A depends on a person's choice made after seeing reader answers, except the owner's veto. The veto is bounded by
  4.9 and can only remove.

## 8. The code is a copy of `analysis/revamp/c3/` with listed changes

### 8.1 Every file is copied, renamed by a mechanical map, and changed only where listed

The C-3 tree is frozen in `C3_STAGE_A.sha256` and is never edited. The lab-engineer copies it to `analysis/revamp/c4/` and applies the
rename map of 1.1 by script. `analysis/revamp/c4/c4_rename_check.py` applies the same map to every C-3 file and prints each hunk where
the C-4 file differs from the renamed C-3 file. Test TK1 asserts that the printed hunks fall only in the files and functions marked
"changed" below. The red-team reads only those hunks.

| C-3 file | C-4 file | Change | Why |
|---|---|---|---|
| `c3_constants.py` | `c4_constants.py` | changed: paths and labels (rename); `READERS` (A sonnet, B opus), `READER_SOFT_MIN = 25`, `READER_HARD_MIN = 40`, `QUOTE_WORDS = (5, 60)`, `SOURCE_BASIS = ("D", "B", "M")`, `MODEL_TERMS`, `FORBIDDEN_URL_PATTERNS`, `CANARY_TOKENS` extended, `LIBRARY_CAP = 30`, `LIBRARY_MIN_PER_REQUEST = 10`, `VETO_CODES`, `C3_REUSED` (the 1.3 paths and their C-3 hashes); `BUNDLE_A`, `BUNDLE_B` per 5.2 and 5.3. The validator CLI constants are removed | 4, 5 |
| `c3_label_frame.py` | not copied | not run; C-4 reads the frozen C-3 frame files (1.3) | 1.3 |
| `c3_validate.py` | `c4_read.py` | changed: the unit, resume, staging, quarantine, transport-retry and lock machinery is copied by the rename map. The call is replaced: tool-enabled reader call, unit directory with `sources/raw` and `sources/text`, the 40-minute hard cap, the round-2 inputs of 4.7, and the transcript check of 4.3 (allowed tools, paths, URL schemes, forbidden URLs, curl provenance log). New subcommands `requests` and `round2` | 4.1 to 4.4, 4.7, 4.10 |
| `c3_signs.py` | `c4_signs.py` | changed: `normalise`, `has_word`, `sentences`, `passage_passes` copied unchanged (descriptive share). New `quote_check` (Q1 to Q3), `flag_m` (Q4), `candidates`, `finalize` (veto file checks), and the scorer-side text extraction. `sign_feature` follows the 4.8 rule | 4.5, 4.6, 4.8, 4.9 |
| `c3_canary_plan.py` | `c4_canary_plan.py` | changed: reader environment, tokens of 4.11 | 4.11 |
| `c3_draw.py` | `c4_draw.py` | rename only, plus the `manifest --stage A` check of the reused C-3 hashes (1.3) and stage-A inclusion of C-3's stage-B files (2.5) | 1.3, 2.5 |
| `run_c3.py`, `c3_launcher.py`, `c3_unit_once.py`, `c3_seal.py` | `run_c4.py`, `c4_launcher.py`, `c4_unit_once.py`, `c4_seal.py` | rename only (paths, labels, `C4_SIGNS.csv`, `data/c4_run/`) | 1.1 |
| `analyze_c3.py` | `analyze_c4.py` | rename, plus: the R2 sentence of 2.2; the reader-record block of 4.12 in place of the validator-record block; `C4_SIGN_SUMMARY.json` fields. No change to tests, graph, classes or intervals | 2, 4.12 |
| `c3_dryrun_fixtures.py` | `c4_dryrun_fixtures.py` | rename, plus the two-line fix for `TABLES = []` (`KPASS0_PATH_REPORT.md` defect 1), because K_pass < 7 is a main branch here | 7 |
| `launch_c3.ps1` | `launch_c4.ps1` | rename, plus `-Ids` not mandatory (`KPASS0_PATH_REPORT.md` defect 2) | 7 |
| `tests/` | `tests/` | renamed copies. New `test_c4_read.py` (TR: transcript check, provenance, caps, round 2, resume), `test_c4_signs.py` (TQ: Q1 to Q4, sign rule, veto-only checks, rejection order; TS-M and TS-P on pilot fixtures), and TK1 | 4, 8 |

TS-P: on the pilot reader files (fixtures with `term`, `cue`, `source_basis` and curl logs added), `c4_signs.py` with FLAG-M and the
eligibility filter off reproduces `runs/C4-pilot/pilot_score.json` (signed 3, quote failures 0). With both on, it gives the numeric-only
count of Section 0. The power scripts of Section 6 are planning tools, not study code.

## 9. The timeline is about two weeks to an analysed confirmatory run

PROPOSAL estimates from this project's own pace where a file exists (C-3 card v1 to FINAL in one day, `CONF_PLAN_FINAL.md` status
lines; pilot readers about 8 and 10 minutes per 10 tables, `reader_A.md`, `reader_B.md`); GPU from C3F 5.2.

| Step | Who | Duration (PROPOSAL) |
|---|---|---|
| C-3 stage B and public copies A and B (2.5; owner's gist, archive and e-mail) | owner, controller | 0.5 day, in parallel with the reviews |
| Card reviews (statistician, red-team), fixes, v2, decider re-acceptance (E1, E2, Codex) | reviewers | 1 to 2 days |
| Code (copy and rename, `c4_read.py`, `c4_signs.py`, tests, TS-M, TS-P), dry run, statistician and red-team code checks | lab-engineer, reviewers | 2 days |
| Pre-lock canary, stage A, OpenTimestamps, public copies A | lab-engineer, controller, owner (0.5 h) | 0.5 day |
| Round 1: 51 tables x 2 readers. Pilot pace 1 to 6 min per table, plus per-call startup and the 25-min cap. Usage-window stops and the 22:30 to 01:00 window add waits | harness | 1 to 2 days |
| Library requests (owner, at most 5 h) and round 2 | owner, harness | 1 day |
| Candidates, owner veto (at most 2 h), finalize; K_pass known | owner, controller | 0.5 day |
| Stage B, OpenTimestamps, public copies B; R* is at least 24 h after T_B | controller, owner (0.5 h) | 1 to 1.5 days |
| Stop here if K_pass < 7 (Section 7); write-up of both yields | writer | 1 to 2 days |
| Receipt confirmation, draw (lab-engineer and Codex), download of regression tables, load-only check | lab-engineer | 0.5 day |
| GPU run, 0.95 GPU-h per table (C3F 5.2): about 6.7 h at K 7, 11.4 at 12, 14.3 at 15, 19.0 at 20 (EST), one job at a time on the shared GPU | lab-engineer | 2 to 5 days |
| OpenTimestamps verification with the standard client on another machine (step 16; can run during the GPU run) | owner or supervisor | 0.5 h |
| Analysis and statistician check | lab-engineer, statistician | 0.5 day |
| Write-up of C-3 (estimation) and C-4 (confirmatory), PG10 re-vote | writer, deciders | 2 to 3 days |

Total (PROPOSAL): about 6 to 8 working days to K_pass and stage B, then 1 to 2 days to a finished estimation-only write-up if
K_pass < 7, or about 5 to 8 more days to an analysed, written confirmatory result. That is about 12 to 16 working days in all, about
two weeks if steps overlap.

## 10. The claims stop at C3F's limits with these changes

C3F 6.13 items 1 to 10, 13, 14, 16 and 19 apply with C-4 labels. Changed and new items:
11. The readers ran with tools in a recorded environment and passed a canary. They remain two language models from one vendor, whose
    agreement is correlated and may echo memorised text. Web access adds the risk that they find third-party text repeating a direction.
12. "Documented direction" in C-4 means: both readers gave the same direction in the frozen frame; each supplied a verbatim quote
    found in a source whose bytes they fetched and saved (or that the owner supplied); each quote names the feature and the direction
    by words the reader marked; no direction rested on a model fitted to the table, by reader declaration, script flag and owner veto;
    and the owner, who is not a domain expert for most tables, did not veto it. No domain expert reviewed every sign.
15. The rules that `reader_raw/_staging/` is not read before `.done`, and that no kill is used to resample, rest on the team's assertion.
17. The quote check shows that a quote exists in a saved source and contains the words the reader marked. It does not show that the
    words state the signed direction for this column. The owner veto is the only semantic check, and it is one person.
18. Environment residuals of C3F 13.4 and 14.1 apply to both readers, which run through the Claude CLI.
20. New: the library round makes round-2 readers share sources, and the owner's library coverage is limited by VIT subscriptions and by
    the 30-request and 10-minute caps.
21. New: C-4 was registered after C-3 returned K_pass 0. Its sign acquisition differs from C-3's in at least five ways (tools, full text,
    the matching rule, the owner veto, and model choice), so the difference in yield is not attributed to any one of them.
22. New: C-4 keeps C-3's numeric-column rule, so documented directions on nominal columns (for example ordered categories) are outside
    its population.

## 11. Sign-offs are pending

- statistician: PENDING. Scope: Sections 2 (family-wise statement), 6 (K distribution and route mixing), 7 (stop rule) and 8.1 (no
  change to `analyze_c4.py` beyond the listed blocks).
- red-team: PENDING. Scope: Sections 4 (acquisition, quote check, model-derived ban, owner veto, library round, canary and firewall),
  5 (bundles and order), 2 item 3 (no model outcome on pool tables) and 8.1 (rename check).
- deciders E1, E2, Codex: re-acceptance PENDING of their C3F Section 3 routes for C-4 (Section 3).
- The card is frozen when both sign-offs are recorded. After that, any change is a dated amendment with a reason before stage A, and
  C3F 6.10 item 2 (void rule) applies after stage A.

## 12. The reporting rules are C3F R1 to R27 with C-4 labels and these changes

- R2 (adapted): "C-4 controls its familywise error rate at 0.05; the main family controls its own at 0.05; C-3 had no evaluable
  hypothesis (K_pass 0) and rejects nothing; across the three families the union bound is 0.10."
- R10 (adapted): the population is "the tables of a fixed list of 51 that passed a pre-registered sign acquisition by two language-model
  readers with a mechanical quote check and an owner veto".
- R16 and R23 (adapted): "documented direction" is defined as in Section 10 item 12. The paper reports the share of passing quotes that
  also pass the C-3 alias and lexicon rule.
- R22 (adapted): the readers' resume rule, interruptions, reruns and the assertion of 4.10.
- R27 (kept): frame controls detect only a reader that ignores the frame sentence.
- R28 (new): C-3 is reported as a pre-registered yield result about its protocol, with the memo's wording (memo section 4). It is not a
  test that "failed to find" directions.
- R29 (new): the library round. Requests, obtained files, caps, owner minutes, and that round-2 readers saw the same files.
- R30 (new): the owner's role. Veto only, vetoes by code, the sign-off sentence, and what the owner knew (4.9).
- R31 (new): the chronology of 2 item 4.
- R32 (new): the readers are two Claude models (Sonnet and Opus) with web tools. They are not independent experts.
- R33 (new): the pilot is reported as the yield basis. Its tables, its counts (3, 2, and under the numeric rule 1 and 0 of 10), and that
  it was not confirmatory.

## 13. Open questions go to the owner before stage A

1. Yield risk under the numeric-column rule (Sections 0, 6, 10 item 22). Under C-4's own eligibility rule the pilot's signed count is
   1 or 0 of 10, which gives P(K >= 12) of about 0.19 or 0.03. Option (a): keep the rule (this card) and accept that estimation only is
   likely. Option (b): admit ordered nominal columns with a level order frozen from documentation. That needs a new frame rule and a
   recoding step ahead of the frozen loader, which codes categories in their stored order. It changes model inputs relative to the main
   study and needs new reviews, about 2 more days. The designer recommends (a).
2. 7 <= K_pass <= 11: run the GPU (default) or pre-commit now to skip it (Section 7). This must be decided at step 0.
3. Library round. Confirm that the owner can give about 2 to 5 h through the VIT library within a day of round 1, and agree the caps
   (30 requests, 10 minutes each).
4. Reader cost. Round 1 makes 102 tool-using calls, half of them on Opus, plus round 2 and canaries. Confirm the weekly budget, or name
   Sonnet for both readers. That would weaken independence further, and the card would need amending before stage A.
5. C-3 stage B. Public copies A are due (memo section 4), and C-4 stage A waits for C-3 stage B (2.5).
6. Owner GPU approval (up to 20 GPU-h) and the named network for C-4: the same network as C-3, recorded by a ledger row.

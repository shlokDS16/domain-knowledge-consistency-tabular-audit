# AM-17 analysis plan: TabICLv2 rerun on the four excluded tier-A tables, then the AM-16 audit on all 14 (PRP4-S35, 2026-12-09)

Status: exploratory, post-freeze, OUTCOMES PARTLY SEEN (see "Disclosure"). Owner approval OI-039 (C1 of D0052); decision row
D0053 after the run. Version 2: statistician fixes 1-15 of research/revamp/audits/STAT_PLAN_AM17_S35.md applied (v1 kept at
research/revamp/design/am17_staging/AM17_ANALYSIS_PLAN.v1.md). Binding once hashed with `tools/freeze_c02.py --amend AM17`:
this plan, analysis/revamp/main/analyze_am17.py and analysis/revamp/main/tests/test_am17.py are hashed in the AM17 entry before
any AM-17 GPU unit runs and before any file under runs/C02-am17/results is opened. Tests use synthetic fixtures and the 10 AM-16
tables only. Any change after the hash is a disclosed deviation row in C02_POST_FREEZE_RECORD.md. AM-16 (AM16_ANALYSIS_PLAN.md,
runs/C02-am16, analyze_am16.py) is not changed or re-run; its 10-table values stay in the record as the AM-16 result.

## Why
AM-16 excluded tier-A tables 196, 982, 46929 and 46950 for a code-version reason, not by outcome: arm a13 was not rerun after
the AM-11 neighbour correction (AM11_PROPOSAL.md l.94; engine.py `knn_neighbors`, training-fold median imputation for the
distance). The frozen a13 rows on these four tables use the pre-correction neighbour set and are not comparable. AM-17 reruns
a13 on them with the corrected code so the TabICLv2 audit covers all 14 tier-A tables, the H1 set. Exploratory breadth only;
nothing confirmatory changes.

## Part 1: the GPU rerun (no analysis code involved)
- Item: `a13` (executors.py `ex_a13`, unchanged: TabICLv2, n_estimators 8, arms A13, A13r_pava, A13r_sort, A13r_a15, plus the
  A13r_a16 pass the executor always runs). A13r_a16 rows are stored by the unit but never read by AM-17.
- Units: 4 tables x seeds 0, 1, 2 = 12 GPU units, output runs/C02-am17 (results/<t>__s<seed>__a13.json, run_meta, STATUS,
  device_lock). Command (project root):
  `python analysis/revamp/main/run_main.py --out runs/C02-am17 --after-freeze --device cuda --tfm-device cuda --drive --tables 196,982,46929,46950 --items a13`
  (the timing unit and any partial approval restrict --tables or stop the driver; no code change).
- Floors: before the first unit, copy runs/C02-am11/floors/{196,982,46929,46950}.json into runs/C02-am17/floors/ byte for byte
  (the A1 floors of the corrected grid used by the signed H1 values on these tables). No jitter item is run.
- Code identity: `python -I tools/freeze_c02.py --verify` reports no mismatch before the first unit and after the last
  (freeze chain = research/revamp/decisions/C02_FREEZE.md5 plus every C02_FREEZE_*.md5 in name order; it covers engine.py,
  executors.py, run_main.py and the model wrappers). No code edit for AM-17 except analyze_am17.py and test_am17.py.
- GPU rules (CLAUDE.md, OI-039): no other research GPU job on the machine (`nvidia-smi` before launch); free RAM > 5 GB; one unit
  per fresh process (`--drive`), each unit written on completion, so an interrupted run resumes at the next pending unit.
- Attempts: at most 2 per unit (initial attempt plus the one retry `--retry-errors` gives). A unit failing both (error, OOM,
  driver reset) leaves its table not evaluable, listed by id with the error; no third attempt without the owner.
- Cost rule: unit 982 seed 1 runs first, alone, as the timing unit (frozen wall 81.86 s). Projection factor f = measured wall /
  81.86 s; projected total = f x 22,812.9 s (frozen a13 wall_s sum of the 12 units; per table 982: 392.9 s, 196: 791.6 s,
  46929: 5668.4 s, 46950: 15960.0 s). If f x 22,812.9 s > 4.0 GPU-h (14,400 s), stop and ask the owner before any further unit.
  (46950 alone is 4.43 h frozen, so the owner prompt is expected.) Preflight after the timing unit: its run_meta config_md5
  and constants_md5 equal those of runs/C02-am11 and its flat_floor_used equals the copied floor; a mismatch stops the run
  before any further unit.
- Cost fallback, fixed now and independent of outcomes. Order of whole tables, all three seeds each: 982, 196, 46929, 46950
  (cheapest frozen cost first). If the owner approves a set of tables, the approved tables run in this order. If the owner
  approves a GPU-hour budget H, a table is started only if the cumulative projection (f x the table sums above; the timing unit
  982 s1 is part of table 982's sum and is not counted a second time) stays within H; the first table that does not fit stops the run (no skipping to a later table). A table not run is
  listed "not run (cost)"; a table with fewer than 3 completed seeds is not evaluable under the H1 rule.

## Part 2: the analysis (CPU)
Script analysis/revamp/main/analyze_am17.py, tests analysis/revamp/main/tests/test_am17.py. It imports the primitives and does
not re-implement them: table_vpr and load_rows (analyze_main.py), hodges_lehmann and hl_interval (stats_exact.py), price
(endpoints.py:82), sign_counts and signed_h1_reference parsing logic (analyze_am16.py). analyze_am16.py hard-codes its 10-table
TABLES in self_checks/analyze (l.24, l.40-61, l.90-126), so analyze_am17.py defines its own 14-table self_checks and analyze that
mirror those functions with the table tuple as an argument; analyze_am16.py is not edited. Self-check (e) is the guard that the
mirror reproduces AM-16.

Rows: A13 family (A13, A13r_pava, A13r_sort, A13r_a15; metrics vpr, vpr_mass, excl_share, flat_share, loss) from
- runs/C02-am17/results/<t>__s<seed>__a13.json for t in {196, 982, 46929, 46950};
- runs/C02-main/results/<t>__s<seed>__a13.json for the 10 AM-16 tables (the same 30 files AM-16 read).
The pre-correction a13 files of the four tables in runs/C02-main are read only by G-5 (column "pre-correction, superseded"),
never by G-1..G-4, the figure or any reading other than the G-5 sentence.
A1 rows for self-check (a): runs/C02-am11-overlay/results (frozen rows with the AM-11 units replaced; identical to runs/C02-main
on the 10 AM-16 tables, post-correction A1 rows on the four), loaded with analyze_main.load_rows.

Table set (fixed now): tier A, all 14: 1050, 1068, 1480, 1510, 44972, 1590, 42192, 46919, 46932, UCI-304, 196, 982, 46929,
46950. Evaluable for an arm = table_vpr gives a value for that arm (AM-16 fix 2 rule). Not-evaluable and not-run tables are
listed by id with reason.

## Self-checks (run first)
Scope: (a) runs on all 14 tables whatever the run state (A1 rows do not depend on the rerun). (b), (c), (d) cover only the
units that exist in runs/C02-am17 and the 30 C02-main AM-16 files; a table with fewer than 3 completed seeds, a failed unit or a
not-run table is excluded from (b) and (d), listed in am17.json under not_evaluable or not_run with its reason, and does not stop
the script. (e) always covers the 10 AM-16 tables. A failed check on a complete table stops the script (exit 2, the check JSON
printed) and no estimand is written.
(a) A1 per-table VPR recomputed by table_vpr from the overlay rows equals the signed H1 value in
    runs/C02-fig-h1-per-table/per_table.csv (model == TabPFN-3.5, column rate) to 5e-7 on every table of the set with a signed
    value (13); allowlist UCI-304 only (no signed H1 value; A1 seeds 0 and 1 missing). A non-allowlisted table absent from
    either side fails.
(b) Row presence: for each table with all 3 seeds run, the A13 vpr rows (finite or NaN) cover every feature of that table's A1
    vpr rows at seeds 0, 1, 2. Presence is counted, finiteness is not; a NaN cell is reported in am17.json and left to table_vpr.
(c) md5 of every a13 json read (the new runs/C02-am17 files, the 30 C02-main AM-16 files, and for G-5 the 12 pre-correction
    C02-main files of the four tables) is written to am17.json input_md5 keyed by relative path; the 30 AM-16 files must equal
    the values under the same path in runs/C02-am16/am16.json input_md5. Paths on both sides are normalised to forward
    slashes, relative to the project root, before comparison (am16.json keys use Windows backslashes).
(d) For each completed runs/C02-am17 a13 unit: json device == "cuda", item == "a13", flat_floor_used == floor_abs_p99 of
    runs/C02-am11/floors/<t>.json by exact float equality (both read from json); runs/C02-am17/floors/<t>.json is md5-identical
    to runs/C02-am11/floors/<t>.json; every run_meta_*.json in runs/C02-am17 has config_md5 and constants_md5 equal to those of
    the runs/C02-am11 run_meta files; `tools/freeze_c02.py --verify` exits 0 (run by the script via subprocess).
(e) On the 10 AM-16 tables, per-table A13 VPR recomputed by the AM-17 script from the files equals runs/C02-am16/am16.json
    per_table A13 to 1e-12 (the AM-16 run output against an independent recomputation; inputs md5-identical by (c)).

## Estimands (descriptive; no p-value, no test; definitions of AM-16 / D0051 on up to 14 tables)
G-1: per-table V13 = table_vpr(A13); n = number of tables evaluable for A13 among the 14; k = #(V13 > 0.05). Hodges-Lehmann
     median over the n tables with the exact 95 % interval (stats_exact.hl_interval) and its achieved coverage printed beside
     it; if n < 6 no interval is printed. The HL median summarises this convenience set of tier-A tables, not a population.
G-2: per-table d = V13 - V1 on the evaluable tables that have a signed H1 value (n2 <= 13); a = #(d > 1e-12),
     b = #(d < -1e-12), ties (|d| <= 1e-12); median d. No interval, no test.
G-3: residual VPR for A13r_pava, A13r_sort, A13r_a15: per arm the median over evaluable tables and the count at or below 0.05.
G-4: repair price per arm, endpoints.py:82 on seed-mean losses against A13; per arm the median over tables; a NaN loss makes a
     table not evaluable for G-4 only.
     Expectation stated now: the four rerun tables have 2 to 4 documented features (196: 3, 982: 2, 46929: 4, 46950: 4), and by
     the frozen design (executors/engine skip of A13r arms at k >= 2 features beyond seed 0, S32 F2) table_vpr will not return
     A13r values on them. G-3 and G-4 then stay on the same 4 single-feature tables as AM-16; the four appear as "not evaluable
     (repair arms read at seed 0 only by the frozen design)", and the G-3/G-4 sentences say "the 4 single-feature tables".
G-5 (AM-17 only, descriptive): m = number of the four rerun tables evaluable for A13; j = #(V13 > 0.05) among them; per table
     the pre-correction V13 (table_vpr on the runs/C02-main a13 rows of that table) beside the corrected value, labelled
     "pre-correction, superseded". A pre-correction value that table_vpr cannot compute is "not evaluable" and that table gets
     no cross-side sentence. G-5 is not pooled with G-1, and no pre-correction value enters any median, count or figure.
Per-table values of G-1..G-5 go to the supplement (Tables S9-S11 grow to 14 rows; G-5 as a separate small table).
am17_figure.csv: 14 rows, one per table (table, tabpfn35_vpr, tabicl_v2_vpr); an unevaluable, not-run or unsigned value is an
empty cell, never 0 and never a pre-correction value. fig:am16 shows these paired dots, 0.05 line, no interval.

## Readings (written now; the text uses the one the numbers select)
Band tests are integer tests: band 1 if 5k >= 4n (r >= 0.8); band 2 if 2k >= n and 5k < 4n; band 3 if 2k < n.
G-1 band sentence:
- band 1: "Exploratory: TabICLv2 also exceeds the 0.05 anchor on k of n tier-A tables, so the violation is not specific to
  TabPFN-3.5."
- band 2: "Exploratory: TabICLv2 exceeds the anchor on k of n tier-A tables; the level of violation varies by model."
- band 3: "Exploratory: TabICLv2 exceeds the anchor on only k of n tables; the level of violation is model-dependent and the
  confirmatory finding stays limited to TabPFN-3.5."
If n < 14 the band sentence reads "k of the n evaluable of the 14 tier-A tables; <ids> not run or not evaluable". The band is
computed on k and n as they stand, with no imputation.
Comparison sentence, always printed after the band sentence, selected by the AM-16 band (band 1, 9 of 10): if AM-17 is in band
1: "The 10-table AM-16 value (9 of 10) and the 14-table value (k of n) fall in the same band." Otherwise: "Adding the four rerun
tables moves TabICLv2 from 9 of 10 to k of n; the 10-table statement does not carry over to the full tier-A set." Both values
are always reported; the paper does not choose between them.
If no unit of the four tables completes, AM-17 produces no readings and the AM-16 result stands unchanged.
G-5: "On the four tables rerun with the corrected neighbour set, TabICLv2 exceeds the anchor on j of m." If j < m, name the
  tables at or below 0.05. Name any table whose pre-correction and corrected values lie on different sides of 0.05 (> 0.05
  versus <= 0.05).
G-2: "TabICLv2's rate is above TabPFN-3.5's on a and below it on b of the n2 tables"; no claim of a difference in either
  direction, whatever a and b are. The paper keeps the AM-16 caveat (n_estimators 8 against 2, different architectures).
G-3/G-4: medians and counts; "the repairs that remove violations from TabPFN-3.5 do the same for TabICLv2" only for an arm whose
  every evaluable table has residual VPR <= 0.05; otherwise name the tables where it does not.
Every sentence carries "exploratory"; none uses confirm, significant, generalise, prove. H1, H1c, H2b and their numbers are not
touched; TabPFN-3.5 remains the only confirmatory foundation model.

## Disclosure (goes into C02_POST_FREEZE_RECORD.md and the paper)
Outcomes partly seen: (i) AM-16 on the 10 other tables is signed and known (G-1 9 of 10, G-2 3 above and 6 below on 9), so 10
of the 14 per-table values are known before AM-17; (ii) pre-correction A13 values of the four tables were seen in aggregate or
in part: the E5 context-size summary (runs/C02-main/SECONDARY.md l.288-298, seed 0) included them in its full-size median over
m = 14 tier-A tables (no per-table value printed), and the S32 ml-expert read-out (research/revamp/panel/S32_DEBATE_R1_mlexpert.md
l.6) included them in "above 0.05 on 11 of 12 evaluable tables" (42192 and 46929 NaN there; minimum 44972), which implies the
pre-correction rows of 196, 982 and 46950 were above 0.05; (iii) the corrected A13 values on the four tables do not exist before
this run; (iv) the AM-16 reading bands (edges 0.8 and 0.5), reused here, were set when 9 of 10 was already known, so they are
not blind to the AM-16 outcome; (v) the signed H1 TabPFN-3.5 values on 196, 982, 46929, 46950 (0.266, 0.372, 0.387, 0.465)
were visible when G-2 was specified; (vi) the four tables were excluded from AM-16 for a code-version reason, not by outcome.
The table set, estimands, readings and cost fallback above were fixed before any AM-17 unit ran. AM-17 is a descriptive
extension, not a test.

## Output
runs/C02-am17/: GPU results (Part 1); am17.json (per-table G-1..G-5, self-check results, input_md5, not_evaluable and not_run
lists with reasons), AM17.md (one screen with the selected readings), am17_figure.csv. Then statistician sign-off (sonnet)
before any text; then writer; PG10 re-vote; re-gate.

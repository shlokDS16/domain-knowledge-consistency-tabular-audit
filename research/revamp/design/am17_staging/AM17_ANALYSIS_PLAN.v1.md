# AM-17 analysis plan: TabICLv2 rerun on the four excluded tier-A tables, then the AM-16 audit on all 14 (PRP4-S35, 2026-12-09)

Status: exploratory, post-freeze, OUTCOMES PARTLY SEEN (see "Disclosure"). Owner approval OI-039 (C1 of D0052); decision row
D0053 after the run. Binding once hashed with `tools/freeze_c02.py --amend AM17` before any AM-17 GPU unit runs; any change after
that is a disclosed deviation row in C02_POST_FREEZE_RECORD.md. AM-16 (plan AM16_ANALYSIS_PLAN.md, run runs/C02-am16) is not
changed or re-run; its 10-table values stay in the paper's record as the AM-16 result.

## Why
AM-16 excluded tier-A tables 196, 982, 46929 and 46950 because arm a13 was not rerun after the AM-11 neighbour correction
(AM11_PROPOSAL.md l.94; engine.py `knn_neighbors`, training-fold median imputation for the distance). The frozen a13 rows on these
four tables use the pre-correction neighbour set and are not comparable. AM-17 reruns a13 on them with the corrected code so the
TabICLv2 audit covers all 14 tier-A tables, the same set as H1. Exploratory breadth only; nothing confirmatory changes.

## Part 1: the GPU rerun (no analysis code involved)
- Item: `a13` (executors.py `ex_a13`, unchanged code: TabICLv2, n_estimators 8, arms A13, A13r_pava, A13r_sort, A13r_a15, plus
  the A13r_a16 pass the executor always runs; A13r_a16 is not analysed by AM-17, as in AM-16).
- Units: 4 tables x seeds 0, 1, 2 = 12 GPU units. Output dir runs/C02-am17 (results/<t>__s<seed>__a13.json, run_meta, STATUS,
  device_lock). Command (project root):
  `python analysis/revamp/main/run_main.py --out runs/C02-am17 --after-freeze --device cuda --tfm-device cuda --drive --tables 196,982,46929,46950 --items a13`
- Floors: before the first unit, copy runs/C02-am11/floors/{196,982,46929,46950}.json into runs/C02-am17/floors/ unchanged (the
  A1 floors of the corrected grid, the ones the signed H1 values on these tables use). No jitter item is run.
- Code identity: the md5 of engine.py, executors.py, run_main.py and the model wrappers at run time must equal their hashes under
  the freeze chain (`tools/freeze_c02.py --verify` passes before the first unit and after the last). No code edit for AM-17 except
  the new analysis script and its tests (Part 2).
- GPU rules (CLAUDE.md, OI-039): one GPU job across all sessions (`nvidia-smi` shows no other compute process before launch);
  free RAM > 5 GB; one unit per fresh process (`--drive`), each unit written atomically on completion, so an interrupted run
  resumes at the next pending unit; no automatic retry of a failed unit beyond the one retry `--retry-errors` gives.
- Cost rule: unit 982 seed 1 runs first, alone, as the timing unit (frozen wall 81.9 s). Projected total = (measured / 81.9 s) x
  the frozen a13 wall total of the 12 units (22,812 s = 6.34 h; runs/C02-main/results/*__a13.json wall_s). If the projection
  exceeds 4.0 GPU-h, stop and ask the owner before any further unit.
- Cost fallback, fixed now: if the owner approves less than the full set, units run in this order of whole tables, all three
  seeds each: 982, 196, 46929, 46950 (cheapest frozen cost first; the order does not depend on any outcome). A table not run is
  listed "not run (cost)" and leaves the denominator n; a partial table (fewer than 3 seeds) is not evaluable under the H1 rule.
- Failure: a unit that fails twice (error, OOM, driver reset) leaves its table not evaluable, listed by id with the error; no
  third attempt without the owner.

## Part 2: the analysis (CPU)
Script analysis/revamp/main/analyze_am17.py with tests in analysis/revamp/main/tests/test_am17.py. It imports from
analyze_am16.py and analyze_main.py (table_vpr, load_rows, price, hodges_lehmann, hl_interval) and re-implements none of them.

Rows: A13 family (A13, A13r_pava, A13r_sort, A13r_a15; metrics vpr, vpr_mass, excl_share, flat_share, loss) from
- runs/C02-am17/results/<t>__s<seed>__a13.json for t in {196, 982, 46929, 46950};
- runs/C02-main/results/<t>__s<seed>__a13.json for the 10 AM-16 tables (the same 30 files AM-16 read).
The pre-correction a13 files of the four tables in runs/C02-main are never read by the estimands.
A1 rows for self-check (a): from runs/C02-am11-overlay/results (frozen rows with the AM-11 units replaced; identical to
runs/C02-main on the 10 AM-16 tables, and the post-correction A1 rows on 196, 982, 46929, 46950), loaded with
analyze_main.load_rows.

Table set (fixed now): tier A, all 14: 1050, 1068, 1480, 1510, 44972, 1590, 42192, 46919, 46932, UCI-304, 196, 982, 46929,
46950. Evaluable = table_vpr gives a value for the arm (AM-16 fix 2 rule); not evaluable or not run tables are listed by id.

## Self-checks (run first; stop on failure; no estimand is printed if one fails)
(a) A1 per-table VPR recomputed by table_vpr equals the signed H1 value in runs/C02-fig-h1-per-table/per_table.csv
    (model == TabPFN-3.5, column rate) to 5e-7 on every table of the set that has a signed value (13); allowlist UCI-304 only.
(b) Row counts: for each AM-17 table, A13 vpr rows for 3 seeds x the documented features of that table's A1 rows.
(c) md5 of every a13 json read written to the run dir; the 30 C02-main files must equal runs/C02-am16/am16.json input_md5.
(d) Provenance of the rerun: every runs/C02-am17 a13 unit has device cuda, item a13, and flat_floor_used equal to
    runs/C02-am11/floors/<t>.json floor_abs_p99; the run_meta code hashes equal the freeze-chain hashes.
(e) Reproduction: on the 10 AM-16 tables, per-table A13 VPR equals runs/C02-am16/am16.json per_table A13 to 1e-12.

## Estimands (descriptive; no p-value, no test; same definitions as AM-16 / D0051, now on up to 14 tables)
G-1: per-table V13 = table_vpr(A13); k = #(V13 > 0.05) of the n evaluable tables; Hodges-Lehmann median over tables with the
     exact 95 % interval (stats_exact.hl_interval).
G-2: per-table d = V13 - V1 on the evaluable tables that have a signed H1 value (n2 <= 13); a = #(d > 0), b = #(d < 0), ties
     (|d| <= 1e-12); median d. No interval, no test.
G-3: residual VPR for A13r_pava, A13r_sort, A13r_a15: per arm median over tables and count of tables at or below 0.05.
G-4: repair price per arm, endpoints.py:82 on seed-mean losses against A13; per arm median over tables; NaN loss -> table not
     evaluable for G-4 only.
G-5 (AM-17 only, descriptive): G-1 restricted to the four rerun tables (j of m above 0.05, per-table V13), and per table the
     pre-correction V13 (table_vpr on the runs/C02-main a13 rows of that table) beside the corrected value, labelled
     "pre-correction, superseded", to show what the neighbour correction changed. Not pooled with anything.
Per-table values of G-1..G-5 go to the supplement (Tables S9-S11 grow to 14 rows); the main figure fig:am16 shows the 14 paired
dots (TabPFN-3.5, TabICLv2), 0.05 line, no interval; UCI-304 has no TabPFN-3.5 dot, as in AM-16.

## Readings (written now; the text uses the one the numbers select; both directions)
G-1 on the 14-table set, r = k / n (same bands as AM-16):
- r >= 0.8: "Exploratory: TabICLv2 also exceeds the 0.05 anchor on k of n tier-A tables, so the violation is not specific to
  TabPFN-3.5."
- 0.5 <= r < 0.8: "Exploratory: TabICLv2 exceeds the anchor on k of n tier-A tables; the level of violation varies by model."
  If AM-16 was in the r >= 0.8 band and AM-17 falls here, the text says so: "Adding the four rerun tables moves TabICLv2 from
  9 of 10 to k of n; the 10-table statement does not carry over to the full tier-A set."
- r < 0.5: "Exploratory: TabICLv2 exceeds the anchor on only k of n tables; the level of violation is model-dependent and the
  confirmatory finding stays limited to TabPFN-3.5."
G-5: "On the four tables rerun with the corrected neighbour set, TabICLv2 exceeds the anchor on j of m." If j < m, name the
  tables at or below 0.05; if a pre-correction value lies on the other side of 0.05 from the corrected one, name that table.
G-2: "TabICLv2's rate is above TabPFN-3.5's on a and below it on b of the n2 tables"; no claim of a difference in either
  direction, whatever a and b are.
G-3/G-4: medians and counts; "the repairs that remove violations from TabPFN-3.5 do the same for TabICLv2" only for an arm whose
  every evaluable table has residual VPR <= 0.05; otherwise name the tables where it does not.
Every sentence carries "exploratory"; none uses confirm, significant, generalise, prove. H1, H1c, H2b and their numbers are not
touched; TabPFN-3.5 remains the only confirmatory foundation model. If the 14-table reading band differs from AM-16's, the
paper reports the 14-table value as the AM-17 result and keeps the 10-table AM-16 value beside it; it does not choose between
them.

## Disclosure (goes into C02_POST_FREEZE_RECORD.md and the paper)
Outcomes partly seen: (i) AM-16 on the 10 other tables is signed and known (G-1 9 of 10, G-2 3 above and 6 below on 9), so 10 of
the 14 per-table values are known before AM-17; (ii) the pre-correction A13 rows of the four tables exist in runs/C02-main, and
the E5 context-size summary in secondary.json and the S32 ml-expert read-out may have included them; (iii) the corrected A13
values on the four tables do not exist before this run. The table set, estimands, readings and cost fallback above were fixed
before any AM-17 unit ran. AM-17 is a descriptive extension, not a test.

## Output
runs/C02-am17/: GPU results (Part 1); am17.json (per-table G-1..G-5, self-check results, input md5, not-evaluable and not-run
lists), AM17.md (one screen with the selected readings), am17_figure.csv (table, tabpfn35_vpr, tabicl_v2_vpr; 14 rows).
Then statistician sign-off (sonnet) before any text; then writer; PG10 re-vote; re-gate.

# AM-16 analysis plan: violation audit of a second foundation model, TabICLv2 (PRP4-S32 controller, 2026-12-09)

Status: exploratory, post-freeze, OUTCOMES PARTLY SEEN (see "Disclosure"). Decision D0051. Binding once hashed with
`tools/freeze_c02.py --amend AM16` and gate-audited; any change after the run is a disclosed deviation row.

## Why
PG10 deciders: "only one foundation model is confirmatory" (PG10_COMBINED_S31.md; GATE_PUBLISHABILITY_C02_S31.md s6 PG5).
The frozen main run already holds TabICLv2 (arm A13, roster.py l.23, n_estimators = 8) and its repaired arms (A13r) on the
tier-A tables, used only inside the repair contrast; the paper states no TabICLv2 violation rate (results.tex l.208).
AM-16 reports that rate with the H1 aggregation rule. No model is fitted, nothing runs on the GPU, nothing confirmatory changes.

## Data (stored, frozen; read only)
runs/C02-main/results/<table>__s<seed>__a13.json, seeds 0, 1, 2: rows with arm in {A13, A13r_pava, A13r_sort, A13r_a15},
metric in {vpr, vpr_mass, excl_share, flat_share, loss}. A1 (TabPFN-3.5) per-table VPR: the values the signed H1 result uses
(same source as the H1 numbers in paper/c02_kbs/SOURCES.md), on the AM-16 table set.

## Table set (fixed now, before any AM-16 quantity is computed)
Tier A (main_config.json tier_a) minus 196, 982, 46929, 46950. Reason: arm a13 was not rerun after the AM-11 neighbour
correction (research/revamp/design/AM11_PROPOSAL.md l.94), so its rows on these four tables use the pre-correction neighbour
set. AM-16 set (10): 1050, 1068, 1480, 1510, 44972, 1590, 42192, 46919, 46932, UCI-304. A table whose A13 VPR is undefined
under the H1 rule (missing seed or feature) is "not evaluable", listed by id, and leaves the denominator n.

## Aggregation (identical to H1)
analysis/revamp/main/analyze_main.py `table_vpr` (l.45): pool folds, mean over seeds per feature, median over documented
features. The script imports that function; it does not re-implement it.

## Self-check (run first; stop on failure)
(a) A1 per-table VPR recomputed by the script (table_vpr on the A1 rows) equals the signed H1 per-table value in
runs/C02-fig-h1-per-table/per_table.csv (model == TabPFN-3.5, column rate, 6 decimals) to 5e-7 on every AM-16 table that has a
signed H1 value. A table absent from either side fails the check unless it is on the allowlist: UCI-304 (no signed H1 value; A1
seeds 0 and 1 missing). The allowlist is part of this plan and of the hashed script.
(b) Row counts: 3 seeds x documented features per table for A13, as in the A1 rows of the same table.
(c) md5 of every a13 json read is written to the run directory.

## Estimands (descriptive; no p-value, no test)
G-1: per-table V13 = table_vpr(A13). Count k of evaluable tables with V13 > 0.05 (the H1 anchor) out of n; Hodges-Lehmann
median over tables with the exact 95 % interval from analysis/revamp/main/stats_exact.py (the function H1's descriptive
interval uses).
G-2: per-table d = V13 - V1 on the AM-16 tables that also have a signed H1 value (9: UCI-304 has none; G-1 and G-3 use up to
10, so n differs between G-1 and G-2 and both are printed). Report a = #(d > 0), b = #(d < 0), ties (|d| <= 1e-12), and the median d.
No interval, no test (red-team R2: another grid-dependent inference on about 10 tables is not warranted).
G-3: residual VPR after repair: table_vpr for A13r_pava, A13r_sort, A13r_a15; per arm the median over tables and the count of
tables at or below 0.05.
G-4: repair price for TabICLv2: endpoints.py:82 (loss(repaired) / loss(base) - 1) applied to seed-mean losses (ratio of means),
to A13r_pava against A13, A13r_sort against A13 and A13r_a15 against A13; per arm the median over tables. A NaN loss makes the
table not evaluable for G-4 only.
Per-table values of G-1 to G-4 go to the supplement; G-1 and G-2 to one main figure (TabPFN-3.5 and TabICLv2 per-table VPR,
paired dots, 0.05 line, no interval).

## Readings (written now; the text uses the one the numbers select)
G-1, with r = k / n:
- r >= 0.8: "Exploratory: a second foundation model, TabICLv2, also exceeds the 0.05 anchor on k of n tables, so the
  violation is not specific to TabPFN-3.5."
- 0.5 <= r < 0.8: "Exploratory: TabICLv2 exceeds the anchor on k of n tables; the level of violation varies by model."
- r < 0.5: "Exploratory: TabICLv2 exceeds the anchor on only k of n tables; the level of violation is model-dependent and the
  confirmatory finding stays limited to TabPFN-3.5."
G-2: "TabICLv2's rate is above TabPFN-3.5's on a and below it on b of the n2 tables" (n2 = G-2 count) and no claim of a difference either way.
G-3/G-4: state medians and counts; "the repairs that remove violations from TabPFN-3.5 do the same for TabICLv2" only if every
evaluable table has residual VPR <= 0.05 for that arm; otherwise name the tables where they do not.
Every sentence carries "exploratory"; none uses confirm, significant, generalise, prove. H1, H1c, H2b and their numbers are
not touched; TabPFN-3.5 remains the only confirmatory foundation model.

## Disclosure (goes into C02_POST_FREEZE_RECORD.md and the paper)
Outcomes partly seen: (i) the A13 rows exist since the frozen main run and enter the repair contrast; (ii) the E5 context-size
summary in secondary.json holds a full-size median TabICLv2 VPR over tier-A tables; (iii) on 2026-12-09, before this plan, the
S32 ml-expert reported an unaudited read-out of A13 VPR to the controller (rate above 0.05 on most evaluable tables). The table
set, estimands and readings above were fixed after (iii). AM-16 is therefore a descriptive extension, not a test.

## Output
runs/C02-am16/: am16.json (per-table G-1..G-4, self-check results, md5 of inputs, not-evaluable list), AM16.md (one screen),
fig data CSV for the figure. Script: analysis/revamp/main/analyze_am16.py with tests in analysis/revamp/main/tests/.
Then statistician sign-off before any text.

## Pre-run fix 1 (2026-12-09, freeze audit GATE_AM16_FREEZE_S32.md = FAIL, no AM-16 quantity computed)
Self-check (a) now reads the signed per-table H1 file (fix 1-2); G-2 table count stated (fix 5); price pinned to endpoints.py:82
(fix 6). Script and tests fixed by Codex (fixes 1-4, 7). Re-frozen as AM16 (second hash set) and re-audited before the run.

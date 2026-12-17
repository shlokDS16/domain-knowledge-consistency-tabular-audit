# D0030 report (PRP4-S23-lab, 2026-12-01)
Task: density-rule sensitivity (ii), reading B beside A (decision D0030). CPU only, no refit, nothing committed, frozen tree and runs/C02-main untouched.

## Files changed (staged)
md5 before -> after
- am11_sens.py 5e6591b232d0a58ce33f2a1029195f42 -> 80df3cef6fe8ad5178dc813341c3665f (docstring note; imports; new curve_vpr_density_b)
- am11_density_pass.py 51fbf93644f35b6e91afe8090dacfc4e -> 3651f1a3429145a567cf932613f15bd7 (pooled reading arg; density_unit rows_b arg; rows_b collection, density_rows.json / density_table_vpr.json / meta)
- tests/test_am11_s22_marg_density.py fadd31ed0b3c507fe504bad95b2c6b87 -> cea9928767c698c041ebba3f1a8f9451 (5 tests appended)
- AM11_PROPOSAL.md: section 11 appended. New dir scratch_density/p196_B and p196_preB (copy of the earlier p196 output). No new source file; AM11*.diff not regenerated (they cover only engine, models, executors, roster, analyze_main, none changed).

## Commands (project root, env LOKY_MAX_CPU_COUNT=4 CUDA_VISIBLE_DEVICES empty)
- `"C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe" -m pytest research/revamp/design/am11_staging/tests -q -p no:cacheprovider` -> 44 passed (39 + 5), 46.6 s. Free RAM was 4.77 GB at the first check and 3.93 GB at the full run start (slightly under the 4 GB rule); no other pytest was running.
- `... am11_density_pass.py --runs runs/C02-main --out research/revamp/design/am11_staging/scratch_density/p196_B --tables 196 --seeds 0 --root .` -> units=2, selfcheck_mismatches=0.
- Mutation: `pv = ms[:-1] & ms[1:]` replaced by all-True; 3 of the 5 new tests failed; restored (md5 above checked).

## Checks on real data
A rows: json.dumps of the A rows of the new file equals the earlier density_rows.json byte for byte; A keys of density_table_vpr.json equal; B rows (12) and keys A1_dens_B, A3_dens_B present. Pairs: A1 12263 (A) and 12263 (B); A3 12258 (A) and 12258 (B).
Golden values for A (test _GOLD_A) were computed before the edit; the pre-edit md5 are above.

## Definition choices of B to be ratified (stated, not tested against the plan)
Row range and flat floor on kept points (same as A); row exclusion when fewer than 5 B-pairs; dedup keeps the first of equal x on the full grid and its mask decides (equal x have equal probe points, hence equal mask, so no practical difference).

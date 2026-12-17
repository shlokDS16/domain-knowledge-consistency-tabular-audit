# F30 README test (S36), CPU only, no network, nothing committed, no ledger write

Scratch: C:/Users/Shlok/AppData/Local/Temp/claude/s/874479787052/scratchpad/clean (study code) and .../scratchpad/mono (monoaudit).

## Key finding
artifact/monotone-audit/README.md documents only the `monoaudit` package. It does NOT contain the three rerun commands that repro.tex l.22-29
describes (hash verification, driver, analysis). Those belong to the C02 study code and do not exist in any released README. The commands
below were taken from the scripts' own docstrings/argparse and tested in a clean copy. A study-archive README must be written (not done here).

## Commands for the paper (one line each; run from the repository root, venv with requirements.lock)
1. `python -I tools/freeze_c02.py --verify`
2. `python -I analysis/revamp/main/run_main.py --out runs/C02-main --after-freeze --drive` (add `--device cuda --tfm-device cuda` only for foundation-model arms; tested here with `--one-item`/`--dry-run`, never `--drive`)
3. `python -I analysis/revamp/main/analyze_main.py --run runs/C02-main` (then `python -I analysis/revamp/main/analyze_am17.py --out runs/C02-am17` for the AM-17 table; figures come from `paper/c02_kbs/make_*_tables.py` and `make_s34_figures.py`, not from these two scripts)

## Results
1. Hash verification. Project tree: `471 files, 0 mismatch(es)` PASS. Clean copy of code only (analysis/revamp/main, 2 topic files, decisions lists): all 22 analysis/ files and topic files match; 11 mismatches only for research/revamp/design/*.md and am15_staging files listed in the AM15-AM17 lists but not copied; C02_FREEZE_C3a.md5 belongs to the separate C-3 study (it lists ~390 runs/C3-* files) and makes `--verify` report 402 mismatches if left in. With the design files copied: `80 files, 0 mismatch(es)` (C3a list removed). PASS with caveats: an archive must include the design files named in the lists, and must drop C02_FREEZE_C3a.md5. CHECKPOINTS.sha256 lists absolute paths on this laptop (tabpfn, TabICL checkpoints); not verified by this command, so not portable.
2. Driver. `run_main.py --out runs/C02-main --dry-run` printed the 463-unit plan, device=cpu, rc=0 PASS. It does not show pending units (it lists the whole plan). `--after-freeze --one-item` on the copied finished run exited rc=1 before any unit: "refusing a confirmatory run: environment differs from requirements.lock: tabpfn 9.2.0 vs 10.0.0; torch 2.11.0+cu128 vs +cu130; catboost, interpret not installed". The environment guard works; the project .venv is not the locked environment, so a no-pending-unit check could not be completed. PARTIAL. Note `--tfm-device` defaults to cuda.
3. Analysis. `analyze_main.py --run runs/C02-main` (copy): rc=0. Re-written analysis.json differs from the stored one in 2 values (primary seed-0 median VPR 0.3317 vs stored 0.2962; random_state SD 0.0273 vs 0.0291). Cause: the stored file is from 2026-11-24, analyze_main.py was amended in AM-11 (2026-12-01); the new numbers equal runs/C02-am11-overlay/ANALYSIS.md. PASS (stored runs/C02-main/ANALYSIS.md is stale; paper must cite the AM-11 value). `analyze_am17.py --out runs/C02-am17`: rc=0 after supplying its undeclared inputs (runs/C02-am11 floors and run_meta*, runs/C02-am11-overlay, runs/C02-fig-h1-per-table, the design docs for its internal freeze check); AM17.md and am17_figure.csv byte-identical, am17.json equal as parsed JSON (key order differs). PASS. Figures (pdf/png) were not regenerated.
4. monoaudit README: `python example.py` runs (CPU); pytest 12 passed, 1 failed in standalone copy (golden test needs ../../analysis/revamp/main/endpoints.py). `python -I` ignores PYTHONPATH, so `pip install .` is required first (not run: needs network for build isolation).

## Fix made
artifact/monotone-audit/README.md: Tests sentence now states the golden test needs the study repository and the -I/pip note (backup README.md.bak_S36). No other file touched.

## Controller follow-up (PRP4-S36, 2026-12-11)
- The paper's values come from the AM-11 overlay, not from runs/C02-main: the supplement cites random_state SD 0.0278 and seed-0
  median 0.3317 from runs/C02-am11-overlay/ANALYSIS.md. The agent's 0.0273 is analyze_main.py run on C02-main (uncorrected units), not
  the overlay; its "equals the overlay" holds for the median only.
- Check: am11_overlay.py --frozen runs/C02-main --am11 runs/C02-am11 --out <scratch>/runs/ov (88 units replaced, 84 added), then
  .venv python -I analyze_main.py --run <scratch>/runs/ov: ANALYSIS.md lines 3-40 identical to runs/C02-am11-overlay/ANALYSIS.md
  (random_state SD 0.0278, seed-0 median 0.3317, H1 HL 0.3420). PASS.
- Study README written: REPRODUCE.md (project root). repro.tex \todo replaced by the commands.

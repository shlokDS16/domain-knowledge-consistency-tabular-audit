# Reproducing the C02 study (feature-direction audit of tabular learners)

Run every command from the repository root, in a Python 3.14 environment built from `requirements.lock`
(`python -m venv .venv`, then `.venv/Scripts/python -m pip install -r requirements.lock`; on Linux or macOS use `.venv/bin/python`).
`python` below means that environment's interpreter. Every script is run with `-I`. The driver refuses a confirmatory run
when the installed packages differ from `requirements.lock`.

## 1. Verify the frozen inputs and code
    python -I tools/freeze_c02.py --verify
Expected: every hashed file matches (`0 mismatch(es)`). The check covers the code, the plan, and the decision and
amendment documents (research/revamp/design and research/revamp/decisions), so a copy without those documents reports
them as mismatches.

## 2. Run the work plan (fresh process per unit, resumable)
    python -I analysis/revamp/main/run_main.py --out runs/C02-main --after-freeze --drive
The foundation-model arms run only with an explicit device: add `--device cuda --tfm-device cuda`. A lock file lets one
process use the GPU at a time. `--dry-run` prints the plan without running anything. Interrupted runs resume where they
stopped.

The paper's confirmatory numbers come from the frozen run corrected by amendment AM-11 (missing-value handling in the
neighbour search). The AM-11 units are rerun into their own directory with the commands of
`research/revamp/design/AM11_PROPOSAL.md` (blocks C1 to C4 and N1 to N6), for example:

    python -I analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cuda --tfm-device cuda --drive --tables 196,46929,46950,982,38,46920,46940 --items jitter,tfm_grid
    python -I analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cpu --drive --tables 196,46929,46950,982,38,46920,46940 --items gbdt_lgb,baselines

Then the overlay, which reads both directories and writes a third, replacing every AM-11 unit:

    python -I analysis/revamp/main/am11_overlay.py --frozen runs/C02-main --am11 runs/C02-am11 --out runs/C02-am11-overlay

## 3. Analyse
    python -I analysis/revamp/main/analyze_main.py --run runs/C02-am11-overlay
This writes `analysis.json` and `ANALYSIS.md` into the overlay: the table-level estimates, Holm-adjusted tests and verdict
words. Run on `runs/C02-main` instead, it gives the frozen (pre-AM-11) result, which the paper reports beside the corrected one.
The AM-17 table: `python -I analysis/revamp/main/analyze_am17.py --out runs/C02-am17`. It reads `runs/C02-am11` (floors and
`run_meta_*.json`), `runs/C02-am11-overlay` and `runs/C02-fig-h1-per-table`. The tables and figures of the manuscript are built by
`paper/c02_kbs/make_*_tables.py` and `paper/c02_kbs/make_s34_figures.py`.

Check (2026-12-11, CPU): rebuilding the overlay from the stored `runs/C02-main` and `runs/C02-am11` and running step 3 on it
reproduced `runs/C02-am11-overlay/ANALYSIS.md` exactly (`runs/F30_README_TEST.md`).

## Audit package
`artifact/monotone-audit/` holds the separate CPU-only `monoaudit` package and its own README.

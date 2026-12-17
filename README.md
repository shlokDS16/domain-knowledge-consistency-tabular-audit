# Domain-knowledge consistency of tabular learners: code and results

Code, frozen plan, hash lists, sign file, run logs and unit-level result files for the paper
**Domain-knowledge consistency of tabular learners: a pre-registered audit of documented feature directions and post-hoc monotone repairs**
by Shlok Kumar Goenka and Ganesh Khekare (School of Computer Science and Engineering, VIT Vellore).

The study audits 31 public tables for violations of documented feature directions (the violation pair rate) across boosted trees, tabular foundation models, monotone networks and post-hoc repairs, under a plan frozen before any held-out table was opened.

## Verify and rerun (from REPRODUCE.md)

Use Python 3.14 and the pinned environment (`python -m venv .venv`, then `.venv/Scripts/python -m pip install -r requirements.lock`; `.venv/bin/python` on Linux or macOS). Run from the repository root.

    python -I tools/freeze_c02.py --verify
    python -I analysis/revamp/main/run_main.py --out runs/C02-main --after-freeze --drive
    python -I analysis/revamp/main/analyze_main.py --run runs/C02-am11-overlay

The foundation-model arms need `--device cuda --tfm-device cuda`. The corrected result (amendment AM-11) is the analysis of the overlay directory; `REPRODUCE.md` has the exact commands, and `artifact/monotone-audit/` holds the separate CPU-only `monoaudit` package.

## What is here

| Path | Content |
|---|---|
| `analysis/revamp/` | study code, unit tests, C3 code |
| `tools/` | `freeze_c02.py` (hash verification), `ledger.py` |
| `research/revamp/decisions/` | freeze and amendment hash lists, post-freeze record |
| `research/revamp/design/` | plan and amendment documents |
| `research/revamp/c3/`, `research/revamp/topic/` | C3 commitment, receipts, sign files, validator outputs |
| `runs/` | result files and logs of the runs the paper cites |
| `data/` | per-table cards, fetch registries with checksums, OpenML metadata |

## What is deliberately not included

- **No row of any table and no file with feature values.** Each table is fetched from its source at run time and checked against the checksums in `data/manifest.jsonl`: 30 tables from OpenML and BlogFeedback from the UCI repository.
- **Stored curve arrays and label files** (`*.curves.npz`, `labels/*.npz`) hold probe feature values and are left out. Consequence: `analyze_main.py` run on the stored directories reproduces `ANALYSIS.md` of the overlay except two sensitivity lines (the tolerance 1e-2 lines of H1 and H1c), which are recomputed from curves after a rerun.
- **Raw data, model weights and checkpoints**, source PDFs and page copies of other authors, agent and session logs.
- **Restricted upstream terms.** Give Me Some Credit (46929), COMPAS (42192) and HELOC (46932) are released in aggregate form only (violation rates per feature and arm, no row-level or split-level files).
- `--verify` on this copy reports 55 mismatches, all of them files that are not included (52 raw data files, one session ledger snapshot, two canary transcripts); the other hashed files match.

## Licence

Code: MIT (`LICENSE`). Data sets remain under the terms of their sources.

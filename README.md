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
| `research/revamp/audits/` | the ten independent gate reviews of the AM-19 amendments that are on a hash list |
| `third_party/LimiX/` | two LimiX-2 configuration files (hashed) and the StableAI licence text; no weights, no code |
| `paper/c02_kbs/` | manuscript sources (`main.tex` without the author e-mail lines, `supplement.tex`, sections, bibliography), the figures they include, the table and figure scripts, `supplement.pdf` |

## Second foundation model (amendment AM-19)

The amendment adds LimiX-2 as a second confirmatory foundation model (arm A25, test H1x). It was registered after the TabPFN-3.5 and TabICLv2 outcomes were known and before any LimiX-2 unit ran. The driver is `analysis/revamp/main/am19_run.py` (adapter `am19_limix.py`, report `am19_report.py`, tests `tests/test_am19.py`); the unit results are in `runs/C02-am19/`, the frozen analysis output in `runs/C02-am19-analysis/` (`H1X.md`, `h1x.json`), and the neighbour-count check of amendment AM-18 in `runs/C02-am18-pg4/` and `runs/C02-am18-pg4-analysis/`. `analysis/revamp/main/LIMIX2_PIN.json` records the Hugging Face commit and SHA-256 of the checkpoint, the licence digest and the interpreter pins.

**Built with StableAI LimiX.** The LimiX-2 checkpoint is used under the StableAI LimiX Non-Commercial License. It is not part of this repository and is not redistributed: obtain it from the publisher under that licence and check it against the SHA-256 in `LIMIX2_PIN.json`. Only two small configuration files and the licence text of the LimiX repository are copied here, because the amendment's hash list names them.

## What is deliberately not included

- **No row of any table and no file with feature values.** Each table is fetched from its source at run time and checked against the checksums in `data/manifest.jsonl`: 30 tables from OpenML and BlogFeedback from the UCI repository.
- **Stored curve arrays and label files** (`*.curves.npz`, `labels/*.npz`) hold probe feature values and are left out. Consequence: `analyze_main.py` run on the stored directories reproduces `ANALYSIS.md` of the overlay except two sensitivity lines (the tolerance 1e-2 lines of H1 and H1c), which are recomputed from curves after a rerun.
- **Raw data, model weights and checkpoints** (including the LimiX-2 checkpoint and any Hugging Face cache), source PDFs and page copies of other authors, agent and session logs.
- **`main.pdf`** and the author e-mail lines of `main.tex`, so that no personal address is published here. The manuscript text is in `paper/c02_kbs/sections/` and `supplement.pdf`.
- **Restricted upstream terms.** Give Me Some Credit (46929), COMPAS (42192) and HELOC (46932) are released in aggregate form only (violation rates per feature and arm, no row-level or split-level files).
- `--verify` on this copy reports `495 files, 55 mismatch(es)`, all of them files that are not included (52 raw data files, one session ledger snapshot, two canary transcripts); the other 440 hashed files match. Line endings: git stores the text files with LF, so a checkout that keeps LF (Linux, macOS, or `core.autocrlf=false`) reports 87 further mismatches; they are line-ending differences only (the content is identical after converting CRLF to LF). The 55-mismatch figure is for a byte-exact copy.

## Licence

Code: MIT (`LICENSE`). Data sets remain under the terms of their sources.

**Export notes (2026-12-21).** `analysis/revamp/main/LIMIX2_PIN.json` in this repository is a cleaned copy: local paths, the interpreter path and the full pip freeze were removed and only the pins the code reads plus the direct dependencies remain. Its new hash is recorded in `research/revamp/decisions/C02_FREEZE_AM19x.md5` (export-only amendment; it supersedes the AM19 hash for this one file; the original is in the project tree). `.gitattributes` keeps the original line endings of the hash-controlled files so that `freeze_c02.py --verify` reproduces the hashes in a fresh checkout; the 55 files reported MISSING are not part of this repository by design (raw data, checkpoint, curve arrays).

# Fixes after the read-only Codex review (research/revamp/audits/TOOL_REVIEW_CODEX_S33.md), PRP4-S33, 2026-12-09
Backups: monoaudit/api.py.bak_S33, README.md.bak_S33, tests/test_monoaudit.py.bak_S33.
- F1 (major): `audit(..., jitter_floor=None)` and `_vpr(..., floor=None)` implement the Methods flat-row rule (range below 100 x
  floor -> excluded) when the caller supplies the floor; settings record it and the distance used. Gower/categorical term NOT
  implemented: README "Scope and differences" states Euclidean on standardised numeric columns and that the tool reproduces the
  study's VPR on stored curves, not the full pipeline. Paper repro.tex "Audit package" to be narrowed accordingly.
- F2 (major): tests added: decreasing direction with ties; flat-row exclusion; fold-pool-then-seed-mean aggregation with unequal
  pair counts (distinguishes fold-mean and all-pooled); public `repair()` for sort, both signs, black-box re-audit = 0; PAVA
  wrapper equals the A2 definition (isotonic fit on each row's grid read at its own value), both signs; bad direction rejected.
- Finding while testing: PAVA through the wrapper, re-audited as a black box, is NOT 0 (VPR 0.53 on a wavy toy model): the A2
  own-value read-off is monotone on each row's grid only. This matches the paper (discussion: "removes the violation on the probe
  grid by construction"; results: off-grid residual joint-dominance rate reported). README states it.
- F3 (minor): README example line count 14; stray control character before `aggregate_reports` and missing backtick fixed;
  "5-95%" mis-encoded dash fixed.
- F4 (minor): `RepairedPredictor` validates directions (+1/-1).
Result: `python -m pytest -q` 13 passed (was 5).

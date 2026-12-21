# GATE AM-19e cap move (2026-12-21 00:00 to 2026-12-21 12:00 IST) - verdict PASS

Auditor: gate-auditor, 2026-12-20. Evidence: diff AM19e.diff (scratchpad/am19d), analysis/revamp/main/am19_run.py lines 59-60, 224-233, 711-730; tests/test_am19.py 905-911; research/revamp/decisions/OWNER_DELEGATION_2026-12-20.md. Result JSONs and curves not opened, as instructed.

## Criteria
1. Diff scope: met. Three hunks only: HARD_STOP_CAP constant (line 60) plus its comment, the refusal message (line 721), and the two date strings in test_n2_n3_refusals (906-908). No change to analysis, bands, estimand, unit order, seeds, cost rule, GPU budget (CLI only, 48 GPU h) or release condition. DEFAULT_HARD_STOP stays 2026-12-19 19:30 (line 59).
2. Test still brackets the cap: met. Refusal for 2026-12-21 12:01 (one minute above), acceptance for 2026-12-21 11:59 (one minute below); the message regex matches the new text. The line-911 check (HH:MM 19:30 with --dry-run) is unaffected because dry-run returns before the "passed" check.
3. Authority: met. OWNER_DELEGATION_2026-12-20.md (items 1-4, addendum) gives the controller the decisions and wants the GPU work finished. Tracked as a cap extension of a CLI-bound limit, same class as AM-19d.
4. The two failing tests: accepted, clock dependence only. parse_hard_stop (228-233) resolves an HH:MM string onto the date of DEFAULT_HARD_STOP (2026-12-19). main() at 729-730 refuses when now_ist() > hard_stop, which is a non-dry-run path. The tests at test_am19.py 672/678 and 927/932 pass "19:00" or "19:30" without --dry-run, so with the real date at 2026-12-20 they correctly hit "refused: hard stop ... passed". That is the intended guard working, not a logic fault. It does not touch the cap comparison at line 720.

## Non-blocking notes
- The real launch must pass a full-date --hard-stop (for example "2026-12-21 11:30"). An HH:MM value resolves to 12-19 and is refused.
- Optional later, outside this gate: make those two tests clock-independent (monkeypatch now_ist or use full-date strings). Not required for the run.
- The 12-hour cap leaves margin over the 00:02:53 projection of table 46929; the cap is a bound, not a target.

No blocker found. PASS.

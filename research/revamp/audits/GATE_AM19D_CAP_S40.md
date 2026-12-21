# GATE AM-19d (hard-stop cap) audit, S40, 2026-12-19

Auditor: gate-auditor (read-only; no result or curve file opened; no file edited except this report).
Evidence: diff `C:/Users/Shlok/AppData/Local/Temp/claude/s/577401554709/scratchpad/am19d/AM19d.diff`; current working-tree `analysis/revamp/main/am19_run.py` and `analysis/revamp/main/tests/test_am19.py`; plan `research/revamp/design/AM19_SECOND_MODEL_PROPOSAL.md` (8.5, 8.13, 10.2).
The diff's context lines match the working tree (am19_run.py 57-60, 716-721; test_am19.py 903-912). The diff has not been applied yet.

## Verdict: PASS (guard-only), with two procedural conditions that are not code blockers

| # | Criterion | Result | Evidence |
|---|---|---|---|
| 1 | Diff touches only the cap constant, its use, the refusal message and one test | met | Hunks: add `HARD_STOP_CAP` (after line 59); line 719 comparison and line 720 message; test lines 906-909 (+ one accept assertion). No other line changes. Nothing in the diff touches planning, estimands, decision rules, unit order, seeds, cost rule (MARGIN, MAX_GPU_H, plan_fit), budget, `release_conditions` or `require_release`. |
| 2 | `DEFAULT_HARD_STOP` stays the default and the HH:MM date base | met | Line 59 unchanged; `parse_hard_stop` (231) and `--hard-stop` default (677) both still read `DEFAULT_HARD_STOP`. `--hard-stop 19:30` / no flag still gives 2026-12-19 19:30. Existing assertions at test lines 277-279, 735, 912, 928, 933 stay valid. |
| 3 | Every gate uses the passed `--hard-stop` | met | `hard_stop = parse_hard_stop(a.hard_stop)` (718) feeds the late-launch refusal (728), the drive loop (736), `make_gate` (817: hard-stop check at 570, per-unit fit at 582, jitter at 587, `plan_fit` at 590), `timing_report` (767, 825) and run_meta (784). No gate reads `DEFAULT_HARD_STOP` or the new cap. The drive loop passes argv, including `--hard-stop`, to the `--one-item` child (733), so the cap check and the gates see the same value on every item. A relaunch with `--hard-stop "2026-12-20 23:00"` is accepted and enforced at 12-20 23:00. One without the flag still stops at 12-19 19:30. |
| 4 | New test is correct; nothing else asserts the old cap | met | Grep over `analysis/revamp` for `later than the registered`, `2026-12-19 19:30`, `DEFAULT_HARD_STOP`: only test lines 906 and 908 (both rewritten by the diff) plus the driver. New regex `later than the registered 2026-12-21 00:00` matches the new message; `2026-12-21 00:01` exceeds the cap; `2026-12-20 23:59` passes the cap check and takes the same dry-run path as the existing line 912 assertion (returns 0). The old second case (`2026-12-20 01:00` refused) is correctly dropped, since it is now valid. I did not execute the test (running it would need the diff applied); the controller must run `pytest analysis/revamp/main/tests/test_am19.py` after applying. |
| 5 | Run cannot start while DRR holds the GPU | met | `require_release` (774, first launch only) and `release_conditions` (309-339) are untouched: drr-night1 ended and not alive (or AM-19b `--drr-free-confirmed`), GPU_LOCK holder none or own, no compute process. The per-unit `D18.check_cuda` guard (804) with foreign-VRAM and utilisation limits is untouched. `runs/C02-am19` has no completed unit per the S40 commit, so the first-launch check still applies. The cap only raises the longest allowed stop; it starts nothing. |

## Conditions (procedural, not code defects)

1. Freeze: `am19_run.py` and `test_am19.py` are hash-controlled (`C02_FREEZE_AM19.md5`, `..._AM19b.md5`; AM19c lists `test_am19.py`). After applying the diff, `tools/freeze_c02.py --amend AM19d --add --files ... --reason ...` and `--verify` must run before the first unit. Otherwise `--verify` fails and `driver_md5` in run_meta will not match the freeze.
2. Record the owner waiver (Shlok, chat 2026-12-19) in `research/revamp/decisions/C02_POST_FREEZE_RECORD.md`. Plan 8.5, 8.13 and 10.2 still say 19:30 IST ("every PRP4 GPU process exits by 19:30 IST on 2026-12-19"). The amendment must state that it supersedes those sentences, and that DRR-S23 has agreed to the changed handover in writing (the release conditions still require its confirmation if drr-night1 did not end ok).

## Non-blocking notes

- The relaunch must pass the full date. A bare `--hard-stop 23:00` resolves to 2026-12-19 23:00, which is not the intended 12-20 stop.
- The `--hard-stop` help text (line 677) still says "HH:MM IST on 2026-12-19"; it stays accurate for HH:MM. The dry-run command print (622) does not quote a date with a space, so use the printed command only as a guide.
- `max_gpu_h` 8 GPU h and the 8.5 projection rule are unchanged. If the owner expects about 20 more GPU hours of work, the projection (rule A2, exit 5 "stop and ask") or `--max-gpu-h` / `--budget-gpu-h` may still stop the run. The owner raises that separately. It is outside this amendment, and the diff does not touch it.

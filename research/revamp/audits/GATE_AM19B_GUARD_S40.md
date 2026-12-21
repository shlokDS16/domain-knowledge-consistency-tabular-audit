# GATE_AM19B_GUARD_S40 (gate-auditor, 2026-12-18)

Verdict: PASS. No fix required. Two low-risk notes below (optional).

## 1. Diff scope
- HEAD blobs md5 equal the AM19 list (am19_run.py 92398818..., test_am19.py 65d8ffe4...), so HEAD is the frozen state.
- `git diff HEAD --ignore-cr-at-eol` on am19_run.py: 14 lines, exactly (a) release_conditions gains `drr_free=None` and the relaxed `ok` for condition 1 (strict term unchanged), (b) new argparse flag `--drr-free-confirmed` (default None), (c) `require_release(holder=..., drr_free=a.drr_free_confirmed)` at the first_launch call. No band, class word, statistic, threshold, projection, unit, self-check, no-peek or report code is touched.
- test_am19.py: the raw diff shows 2224 lines only because the working copy is CRLF and HEAD is LF (line-ending change, not content). Ignoring EOL it is +14 lines: the single new test. Fix suggestion (optional, housekeeping): restore LF before the AM19b md5 list is written so the hash diff is reviewable.
- Conditions 2 and 3 lines are byte-identical to HEAD.

## 2. Relaxed branch
relaxed = newest exists AND newest.alive is not True AND newest.status in (ok, failed, stopped) AND drr_free non-blank (after strip).
- Newest running: status "running" is not in the set, so refused regardless of alive (also refused if alive True). Test covers it.
- Empty job list: newest None, relaxed False, strict False. Covered.
- drr_free None, "" or "  ": False. Covered (None, blank).
- Conditions 2 or 3 failing: `ok=all(...)` still requires them. Covered.
- alive None (no pid, or psutil missing): the code treats it as not alive (`is not True`). Acceptable here because the status gate is the real test: only an ended status (written by an explicit end event) can pass, so a running job with alive None is refused. Residual risk: an ended job whose process is really still running with alive None; mitigated by condition 3 (nvidia-smi) and the required confirmation text. psutil 7.2.2 is installed in prp4-p07, and jobs.py is run by sys.executable, so alive is a real bool in practice. pid reuse can only give alive True, which blocks (conservative).
- Ordering: `started` is the ISO string with a constant +05:30 offset, so lexicographic order equals time order. Real file research/live/jobs.jsonl (read only): drr-night1 (14:12:06, failed), -a2 (20:11:55, stopped), -a3 (20:12:47, stopped), -a4 (20:21:33, failed, ended 23:31:17). Newest = drr-night1-a4, status failed, alive false (confirmed with `jobs.py list --all`), so the relaxed branch would pass today with a confirmation text and holder none and no compute process. Note: the prefix match also catches any later drr-night1-aN, which is the intent.
- Low-risk note A: a job record with no `started` (an end/owner event without a start event) sorts as "None" and would rank newest. Not present in the real file; owner-only has no status so it would be refused anyway. No change needed.
- Low-risk note B: the confirmation is only checked as non-blank text; it cannot verify that DRR-S23 wrote it. That is by the amendment's design (conditions 2 and 3 are the machine checks).

## 3. --drive children
The --drive parent never calls require_release. It re-execs itself with every argv element except `--drive` plus `--one-item`, so `--drr-free-confirmed <text>` is forwarded to every child. Each child recomputes `first_launch = not any(is_done...)` and calls require_release with the flag; later children are not first_launch and do not need it. A child that dies before finishing a unit re-enters first_launch and still has the flag. Correct.

## 4. Tests
`PYTHONDONTWRITEBYTECODE=1 ...python.exe -m pytest analysis/revamp/main/tests/test_am19.py -p no:cacheprovider -q` : 73 passed in 12.14 s. No GPU, checkpoint or runs/C02-am19 touched; nothing modified except this report.

# C-3 deviations log (append-only; each entry is disclosed in the paper under R24)

## DV1 (2026-12-11, recorded by lab-engineer on the controller's order PRP4-S36, red-team re-check item B9)

- **What:** the feature matrix of pool table 41147 (albert) was read before stage A, by test T-R12 of `analysis/revamp/c3/tests/test_run_c3.py`
  (the first version, now replaced). The file read was `data/c3/raw/openml_arff/dataset_41147.arff` (SHA-256 `7e5d2ba3…190d`, listed in
  `data/c3/manifest_c3.jsonl`). In that test, `data_loader.freeze_ok` was patched to True.
- **When:** two pytest sessions on 2026-12-11. (1) The targeted run of T-R11, T-R12 and TD24, shortly before 00:27 IST. (2) The full-suite run
  of the Update 4 addendum, in pytest-485, which started at 00:27:42 IST; its T-R12 output files are timed 00:28:42 to 00:28:44 IST. No other
  run read it: after the B9 rewrite, the suite runs of 00:35 and later did not include the old T-R12.
- **What was done with it:** the ARFF was converted to a parquet in the pytest temporary directory and loaded once per session with the
  frozen loader (deduplication, 3000-row cap). This was only to check the loaded table's shape against `C3_FRAMES.csv`: 26 eligible columns
  present and 3000 rows. Inside its assertions the test also checked that the label share lay strictly between 0 and 1 and that the
  positive label was "0". It wrote `features/41147.json` for one synthetic sign row (one column, with its distinct-value count) in the
  temporary directory.
- **What was not done:** no model was fitted and no statistic was computed for any hypothesis. Nothing was printed or shown: pytest
  reported only "passed", and no value, shape or count was displayed or logged. No file under `research/`, `runs/C3-main/` or `data/` was
  written.
- **Clean-up:** the session-(1) temporary directory had already been removed by pytest's three-directory retention. The session-(2)
  directory (pytest-485) was removed by the same retention during the B9 test runs. A search of the pytest temporary root and the project
  `runs/` finds no remaining file derived from 41147.
- **Fix:** T-R12 now runs on a synthetic ARFF with a quarantined parquet, and no test patches the freeze guard. T-R11 and T-R12 create a
  fixture stage-B manifest under their temporary root and assert that the load refuses before it exists.
- **Disclosure:** R24 states that the pool ARFF for 41147 was read in full by two test runs on 2026-12-11 before stage A, for a shape check
  only.

## DV2 (2026-12-11, recorded by lab-engineer on the controller's order PRP4-S36, 06:45 IST)

- **What:** the dummy OpenTimestamps proofs of alice (behind a.pool.opentimestamps.org) and bob (behind b.pool.opentimestamps.org) were
  Bitcoin-attested well before they were seen. `c3_draw.fetch_proof` requested every proof from the submission host. The a.pool and
  b.pool aggregators answer 404 for every commitment, so the dummy poll (PID 75128, started 2026-12-10 18:13 IST) never saw them. Only
  finney, whose pending URI is its own host, was seen (`proof_2.bin`, block 979566). The production `confirm_once` had the same flaw.
- **Fix:** proofs are now requested from the URI inside the receipt's pending attestation, accepted only if it is https and its host is
  on `c3_draw.PROOF_HOSTS` (alice, bob, finney) or is a configured submission calendar; any other URI is recorded as "pending URI not
  allowed" and never requested. Every attempt records the URI used. Test TD15f.
- **Run:** the poll was stopped at about 06:42 IST. `c3_draw.py confirm --dummy` ran on Wi-Fi/"Navin 5G" and confirmed all three in one
  poll (attempts at 01:12:23 to 01:12:30 UTC = 06:42:23 to 06:42:30 IST). alice and bob are at height 979550 (Merkle root c322ef4b…,
  internal byte order) and finney at 979566 (71721975…).
- **Latency as computed** (`research/revamp/c3/dummy/latency.json`, submission to the first attested proof SEEN): a.pool 44931.5 s, b.pool
  44934.5 s, finney 44937.8 s (about 12.5 h). For alice and bob this is an upper bound on attestation latency, not the latency itself.
  They were attested earlier (block 979550 precedes finney's 979566, which the old poll saw on 2026-12-10), but the old fetch could not
  see them. The finney figure is also the time it was re-seen by this run, not its first sighting by the old poll.
- **Disclosure:** R24 states the defect, the fix, and that the recorded latencies are times seen, not times attested.
- **Controller ruling on red-team N27 (PRP4-S36, 2026-12-11 ~06:55 IST):** R25 does not report `latency.json` as attestation latency.
  It reports the bracket that the record supports (source: `research/revamp/audits/REDTEAM_CODECHECK_C3.md`, "Re-check Update 4e", N27):
  lower bounds from the block-header times, which are consensus-accurate only to about 2 h (block 979550 at 13:28:57 Z, 2,721 s after
  submission, for alice and bob; block 979566 at 15:07:12 Z, 8,616 s after, for finney); the old poll's first sighting of finney,
  suggested by the mtime of `runs/C3-plan/dummy_before_pending_fix/proof_2.bin`, at about 10,814 s; and the seen-time upper bound of
  about 44,930 s in `latency.json`. All of these fall below the 24 h gap between T_B and R*, so the margin argument holds under every
  bound. `submitted_unix` is one time written after all three submissions, so each figure is short by up to about 4 s.

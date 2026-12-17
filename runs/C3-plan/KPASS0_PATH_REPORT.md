# K_pass = 0 path check (lab-engineer, 2026-12-11). Scratch copies only.

Result: no crash and no refusal on any step. No R-C2 amendment is needed. Nothing under research/revamp/c3/, analysis/revamp/c3/, data/c3/,
research/ledgers/ or research/revamp/design/ was written (find -newer check after the runs: no hits; scratch drivers are in
runs/C3-plan/kpass0_scratch/). No network: sockets were blocked in drivers b, c, d; drand, calendars and the clock were the test seams
of tests/test_c3_draw.py (fake round fixture, fake opener, fake now), c3_draw.LOG was redirected to scratch.

| Step | How tested | Outcome |
|---|---|---|
| (a) stage-B manifest | `c3_draw.copy_ledger` + `make_manifest("B", root)` on `kpass0_scratch/rootA` (copy of research/revamp/c3 + decisions.jsonl, fake C3_PUBLIC_COPIES_A.md). The CLI has no --root option, so the functions were called with root=scratch. Real empty C3_SIGNS.csv (header only) and real K_pass 0 summary. | Completes. Digest 671e3e28...; 331 files listed; the 308-file validator_raw check, the stage-A ledger-row check and the staging check all pass. |
| (b) draw, zero accepted tables | `c3_draw.draw` on a K=0 world from tests/test_c3_draw `_world(n_ids=0, confirmed=True)` (this also ran stamp A/B and run_confirm with fakes, i.e. confirm does not depend on K), fake drand round, fake clock, seven checks real. | Completes. k_pass 0, K 0, run_set [], order [], beyond_cap [], fallback false; `--stdout` (Codex, readonly) output byte-identical. Line 1391 `accepted_ids` reads only the `id` column, so the header-only real file is fine. |
| (c) run_c3 / launcher | `c3_launcher.main_run("", "runs/C3-main", ...)` (the code behind run_c3.py) with SL.ROOT and R.ROOT set to `kpass0_scratch/rootC` (copy of all 392 stage-A files + draw log pair with run_set []), tfm_device cpu, real .venv-am17. | Completes, return code 0. drawn_run_set -> [], stage-A re-hash passes, environment check passes, writes COMPLETE.json `{"tables":{}}` and device_lock.json, loop over zero tables, no GPU, no unit started. |
| (d) analyze_c3, K = 0 | `analyze_c3.analyze` with root=`kpass0_scratch/worldD`, built by c3_dryrun_fixtures.make_fixtures with TABLES=[]. | Completes. meta K 0, K_pass 0; H1, H2, H3, H4, H4c all class "ESTIMATION ONLY" (m 0, evaluable false); routes E1 false, E2 false, K 0; yield k_pass 0, pool 51, share 0.0; no warnings; analysis.json written, no NaN token in it. |

## Defects found (none in code that is amendable)

1. c3_dryrun_fixtures.py (not RUN_CODE, stage-A file, not amended; only a dry-run helper): with TABLES=[] it crashes at line 115
   `shutil.rmtree(run / "ckpt")` (FileNotFoundError, the directory is never created) and then at line 121 `ids[2]` (IndexError).
   Smallest fix would be `ignore_errors=True` and a guard `if len(ids) > 2`. Not needed for production; the K=0 fixture was built by a
   scratch workaround (ckpt dir pre-created). Consequence: `_seal` did not run in that fixture, so SEALED.sha256 was absent; analyze still
   passed with no sealed files. The real K=0 run dir (rootC) has no sealed dir either.
   Not an R-C2 case: the file is neither run_c3.py nor c3_launcher.py, and it is not a crash on the production path.
2. launch_c3.ps1 declares `-Ids` Mandatory string, so `-Ids ""` fails PowerShell parameter binding. Irrelevant: with K = 0 no GPU run is
   launched (and the wrapper is not amendable under R-C2). Call run_c3.py directly (`--ids ""`) if a no-op launch is ever wanted.

## R-C2 (CONF_PLAN_FINAL.md Section 11) conditions
No change to run_c3.py or c3_launcher.py is proposed, so the eight conditions are not engaged: there is no failing frozen test and no
production crash on the K=0 path. A change for item 1 would NOT qualify (wrong file, no crash on the study path). Do not amend.

## Caveats
- Step (d) used fixture-built K=0 inputs with the real analysis code; the real C3_SIGN_SUMMARY.json (validators block) could not be swapped in
  because preflight re-hashes it against the stage manifests (correct behaviour). The analysis reads only K_pass from it.
- Step (b) ran in a synthetic world (test _world helper), not the real ledger and receipts, since stage B is not stamped.
- The real stage-B CLI (`c3_draw.py manifest --stage B`) was not run; it would write into research/revamp/c3 (no --root option).

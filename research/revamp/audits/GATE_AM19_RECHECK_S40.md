# Gate re-audit: AM-19 staged code after the S40 fixes (gate-auditor, 2026-12-18 ~16:20 IST, PRP4-S40)

Scope: the five applied files in `analysis/revamp/main/` (`am19_run.py`, `am19_report.py`, `am19_limix.py`, `LIMIX2_PIN.json`, `tests/test_am19.py`) against plan sections 9 and 10 and the two earlier audits `GATE_AM19_STAGED_S40.md` (B1, B2, N1-N7) and `GATE_AM19_ADAPTER_S40.md` (B1, N1-N7). Engine: opus, no subagent. No GPU, real checkpoint not loaded (size and mtime only), `runs/C02-am19` does not exist and was not touched, one Python process at a time, last Python finished 16:17 IST.

## VERDICT: PASS (all three blocking fixes met; 4 small non-blocking items remain, none needs a design change)

## Evidence run today

| check | result |
|---|---|
| `PYTHONDONTWRITEBYTECODE=1 prp4-p07 python -m pytest analysis/revamp/main/tests/test_am19.py -p no:cacheprovider -q` | 71 passed in 12.3 s |
| `python -I tools/freeze_c02.py --verify` (after the pytest run, which includes a subprocess import of `model.v2_0.loading`) | 476 files, 0 mismatch |
| `limix_source.md5` against `third_party/LimiX` (run from inside that folder, CR stripped) | 58 of 58 OK, 0 not OK; 55 `.py` in inference/model/limix/utils found on disk, matching the 58-entry list (55 + LICENSE.txt + 2 configs) |
| `git status third_party` | empty, but `third_party/` is gitignored (`.gitignore:10`), so this proves nothing alone; the md5 check above is the real evidence that no file was edited or added |
| checkpoint | size 1625774719 equals `LIMIX2_PIN.json` `file_bytes`; mtime 15:27 today (download), before every fix; not re-hashed (the earlier audit did) |
| applied files vs `research/revamp/design/am19_staging/` copies | identical (`diff -q` silent for run, report, limix, pin, md5, tests); there is no diff to read, so the changed functions were read in full in the applied files |
| other tracked changes | none under `analysis/` or `tools/`; the new AM-19 files are untracked, rest is SYNC and paper build output |

## Blocking fixes

| fix | status | where |
|---|---|---|
| Driver B1: hard-stop fit test with no exemption | met | `am19_run.py:577-578`: for every non-jitter unit, `now + per_unit_s[u.key] > hard_stop` returns `("no_fit", ...)`, placed before the table-level `plan_fit` test and before the exemption at `:588` (which now only concerns the table budget). Test `test_am19.py:871-879` (second unit of started table 982, 125 s projected: `hs-60 s` gives `no_fit`, `hs-600 s` gives None). Mutation read: with `:577-578` removed, `plan_fit` rejects 982 but `:588` exempts it because the timing unit is done, so the gate returns None at `hs-60 s` and the test fails |
| Driver B2: release condition 1 | met | `am19_run.py:323-324`: `ok = bool(night) and not alive and all(status == "ok")`, detail "absent" when no job. Tests `:705-706` (status running/alive, failed, stopped, absent each fail only condition 1) and `:714` (absent is not a release). Reverting to the old rule makes `:705` (failed, stopped) and `:714` fail |
| Adapter B1: triton import-only shim plus `rmsnorm_impl='torch'` in the in-memory config before the model is built | met | `am19_limix.py:206-224` (`install_triton_shim`: no-op when triton is importable or already in `sys.modules`; stub `jit`, `next_power_of_2`, `language.constexpr`; installs nothing on disk), `:227-249` (`force_torch_rmsnorm`: top level plus every nested dict, returns the count of non-torch keys), `:252-271` (`build_predictor`: `prepare_import`, shim, `torch.load`, `resolve_arch_version`, patch `ckpt["config"]`, then `LimiXPredictor(..., ckpt=ckpt)`, so the patch precedes `load_from_checkpoint`, which reads `state_dict['config']` at `third_party/LimiX/model/v2_0/loading.py:154`; predictor path `inference/v2_0/predictor.py:348-350` uses the passed `ckpt`). Record fields at `:270` and `am19_run.py:490`. No pip install, no file under `third_party/LimiX` edited (md5 58/58). Traced the places that could still default to 'triton': `encoders.py:118,185` receive `rmsnorm_impl` from `transformer.py:286-289` (top-level value), `encoders.py:442` and `build_rmsnorm` default to 'torch', the rest take `self.rmsnorm_impl`, so a patched top-level key covers them. Tests: `:972-978` (count, nested, idempotence), `:981-1010` (shim import-only and idempotent), `:1013-1048` (order, config at construction is torch, record fields, `mix_precision` pass-through), `:1065-1072` (subprocess: shim then `import model.v2_0.loading` with the dry-run PYTHONPATH; fails without the shim because triton is absent), `:1075-1078` (pin notes, no `CHUNK_TOL`) |
| Plan 10.2: running ratio recomputed before every table | met | `am19_run.py:257-273` (`running_ratio`: sum of completed A25 main units over matching A1 `exec_s`; MEMCAP, missing-cost units and jitter excluded), `:575-576` (recomputed at every gate call, therefore before every unit and every table; falls back to the timing projection when no unit is complete); the 8 h cap and 19:30 stop apply at `:577,586`. Test `:882-902` (ratio moves from 1 to 1900/300 after seeds 0 and 2 of 982 complete, the gate then returns `projection` for the next table; fails if the gate used `unit_projection` only) |

## Non-blocking items

| item | status | where |
|---|---|---|
| Staged N1 (no `AM19_FROZEN_DIR` redirect) | done | `am19_run.py:40`, `am19_report.py:27`; test `:915-918` |
| Staged N2 (`--hard-stop` not later than 19:30) | done | `am19_run.py:712-714`; test `:905-912` |
| Staged N3 (VRAM floor 8 GB not lowerable) | done | `am19_run.py:708-709`; test `:910-911` |
| Staged N4 (environment check on every exit status) | done | `am19_run.py:813-814`; test `:921-934` |
| Staged N5(a) (stdout and ERROR files free of vpr/viol/mass) | partly | test `:937-955` exists but raises its own message ("non-finite LimiX output in a chunk"); the real message contains the word "violation" (see NB1) |
| Staged N5(b) (m = 0 and m = 1 end to end through `analyse` and `to_markdown`) | not done | no test; I ran m = 0 and m = 1 once in a scratch script (`analyse` plus `to_markdown`): no exception, but nothing guards it |
| Staged N6 (table states in the markdown) | done | `am19_report.py:411`; test `:958-968` |
| Staged N7 / adapter (stale `CHUNK_TOL`) | done | no hit in `analysis/revamp/main/*.py`; test `:1078` |
| Adapter N1 (pipeline count comment) | done in code, not in plan | `am19_limix.py:132`; plan s1 "Design family" row still reads "8 preprocessing pipelines by default" (`AM19_SECOND_MODEL_PROPOSAL.md:11`) |
| Adapter N2 (record knobs, `--limix-fp32`) | done | `am19_limix.py:283-287`, `am19_run.py:676,790`; test `:1013-1048` |
| Adapter N3 / N4 (chunk dependence text) | done as disclosure | plan 10.3, `am19_report.py:437-439`; test `:968`; chunk 506 not adopted (owner decision, 10.3 keeps 512) |
| Adapter N5 (large-table probe) | replaced | by the running ratio of 10.2; the first big table still runs before its true cost is known, bounded by the per-unit hard-stop test |
| Adapter N6 / N7 (stray directory note, cuBLAS workspace) | done | `am19_limix.py:256-257,379-381`; tests `:1051-1062,1075-1078` |
| No VPR path introduced | met | only `am19_report.py` opens `results/*.json` of AM-19; the driver reads sidecars, AM-18 `exec_s`, the frozen A20 row and overlay x arrays (`am19_run.py:243,633` read AM-18 reference only); `am19_limix.py` has no vpr/viol identifier in code (test `:445-459`); sidecar keys at `:487-490` are loss, `exec_s`, memory, self-check and limix record only; `rmsnorm`/triton fields carry no metric |

## Remaining non-blocking defects (fix before the `--amend AM19` hash; no gate impact)

**NB1. The word "violation" can reach `*.ERROR.txt` and the log.** `am19_limix.py:182` raises `NonFinitePrediction(f"... never a violation rate of 0")`; `run_loop` writes `traceback.format_exc()` to `<unit>.attemptN.ERROR.txt` (`am19_run.py:546`), and the traceback also echoes the source line. No number leaks, but plan 8.11 says no output other than the result json and curves contains `vpr`, `viol` or `mass`, and test `:937-955` uses a different message, so it cannot catch this. Fix: reword the message (`"... a failed attempt (plan s8.6), never a value of 0"`), keep the comment out of the raised line, and make the test at `:950` raise the real one via `L.limix_predict` with a model returning NaN, then keep the regex check.

**NB2. Plan text still carries two superseded sentences.** s8.9 (line 119) still says "`triton`/flash-attn not required (import of `inference.predictor` verified on 2026-12-18)" and s1 (line 11) "8 preprocessing pipelines by default"; s10 wins by precedence, but the plan is hashed as one file. Replace by the sentences given in `GATE_AM19_ADAPTER_S40.md` (B1 text and N1) before the freeze.

**NB3. Running ratio mixes two cost measures.** `am19_run.py:268` uses `wall_s` for the timing unit and `exec_s` for the others; plan 10.2 says `exec_s`. It errs high (wall includes model load and self-checks), which is conservative, and is documented in the docstring. Either write "wall of the timing unit, exec_s of the rest" into 10.2 or leave; no code change needed.

**NB4. Staged N5(b) test missing.** Add `R.to_markdown(R.analyse(table_inputs(m=0)))` and `m=1` style calls (all but 0 or 1 tables dropped) to the test file, to pin the behaviour I saw once.

Editing the test file or the plan for NB1, NB2, NB4 needs a fresh `pytest` (expect 71 plus the new asserts) and `--verify` 0 mismatch, since the plan is not frozen yet.

## Not verifiable here (first GPU unit only)

The real model build and `load_state_dict` after the patch, finite fp16 outputs, sm_120 SDPA with mask, peak VRAM on the wide tables, and the three self-check numbers. The record fields `triton_shim`, `rmsnorm_impl`, `rmsnorm_keys_changed` will show on the first sidecar.

## Verdict line for progress.md

`research/progress.md` has no AM-19 line (grep found none), so nothing was ticked. Status: staged AM-19 driver, report and adapter PASS the re-audit on the three blocking fixes plus plan 10.2; four non-blocking items open (NB1-NB4).

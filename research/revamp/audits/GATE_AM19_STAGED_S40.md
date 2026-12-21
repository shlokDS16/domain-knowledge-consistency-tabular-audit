# Gate audit: AM-19 staged driver and report (gate-auditor, 2026-12-18, PRP4-S40)

Scope: `analysis/revamp/main/am19_run.py` (driver) and `am19_report.py` (report), against `AM19_SECOND_MODEL_PROPOSAL.md` s2, s7, s8, s9 (later sections win), the two S40 audits, and the staging report. The adapter `am19_limix.py` is audited by another agent; I read only its self-check functions, pins and imports. Engine: opus (this agent), no subagent, no GPU, real checkpoint not loaded (it was only hashed with `sha256sum`), `runs/C02-am19` not touched (does not exist).

## VERDICT: FAIL (2 blocking fixes, both small and fixable by text; 7 non-blocking)

Everything else is met. After B1 and B2 (and their two test lines) a re-run of the 58-test file and a fresh `--verify` is enough for PASS; no design change is needed.

## Evidence run today

| check | result |
|---|---|
| `python -I tools/freeze_c02.py --verify` (before and after the pytest run) | 476 files, 0 mismatch |
| `git status`: tracked files changed | only `AM19_SECOND_MODEL_PROPOSAL.md` (not frozen yet) and SYNC/paper files; no file under `analysis/` or `tools/` modified; new files untracked |
| pytest (prp4-p07, `PYTHONDONTWRITEBYTECODE=1`, applied layout) | 58 passed in 10.2 s |
| applied files vs staged copies (md5) | identical (limix df864bcf, run aae7ec9f, report 605d3fbb, pin 736130c6, source.md5 932db8c4, tests ca2e6036) |
| `LIMIX2_PIN.json` against facts | size 1625774719, sha256 ed01f7a0...b8fe81, HF commit de07b679...7440, licence md5 0cb70dc4...3b57, config md5 reg 2e8c9c81..., cls 4798f239... all equal; `am19_limix.py:35-45` constants equal the pin file |
| actual files | `stat` size 1625774719; `sha256sum` of `LimiX-2.ckpt` = ed01f7a0a18d25451bc9d1058b479ba6b68048aa1ebde06156c8fcfaf8b8fe81; `md5sum` of `LICENSE` = 0cb70dc4cafd3cd3262f465801503b57; both config md5 equal the pin |
| `limix_source.md5` against the tree | CRLF file (written by `write_text` on Windows; `check_source_md5` uses `splitlines`, so it is fine); after stripping CR, `md5sum -c` shows 58 of 58 OK; 58 = 55 `.py` in inference/model/limix/utils + LICENSE.txt + 2 configs, the complete set of `source_files()` |

## Criterion table (file:line)

Spec item | status | where
---|---|---
7.1 count table; SUPPORT needs median, lower end, count, p | met | `am19_report.py:79-84`, `verdicts.classify` via `ladder` `:121-173`; test `test_am19.py:40-45` (smallest passing count 8,8,7,7,7,6,6,6)
7.1 REFUTE rule (median and upper end at or below 0.05, or count at or below floor(0.4 m)) | met | `verdicts.py:65`; test `:57-69` (the 5-of-13 case has HL median 0.45, so the count branch is isolated)
7.1 ESTIMATE FAVOURS only by ladder (fewer than 6 non-zero tables, or a drop on a would-be SUPPORT) | met | `am19_report.py:133-134,169`; `verdicts.base_word:89-98`; tests `:48-54,85-90,98-127`
7.1 m <= 5 estimation-only, wording "estimate favours" / "estimate does not exceed 0.05", full Walsh range, count | met | `:128-131`, `BANDS :58-59`; test `:75-82`
7.2 count rule necessary not sufficient | met | `h1_counts` used unchanged, report prints count minimum and refute maximum (`:409`)
7.3 / 9.4 drop rules via frozen functions: tolerance D7, S restricted (46929, 46919, 1e-2), stratum D6, adverse imputation D4; E6, K=64, minA4A6, UCI-304 absent; "not computable" does not fire | met | `:136-168`, `analyse :245-257`; tests `:98-136`; `drop_one_level` as is, alternative word removed (test `:125,774-779`)
7.4 contrasts without class words; 9.5 corrected AM-17 set | met | `contrast :87-94`, `analyse :263-265`, `load_inputs :379-382`; tests `:173-179,772-779`
7.5 four-test Holm, p of H1, H1c, H2b from `analysis.json`, sentence chosen by printed result | met | `holm_four :200-204`, `load_inputs :378`; test `:165-170`
7.6 contrast sentence (I_1 sign, I_3 less/more/not distinguished, nothing else) | met | `contrast_sentence :101-117`; test `:157-162` (16 combinations)
7.7 band rows (REFUTE count form, "model-dependent" only if I_1 hi < 0, "does not exceed the anchor" only if median and upper both at or below 0.05) | met | `band_sentence :176-197`; test `:57-69`; bands pinned to plan text `:182-189`
8.1 thresholds with 9.1 (d0 abort 0.10, diagnostic 0.01 printed) | met | `am19_limix.py:238-274`, `am19_run.py:365-386`; test `:426-442`; (i) reads frozen `runs/C02-main` A20 row (`am19_run.py:345-354`, real row checked at test `:722-723`)
8.5 projection formula, fixed table order, whole tables, budget H, exit 5 | met | `:251-256,259-281,557-558`; tests `:268-273,289-326`
8.5 / 8.13 hard stop 2026-12-19 19:30 IST: units that do not fit are not started | **partly** | `:539-540` (start refused after the stop) and `:559-560`; a unit of an already started table is exempt from the fit test (`and not any(x.table == u.table and x.key in done ...)`), so a unit can start at 19:29 and run past 19:30. See B1
8.6 attempt rules (error/OOM = attempt; MemGuard free and lost lock not; two attempts drop the table; non-finite = attempt; table with fewer than 3 seeds not evaluable; pin mismatch stops) | met | `run_loop :468-532`, `am19_limix.py:183`, report `table_states :281-297` plus `AM.table_vpr` (all seeds required); tests `:592-630`
8.8 floors byte-for-byte copy, md5 equality, refusal on missing; jitter never calls `ex_jitter`, writes only `floors_own/` | met | `:313-321,395-396,413-455,499`; tests `:549-560,806-836`
8.9 environment check before first unit and after last | partly (non-blocking N4) | `:711-713` before; `:724-728` after only when no unit is pending; not reached on an exit via `no_fit`, `hard_stop` or `errors`
8.9 x-grid pairing bit for bit, x arrays only, NaN positions | met | `:324-342,402`; test `:513-536`
8.11 result json and curves first, sidecar last; sidecar holds loss, exec_s, memory, self-checks only; no vpr/viol/mass outside result json and curves | met | `:458-464,496-502`; test `:569-589,633-655`
8.11 report writes ANALYSIS_OPENED before reading any result; sidecars and attempt names only before | met | `am19_report.py:300-315,477`; test `:207-219`
8.13 DRR-S23 release conditions: drr-night1 status ok AND not alive; GPU_LOCK holder none; no compute process | **partly** | `am19_run.py:294-301`: condition 1 tests only "not alive", absent job counts as pass, status "failed" or "stopped" passes. See B2
8.13 VRAM at least 8 GB, RAM floor 3 GB, device lock, GPU lock, resumability, atomic rename, exit codes | met (VRAM override: N3) | `:66,651,677,719-720,764`, `am18_pg4_run.check_cuda`, `D18.atomic_write_json`; tests `:659-713`
(2) no code path computes, prints, logs or returns a violation rate in the driver or self-check; only the report opens `results/*.json` | met | driver reads only `*.status.json` (`:190-192`), AM-18 `exec_s`, frozen A20 loss row, overlay x arrays; `am19_limix.py` has no vpr/viol/curve_ identifier (test `:445-459`); `stop_rule=False` so `engine._stop_check` prints cannot run (`:401`); no `glob` of `results` in the adapter
(4) nothing frozen edited | met | see evidence table

## Blocking fixes

**B1. Hard stop is not applied to every unit (am19_run.py `make_gate`).** Spec 8.5: "if the projected end time passes 19:30 IST on 2026-12-19 ... the run does not start the units that do not fit"; 8.13: "every PRP4 GPU process exits by 19:30". Today only the first unit of a table is tested against the whole pending table, units of a started table are exempt, and the only per-unit test is `now > hard_stop`.
Replace, in `make_gate`, directly after the line `pr = unit_projection(st["wall_s"], ref)` (am19_run.py:549), by inserting these two lines (main units only; the jitter branch below keeps its own rule):
```python
        if not is_jitter(u) and now + timedelta(seconds=pr["per_unit_s"].get(u.key, 0.0)) > hard_stop:
            return ("no_fit", f"unit {u.key} (projected {pr['per_unit_s'].get(u.key, 0.0):.0f} s) does not end before the hard stop {hard_stop.isoformat()}; not started")
```
Add one test beside `test_gate_hard_stop_projection_selfcheck_and_fit`: timing sidecar with wall 100 s and ref 100 s per unit (per-unit projection 125 s), `now = hs - 60 s`, gate on a second unit of the already started table 982 must return `("no_fit", ...)`; with `now = hs - 600 s` it must return None.

**B2. Release condition 1 must require status ok and a present job (am19_run.py:294-298).** Spec 8.13 and the brief name "drr-night1 status ok and alive false". Today `status` is never read and `jobs=[]` passes (test `:713` asserts that). Replace the condition-1 entry of the list `c` by:
```python
    c = [dict(n=1, text="drr-night1 status ok and not alive (jobs.py list --all)", ok=(bool(night) and not alive and all(j.get("status") == "ok" for j in night)),
              detail=("absent" if not night else f"alive={night[0].get('alive')} status={night[0].get('status')}")),
```
(the entries n=2 and n=3 stay). In the tests: change `:713` to `assert not D.release_conditions(jobs=[], lock_md_text="holder: none\n", smi_procs=[])["ok"]` with the comment "drr-night1 absent is not a release"; add to the loop at `:705` the case `(dict(jobs=[dict(name="drr-night1", status="failed", alive=False)]), 1)`. Note: right now `drr-night1` is `status running, alive true` in `jobs.py list --all`, so the real condition fails today, as it should.

## Non-blocking fixes (recommended before the freeze, free to take)

N1. `AM19_FROZEN_DIR` environment override (am19_run.py:40, am19_report.py:27) lets an environment variable redirect `constants`, `engine`, `verdicts`, `stats_exact` to another folder; nothing uses it. Replace line 40 by `MAIN = HERE if (HERE / "data_loader.py").is_file() else ROOT / "analysis" / "revamp" / "main"` and line 27 by `MAIN = HERE if (HERE / "analyze_main.py").is_file() else ROOT / "analysis" / "revamp" / "main"`.
N2. `--hard-stop` can be set later than the registered 2026-12-19 19:30 (the tests use 23:59). After `hard_stop = parse_hard_stop(a.hard_stop)` (am19_run.py:680) add `if hard_stop > parse_hard_stop(DEFAULT_HARD_STOP): raise SystemExit("refused: --hard-stop is later than the registered 2026-12-19 19:30 IST (DRR-S23)")` and change `--hard-stop 23:59` in the tests at `:672,678` to `--hard-stop 19:00`.
N3. `--min-free-vram-gb` can be lowered below 8 (RAM has the owner-floor refusal, VRAM has none). After the `free_min_gb` check (:676-677) add `if a.min_free_vram_gb < MIN_FREE_VRAM_GB: raise SystemExit(f"refused: --min-free-vram-gb {a.min_free_vram_gb} is below the registered {MIN_FREE_VRAM_GB} GB")` and a one-line test.
N4. Environment check "after the last unit" is skipped when the run ends by `no_fit`, `hard_stop` or `errors`. After `res = run_loop(...)` (:778) add: `if res["status"] in ("complete", "errors", "no_fit", "hard_stop"): print("environment after this launch:", RM.check_environment() or "unchanged")`.
N5. Tests that would not catch some leaks or mistakes (mutation read): (a) no test captures the stdout of `timing_report` or the content of an `*.ERROR.txt` for vpr/viol/mass; add `test_timing_report_prints_no_violation_metric` (capsys on `D.timing_report(out, ref, hs, units, say=print)` after `write_timing` with a full selfcheck dict) and, in `test_two_failed_attempts...`, a regex check of the ERROR files; (b) the `ESTIMATION_ONLY` and `NOT_EVALUABLE` paths of `analyse` and `to_markdown` with m = 0 and m = 1 are not run end to end (only `ladder`); add `R.to_markdown(R.analyse(table_inputs(m=0, dropped=all)))` or make `analyse` return early for m == 0 (not verified whether `AM.estimate({})` raises; `signed_rank_exact` on an empty array was not exercised).
N6. `to_markdown` does not list the per-table state ("not run (cost)", "dropped_A4") that plan 8.5 says must be listed; `res["table_states"]` is in `h1x.json` only. Add under "Estimate first": `f"- table states: " + ", ".join(f"{t} {s}" for t, s in res.get("table_states", {}).items() if s != "complete")`.
N7. Stale constant `CHUNK_TOL = 1e-3` (am19_limix.py:33) contradicts 9.1 (abort 0.10, diagnostic 0.01); unused by the logic I read, remove or relabel (adapter auditor to confirm).

## Observations (no action required)

- Table order follows plan 8.5 (982, 196, 1510, 1480, ...); the earlier audit text R5 listed 1480 before 1510; 8.5 wins.
- Cost reference is the mean of the AM-18 k = 20 and k = 100 `exec_s` per unit, the sum is the per-grid 1.21 GPU h of 8.5; the timing wall includes model load and the self-check predictions, so the projection errs high (conservative).
- Release conditions are checked at the first unit only (staging issue 8); with `--selfcheck` first, the second command does not re-check them. Acceptable, the AM-18 foreign-process guard still runs per unit.
- Self-check (iii) compares chunk 128 and shift 37 each against chunk 512, as in 8.1 and AM-07; consistent with 9.1.
- Real predictor path (`build_predictor`, GPU) remains untested by construction; that is the adapter audit and the first GPU unit.

## Verdict line for progress.md

No AM-19 gate line exists in `research/progress.md`, so nothing was ticked or unticked. Status: staged driver and report FAIL on B1 and B2 only; re-audit needs the two text fixes, the two test edits, the 58-plus-2 tests green, and `--verify` 0 mismatch.

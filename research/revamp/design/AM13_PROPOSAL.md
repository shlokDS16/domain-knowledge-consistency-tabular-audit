# AM-13 PROPOSAL (PRP4-S27-am13, lab-engineer, 2026-12-04): E4 predict-time multiple per repair and the logit-scale E1 sensitivity for H1 and H1c

Status: STAGED, not applied. Nothing under analysis/revamp/main was edited, no frozen file touched (`python -I tools/freeze_c02.py --verify` to be re-run at the end: expected 60 files, 0 mismatch), no `freeze --amend`, no GPU, nothing committed. The only run directory written is the disposable `runs/C02-am13-dryrun/`. Dry-run values are NOT citable; they become citable only after apply, gate and statistician sign-off, from a hash-controlled re-run.
Authority: decision D0036 (research/ledgers/decisions.jsonl; research/revamp/OWNER_QUESTIONS.md OQ-S25-02, "run E4 and the E1 (iii) logit scale under a new gated amendment AM-13; drop and disclose the rest"). Pattern: AM12_PROPOSAL.md, GATE_AM12_STAGED_S25.md / GATE_AM12_APPLY_S25.md, Record AM-12 block, STAT_AM12_READING_S25.md.
Interpreter: `C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe` (Python 3.14, tabpfn 10.0.0, lightgbm 4.7.0), WITHOUT `-I` (it cannot import numpy under `-I`; tools/ scripts keep system python with `-I`). Always `CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4`; the E4 script sets `CUDA_VISIBLE_DEVICES=-1` itself (cheat-sheet: an empty value does not hide the GPU from torch on Windows).

Staged files (research/revamp/design/am13_staging/):

| Staged file | Tree target (new, absent today) | what |
|---|---|---|
| report_e1_logit.py | analysis/revamp/main/report_e1_logit.py | item 2, read-only, seconds |
| run_e4_timing.py | analysis/revamp/main/run_e4_timing.py | item 1, CPU timing run + summary |
| tests/test_report_e1_logit.py | analysis/revamp/main/tests/test_report_e1_logit.py | 11 tests |
| tests/test_run_e4_timing.py | analysis/revamp/main/tests/test_run_e4_timing.py | 16 tests (15 functions, one parametrised x6) |

md5 of the staged files: see s10 (recomputed at apply time; any later edit changes them). All four are new files: no frozen or unhashed file is overwritten. Freeze after apply: 60 + 4 = 64 files.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 1 What and why

Plan line 143: "E4: predict-time multiple = (probe + repair time) / plain batch predict time per constrained feature, per repair. P01 (grid PAVA, 21 points): 8.3x. Expected for A15a: about 2.4x that." Plan s4 (cost line): "E4 reported for every repair; no threshold". Plan E9: "the E4 multiple for A22 (about 1.0x: no context at predict time) against A2 (P01 8.3x)". The KBS paper's cost claim (deployable, near-zero-cost remedy) rests on it. No stored result carries a time (analyze_secondary.py l.227, 255, 529 name it; no `time`/`exec_s` row exists per arm), so a new CPU timing run is the only honest source.
Plan line 137 (E3)(i): "Output scale: probe on predict_proba (classification) ... logit scale reported as sensitivity." This is the part of E1 sensitivity (iii) that needs no refit: the saved grid curves of A1 and A3 on the classification tables are transformed after the fact. (The 20 and 100 neighbour part of (iii) is dropped and disclosed by D0036.)

---------------------------------------------------------------------------------------------------------------------------------------------------
## 2 Item 2: logit-scale E1 (report_e1_logit.py)

`python report_e1_logit.py --runs runs/C02-am11-overlay runs/C02-main --out runs/C02-am13-logit` (CPU, seconds; ~25 s measured including the frozen run's build_data).
First run = the corrected overlay (citable primary; MANIFEST.json of runs/C02-am11-overlay lists 88 replaced and 84 added units); further runs are reported beside it (frozen runs/C02-main). It reads `results/*.json` and `*.curves.npz` (A1 = tfm_grid, A3 = gbdt_lgb), `floors/<table>.json`, `analysis.json`; writes `e1_logit.json` and `E1_LOGIT.md` into a NEW directory; refuses any path under a directory named C02-main, any --runs directory, any existing output (tested).

Exact definition, mirroring `analyze_main.vpr_from_curves` (the AM-11/AM-12 recomputation path) and `endpoints.curve_vpr` line by line:
- Table values of the PRIMARY are those of `analyze_main.build_data` (called, not copied): per documented feature the pooled-over-folds VPR, mean over seeds 0,1,2, median over features; A1 floor on both arms.
- Logit table value (classification tables only): the same loop with F replaced by `z = logit(clip(F, 1e-4, 1 - 1e-4))`. Grid, sign, adjacent-distinct-points pair rule, >= 5 admissible pairs per row, tolerance `constants.E1_TOLERANCE` = 1e-3 are those of `endpoints.curve_vpr`; the RANGE in "tolerance x row range" is recomputed on the logit scale because `curve_vpr` computes it from the values it is given. Sign is unchanged (logit is increasing).
- Clip: `constants.CLF_CLIP` = 1e-4 (the plan's clip is stated at plan l.118 (A16 bullet) "clipped to [1e-4, 1 - 1e-4] before log loss, the same clip for every arm"; constants.py cites "s2.1 line 116", which is two lines off; the value is verified). The primary VPR uses unclipped curves; the clip is needed for a finite logit and is an interpretation (R-L1). Saved curves reach 4.0e-5 (A1 46950, 1590) and 2.1e-6 (1510): the clip is active on 3 of 11 classification tables.
- Flat-row set: decided on the PROBABILITY scale exactly as the primary (rows with >= 5 pairs and range < 100 x the table's absolute jitter floor, plan s10.12) and the same rows removed on the logit scale (R-L2), so only the scale changes. Floor values stay in probability units; no logit-scale floor is invented.
- Regression tables (196, 44972, UCI-304): "unchanged by definition" (no probability to transform); they enter with their primary table value, so m is the primary's m.
- A classification table whose A1 or A3 curves are missing for any seed cannot be recomputed: dropped, listed (arm `A1_logit`/`A3_logit`), companion adverse imputation (AM-12 `imputed`). On the real runs none is dropped; UCI-304 (regression, A1 seeds 0,1 MEMCAP) is dropped by the primary itself, so m = 13 as in the primary.
- Estimates, class words, matched primary, attribution: AM-12's `estimate_h1`, `estimate_h1c`, `reading`, `holds` imported from report_e1_sens.py (applied, frozen under AM12), with the word "grid" replaced by "scale" (`_scale_words`). Class = s4 interval-and-count class without Holm and with attainability; compared with the REGISTERED primary class computed the same way; the primary on exactly the sensitivity's table set (matched) serves attribution only. No Holm slot, no p enters the family, no verdict word is chosen for the paper.
- Self-checks: (a) the probability-scale primary values reproduce `analysis.json` (HL estimate and m of H1 and H1c, tolerance 1e-12) or the script aborts; (b) test: the `prob` branch equals `analyze_main.vpr_from_curves` to the last digit on synthetic curves.

Dry-run result (runs/C02-am13-dryrun/logit, not citable): see DRYRUN.md.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 3 Item 1: E4 predict-time multiple (run_e4_timing.py)

### 3.1 Definition (printed in every output)
- plain = one call of the unrepaired base predictor on the batch: A1 (TabPFN-3.5, `executors.tfm_fit`, n_estimators 2, the frozen configuration) for the TFM family, A3 (tuned LightGBM, `models.gbdt_fit_fns` K = 16, the frozen search) for the LightGBM family.
- repaired = one call of the DEPLOYED repaired predictor g(batch), probe and repair both inside g: A2, A8a, A5, A8b through `engine.compose_additive_repair`; A15a, A15b through `engine.a15_predictor` (the unshared reference implementation, same values as the shared one by the stop rule; the shared `A15Shared` is a study-evaluation cost lever, not a deployed cost); A16a, A16b through `engine.a16_fit` with the 70/30 split exactly as `run_repair_suite` builds it (one extra TabPFN fit on proper-train rows; its setup time is recorded, never in the multiple). For every constrained feature separately: cols = [c], k = 1 (cost of the additive rule for k >= 2 is about 1 + 21 k base rows per row; with k = 1 there is no cross-feature term).
- multiple = median(time of g over reps) / median(plain time over reps; measured before and after the repairs of the unit, to expose drift). One tiny warm-up call (8 rows) precedes each timed series.
- Natives and the student are timed the same way and reported as multiples of plain, not as repairs: A4 (monotone LightGBM) over A3 (the plan's "natives at about 1.0x"); A22 over A3 (plan E9 "about 1.0x") and, where the TFM was timed, also over A1.
- Per call the number of BASE-model rows evaluated and calls is recorded by a counting wrapper (the "probe count" is data: expected 21 B for A2/A5/A8, 51 B for A15, B for A16, B for natives; tested).
- Setup (base refits, A16 calibration, A22 refit) is recorded in `setup_s` and excluded from every multiple.

### 3.2 Why the batch is 128 and what the multiple is (finding of the dry runs)
On CPU a TabPFN call costs about one context pass per 128-row chunk (`models.BS = 128`, `tfm_predict`): dry run on 1510 (n_train 455) B = 16: plain 1.0 s, A2 (336 base rows, 3 chunks) 3.2 s, A15a (816 rows, 7 chunks) 8.6 s. So the multiple of a TFM repair is close to the ratio of chunk counts and depends on B (B = 200, the study's probe rows, gives 2 chunks plain and 33 for A2: 16.5x; B = 128 gives 1 and 21: about 21x, the asymptotic and least flattering value). Default `--batch 128` (= one TFM chunk) is therefore pre-declared; the batch is printed with every result. P01's 8.3x for A2 (device and batch not recorded in the plan line) cannot be compared without that; the paper must state B and the device.
The LightGBM family has no per-chunk fixed cost; its multiple is dominated by Python-level repair work (PAVA, read-off) and is measured the same way.

### 3.3 Scope (smallest that yields the plan's quantity honestly) and why it is not all 14 tables on TFM
Default scope: tier-A tables, seed 0, outer fold 0, first documented constrained feature (`--features first`; `all` times every feature, k <= 4), B = 128, reps 3 (TFM family) and 11 (LightGBM family).
- LightGBM-family arms (A5, A8b, A15b, A16b), A4, A22: all 14 tier-A tables (CPU, cheap; A22 needs the TabPFN teacher label file of fold 0, copied from runs/C02-am11/labels else runs/C02-main/labels into the run's own `labels_in/`, never written to a study run).
- TFM-family arms (A2, A8a, A15a, A16a): only tables with n_train <= 1200 (`--tfm-max-train`): CPU TabPFN needs more than the machine's free RAM above that. Measured: 46950 (n_train 2400, 64 features) peaked at USS 4.31 GB with 1.15 GB free (cap 3.5 GB did not stop the first 128-row chunk: overshoot), UCI-304 was MEMCAP at 9.1 GB in the study, and the study ran TFM arms on the GPU (peak USS 2.6 to 2.8 GB, cap 4.0). On this machine free RAM moves between 3.5 and 5.2 GB because of other sessions. Pre-declared TFM tables (7): 196 (318 train), 982 (241), 1480 (456), 1510 (455), 1068 (763), 44972 (1087), 1050 (1151). The other 7 (1590, 42192, 46919, 46929, 46932, 46950, UCI-304) get no CPU TFM multiple; the paper reports E4 for the TFM family on 7 tier-A tables and says why (memory, CPU), plus the arithmetic structure of the multiple (chunk counts, s3.2) for the rest. Alternative the owner may choose: run the TFM arms on the GPU (one job, after `nvidia-smi` and the orchestrator's go); then every table is covered but the device is the study's, GPU timing is not CPU timing, and the GPU rule applies. Not done here.
- Device statement for the paper: E4 is a CPU measurement on this laptop (hardware recorded: CPU model, logical CPUs, C02_THREADS (frozen CPU items: 8), OMP/MKL/OPENBLAS threads, torch threads, LOKY_MAX_CPU_COUNT = 4, package versions, free RAM and CPU load at start). The study's TFM arms ran on cuda; a CPU multiple is not the study device's multiple.
- Real-run time estimate and budget: see s6.

### 3.4 Hygiene
CPU only (`CUDA_VISIBLE_DEVICES=-1`, `torch.cuda.is_available()` must be False or it refuses); refuses to start with free RAM < 4.5 GB or free disk < 20 GB on the output drive (`--min-free-gb`, `--min-disk-gb`); memory-guard breach in a cell (`models.guard`, `C02_USS_CAP_GB` default set to 3.5 for this run) is recorded as MEMCAP for that cell and the run continues, as in the study; resumable (one file per table, existing files skipped); refuses `--out` under C02-main, C02-am11, C02-am11-overlay; one table in memory at a time; writes `labels_in/` copies only inside its own output directory.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 4 What stays frozen

analyze_main.py, analyze_secondary.py, constants.py, verdicts.py, engine.py, executors.py, models.py, repairs.py, roster.py, report_e1_sens.py, every test of the 60-file freeze list, the primary analysis.json and secondary.json, runs/C02-main, runs/C02-am11, runs/C02-am11-overlay (read only), the plan's thresholds, the Holm family {H1, H1c, H2b}, the E1 tolerance 1e-3. Neither item adds a hypothesis, a threshold, a Holm slot or a verdict word. E4 has "no threshold" in the plan (the 10x card line is a reported fact).

## 5 Tests (staged, CPU, stubs and synthetic curves; one pytest at a time)

`CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -m pytest research/revamp/design/am13_staging/tests/test_report_e1_logit.py -q` then the same for test_run_e4_timing.py. Results: s10.
Logit (hand values in the test comments): identity and clip of `to_scale`; prob branch equals `curve_vpr`; a clear violation survives the monotone transform; the tolerance is relative to the range on the logit scale (dip 1e-4 at p = 0.003 with range 0.899: 0 of 6 pairs on the probability scale, 1 of 6 on the logit scale with range 9.104); flat rows are the probability-scale set on both scales; `vpr_from_curves_scale` prob equals `analyze_main.vpr_from_curves` and pools like it; regression tables pass through and missing curves are dropped and listed; self-check pass and fail; "grid" to "scale" wording; refusal paths; real overlay + frozen end to end (m 13, regression tables unchanged, self-check ok).
E4: counting wrapper; warm-up and reps; the multiple by hand; probe rows per input row are 21 (A2, A8a, A5, A8b) and 51 (A15a, A15b) at k = 1; the repaired predictor equals the engine constructor; A16 reads the base model once per call; refusals (study runs, free RAM, CUDA, disk); summary medians and files; the declared default arms.

## 6 Cost of the real run (measured on the dry run, extrapolated; see DRYRUN.md for the data)

Measured on the dry run (runs/C02-am13-dryrun/DRYRUN.md): a TabPFN CPU call costs one context pass per 128-row chunk, 2.1 to 2.3 s at 455 context rows (1510, whole unit 636 s with all 10 arms, reps 3) and 4.3 to 4.6 s at 1151 (1050: plain 4.26 s, A2 96.6 s = 22.7x). A table needs about (21 + 21 + 51) x B/128 chunks per rep for A2, A8a, A15a, times 3 reps, plus 2 x 7 plain calls. LightGBM-family arms: about 17 s per 2400-row table (42192) including three refits.
Estimate of the real run, default scope (7 TFM tables, all 14 for the LightGBM family and A4, A22, `--features first`): about 1 h 45 min (196 6 min, 982 5, 1480 10, 1510 11, 1068 18, 44972 22, 1050 23, LightGBM family 5), range 1.5 to 2.5 h on the shared CPU [NV: the larger tables are extrapolated from 1510 and 1050]; inside the ~2 h target. Reduced scope if wanted: TFM on 196, 982, 1480, 1510, 1068 only, about 1 h. `--features all` multiplies the TFM part by k (up to 4): not in the budget; one table (`--tables 1068 --features all`) is the suggested check of R-E3. Resumable per table; re-run the same command to continue.

## 7 Reading rules left for the statistician (not decided here)

- R-L1 Clip before the logit: [1e-4, 1 - 1e-4] borrowed from the plan's log-loss clip (l.118); alternative: no clip with an epsilon, or drop rows touching 0/1. Is borrowing it acceptable for E1?
- R-L2 Flat-row set on the probability scale (default) versus a logit-scale rule (the plan's floor is in probability units; a logit-scale floor would have to be derived).
- R-L3 "Holds" language: AM-12 words ("holds", "same class", attribution) are reused with "scale"; the plan gives the logit scale no hold rule ("reported as sensitivity"). Is "same class / class differs" with attribution enough, and is the overlay (corrected) the sole decision value with frozen printed beside?
- R-L4 H1c wording when the class differs under the logit scale: same open owner item as OQ-S25-01 (script prints classes only).
- R-E1 Batch: B = 128 (one TFM chunk) versus the study's 200 probe rows; both can be reported (`--batch`). Which is the headline, and may the multiple be reported as a range over tables without a test?
- R-E2 A CPU multiple for a study whose TFM arms ran on the GPU: wording and the 7-table TFM coverage.
- R-E3 k = 1 per-feature multiple versus the deployed k-feature predictor (additive cost ~ 1 + 21 k): report the per-feature multiple (the plan's wording) and optionally one `--features all` check on one table.
- R-E4 A22's denominator: A3 (same learner family; "about 1.0x") and A1 (the TFM it replaces) both printed.

## 8 Risks

- RAM: free RAM on the laptop oscillates around the 4.5 GB launch floor because of other sessions; the script refuses rather than starts; the real run may need a retry loop at launch (not a lowered floor). TabPFN CPU USS overshoots the cap inside a chunk (46950: 4.3 GB at cap 3.5), hence the 1200-row limit on TFM tables.
- Timing noise: shared machine (CPU load recorded at start), median of 3 for TFM arms; a very fast LightGBM call (about 1 ms) is timed 11 times; drift is exposed by the pre/post plain series. No hypothesis rests on it.
- The multiple depends on B, device, thread count and the TabPFN build; each is printed.
- A16 alpha 0.01 is not timed separately (same predict-time code path; only offset widths differ).
- A22 refit uses the TabPFN teacher labels of fold 0; if the file is missing the cell is an error row, not a guess.
- Timing run fits models again on held-out tables (already opened by the study); it writes only into its own run directory.

## 9 Apply commands (project root, quoted path; preconditions: free RAM >= 4.5 GB; no GPU job; C: > 20 GB)

```
# 1. copy (all four new; nothing overwritten)
cp research/revamp/design/am13_staging/report_e1_logit.py analysis/revamp/main/report_e1_logit.py
cp research/revamp/design/am13_staging/run_e4_timing.py analysis/revamp/main/run_e4_timing.py
cp research/revamp/design/am13_staging/tests/test_report_e1_logit.py analysis/revamp/main/tests/test_report_e1_logit.py
cp research/revamp/design/am13_staging/tests/test_run_e4_timing.py analysis/revamp/main/tests/test_run_e4_timing.py
md5sum analysis/revamp/main/report_e1_logit.py analysis/revamp/main/run_e4_timing.py analysis/revamp/main/tests/test_report_e1_logit.py analysis/revamp/main/tests/test_run_e4_timing.py   # equal to the staged md5 (s10)
# 2. tests (one pytest at a time)
CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -m pytest analysis/revamp/main/tests/test_report_e1_logit.py -q
CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -m pytest analysis/revamp/main/tests/test_run_e4_timing.py -q
CUDA_VISIBLE_DEVICES= LOKY_MAX_CPU_COUNT=4 C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -m pytest analysis/revamp/main/tests -q       # full suite, expect 257 + new
# 3. freeze (58 now? verify first: expected 60 files before, 64 after)
python -I tools/freeze_c02.py --verify
python -I tools/freeze_c02.py --amend AM13 --add --who <session id> \
  --files analysis/revamp/main/report_e1_logit.py analysis/revamp/main/run_e4_timing.py analysis/revamp/main/tests/test_report_e1_logit.py analysis/revamp/main/tests/test_run_e4_timing.py \
  --reason "AM-13: read-only logit-scale E1 sensitivity for H1 and H1c (plan l.137) and the E4 predict-time timing run (plan l.143); no change to a frozen file, no Holm slot"
python -I tools/freeze_c02.py --verify          # expected: 64 files, 0 mismatch(es)
# 4. the outputs (NEW directories; never runs/C02-main)
C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe analysis/revamp/main/report_e1_logit.py --runs runs/C02-am11-overlay runs/C02-main --out runs/C02-am13-logit
C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -W ignore analysis/revamp/main/run_e4_timing.py --out runs/C02-am13-e4 --tables <the 14 tier-A ids>   # CPU, resumable; see s6 for the time; re-run the same command to resume
```
After step 4: gate-auditor on staged-equals-applied md5 and on e1_logit.json against analysis.json and the saved curves, and on e4_timing.json against the per-table files; statistician reads s7 before any number enters the paper.

## 10 Dry run, md5 and record block

Dry run: runs/C02-am13-dryrun/ (DRYRUN.md; values NOT citable). Logit: overlay H1 0.3408 against primary 0.3420 (SUPPORT, same class, 13 of 13 tables above 0.05), H1c 0.2300 against 0.2348 (DIFFERS, same class); frozen 0.3176 against 0.3196 and 0.2012 against 0.2045, same classes; regression tables unchanged; the largest table moves are 46950 (0.465 to 0.410) and 1510 (0.422 to 0.412). E4 (1510, n_train 455, B = 114): A2 22.0x, A8a 22.6x, A15a 53.4x of plain TabPFN on CPU (21 B, 21 B, 51 B base rows), A16a about 0.6x (noisy), LightGBM-family A5 12x, A8b 17x, A15b 33x, A16b 0.9x, A4 0.4x, A22 1.1x of A3.

Staged md5 (2026-12-04): report_e1_logit.py d057c67405f57737904f1acbf845906d; run_e4_timing.py 360e40053e13c7acb493ba165fb2a207; tests/test_report_e1_logit.py 4a21071a9e3b184eab82e35427b27fab; tests/test_run_e4_timing.py 35edcb80fb049ef4429dceaa57ead979.
Staged tests (CPU, one pytest at a time): test_report_e1_logit.py 11 passed (25 s, includes the real overlay + frozen end to end); test_run_e4_timing.py 16 passed (1.2 s). Full suite not run.
`python -I tools/freeze_c02.py --verify` at the end of this work: 60 files, 0 mismatch(es) (no frozen file touched).

Record block (append to research/revamp/decisions/C02_POST_FREEZE_RECORD.md after review):
```
## AM-13 ([APPLY-TIME: controller session id], 2026-12-04 [APPLY-TIME: HH:MM] IST): read-only logit-scale E1 sensitivity for H1 and H1c; E4 predict-time timing run
Trigger. D0036 (OQ-S25-02): plan l.143 (E4 predict-time multiple per repair; l.168 "E4 reported for every repair") and l.137 (E3)(i) ("logit scale reported as sensitivity") were never produced; stored results carry no timing; the other items of OQ-S25-02 are dropped and disclosed (DEVIATIONS_POST_C02.md last section).
Change. New analysis/revamp/main/report_e1_logit.py, run_e4_timing.py and tests/test_report_e1_logit.py, tests/test_run_e4_timing.py under hash control (freeze list 60 + 4 = 64). report_e1_logit: VPR of classification tables recomputed from the saved A1 and A3 grid curves on logit(clip(p, 1e-4, 1 - 1e-4)), tolerance 1e-3 of the row range recomputed on the logit scale, 21-point grid, flat-row set of the primary, regression tables unchanged; H1 and H1c classes (s4, no Holm, attainability) against the registered primary class, matched primary and attribution as AM-12; overlay (corrected) first, frozen beside. run_e4_timing: CPU timing of the deployed predictors (A2, A8a, A5, A8b via engine.compose_additive_repair; A15a, A15b via engine.a15_predictor; A16a, A16b via engine.a16_fit; A4, A22 as natives) against the plain base predict, seed 0, outer fold 0, first constrained feature, batch min(128, test rows), median of 3 (TFM) or 11 (LightGBM) calls; TFM family on the 7 tier-A tables with n_train <= 1200 (CPU memory), LightGBM family on all 14; hardware, threads, batch and probe rows recorded.
Rules used (statistician, not the controller): [APPLY-TIME: STAT_AM13_READING_S27.md rulings on R-L1..R-L4, R-E1..R-E4].
Gates. [APPLY-TIME: GATE_AM13_STAGED_S27.md, GATE_AM13_APPLY_S27.md]. Tests: [APPLY-TIME: pytest results, full suite].
Outputs. runs/C02-am13-logit/e1_logit.json, E1_LOGIT.md; runs/C02-am13-e4/results/*.json, e4_timing.json, e4_multiples.csv, E4_TIMING.md [APPLY-TIME: values copied from the files].
Not changed: analyze_main.py, analyze_secondary.py, constants.py, engine.py, executors.py, models.py, report_e1_sens.py, any frozen file, any threshold, the Holm family, the primary verdict wording. Dropped and disclosed (D0036): E1 (iii) 20 and 100 neighbours, E3/H3 admission check, rows-with-violation and wrong-sign cost, E9 ablations other than no-augmentation, price of A10/A11a-d, tuned hyper-parameters, A18-A20 floor contrasts.
```


## Revision S27b (2026-12-04, PRP4-S27-am13fix): reviews GATE_AM13_STAGED_S27 (F1-F6) and STAT_AM13_READING_S27 (R1-R4) built in; STILL STAGED, NOT APPLIED
History above is kept unchanged. Where this section and the text above disagree (s3.3, s9, s10), this section wins.

What changed (staged files only; no frozen file touched, `freeze_c02.py --verify` = 60 files, 0 mismatches).
- report_e1_logit.py (R1): per classification table and arm the number and share of curve points clipped at 1e-4 or 1 - 1e-4, and the number of flat rows removed (the probability-scale set), are saved in e1_logit.json (table_info: n_points, n_clipped, share_clipped, n_flat_removed) and printed in E1_LOGIT.md as a new table with the sentence "flat rows were identified on the probability scale and the same rows removed on the logit scale". No change in any value.
- run_e4_timing.py (F1, F2, F5, F6, R2): (a) per-cell fields: B below the headline 128 (stratum), base-row ratio to plain, absolute added ms, per-rep min and max of repaired and plain, plain pre-series and post-series medians, drift ratio and drift flag (post/pre above 1.5 or below 1/1.5), flag "plain median under 1 ms"; (b) E4_TIMING.md and e4_timing.json: one row per arm and B stratum (B>=128 and B<128 never pooled in one median; the old pooled entry stays in summary_by_arm only with mixes_B = true), B min-max and n_train min-max per row, median plain and repaired seconds, median added ms with range, the note "sub-millisecond denominator, ratio indicative only" for plain median under 1 ms, LightGBM-family (denominator A3) drift cells listed and not used in the median (TFM-family drift stated, cell kept), counts of cells above 10x and above 100x, "TFM-family coverage" line with the tables timed and the tables skipped with the cause (tfm_skipped), a per-table block (task, n_train, B requested and effective, timed feature, TFM timed or not), the sentences "CPU measurement; the study ran TFM arms on cuda" and "first documented constrained feature per table (k = 1)" and "one seed, one fold, one timed feature per table"; (c) stdout: full hardware JSON at launch and, per table, task, n_train, effective B, requested B and timed features (and B and n_train in the "done" line); (d) preflight refuses unless torch_cuda_available is False (F6: None no longer passes). F5 is met by the sub-ms note and drift exclusion plus the apply command below (`--reps-fast 31`); the code default of --reps-fast stays 11.
- tests (R3, F1): 35 passed in 20 s (test_report_e1_logit.py 16 + test_run_e4_timing.py 19; see below). New: `_scale_words` through the real AM-12 `holds()` for all four attribution cases, H1 and H1c, never prints "grid"; clip and flat counts; cell diagnostics (drift, sub-ms, added ms, row ratio); summary stratification, drift exclusion, TFM coverage and B range in the md; preflight with unknown CUDA state.

New staged md5 (2026-12-04, supersede s10): report_e1_logit.py 1b010f058e267b7dd1d38cd5fa532ac1; run_e4_timing.py 1b795c1b3537b019b7c9600826c48753; tests/test_report_e1_logit.py 5b7392d5b4ca03f94fc0156996b7ec0a; tests/test_run_e4_timing.py 8d644f4630a861a8a468e0fadb8bcb00.

Corrections of stale wording (F3, F4, N1, R4).
- s9 step 3 comment "58 now? verify first": the count is 60 now (verified 2026-12-04), 64 after AM-13.
- s9 step 4 E4 command must read: `C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -W ignore analysis/revamp/main/run_e4_timing.py --out runs/C02-am13-e4 --tables <the 14 tier-A ids> --features first --reps 3 --reps-fast 31 --reps-plain 7` (default batch 128; R4 of the statistician; pre-declared). Before the 14-table run the apply auditor runs one table (`--tables 1510 --out runs/C02-am13-e4-check`) to see the md output; a directory used only for that check is not citable.
- s9 step 2 "expect 257 + new": new tests are 35 (19 + 16), full suite not run in this revision.
- s10: the first E4 dry run (runs/C02-am13-dryrun/e4) used a version of run_e4_timing.py from before `--reps-plain` and before these changes. The staged-as-hashed script above ran end to end on table 1510 in runs/C02-am13-dryrun/try2/ (521 s, 10 cells, no error; B = 114, n_train 455; free RAM 11.4 GB at start; the md was then re-generated with --summarise after a one-line column-format change of run_e4_timing.py, whose final md5 is the one above). Dry-run values are NOT citable (A2 17.9x, A8a 16.6x, A15a 35.7x of plain TabPFN on CPU; A16a 0.79x; LightGBM family A5 11.6x, A8b 19.3x, A15b 26.3x, all flagged sub-millisecond; between the first and the second dry run the same cell moved from 22.0x to 17.9x because the plain TabPFN call moved from about 1.5 to 2.2 s: this is the machine drift the drift flag reports).
- Record block and s3.3 add (F4): "E4 times the first documented constrained feature per table (plan: per constrained feature; one table with `--features all` is an optional R-E3 check, not part of the median)"; "A16a and A16b are timed although D0038 names A2, A8a and A15a only"; "batch B is min(128, test rows) and differs among tables (61 to 114 rows on 196, 982, 1480, 1510); the summary separates B >= 128 from B < 128"; "CPU measurement, not the study's GPU"; "the AM-13 reading rules were fixed after the dry run was seen" (statistician disclosure). N1: both scripts accept the environment variable AM13_FROZEN_DIR to redirect the import directory of the frozen modules (used by the tests; same as AM-12); say so in the Record block. The E1 logit reading follows STAT_AM13_READING_S27 rulings 1 to 3 (clip accepted, flat rows from the probability scale, classes read as AM-12 with "scale" for "grid").
- Gate G3 note on 1c/d/5/6: items (c), (d) and the disclosure of tfm_skipped now sit in the output (E4_TIMING.md); the remaining apply-gate items are unchanged (md5 staged equals applied, 64 files, pytest of the applied tree, full suite).

## Revision S27c (controller PRP4-S27, 2026-12-04 ~04:35 IST; wording only, no staged file or md5 changes; closes GATE_AM13_STAGED_RECHECK_S27 wording fixes 1-3)
Record-block sentences (these replace the [APPLY-TIME] placeholders of the Record block above for the Record entry written at apply):
- Scope: E4 is timed on the first documented feature of each table (k = 1); A16 is timed in addition to the plan's repair list; B = min(128, test rows), which is 61 to 114 on tables 196, 982, 1480, 1510; timings are on CPU (CUDA_VISIBLE_DEVICES empty), whereas the study's model runs used CUDA; TFM-family arms on 7 of 14 tier-A tables (D0038); the AM13_FROZEN_DIR override exists for tests only.
- The statistician's reading rules (STAT_AM13_READING_S27.md) were fixed after the dry run had been seen; disclosed.
- Between-run variability: a single-cell multiple varied by about 20 % between two runs on the same machine (table 1510, A2: 22.0x against 17.9x; plain TabPFN predict 1.5 s against 2.2 s; dry runs, not citable). The drift flag is within-cell only and does NOT detect this; the earlier phrase in Revision S27b that "the drift flag reports" it is corrected here. E4 multiples are therefore quoted as ranges with the per-rep spread (json repaired_min_s/max_s, plain_min_s/max_s), never as point values.
- s9 step 2: expected full suite = 257 + 35 tests.

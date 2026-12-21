# C02 post-freeze record and amendments (append-only; the frozen files are never edited)

The freeze is research/revamp/decisions/C02_FREEZE.md (2026-11-19 10:47 IST, 29 files, md5 list 54706179f2f285dd0d6d1aac4e767b00). Under plan s9,
every change after it is a dated entry here, with a reason. This file is not in the freeze list. Data-side deviations are in
research/revamp/reports/DEVIATIONS_POST_C02.md (data-steward).

## PF-01 (PRP4-S16 controller, 2026-11-19 ~11:20 IST): closure of GATE PREREG fixes F-1 to F-9 (reports/GATE_PREREG_S16.md)
No held-out number exists; nothing below changes a threshold, direction, family, tolerance or number.

- F-1 (precedence). Where the plan's older text in s3, s4, s5 or s8 differs from s10, s10 governs. In particular: s4 lines 149-150, 152, 156-157,
  160, 172 and 176, and s5 lines 179-181, which speak of Holm over four, HDI as confirmatory, "9 tables", "6 of 9" or "3 of 9", "2^9 = 512" and
  "four tests", are read as s10.1, s10.7 and s10.18 state them: the family is {H1, H1c, H2b}, Holm over three, HDI is estimation only,
  m_A = 14, and the counts are 9 of 14 and 5 of 14. s3 line 136 ("A15 ... with its random references") reads as s10.20 item 3 states
  it: fixed per-(fold, feature) references. s8 item 13 (sequential PAVA as the control) reads as s10.18 states it: the additive rule, with
  nesting only as the exploratory S1/S2 checks. The frozen code follows s10 (constants CONFIRMATORY_FAMILY, HOLM_K = 3, M_A = 14).
- F-2 (row cap). s8 item 23 at plan line 256 (STAT-C02H-5 D8) governs over the earlier wording at s5 line 187. H2b on uncapped tables is
  descriptive and changes no verdict word, with an estimate and exact interval only if at least 6 such tables. The list of capped tables is not
  part of the freeze. It is recorded in the post-freeze analysis/revamp/main/table_meta.json (`capped_tables`), whose sha256 the data-steward
  records in DATA_AUDIT_C02.md and DEVIATIONS_POST_C02.md.
- F-3 (P3-01). The plan's s10 line 333 says "P3-01 countersigned by gate-auditor". That line was written before the event. The countersign
  happened at GATE PREREG, 2026-11-19 ~11:00 IST (reports/GATE_PREREG_S16.md section 5, `P3-01 COUNTERSIGN: yes`). Its search log is
  reports/P3_01_SEARCH_LOG_S16.txt (md5 6adc57decbd2b29e310b4698eb5a7779). Conditions carried forward: no K or tuning decision may read
  46919 or 46929, and without-46919 and without-46929 stay in S. DECISIONS.md has the matching line.
- F-4 and F-5 (clarification of s10.20). The time "~10:50 IST" in the last plan line is wrong. The line was written at about 10:44 IST (the plan
  mtime is 10:44:34), before the 10:47 freeze. The statistician countersigned the clarification: reports/P3_08_CARD_STAT.md, last line,
  `COUNTERSIGN P3-08-CLAR: accept`. The remaining risk named there is a fault specific to a later feature, such as a categorical one.
- F-6 (S1 in the freeze record). S1 (plan s10.18) on development table 37 (k = 2, real TabPFN-3.5 on CPU, 20 probe rows x 5 folds, seed 0):
  the median |additive - nested| is 0.83 % of the output range, and the relative loss difference (nested - additive)/additive is -0.54 %.
  Source: runs/P3-S1-B1-dev/summary.json, ledger X0017. Since |0.54 %| > 0.5 %, the paper states it in one sentence (s10.18). The A15
  reference seed form in the frozen code is RandomState([seed x 100 + fold, column]), with a third element (the tag 1 or 2) for the
  exploratory a15_refseed draws (reports/LAB_S16_P308.md open items 2-3). A15_N_REF = 50 random values plus the row's own value (a
  51-point path).
- F-7 (freeze guard). (i) Before every held-out launch, `python -I tools/freeze_c02.py --verify` must print 0 mismatches. The launcher runs
  it first and does not start the run otherwise (procedure; run_main.py checks only that the freeze file exists and that the environment
  matches requirements.lock). (ii) The 29 frozen files and C02_FREEZE.md/.md5 were set read-only (Windows attribute R) at about 11:20 IST.
  This changes no content and no md5.
- F-8 (licences, RT F4; COMPAS mapping, RT F10). TabPFN-3.5 weights: licence "tabpfn-3-5-license-v1.0", read on the model card
  https://huggingface.co/Prior-Labs/tabpfn_3_5 on 2026-11-19 ~11:15 IST. It permits research, testing, evaluation and internal benchmarking.
  It forbids any commercial or production use of the model, its derivatives and its outputs. The checkpoint used,
  tabpfn-v3.5-20260909.safetensors (sha256 in CHECKPOINTS.sha256), is the card's default. Access is gated and was accepted through the
  package's browser licence flow (tabpfn/browser_auth.py). Our use, a non-commercial academic study that publishes aggregate results, falls
  inside the research permission, and the paper states the licence. The inference code tabpfn 10.0.0 is Apache-2.0 (dist-info LICENSE),
  Copyright 2026 Prior Labs GmbH. TabICLv2 is BSD-3 (plan s2 row A13). COMPAS (42192) name mapping: checked at GATE DATA against the
  data-steward's feature-name check in DATA_AUDIT_C02.md. It stays open until then.
- F-9 (constants). constants.SENS_CONCORDANCE lists "leave_one_out". That contradicts the closed set S of s5 line 186, where leave-one-out
  "change[s] no word". The constant is never read; analyze_main builds S from its own names. The closed set S of s5 line 186 governs. The
  exploratory a15_refseed item needs n_rows per tier-A table in table_meta.json, which the data-steward writes.

AI-use: Claude Opus 5.5 (controller PRP4-S16); sources: reports/GATE_PREREG_S16.md, P3_08_CARD_STAT.md, the TabPFN-3.5 model card (built-in
browser), the tabpfn 10.0.0 dist-info; files touched: this file, DECISIONS.md (one line), file attributes of the frozen files.

Correction to PF-01 (PRP4-S16, 2026-11-19 11:08 IST): the times "~11:20 IST" (PF-01 heading and F-7) and "~11:15 IST" (F-8) are wrong. PF-01 was
written at about 11:01-11:02 IST (sync event #293 is 11:02); the TabPFN-3.5 card was read at about 11:00 IST and the read-only attribute set at
about 11:02 IST. The content is unchanged.

## AM-01 (PRP4-S16 controller, 2026-11-19 11:08 IST): post-freeze code amendment for data compatibility, before any held-out unit has run
Trigger: reports/DATA_AUDIT_C02.md and DEVIATIONS_POST_C02.md POST-D1 to D7 (data-steward, after the 10:47 freeze), plus a controller check of the
frozen code against the stored schemas (column names only; no values read). The frozen code cannot run three tier-A tables: executors.signed_features
(line 53) needs the sign-file text to equal a column name, but the VERIFIED rows of 1480 ("V3 (total bilirubin; UCI column order)" and so on) and
1510 ("V1 (mean radius)") carry annotations; and data_loader.load_table (line 59) refuses UCI-304 (not on OpenML), whose loader the plan calls "a
separate, freeze-time step" and which was never written. Four tier-B tables fail on string columns (POST-D1). Every rule below is mechanical and
fixed before any model has seen a held-out row. It reads only schemas and source descriptions and changes no hypothesis, threshold, arm,
tolerance, seed or endpoint.
1. Feature resolution (executors.signed_features). A sign-file feature resolves to (a) the column of the same name; else (b) the text before the
   first " (", if that is a column; else (c) table_meta[table]["feature_map"][text], written from the schema and the OpenML or UCI description
   only (44990 "bathrooms" -> bathroom; 46920 "departure delay" -> DepartureDelayinMinutes, "arrival delay" -> ArrivalDelayinMinutes; 46962
   "Debt_ratio_% (name per plan)" -> Debt_Ratio_Percent; 1068 "V (Halstead volume)" -> V). A group item that names no single column (44 "capital
   run length", "spam-word frequencies"; 44992 "clocks", "core counts") is not constrained. It is counted as unresolved and reported (tier B only,
   descriptive). An unresolved VERIFIED feature of a tier-A table still raises. Resolution happens before the cap of 4 in sign-file order. The
   UNVERIFIED rows of 1510 (perimeter, area, concavity) are not used, because tier A uses VERIFIED rows only, so the inferred V3/V4/V7 mapping
   is not needed.
2. String feature columns (data_loader). An object or string feature column becomes a categorical (codes, cat = True), as OpenML nominal columns
   already are. Columns listed in table_meta[table]["drop_cols"] are dropped as identifiers (44974 "id"). Columns in table_meta[table]["date_cols"]
   become numeric days since the earliest date in the table (46940 Dt_Customer). This applies to 44962 (month, day), 44974, 46940 and 46956
   (ghazard), all tier B.
3. UCI-304 loader (data_loader, branch for on_openml false). Verify the zip sha256 against table_meta; read blogData_train.csv only (header=None,
   columns A1..A281; target A281, regression). The 60 test files are not used. The source split is temporal; the train file is the published
   training set; stated in the paper. Then follow the OpenML path from deduplication on: drop duplicates, the same column rules, and the seeded
   3000-row cap. Extraction, if any, stays in data/raw/uci_304/.
4. Positive classes (POST-D2). For a classification table, pos is the class whose probability the sign-file direction refers to (the event class
   of the source quote). The data-steward's choices in table_meta.json are checked at GATE DATA by the gate-auditor, using only the OpenML or UCI
   descriptions and the sign-file quotes: for every tier-A classification table (1050, 1068, 1480, 1510, 1590, 42192, 46919, 46929, 46932, 46950,
   982), and at least 46920 in tier B. A changed pos is a table_meta edit recorded in DEVIATIONS_POST before any unit runs.
5. Leakage candidates (POST-D7, tier B: 44960 cooling_load, 44990 cost components, 44974 umem). Tables are used with the feature set as published
   (OpenML/TabArena). No column is removed post hoc. The tier-B results that involve them are descriptive and carry a footnote naming the column.
6. Earlier-paper tables (POST-D6). 44956, 44972 (tier A), 44974, 44984, 44990, 44992 and 45012 were used in the earlier degrees-of-freedom paper
   (a different question, no monotonicity analysis). The gate-auditor checks at GATE DATA that no C02 development, pilot, tuning or sign decision
   read them (grep of C02 runs and pilots, as for P3-01).
7. Row counting (POST-D5). n is counted after deduplication, as the loader does; capped_tables (18) stands.
8. Freeze mechanics. The original freeze (C02_FREEZE.md and .md5) is never rewritten. Files changed by AM-01 get new hashes in
   research/revamp/decisions/C02_FREEZE_AM01.md5, with a header that names AM-01. tools/freeze_c02.py --verify applies the base list and then
   every amendment list in name order, and reports any file whose hash matches neither. Only the files AM-01 needs are unlocked (read-only
   cleared) and re-locked after.
9. Tests: feature resolution (a)/(b)/(c), group-item skip, and a tier-A raise; the string, identifier and date rules on synthetic frames; UCI-304
   loader column naming and sha256 refusal on a synthetic zip; the full suite.
Validator: gate-auditor at GATE DATA. No statistician sign is required (no statistical quantity is defined here); the auditor may ask for one.


## AM-03 (PRP4-S18 controller, 2026-11-19 19:18 IST): arms A11b (calibrated lattice) and A11e (calibrated linear) enabled by the owner's approval OI-035, before any held-out unit has run either arm
Trigger: owner approval OI-035 (CPU torch 2.5.1 and pytorch-lattice 0.2.0 into a separate Python 3.12 venv). The plan (C02_HELDOUT_PLAN.md l.76,
l.114, l.185, l.247, l.303) names A11b a limitation "unless approved"; the approval removes the condition. Decision on the width of A11b: debate
research/debates/2026-11-19-PRP4-S18-a11b-lattice-width, VERDICT.md, option d. The changes are mechanical and fixed before any A11b or A11e result
exists. No A11b or A11e result has been seen: neither arm has run on a held-out table, only on synthetic data in unit tests and timing runs
(lab-S18-am03 report LAB_S18_AM03.md). No hypothesis, threshold, tolerance, seed, endpoint or other arm changes.
1. Environment. venv C:\Users\Shlok\envs\prp4-lattice312 (CPython 3.12.14, torch 2.5.1+cpu, pytorch-lattice 0.2.0, numpy 1.26.4); pip freeze in
   analysis/revamp/main/env/lattice312_freeze.txt. The main venv is unchanged.
2. New files. lattice_bridge.py (fit_lattice, fit_calibrated_linear, lattice_space, linear_space, persistent worker, timeouts, process-tree kill),
   lattice_worker.py (runs in the venv), tests/test_lattice_bridge.py, env/lattice312_freeze.txt.
3. A11b, as in the plan. One CalibratedLattice (per-feature monotone piecewise-linear calibrators, lattice size 2, SIMPLEX interpolation, Adam, 50
   epochs, batch 64). K = 16 = author defaults (lr 1e-3, 5 keypoints, no output calibrator, no weight decay) plus 15 scrambled-Sobol draws (seed 0)
   over learning rate (log, 1e-3 to 1e-2), width (num_keypoints 5, 10, 20), depth (2 or 3 stages; 3 adds an output calibrator of 10 keypoints) and
   weight decay (log, 1e-6 to 1e-2); 80/20 inner hold-out and refit; median imputation fit on training folds (plan l.185). Cap: a single lattice has
   2^d parameters, so A11b runs on tables with at most 20 non-constant features (measured fit time 27 to 41 s at d = 20, n = 3000, and about 16 times
   more per 4 further features); wider tables record A11b as a named limitation in named_limitations (mono_nets runs on tier A seed 0: by table_meta n_features, 7 of the 14 tier-A tables run A11b -- 196, 1480, 46929, 44972, 42192, 982, 1590 -- and 7 do not; the rule itself is applied to the loaded non-constant columns). Reason for the
   cap: debate verdict above; pytorch-lattice 0.2.0 has no ensemble model, and an own ensemble would be a different arm.
4. A11e (new, exploratory, descriptive). pytorch-lattice 0.2.0 CalibratedLinear (package model, no feature cap, no 2^d kernel): monotone calibrators
   in the sign-file direction, a sign-constrained linear layer, optional output calibrator. Same protocol as A11b (the same K = 16 configurations,
   80/20 inner hold-out, refit, median imputation, training settings); runs in ex_mono_nets beside A11a to A11d on every table. Reason: the width
   selection of A11b leaves a subset of tables without a coverage figure for the calibrated-model family; A11e gives every table one. A11e is never
   pooled with A11b, appears only in descriptive tables and carries the label exploratory. It is not a confirmatory or price arm and enters no
   endpoint, verdict or multiplicity count.
5. Code changes to frozen files. executors.py: import lattice_bridge as LB; build_fit: the A11b raise is replaced by the capped holdout_search, and an
   A11e branch is added; ex_mono_nets iterates A11a to A11e and moves the `continue` inside the except branch; module docstring. roster.py: ARMS gets
   A11e, A11b loses the stale `blocked` text, ITEMS["mono_nets"]["arms"] gains "A11e". tests/test_executors.py: the stub test forces the cap to 3
   to see the NamedLimitation; the mono_nets test now expects A11a to A11e. grep for "A11d" found no other enumeration (analyze_main.py, verdicts.py,
   endpoints.py, engine.py, stats_exact.py, run_main.py, constants.py, main_config.json: no hit; e10_cp lists its own arm tuple, unchanged on purpose;
   analysis reads arm names from the rows).
6. Freeze mechanics. New hashes in research/revamp/decisions/C02_FREEZE_AM03.md5 via
   `python -I tools/freeze_c02.py --amend AM03 --add --who PRP4-S18 --reason "A11b calibrated lattice (cap 20) and A11e calibrated linear, OI-035"
   --files analysis/revamp/main/executors.py analysis/revamp/main/roster.py analysis/revamp/main/tests/test_executors.py
   analysis/revamp/main/lattice_bridge.py analysis/revamp/main/lattice_worker.py analysis/revamp/main/tests/test_lattice_bridge.py
   analysis/revamp/main/env/lattice312_freeze.txt`
   (--add for the four new files). The base, AM-01 and AM-02 lists are not rewritten. Unlock only executors.py, roster.py and
   tests/test_executors.py (read-only cleared) for the patch and re-lock after.
7. Tests. 17 bridge tests (12 for A11b, 5 for A11e: K = 16 equals the A11b configurations, shapes, exact monotonicity on a probe grid, no feature cap,
   NaN equals the median, worker cleanup); the full suite; the amended executor tests.
Validator: gate-auditor (no statistician sign needed: no statistical quantity is defined).
Status: recorded 19:18 IST by the controller before the code is applied; the code is applied only between GPU jobs (no GPU unit imports a half-patched file) and no A11b/A11e unit runs before the gate-auditor check.
AM-03 gate fixes (gate-S18-am03, reports/GATE_AM03_S18.md, PASS-WITH-FIXES; applied by PRP4-S18 at 19:58 IST, before the code was hashed and before
any A11b/A11e unit):
- F1. E10 (plan l.145) lists "A11a-A11d" among the constrained models of the ceteris-paribus probe. The frozen e10_cp tuple left out A11b only
  because A11b was a named limitation. Now that A11b runs, it is added to the e10_cp tuple in executors.py and roster.py (plan-faithful). On tables
  above the 20-feature cap the E10 A11b fit records the NamedLimitation in arm_errors (missing-arm rule F8). A11e is not in the plan's E10 list and
  stays out of E10. tests/test_executors.py::test_e10_runs_available_arms now expects A11b.
- F2. The A11e roster entry carries exploratory=True (machine flag) in addition to its label.
- F3. RAM. The lattice worker (one per process, about 0.3 to 0.4 GB RSS measured on synthetic data) is a child process, so it is outside the
  per-process USS cap of models.guard; it is covered by the system free-RAM floor (0.5 GB for CPU items). Parallel CPU units each start their own
  worker, so the controller counts 0.4 GB per parallel mono_nets or e10_cp unit when sizing CPU parallelism.
Tests after application: full suite 174 passed (157 earlier + 17 bridge tests), plus the amended E10 test.

## AM-04 (PRP4-S12 controller, 2026-11-20 ~14:20 IST): the GPU-class free-RAM rule is applied at launch, as the plan says, before any tfm_grid unit has completed
Owner decision (AskUserQuestion, 2026-11-20 ~14:10 IST): "Amend code to plan (Recommended)".
1. Finding. Plan s10.4 (topic/C02_HELDOUT_PLAN.md l.289-290) says GPU-class TFM items get a 4 GB USS host cap and "launch only at >= 4.5 GB free
   RAM". The frozen code (roster.memory_limits -> C02_FREE_MIN_GB = 4.5 -> models.guard) applied the 4.5 GB as a floor during the whole unit. A CUDA
   TabPFN unit uses about 2.6 GB of host memory (P07 GT1), so free RAM fell below 4.5 GB once the model loaded. tfm_grid unit 196__s0 started
   33 times between 21:05 and 21:42 IST on 2026-11-19 and once at 14:01 IST on 2026-11-20 (runs/C02-main/logs/tfm_grid_20261119-2105.out and
   tfm_grid_20261120-1401.out). Every attempt ended through the clean free-RAM exit (uss 1.30-1.38 GB, free 2.57-3.53 GB); 0 results, 0 errors.
   The stricter behaviour was not a plan choice; GPU job 1 (jitter) passed under it because its units are lighter.
2. Change (code to plan; the plan text is unchanged). constants.py: GPU_TEACHER_MIN_FREE_GB = 4.5 stays as the launch threshold; new
   GPU_RUN_MIN_FREE_GB = 1.0 is the floor during a GPU-class unit. roster.memory_limits returns launch_free_gb (4.5 GPU class, 0.5 CPU class) and
   min_free_gb (1.0 GPU class; 0.5 CPU class, unchanged). run_main.launch_check refuses to start a unit below launch_free_gb (MemGuard kind 'free',
   clean exit 3, the --drive loop waits and relaunches) and runs before the table is loaded. The 4 GB USS host cap (MEMCAP), the CPU 2.5 GB cap and
   every statistical quantity are unchanged. No GPU-class tfm_grid unit has a result, so nothing is re-run or discarded.
3. Safety. The 1.0 GB floor still stops a unit cleanly if another program takes the memory; the unit itself stays bounded by the 4 GB USS cap.
4. Tests. tests/test_runner_loader.py::test_memory_limits_tfm_gpu_class_p3_02 expects the new dict; new test_launch_check_am04 (launch refused at
   4.4 GB, allowed at 4.6 GB, in-run floor 1.0 GB, CPU class unchanged); full suite.
5. Freeze mechanics. `python -I tools/freeze_c02.py --amend AM04 --who PRP4-S12 --reason "GPU free-RAM rule at launch per plan s10.4"
   --files analysis/revamp/main/constants.py analysis/revamp/main/roster.py analysis/revamp/main/run_main.py
   analysis/revamp/main/tests/test_runner_loader.py`. Only these four files were unlocked; they are re-locked after hashing. This record file is not hashed.
Validator: gate-auditor. Status: applied between GPU jobs (driver PID 64740 stopped ~14:12 IST, no unit running); relaunch only after the gate line.
Tests after application (14:50 IST): test_runner_loader.py 21 passed; full suite 174 passed, 1 failed: test_lattice_bridge.py::
test_worker_exits_when_parent_pipe_closes, a lattice-worker exit-timing test that AM-04 does not touch. Re-run alone, it passed in 5.4 s, and it had
passed in the AM-03 re-check at 13:3x IST, so it is read as a timing flake under full-suite load (not fixed here; noted for the gate).
C02_FREEZE_AM04.md5 written 14:54 IST (4 files); verify base+AM01-AM04 = 37 files, 0 mismatch; the four files re-locked read-only.
Gate: research/revamp/audits/GATE_AM04_S20.md, `GATE AM04: PASS`. Its minor note that the test file is not hashed was checked and does not hold:
C02_FREEZE_AM04.md5 line 6 lists tests/test_runner_loader.py (1a030c67...), equal to its md5sum. Its note that a unit needs about 5 GB free
to survive launch was made under the pre-AM-04 rule; under AM-04 a unit of about 2.5 GB USS started at >= 4.5 GB free leaves about 2 GB, above the
1.0 GB floor. (The 1401 log shows 29 attempts before the stop, not one: uss 1.2-2.6 GB, free 2.7-4.5 GB.)

## AM-05 (PRP4-S12 controller, 2026-11-20 ~16:15 IST): the run-time stop rule (plan s10.20 item 2) fired on every seed-0 tfm_grid unit; (a) a NaN bug in the unshared A15 reference, (b) a self-calibrated allowance for the TFM's batch-size noise
Trigger. tfm_grid relaunched 14:56 IST under AM-04 (log runs/C02-main/logs/tfm_grid_20261120-1456.out). Seeds 1 and 2 of 196 and 982 completed;
the seed-0 units raised the stop rule: 196 A15a 'weight' diff 5.3 on 5 of 5 rows; 982 A2 'trestbps' 1.02e-4 on 5 of 5; 1050 A2
'CYCLOMATIC_COMPLEXITY' 9.49e-5 on 1 of 5 (results/<t>__s0__tfm_grid.ERROR.txt). The driver (PID 13288) was stopped ~15:31 IST. Diagnosis:
runs/C02-debug-stoprule/REPORT.md (lab-engineer, CPU, deterministic stand-in model; scripts and outputs in the same folder).
(a) Bug (AM-05a). engine.own_index (argmin |xg - own|) returned the first NaN whenever the sorted A15 path held a NaN, so the UNSHARED a15_predictor
   misplaced the row's own value; the shared path (_own_pos, searchsorted) was right. Table 196 has 6 NaN in the constrained 'horsepower'.
   Reproduced on CPU without TabPFN (b_196_gb.txt: fires, 1.92 on 5 of 5); after the fix the same script does not fire on any fold (controller
   re-run 2026-11-20 ~16:10 IST, real engine code). Fix: own_index counts path values below the own value, NaN last (consistent with np.sort and
   searchsorted). It also corrects ex_e1b_joint, which deploys a15_predictor (not yet run). Deployed tfm_grid values are not touched: they come
   from A15Shared and node_grid_curves; the unshared predictors are called only inside the check. The completed s1/s2 units of 196 and 982 stand.
(b) Tolerance (AM-05b; owner decision 2026-11-20 ~16:05 IST, AskUserQuestion: "Self-calibrated (Recommended)"). The 982 and 1050 failures are not
   logic errors (deterministic model on CPU: no firing). TabPFN on CUDA gives outputs that depend on batch size at about 1e-4; the check compares
   curves from the 200-row x 21-point deployed batch with the unshared predictor on 5 rows, and on near-flat rows 1e-3 x row range is below that
   noise. ex_jitter measures same-size repeats and permutations only, so the s10.12 floors do not cover a batch-size change (1050: floor 0).
   Change: _stop_check also evaluates the BASE model's curve on the same m rows alone and takes d0 = max |base curve in the deployed batch - base
   curve on the m rows alone|; each row admits max(the frozen allowance, STOP_RULE_BATCH_MULT x d0) with STOP_RULE_BATCH_MULT = 10. A deterministic
   base model gives d0 = 0, i.e. the frozen rule. Logic errors of the size seen on 196 (0.5 to 5) stay far above 10 x d0 (about 1e-3). Condition (i)
   (exact 0 VPR of A2/A5 at k = 1 on the unshared curve) is unchanged. No confirmatory quantity, tolerance of any endpoint, or Holm family changes:
   this allowance is used only by the run-time check. Cost: one extra base curve of 5 rows x 21 points per checked (arm, fold) at seed 0.
Files: analysis/revamp/main/constants.py (STOP_RULE_BATCH_MULT), engine.py (own_index; _stop_check(..., predict, base_shared); the call site
   passes predict and base_F.get(c)), tests/test_shared_eval.py (test_own_index_nan_aware_am05a; test_stop_check_admits_base_batch_noise_but_not_
   logic_error_am05b; earlier positional calls unchanged, d0 = 0). Rerun: the three seed-0 ERROR units with --retry-errors after the gate.
Tests: test_shared_eval.py + test_additive_repair.py 47 passed; full suite 177 passed, 0 failed (2026-11-20 ~16:25 IST). Existing results: only
jitter (31) and tfm_grid (4 done, 3 ERROR) exist; neither calls a15_predictor, so AM-05a changes no stored value. C02_FREEZE_AM05.md5 (3 files);
verify base+AM01-AM05 = 37 files, 0 mismatch; files re-locked. Validator: gate-auditor (with a statistician read of (b)).
Gate: research/revamp/audits/GATE_AM05_S20.md, `GATE AM05: PASS-WITH-FIXES (R1 record d0; R2 cap on 10 x d0)`; both fixes are applied as AM-06.

## AM-06 (PRP4-S12 controller, 2026-11-20 ~16:45 IST): GATE AM05 fixes R1 and R2, before tfm_grid resumes
- R1. _stop_check prints one line per check, "stop-check d0 arm=... feature=... k=... d0=... base_span=...". It reaches the driver's .out log,
  because the unit's stdout is inherited, so every d0 used is on disk.
- R2. If d0 > STOP_RULE_D0_MAX_REL x span, with STOP_RULE_D0_MAX_REL = 0.01 and span = ptp of the base curves over the m checked rows and all
  grid points, the unit stops with "STOP RULE (plan s10.20 item 2, AM-06)". The batch allowance therefore cannot exceed about 10 % of the base
  output span, and the check cannot become vacuous. A base model that is constant across the 5 rows and the grid (span 0) with any batch noise
  stops too; that is the conservative side.
Files: constants.py (STOP_RULE_D0_MAX_REL), engine.py (_stop_check), tests/test_shared_eval.py (test_stop_check_d0_ceiling_am06).
Tests: test_shared_eval.py + test_additive_repair.py 48 passed. The CPU reproductions with the deterministic stand-in (runs/C02-debug-stoprule/repro_b.py) on
196, 982 and 1050 do not fire. Full suite 178 passed, 0 failed. C02_FREEZE_AM06.md5 lists 3 files; verify base+AM01-AM06 = 37 files,
0 mismatch; the files are re-locked. Validator: the gate-auditor's re-check of R1 and R2.
Gate: GATE_AM05_S20.md, section "AM-06 re-check": `GATE AM05 RECHECK: PASS`.

## AM-07 (PRP4-S12 controller, 2026-11-20 ~17:30 IST): d0 also measures batch-POSITION noise; the AM-05b decision applied as intended
Trigger. Relaunch at 16:11 IST (log runs/C02-main/logs/tfm_grid_20261120-1611.out).
- 196 s0 passed (d0 = 0; the NaN fix was the cure).
- 982 s0 passed (d0 1.0e-4 to 2.4e-4, admitted).
- 1050 s0 stopped again with the identical value: A2 'CYCLOMATIC_COMPLEXITY' 9.49e-5 on 1 of 5 rows, with "batch d0 0". The same number in two
  runs means a deterministic numeric effect, not random jitter.
Mechanism.
- TFM predictions go through models.tfm_predict in 128-row batches (models.py:28).
- The unshared A2 at k = 1 (compose_additive_repair -> node_pi on the 22 expanded grid copies of each row) re-predicts the row's identical node
  inputs at other positions inside those batches.
- The AM-05 d0 compared the 5 rows' grid inputs at the same offsets (the first 105 rows in both calls), so it read 0.
- This is the same batch noise the owner's AM-05b decision ("Self-calibrated") meant to admit, measured on the wrong batch layout.
Change. _stop_check also predicts the 5 rows' grid inputs Z with STOP_RULE_SHIFTS = (37, 64, 101) pad rows in front, so the same inputs sit at
other offsets, and takes d0 = max(AM-05 d0, max over shifts |shifted - unshifted|). Everything else is unchanged:
- the allowance is max(frozen allowance, 10 x d0);
- the AM-06 ceiling (d0 <= 1 % of the base span) and the d0 log line stay;
- condition (i) stays;
- no endpoint changes.
Cost: about 3 x 150 extra rows per checked (arm, fold) at seed 0.
Files: constants.py (STOP_RULE_SHIFTS), engine.py (_stop_check), tests/test_shared_eval.py (test_stop_check_batch_position_noise_am07).
Results. 1050__s0__tfm_grid.ERROR.txt is moved to runs/C02-main/results_superseded_AM05/ (as _am06). Driver PID 27908 stopped ~17:15 IST. The
completed units 196 s0, 982 s0 and earlier stand: their deployed values do not depend on the check.
Tests: test_shared_eval.py 27 passed; full suite 179 passed, 0 failed. C02_FREEZE_AM07.md5 lists 3 files; verify base+AM01-AM07 = 37 files,
0 mismatch; the files are re-locked. Validator: gate-auditor. Empirical confirmation: the 1050 s0 rerun.
Gate: GATE_AM05_S20.md, section "AM-07", `GATE AM07: PASS`. Confirmation (relaunch at 17:21 IST, log tfm_grid_20261120-1721.out):
1050 s0 done in 330 s. The shift-probe d0 is 5.3e-5 to 1.76e-4 over the 5 folds, where the AM-05 grid-only d0 read 0, and the check passed.
So the batch-position explanation holds on the real model.

## AM-08 (PRP4-S12 controller, 2026-11-20 ~17:50 IST): condition (i) of the stop rule under measured batch noise
Trigger. In the relaunch at 17:21 IST, 1050 s1/s2 completed and 9 units were done in all. Then 1068 s0 stopped (results_superseded_AM05/
1068__s0__tfm_grid.ERROR_am07.txt):
"unshared deployed E1 VPR of A2 on feature v(g) is 1 violating pairs, not exactly 0 at k = 1". Condition (ii) had passed, with d0 = 1.6e-4 to 2.4e-4
(log lines "stop-check d0 ... v(g)").
Mechanism. This is the same batch-position noise as AM-07:
- At k = 1 the unshared A2 rebuilds every grid point from separately predicted node values, so its curve can dip by noise (one pair here).
- The deployed A2 is one monotone fit per row, so its curve is exactly monotone and is not affected.
- The owner's AM-05b decision, to admit the self-measured batch noise in the check, covers this condition too.
Change.
- When curve_vpr finds a violation on the unshared curve, a decrease counts only beyond the same per-row allowance as condition (ii),
  max(frozen allowance, 10 x d0).
- d0 = 0 keeps the frozen exact-0 rule.
- Every admitted dip is logged ("stop-check (i) ... admitted").
- The ceiling of AM-06 still applies.
Files: engine.py (_stop_check, condition (i)) and tests/test_shared_eval.py (test_k1_zero_rule_admits_noise_dip_only_with_measured_d0_am08).
Driver PID 5860 stopped ~17:40 IST.
Tests: test_shared_eval.py + test_additive_repair.py 50 passed; full suite 180 passed, 0 failed. C02_FREEZE_AM08.md5 lists 2 files; verify
base+AM01-AM08 = 37 files, 0 mismatch; the files are re-locked. Validator: gate-auditor.

## AM-09 (PRP4-S20 controller, 2026-11-24 ~15:15 IST): the E7 simulation takes the GPU memory class on CUDA, before any e7_sim result exists
Trigger. The GPU block of 2026-11-23 ran e7_sim last; it stopped after 40 s with models.MemGuard uss = 2.55 GB, free = 10.11 GB
(runs/C02-main/logs/e7_sim_20261123-2002.err). No row of e7_sim was written, so no E7 quantity has been seen.
Mechanism. Only execute() (table items) sets C02_USS_CAP_GB / C02_FREE_MIN_GB from roster.memory_limits. The --sim branch of run_main.py
set neither, so models.guard used its 2.5 GB default, the CPU class (s10.13), although the simulation fits TabPFN (arm A1) on the GPU.
Plan s10.4 and P3-02 give every TFM item on the GPU the GPU class (4 GB USS host cap, launch at >= 4.5 GB free, in-run floor 1.0 GB,
AM-04). e7_sim is not in TFM_ITEMS (it has no table), so memory_limits("e7_sim", "cuda") would also return the CPU class.
Change.
- New run_main.sim_limits(device): the GPU class on cuda (the same constants as memory_limits for a TFM item on cuda), the CPU class on cpu.
- The --sim branch calls launch_check(lim) (AM-04 rule), sets both environment variables before execute_sim, and stores memory_limits in
  the result record, as execute() does.
- Not changed: TFM_ITEMS, roster.py, the simulation design (E7 arms, repeats, seeds), any cap value, any confirmatory quantity. E7 is
  exploratory (roster: exploratory=True).
Files: analysis/revamp/main/run_main.py and analysis/revamp/main/tests/test_runner_loader.py (test_sim_limits_am09).
Tests: test_runner_loader.py 22 passed; full suite 181 passed, 0 failed (180 before + 1 new). C02_FREEZE_AM09.md5 lists 2 files; the files
are re-locked. Validator: gate-auditor (Sonnet), audits/GATE_AM09_S20.md.

## AM-11 (PRP4-S24, 2026-12-01 01:58 IST): training-fold median imputation in the neighbour distance, A10 and A19; corrected-unit rerun, the plan's E1 sensitivities (i) and (ii), and the table_vpr seed-subset correction
Trigger. Independent audit research/revamp/audits/VERIFY_KNN_NAN_S21.md (VERDICT: CONFIRMED): engine.knn_neighbors standardises with Xtr.mean(0)/std(0) with no NaN
handling, so on a table with a NaN in any other numeric column every probe row received the first 50 training rows in file order as neighbours (196 weight and displacement,
46929, 46950, 982; tier B 38, 46920 Departure, 46940), and A10 and A19 had no imputation although plan line 185 lists linear and kNN among the median-imputed models.
The results of the main run were seen before this amendment; they are kept unchanged as the confirmatory record. Owner rulings OI-036 / D0025 (option C, 2026-11-24 17:50 IST) and
OI-037 / D0026 (scope, 18:10 IST); staging decisions D0027 (jitter floors rerun; density pairs between adjacent kept points), D0028 (UCI-304 kept and run last; the two new items
carry exploratory=True meaning "outside the confirmatory set"), D0029 (table_vpr seed-subset fix included, with disclosure). Codex review of the defect and the plan:
research/debates/2026-11-24-PRP4-S21-knn-nan-defect; Codex review of the AM-11 code: research/debates/2026-11-24-PRP4-S21-knn-nan-defect (VERDICT agreed, round 07, 2026-12-01; round 05 Q2 led to D0030);
gate-auditor: research/revamp/audits/REVIEW_AM11_S22.md (PASS-WITH-FIXES, 4 fixable, closed in research/revamp/design/am11_staging/FIXES_REPORT_S22.md), research/revamp/audits/RECHECK_AM11_S22.md (GATE AM11 STAGED: PASS), research/revamp/audits/RECHECK_D0030_S23.md (PASS 6/6) and apply-time gate research/revamp/audits/GATE_AM11_APPLY_S24.md (pending).
Change.
- engine.py: train_medians, fill_nan; knn_neighbors fills NaN with the training-fold column medians before standardising (distance only; the constrained column stays out of the
  distance, categorical codes unchanged; X given to TFMs and GBDTs is never filled). A matrix without NaN takes the old path unchanged (byte-identical neighbour sets, tested).
  run_repair_suite takes grid_fn=None (default: knn_grid; one changed line).
- models.py: fit_linear_signed (A10) and fit_knn (A19) fit and predict with training-fold median imputation.
- executors.py: grid curves of the native arms (A4, A6, A17), A10, A19, A20 and the factorial cells are saved (no computed quantity changes); executors ex_e1_marg_tfm, ex_e1_marg_lgb.
- roster.py: items e1_marg_tfm (A1_marg, GPU) and e1_marg_lgb (A3_marg, CPU), both exploratory=True; e1_marg_tfm in TFM_ITEMS. The A3 companion is needed because H1c is d = VPR(A1) - VPR(A3).
- am11_sens.py, am11_density_pass.py (sensitivity ii: a probe point is kept only if its distance to its 10th nearest training row is at most the 95th percentile of the leave-one-out
  value over training rows; a dropped point is removed and its neighbours become adjacent; E1 is evaluated on the kept points, so the row range, tolerance and flat-row floor follow the
  kept curve), am11_copy_floors.py, am11_overlay.py, am11_units.py, dump_analysis.py: new, CPU, no model is fitted by them.
- analyze_main.py (D0029): table_vpr averages only the requested seeds (before: every seed present). Effect, all computed: see the disclosure below.
- D0030 (decision of 2026-12-01, fixed before any corrected number exists): "For the density-rule sensitivity (ii), reading A (pairs formed between adjacent kept points, D0027) is the primary reading, fixed 2026-11-24; reading B (only pairs that were adjacent on the full deduplicated grid and have both endpoints kept) is a disclosed alternative implementation of the same plan sensitivity (ii), not a new sensitivity, computed from the same saved curves with no refit; the H1 'must hold under (ii)' reading uses A, and any disagreement between A and B is stated."
- e1_marg_lgb (A3_marg) is a companion analysis for reading H1c on the same grid; it is not plan-mandated (Codex round 05 Q1).
Rerun: 172 run_main units (76 GPU, 96 CPU; AM11_PROPOSAL.md s9; the apply-time dry-run gave 172 = 76 GPU + 96 CPU, runs/C02-am11-apply/dryrun_172.log) and the density pass (84 table-seed-arm passes) into runs/C02-am11 and runs/C02-am11-dens ([pending: appended by controller after launch: launch time and GPU release]);
corrected results are read beside the frozen ones through runs/C02-am11-overlay as a post-result deviation. The frozen analysis.json, ANALYSIS.md, secondary.json, SECONDARY.md and runs/C02-main/results are not edited.
Reading rule: "the H1 verdict must hold under (i) and (ii)" is evaluated on A1 (and A1 against A3 for H1c), not on repaired arms on the marginal grid; the verdict wording of H1, H1c and H2b is decided by the owner and the gate rule, not by this record.
D0029 disclosure. Path list source: research/revamp/design/am11_staging/am11_analyze_changed_keys.json. Values: frozen in runs/C02-main/analysis.json and runs/C02-main/secondary.json; corrected in runs/C02-am11-overlay/analysis.json and secondary.json
([pending: appended by controller after the overlay analysis: frozen and corrected value per path, copied from those files]).
analysis.json changes at 2 paths, both print-only: /hypotheses/H1/e6/primary_seed0_median; /hypotheses/H1/random_state_sd. Every H1, H1c and H2b estimate, interval, p, m, verdict word and concordance member is equal (REVIEW_AM11_S22.md check 4).
secondary.json changes at 20 paths (sections[i] items):
  sections[4] student A22: arms/A22/zero_violation/n_vpr_zero; arms/A22/zero_violation/n_zero_violation (the A22 zero-violation count the plan ties to a unit test, line 172);
  sections[7] 41-point against 21-point grid, A1 seed 0: mean_abs_difference; mean_signed_difference; values/1050/g21; values/1068/g21; values/1480/g21; values/1510/g21; values/44972/g21 (the plan's agreement check, line 135 iv);
  sections[8] E5 by_n/full for LightGBM, TabICLv2, TabPFN: median_vpr_all; median_vpr_common; median_mass_common (9 paths);
  sections[11] A15a reference-draw stability: A15a/vpr/1068; A15a/vpr/1510.
Not changed: any threshold, tolerance, family, direction, table list, sign file, seed, probe size, the primary grid definition (21 quantiles of 50 neighbours plus own value), the
repair definitions, the NaN read-off of the repaired arms (kept, D0026 item 3: a NaN constrained value keeps the s10.13 missing-arm rule, cause disclosed).
Known omissions, disclosed (D0026 item 4): median imputation for EBM, pyGAM, RealMLP, A11a, A11c (plan line 185) is not added and not rerun.
Files: changed analysis/revamp/main/engine.py, models.py, executors.py, roster.py, analyze_main.py; added am11_sens.py, am11_density_pass.py, am11_copy_floors.py, am11_overlay.py, am11_units.py,
dump_analysis.py, am11_analyze_changed_keys.json, tests/am11_paths.py, tests/test_am11_*.py (4), tests/make_frozen_reference.py, tests/fixtures/pre_am11.md5.json, tests/fixtures/pre_am11/*.py (5), all under hash control (amendment AM11, research/revamp/decisions/C02_FREEZE_AM11.md5, 24 files; freeze_c02.py --verify after: 56 files, 0 mismatch).
Tests: 234 passed, 0 skipped after application (runs/C02-am11-apply/post_apply_pytest.log: 226 passed, 8 failed; the 8 failures were all models.MemGuard refusals from low free RAM (free 0.31 to 0.49 GB) in test_executors.py, no assertion failed; rerun of those 8 alone with about 4.5 GB free: 8 passed, runs/C02-am11-apply/post_apply_rerun_8tests.log; same S23 precedent as the pre-apply baseline). The s10.4 template expectation (225 passed, 4 skipped = 186 + 39) was superseded by the pre-apply baseline (runs/C02-am11-apply/BASELINE_NOTE.md: 190 passed, 0 skipped) plus 44 AM-11 tests (39 staged in S22 + 5 added for D0030) = 234. Real-data density check on table 196 seed 0 at apply time: 0 self-check mismatches, A rows byte-identical to the staged scratch output (runs/C02-am11-apply/density_196_s0/). Validator: gate-auditor, research/revamp/audits/GATE_AM11_APPLY_S24.md (pending); [pending: appended by controller after the final validator verdict].

AM-11 addendum (PRP4-S24, 2026-12-01 02:07 IST; appended, the block above is not edited): apply-time gate research/revamp/audits/GATE_AM11_APPLY_S24.md
"GATE AM11 APPLY: PASS" (checks 1-8, gate-auditor PRP4-S24-audit, 02:05 IST); it replaces "(pending)" for the apply-time gate. Suite after application: 226 passed
plus 8 models.MemGuard refusals at free RAM 0.31-0.49 GB, the 8 passed when rerun alone (lab), and the auditor's own rerun of the 8 plus the test_am11_* files passed 52 of 52
at 5.09 GB free; full-suite single-pass rerun not done (RAM). Still pending: launch time and GPU release (written when the block runs), D0029 per-path values (after the overlay
analysis), final validator verdict on the corrected results.

AM-11 addendum 2 (PRP4-S24, 2026-12-01 02:24 IST; appended): rerun block launched; driver runs/C02-am11-apply/am11_block.sh took the GPU at 2026-12-01 02:23:19 IST
(prp4.lock + DR Frontiers shared GPU_LOCK.md holder PRP4-S24; GPU 12 MiB used, free RAM 6.26 GB), first unit block C1 jitter at 02:23:21 (runs/C02-am11-apply/am11_block_driver.log).
GPU release time: pending (written when the GPU part completes).

AM-11 addendum 3 (PRP4-S25 controller, 2026-12-02 23:40 IST; appended, the blocks above are not edited): interruption and relaunch of the rerun block.
The GPU part did not complete in the first launch. S1 e1_marg_tfm try 1 ended 2026-12-01 13:12:27 IST with rc=3 (free-RAM guard) after 23 units; the laptop then rebooted at
2026-12-01 14:05:44 IST and the driver died (no BLOCK STOP line; EVENTS #445). The GPU locks went stale at the reboot: S25 removed ~/.claude/gpu-locks/prp4.lock at ~18:05 IST
(copy runs/C02-am11-apply/stale_prp4_lock_after_reboot_20261201.txt) and DRR-S17 used the GPU (EVENTS #446, #451-#453). Results on disk were intact (EVENTS #445; freeze 56 files,
0 mismatch). Owner: relaunch "wait" (#450), then "continue working till tomorrow 06:00" (2026-12-02, in S25). Relaunch 2026-12-02 23:36 IST, same driver, unchanged files (freeze
56/0 before launch; GPU 0 MiB, FR holder none, free RAM 8.21 GB): C1, C2 and N5 resumed as complete from their result files (0 done, all skipped), S1 try 1 launched
23:36:40 IST from the resume point (runs/C02-am11-apply/am11_block_driver.log, line "RELAUNCH by PRP4-S25"). No code, threshold or unit list changed.
GPU release time of the relaunched GPU part: pending (appended when the driver prints "GPU PART COMPLETE").

AM-11 addendum 4 (PRP4-S25 controller, 2026-12-03 01:10 IST; appended): GPU part complete and GPU released.
Driver log runs/C02-am11-apply/am11_block_driver.log: "2026-12-03 01:02:41 end S1_e1_marg_tfm try 1 rc=0 :: complete", "01:02:41 GPU locks released", "01:02:41 GPU PART
COMPLETE"; DR Frontiers shared GPU_LOCK.md "holder: none", "last: ... released 2026-12-03 01:02:41 IST"; ~/.claude/gpu-locks/prp4.lock absent. S1 relaunch: 17 units done,
2 units MEMCAP (runs/C02-am11-apply/logs/S1_e1_marg_tfm_try1_20261202-2336.out lines 719 and 762): UCI-304__s0__e1_marg_tfm "uss=8.35 GB free=0.78 GB" and
UCI-304__s1__e1_marg_tfm "uss=4.00 GB free=7.11 GB" (host USS cap 4.0 GB, AM-04 / plan line 324); UCI-304__s2__e1_marg_tfm completed (peak_uss_gb 2.64,
runs/C02-am11/results/UCI-304__s2__e1_marg_tfm.json). All 42 S1 result files exist; the two MEMCAP files carry rows=[] and memcap_exceeded.
Handling, pre-specified, no amendment: a memory-cap breach is recorded and never retried (run_main.py:8, plan line 324), and the cap is not raised after seeing which
units breach (plan line 331, RT-C02-S8 missing-arm rule). Consequence: UCI-304 lacks seeds 0 and 1 of the E1 marginal-grid sensitivity arm, so it counts as dropped in
any reading of that sensitivity that needs all three seeds, listed with arm and seeds, with the plan's adverse imputation where that rule applies; the frozen primary
analysis is untouched (e1_marg_tfm is an AM-11 sensitivity item, absent from runs/C02-main/results). To be stated in the sensitivity table and the AM-11 deviation row.
CPU part launched 2026-12-03 01:02:43 IST (C3C4_lgb_baselines, free RAM 9.54 GB).

AM-11 addendum 5 (PRP4-S25 controller, 2026-12-03 14:32 IST; appended): rerun block complete.
Driver log: C3C4_lgb_baselines complete 01:27:19 (done 30), N6_fact_students 02:58:14 (done 12), N3N4_xgb_cat 06:59:51 (done 12), S2_e1_marg_lgb 14:22:19 (done 42), all
memcap 0 and error 0; "2026-12-03 14:27:20 AM-11 BLOCK COMPLETE (GPU + CPU + overlay + density)". Overlay runs/C02-am11-overlay (logs/overlay.out: "88 units replaced, 84
added"; results/ holds SIM__s0__e7_sim.json); density runs/C02-am11-dens (logs/density.out: "units=82 rows=642 selfcheck_mismatches=0"). Freeze verify after: 56 files,
0 mismatch. The only incomplete AM-11 units are the two S1 MEMCAP units of addendum 4. Next: AM-10 application, overlay analysis, D0029 values (this record), statistician.

## AM-10 (PRP4-S25 controller, applied 2026-12-03 14:36 IST): separate labelled script for secondary and exploratory quantities, applied to the frozen and the AM-11 overlay run; E7 section; NaN loss of the repaired arms documented, not repaired
Trigger. Statistician sign-off S20 (audits/STAT_SIGNOFF_S20.md) F-2: analyze_main.py writes no tier-B, HDI, H2a, S, D1, E2 or E7 output, so any such number in a draft had no source; F-3: H2b drops three tables, not one, because tables 196 and 46950 have a NaN A2 loss on every seed. Gate AM11 APPLY (audits/GATE_AM11_APPLY_S24.md, note N1): analyze_secondary.py and its test were outside hash control. Decision D0029: the corrected secondary.json values are produced by this script and SECONDARY.md is re-signed by the statistician under AM-10.
Cause of the NaN (research/revamp/reports/SECONDARY_AND_NAN_S20.md). (a) A NaN in a constrained feature of a test row (196: horsepower, 6 rows; 46950: 2 rows) gives a NaN np.interp read-off of the repaired prediction and so a NaN pooled loss for A2, A5, A8a, A8b, A13r and A16; loss_inside and outside_share stay finite because NaN rows count as outside the node range. (b) A NaN in any non-constrained numeric column made the kNN distances NaN (196, 46929, 46950, 982 in tier A): corrected for the neighbour distance by AM-11. (c) A10 had no median imputation: corrected by AM-11. It is not MEMCAP and not a model failure. The NaN read-off of the repaired arms is kept (D0026 item 3); the missing-arm rule of s10.13 applies as written. Nothing is repaired by this amendment.
Change. analysis/revamp/main/analyze_secondary.py (imports analyze_main, stats_exact, constants, roster; no copy of frozen logic; DV-TB2 tables 44 and 44992 excluded, F8 as in analyze_main) and tests/test_analyze_secondary.py are brought under hash control. Compared with the unhashed 2026-11-24 version: (1) E7 section from results/SIM__s0__e7_sim.json (480 rows, finished 2026-11-24 19:18; per model and n_train: repeats, mean, median, q05, q95, max, repeats with a violation, mean violation mass and loss; exploratory floor, no test); (2) --out, --e7-file, --overwrite (no existing secondary.json or SECONDARY.md is replaced without --overwrite); (3) provenance block in secondary.json and SECONDARY.md; (4) 7 new tests. Every seed-0 table value goes through analyze_main.table_vpr as corrected in AM-11 (D0029). Every item is labelled exploratory or secondary; no Holm slot, no verdict word.
Outputs. runs/C02-main-secondary-am10/ (frozen data, AM-11 table_vpr, E7) and runs/C02-am11-overlay/secondary.json, SECONDARY.md (corrected run). The frozen runs/C02-main/secondary.json and SECONDARY.md (2026-11-24 15:38) are not edited and stay the "frozen value" in every side-by-side. Paths of secondary.json that differ between the 11-24 file and the same-data rebuild: the 20 paths of design/am11_staging/am11_analyze_changed_keys.json (A22 zero-violation n_vpr_zero and n_zero_violation; 41-point agreement mean_abs_difference, mean_signed_difference and g21 for 1050, 1068, 1480, 1510, 44972; E5 by_n/full median_vpr_all, median_vpr_common, median_mass_common for LightGBM, TabICLv2, TabPFN; A15a vpr for 1068 and 1510), plus the new sections[14] (E7), the new top-level provenance key, and the removal of the E7 entry from not_implemented. Frozen, rebuilt and corrected value per path: runs/C02-am10-apply/D0029_VALUES.md (written by runs/C02-am10-apply/d0029_values.py from the three files); apply-time diff runs/C02-am10-apply/diff_frozen_vs_rebuild.txt: 23 differing leaf paths = the 20 listed paths + sections length 14->15 (E7) + provenance added + not_implemented length 8->7; no other difference. Paths that differ between the frozen and the overlay run are data effects of AM-11 and are listed in the AM-11 comparison, not here.
Not produced (named in the plan, disclosed, not done): E4 predict-time multiple per repair (no timing metric stored); E3 and H3 admission check (dropped by small cut c1, s10.5; no rows); E1 sensitivity (iii) 20 and 100 neighbours and the logit scale (no arm; (i) and (ii) are AM-11 outputs of am11_sens.py and the density pass and this script does not ingest them); rows with any violation and wrong-sign cost per family (needs row-level probe output and flipped-sign runs); E9 ablations other than no-augmentation (no arms); price of A10 and A11a-A11d (the plan names no unconstrained base); selected tuned hyper-parameters and the A19, A20, A18 floor contrasts (the plan defines no quantity). The script lists them under not_implemented with the reason.
Not changed: analyze_main.py, any frozen file, any confirmatory quantity, any threshold, the seed list, the NaN read-off, the DV-TB2 exclusion.
Files: added analysis/revamp/main/analyze_secondary.py, analysis/revamp/main/tests/test_analyze_secondary.py (hash control from amendment AM10; freeze list 56 + 2 = 58 files).
Tests: test_analyze_secondary.py 17 passed (16 staged + the controller F1 test; runs/C02-am10-apply/pytest_target.log); full suite 242 passed, 0 failed, 0 skipped (runs/C02-am10-apply/pytest_full.log; 234 before + 8); no test edited, staged md5 = applied md5 (bc15bd38..., 836f1966...). Validator: gate-auditor research/revamp/audits/GATE_AM10_APPLY_S25.md (pending); statistician re-sign of SECONDARY.md (pending).
Freeze: C02_FREEZE_AM10.md5 written 2026-12-03 ~14:36 IST; freeze_c02.py --verify: 58 files, 0 mismatch. Pre-apply copies: runs/C02-am10-apply/pre_apply/ (md5 48fddaaa..., 4f07f38e... = the proposal's 'before'). E7 input present in the overlay (N4): runs/C02-am11-overlay/results/SIM__s0__e7_sim.json. Frozen runs/C02-main/secondary.json, SECONDARY.md, analysis.json unchanged (md5 435f9102..., b9c9c327..., 0527a8ed...).

AM-10 addendum (PRP4-S25 controller, 2026-12-03 ~15:00 IST; appended, the block above is not edited): apply-time gate research/revamp/audits/GATE_AM10_APPLY_S25.md
"GATE AM10 APPLY: PASS" (8 checks; gate-auditor PRP4-S25-gate10; F1 re-checked with 8 path spellings, with and without --overwrite, all refused before any data read).
It replaces "(pending)" for the validator. Precision notes from the gate: (1) "applied 14:36" is the copy time; the freeze file and the two secondary outputs carry 14:37
timestamps. (2) "234 before" is the AM-11 apply-time suite count in the AM-11 block above ("Tests: 234 passed, 0 skipped after application"); 242 = 234 + 8 new tests
(9 -> 17 in test_analyze_secondary.py). Still pending: statistician re-sign of SECONDARY.md (D0029); until then no number from the new secondary.json / SECONDARY.md
enters a draft.

## AM-12 (PRP4-S25 controller, applied 2026-12-03 ~15:20 IST): read-only report of the plan's E1 sensitivities (i) marginal grid and (ii) density rule for H1 and H1c, with the primary on each sensitivity's own table set
Trigger. The AM-11 reading rule ("the H1 verdict must hold under (i) and (ii)", on A1, and A1 against A3 for H1c; AM-11 block above) had no script: AM11_PROPOSAL.md l.168
names "a small read-only reporting script"; analyze_main.py and analyze_secondary.py do not read the arms A1_marg, A3_marg, A1_dens, A3_dens (0 hits in runs/C02-am11-overlay
analysis.json and secondary.json, EVENTS #462).
Rules used (statistician, not the controller): research/revamp/audits/STAT_AM12_READING_S25.md rulings 1-6 and Addendum S25b: s4 class without Holm and with attainability (no
Holm slot; plan l.135, l.330-331); adverse-imputed set printed as a companion only; the plan-literal comparison with the registered primary class decides "holds"; the primary on
the sensitivity's matched table set is printed for attribution (none / grid / table set / grid and table set; "grid-dependent" only for attribution "grid"); 46919 dropped from
(i) under the missing-arm rule F8 (no finite VPR on seeds 0 and 1, every probe row excluded), UCI-304 under MEMCAP (addendum 4 of AM-11); reading A of (ii) decides (D0030),
reading B printed beside it. The script chooses no H1c verdict word: the plan is silent (ruling 6); owner card OQ-S25-01 (research/revamp/OWNER_QUESTIONS.md).
Change. Added analysis/revamp/main/report_e1_sens.py (imports analyze_main, stats_exact; no copied test logic; refuses runs/C02-main, --run, --dens and existing outputs) and
tests/test_report_e1_sens.py (15 tests, synthetic frames, hand values, exact strings). Staging: research/revamp/design/AM12_PROPOSAL.md with Revisions R1-R5 and S25c.
Gates. GATE AM12 STAGED: PASS-WITH-FIXES, then re-check PASS (research/revamp/audits/GATE_AM12_STAGED_S25.md). Apply-time gate: research/revamp/audits/GATE_AM12_APPLY_S25.md (pending).
Tests. analysis/revamp/main/tests/test_report_e1_sens.py 15 passed (runs/C02-am12-apply/pytest_target.log); full suite 257 passed, 0 failed (runs/C02-am12-apply/pytest_full.log;
242 after AM-10 + 15). Applied md5 = staged md5 (80534676..., 8c806bef...). Freeze: C02_FREEZE_AM12.md5; freeze_c02.py --verify: 60 files, 0 mismatch.
Output. runs/C02-am11-e1sens/e1_sens.json and E1_SENS.md (runs/C02-am12-apply/e1sens.log); equal to the dry run runs/C02-am12-dryrun/try4 (0 differing leaf paths). Self-check:
the matched computation on the registered table set equals runs/C02-am11-overlay/analysis.json H1 and H1c to 1e-12. The values are not cited in any draft until the statistician
signs this output (with SECONDARY.md, D0029) and OQ-S25-01 is answered and logged as a decision row.
Not changed: any frozen file, analyze_main.py, analyze_secondary.py, any confirmatory quantity, threshold, family, seed list, the primary verdict words, Holm.
AM-12 timing note (PRP4-S25, appended): the freeze file C02_FREEZE_AM12.md5 is stamped 15:02 IST; the files were copied in shortly before; '~15:20' in the heading above is superseded by 15:02.
AM-12 addendum (PRP4-S25 controller, 2026-12-03 ~15:10 IST; appended): apply-time gate research/revamp/audits/GATE_AM12_APPLY_S25.md "GATE AM12 APPLY: PASS" (7 checks;
gate-auditor PRP4-S25-gate12c); it replaces "(pending)" for the apply-time gate. Statistician sign-off: pending (research/revamp/audits/STAT_SIGNOFF_S25.md).

AM-11 addendum 6 (PRP4-S25 controller, 2026-12-03 ~15:15 IST; appended, nothing above is edited): statistician conditions C3 and C4 (research/revamp/audits/STAT_SIGNOFF_S25.md
"STAT SIGNOFF S25: SIGNED-WITH-CONDITIONS").
C4 (placeholders). The "[pending: appended by controller after the overlay analysis: frozen and corrected value per path ...]" of the D0029 disclosure in the AM-11 block is filled
by runs/C02-am10-apply/D0029_VALUES.md (frozen runs/C02-main, same-data rebuild runs/C02-main-secondary-am10, corrected runs/C02-am11-overlay; 2 analysis.json paths and 20
secondary.json paths; written by runs/C02-am10-apply/d0029_values.py; gate check 7 of research/revamp/audits/GATE_AM10_APPLY_S25.md). The "(pending)" final validator verdict
on the corrected results is research/revamp/audits/STAT_SIGNOFF_S25.md (signed with conditions C1-C5; C1 closed by GATE AM12 APPLY: PASS).
C4 (clarifying sentence to the AM-11 block line "Every H1, H1c and H2b estimate, interval, p, m, verdict word and concordance member is equal (REVIEW_AM11_S22.md check 4)"):
that equality is for the same-data rebuild (frozen results, fixed table_vpr); the corrected-data run runs/C02-am11-overlay/analysis.json differs from runs/C02-main/analysis.json at
180 leaf paths (runs/C02-am10-apply/diff_analysis_frozen_vs_overlay.txt); the verdict words H1 SUPPORT and H1c DIFFERS are unchanged, H2b stays INCONCLUSIVE and adds the
qualifier "missingness-dependent" (STAT_SIGNOFF_S25 section A).
C3 (disclosure). Not rerun in AM-11 (AM11_PROPOSAL.md l.94), so still computed on the pre-correction neighbour set on tables 196, 982, 46929, 46950: E6 (default ensemble),
E5 below full n, E1b joint, a2_nest, A15a, E10, e9. Any such number is cited only with the caveat "pre-correction neighbour set on four tables". E6 worst-case bound
(STAT_SIGNOFF_S25 section A): the E6 gate cannot flip (8 of 13 above 0.05 with those three at VPR 0, 8 needed).

## AM-13 (PRP4-S27 controller, applied 2026-12-04 ~04:40 IST): E4 predict-time multiple (CPU timing run) and the logit-scale part of E1 sensitivity (iii), read-only
Trigger. Owner-delegated decision D0036 (research/ledgers/decisions.jsonl; research/revamp/OWNER_QUESTIONS.md Answers): run the plan's E4 (plan research/revamp/topic/C02_HELDOUT_PLAN.md
l.143; s4 "E4 reported for every repair", l.168) and the logit-scale sensitivity of E1 (l.137 (E3)(i)); drop and disclose the other not-produced items (DEVIATIONS_POST_C02.md last section).
Scope decision D0038: E4 on CPU; TFM-family arms on the 7 tier-A tables feasible in free RAM (196, 982, 1480, 1510, 1068, 44972, 1050), LightGBM family, A4 and A22 on all 14; GPU full
coverage put to the owner.
Rules used (statistician, not the controller): research/revamp/audits/STAT_AM13_READING_S27.md (rulings 1-5, changes R1-R4): clip [1e-4, 1-1e-4] before the logit, no second clip; flat-row
set from the probability scale; if H1 or H1c changes class under the logit scale, the primary word is kept with the qualifier "scale-dependent", no level drop (D0035 rule); overlay decides,
frozen beside it; E4 headline at B = 128, median over tables with min-max and n, no test, one seed, one fold, first feature; LightGBM headline in absolute added ms. These rules were fixed
after the dry run had been seen (disclosed).
Scope and disclosure sentences (AM13_PROPOSAL.md Revision S27c): E4 is timed on the first documented feature of each table (k = 1); A16 is timed in addition to the plan's repair list;
B = min(128, test rows), 61 to 114 on tables 196, 982, 1480, 1510; timings on CPU (CUDA_VISIBLE_DEVICES empty) whereas the study's model runs used CUDA; AM13_FROZEN_DIR override exists for
tests only. Between-run variability: a single-cell multiple varied by about 20 % between two dry runs on the same machine (1510 A2 22.0x against 17.9x; plain TabPFN 1.5 s against 2.2 s; not
citable); the within-cell drift flag does not detect this, so E4 multiples are quoted as ranges with the per-rep spread, never as point values.
Change. Added analysis/revamp/main/report_e1_logit.py, run_e4_timing.py, tests/test_report_e1_logit.py (16), tests/test_run_e4_timing.py (19). No frozen file changed. Staging:
research/revamp/design/AM13_PROPOSAL.md with Revisions S27b and S27c; research/revamp/reports/AM13_STAGING_S27.md.
Gates. GATE AM13 STAGED: PASS-WITH-FIXES (research/revamp/audits/GATE_AM13_STAGED_S27.md), re-check PASS-WITH-FIXES, wording only, closed by Revision S27c
(research/revamp/audits/GATE_AM13_STAGED_RECHECK_S27.md). Apply-time gate: [pending: GATE_AM13_APPLY].
Tests. AM-13 tests 16 + 19 passed; full suite 292 passed, 0 failed (runs/C02-am13-apply/full_suite.log; 257 + 35). Applied md5 = staged md5 (1b010f05..., 1b795c1b..., 5b7392d5...,
8d644f46...). Freeze: research/revamp/decisions/C02_FREEZE_AM13.md5; freeze_c02.py --verify: 64 files, 0 mismatch.
Output. runs/C02-am13-logit (E1_LOGIT.md, e1_logit.json; log runs/C02-am13-apply/logit_run.log). E4: check run runs/C02-am13-e4-check (1510 only, not citable); 14-table run runs/C02-am13-e4
[pending]. Nothing citable before the apply-time gate and the statistician's sign-off of the actual outputs (ruling 5).
AM-13 addendum 1 (PRP4-S27, 2026-12-04 ~06:10 IST; closes GATE_AM13_APPLY_S27 F1, F2; the "[pending]" markers of the AM-13 block above are superseded by this addendum):
- Apply-time gate: PASS-WITH-FIXES, wording only (research/revamp/audits/GATE_AM13_APPLY_S27.md): applied md5 = staged md5, verify 64/0, check run 1510 (ended 04:42:33) before the 14-table run (started 04:42:55), CPU-only state matches run_meta, e1_logit.json byte-identical on rerun, e4_timing.json equals the 14 per-table result files (111 cells) and E4_TIMING.md.
- E4 output: runs/C02-am13-e4 (E4_TIMING.md, e4_timing.json, e4_multiples.csv, run_meta.json; log runs/C02-am13-apply/e4_full.log; rc=0, ~04:42-06:00 IST). Ledger X0025 (logit), X0026 (E4).
- UCI-304 A22: the A22 cell has no timing on UCI-304 because the student needs the TabPFN teacher labels of fold 0, and the study's fact_labels_tfm units for UCI-304 hit MEMCAP on seeds 0, 1 and 2, so no teacher-label file exists ("labels file not found" in E4_TIMING.md means this). A22 is therefore timed on 13 of 14 tables. Disclosed coverage gap, not a defect; no amendment.
- Quoting rule (F3): E4 is quoted only from the stratified rows (B >= 128 and B < 128 apart, drift exclusion applied), never from summary_by_arm, which pools the strata.

## AM-14 (PRP4-S28, 2026-12-04 09:27 IST): `--device cuda` option for run_e4_timing.py (GPU stratum of E4, D0038/D0041; STAT_AM14_GPU_READING_S28 built in); cpu path unchanged
Files and md5: analysis/revamp/main/run_e4_timing.py 937104af4b5cee01c2c267b1caedae68 (supersedes the AM13 hash 1b795c1b3537b019b7c9600826c48753); analysis/revamp/main/tests/test_am14_run_e4_timing.py aa878546af2f3dd478fe0e1051dfc29e (48 tests). Proposal research/revamp/design/AM14_PROPOSAL.md (incl. Revision S28b); staging report research/revamp/reports/AM14_STAGING_S28.md.
Gates: GATE_AM14_STAGED_S28.md PASS-WITH-FIXES -> re-check S28b PASS; STAT_AM14_GPU_READING_S28.md (rules written before any GPU outcome) -> proposal reading ACCEPT-WITH-CHANGES -> re-read S28b ACCEPT. Before results: yes (no GPU timing existed at apply).
Tests: AM-13 + AM-14 67 passed (runs/C02-am14-apply/am14_tests.log); full suite 340 passed (runs/C02-am14-apply/full_suite.log, rc=0). Freeze: `--amend AM14 --add` -> research/revamp/decisions/C02_FREEZE_AM14.md5 (2 files); verify 65 files, 0 mismatch.
AM-13 CPU outputs untouched (md5 before the GPU run: runs/C02-am13-e4/e4_timing.json ce97d46b7141674811c7c70e72b28a37, e4_multiples.csv 0a1220b161a4b15292a770beb19605f2). The GPU stratum is never pooled with CPU timings; citable only after an apply-time gate of real outputs, a ledger row and the statistician's sign-off (STAT_AM14 ruling 8).

AM-13 note (PRP4-S25, 2026-12-04 ~21:05 IST; appended): the marker "[pending: GATE_AM13_APPLY]" near line 433 above is resolved: research/revamp/audits/GATE_AM13_APPLY_S27.md gives PASS-WITH-FIXES (fixes appended as AM-13 addendum 1). Flagged by debate D1 (rt_r2.md).

## AM-15 (PRP4-S31 controller, frozen 2026-12-08 before any AM-15 quantity existed): decision flips (part A) and cross-validated selection check of the decision rule (part B); exploratory, cannot change H1, H1c or H2b
Decision D0050 (owner delegation). Proposals: research/revamp/design/AM15_PARTA_PROPOSAL.md, AM15_RULE_PROPOSAL.md (Revision after D3 governs).
Analysis plan: research/revamp/design/AM15_ANALYSIS_PLAN.md incl. Addendum 1 (md5 2bfcee02d3e11d24ecb7b79da9553599; hash history research/revamp/design/am15_staging/PLAN_HASHES.md5, first hash 25d4c752... before any code).
Debates: research/revamp/debates/S31_D3/{ml,rt}.md; Codex research/debates/2026-12-08-PRP4-S31-am15-rule-check (split: sound but modest).
Code (frozen in place, staging folder): research/revamp/design/am15_staging/{run_am15_rule.py, analyze_am15_rule.py, am15_flips.py, tests/}; built by Codex; GATE research/revamp/audits/GATE_AM15_STAGED_S31.md FAIL -> fix round 1 -> PASS-WITH-FIXES -> item 9 closed in fix round 2 (mixed TFM/tree passes refused; device set before each TFM fit; verified by the controller in run_am15_rule.py main()).
Tests (run env C:/Users/Shlok/envs/prp4-p07, no -I): staging 37 passed; frozen suite 340 passed (runs/C02-am15-apply/frozen_suite_prestage.log). Part A full dry-run self-check 78 units, 0 failures (gate re-check).
Freeze: `--amend AM15 --add` -> research/revamp/decisions/C02_FREEZE_AM15.md5 (9 files); verify 74 files, 0 mismatch.
Order: part A (CPU, stored curves) and part B trees (CPU) first; part B TFM arm A2 (and its base) on cuda only after the owner's yes and the GPU lock protocol.

### AM-15 fix 3 (PRP4-S31, 2026-12-08 ~16:05 IST): NaN-safe inner-fit guard (code bug, no quantity changed)
Tree process 3 crashed on table 46929 (native missing values) at the guard `assert np.array_equal(X, Xfit)` in run_am15_rule.py
(NaN != NaN); no 46929 unit was written (runs/C02-am15-rule/logs/trees_p3.log). Replaced by `_same_rows` (same shape and dtype;
numeric: array_equal with equal_nan for floats; object: identity, then type-strict comparison, exceptions -> not equal). Tests 40
passed (3 new). Review: Codex read-only rounds 1-2 REJECT (object arrays; pandas.NA) -> both fixed; round 3 REJECT claimed
bool(pd.NA) uncaught, refuted by execution (pd.NA is a singleton; mixed cases return False; TypeError caught, l.117). Units of
processes 1-2 come from the pre-fix code, identical except this guard. Freeze: `--amend AM15F3` -> C02_FREEZE_AM15F3.md5.

### AM-15 fix 4 (PRP4-S31, 2026-12-08 ~16:25 IST): POST-RESULT deviation, part A aggregation (disclosed)
The first part A run (now runs/C02-am15-flips_asrun_superseded_F4/) aggregated features with np.median without the frozen
table_vpr NaN rule, so tables 42192 and 46929 dropped out silently (m = 11; the plan fixes 13 and says the H1 aggregation is reused
exactly). The statistician rejected the run (research/revamp/audits/STAT_SIGNOFF_AM15A_S31.md) after seeing its values, and also
reported a NaN-dropped m = 13 recompute. Fix: the aggregation follows the frozen rule exactly (Codex, 44 tests); frozen AM15F4.
The paper reports the m = 13 rerun and states this deviation and the as-run values beside it. Not a choice: the plan text decides.
Ledger note: research/ledgers/experiments.jsonl lines 33 and 34 are byte-identical copies of X0033 (a duplicated background call);
line 34 is a duplicate and carries no new information.

### AM-15 part B, operational note 1 (PRP4-S31 controller, 2026-12-09 ~04:15 IST): GPU memory class for the A2 pass
- Event: the chained A2 cuda pass (runs/C02-am15-rule/logs/chain.log, 04:02-04:04 IST) stopped twice at models.guard with
  `MemGuard: uss=2.52 GB` (tfm_a2.log lines 27, 54) before any A2 fold finished; no A2 output was written (0 result files contain "A2").
- Cause: the staged runner run_am15_rule.py never sets C02_USS_CAP_GB / C02_FREE_MIN_GB, so models.guard used its CPU default
  (2.5 GB cap). The frozen memory class for a TFM item whose effective device is the GPU is roster.mem_limits
  (analysis/revamp/main/roster.py:236-249; constants.py:77-79): 4.0 GB USS host cap, launch only at >= 4.5 GB free RAM,
  1.0 GB free floor during the unit (plan s10.4/s10.6, AM-04).
- Action: re-launch the same A2 cuda pass with C02_USS_CAP_GB=4.0 and C02_FREE_MIN_GB=1.0 set in the environment and a
  launch check of >= 4.5 GB free (runs/C02-am15-rule/gpu_a2.sh). No frozen file changes (freeze verify unchanged); no A2 loss
  had been computed, so nothing was seen. The two failed attempts are an infrastructure fault before any unit finished, not a
  unit failure under the stopping rule. Same seeds, same code, same owner GPU approval (2026-12-08 "Yes, run on GPU").

### AM-15 part B, operational note 2 (PRP4-S31 controller, 2026-12-09 ~08:30 IST): free-RAM stop on table 46932
- The relaunched A2 cuda pass completed 30 of 33 units (all seeds of 10 tables; runs/C02-am15-rule/logs/tfm_a2_r2.log). Table
  46932 stopped twice at the free-RAM floor (`MemGuard: ... free=0.99 GB`, lines 74 and 147; host USS 2.90 and 2.46 GB, under the
  4.0 GB cap), with other processes on the shared laptop holding RAM.
- Frozen convention: a free-RAM stop (MemGuard kind "free") is not a unit failure; the runner exits cleanly and a relaunch
  resumes (analysis/revamp/main/run_main.py:192-195, AM-04). A cap breach would be MEMCAP, never retried; this was not one.
- Action: relaunch A2 for table 46932 only, starting when free RAM >= 4.5 GB (frozen launch threshold) and the GPU lock is free
  (runs/C02-am15-rule/gpu_a2_46932.sh). Same seeds, code and settings as operational note 1.

### AM-15 part B, deviation row (PRP4-S31 controller, 2026-12-09 ~10:25 IST): reproduction anchor premise (sign-off condition C3)
- AM15_ANALYSIS_PLAN.md part B section 2 anchors the reproduction check on the frozen C02-main fold -1 rows and attributes any A2
  mismatch to cuda nondeterminism. For tables 982 and 46929 the frozen A2 rows were superseded by the AM-11 neighbour-set
  correction (runs/C02-am11-overlay); the A2 re-run equals the overlay rows to 4e-16 and A1 matches C02-main to 1e-16 on all 33
  units (research/revamp/audits/STAT_SIGNOFF_AM15B_S31.md; runs/C02-am15-rule/stat_check_s31.json). The plan premise was wrong,
  not the run.
- Handling: the plan-literal result (m = 9, both tables excluded) stays the primary; the 11-table overlay-anchored result is
  reported beside it as a post hoc descriptive sensitivity (S4), with the direction of the exclusion stated (982 is a high-regret
  table; excluding it favours the rule). No number changed; no re-run.

### AM-16 (PRP4-S32 controller, 2026-12-09 ~12:20 IST): exploratory TabICLv2 violation audit from stored rows (OUTCOMES PARTLY SEEN)
Decision D0051 (owner: iterate on PG8 and PG10; design debate S32, ml-expert vs red-team 2 rounds + Codex
2026-12-09-PRP4-S32-s32-pg8-pg10-design). Plan research/revamp/design/AM16_ANALYSIS_PLAN.md (md5 2347b54b9a36a75c1ae30f146fa7d503);
script analysis/revamp/main/analyze_am16.py and tests/test_am16.py (Codex, 8 synthetic tests, dry-run with self-checks (a) and (b)
pass, no A13 quantity computed: research/revamp/design/am16_staging/BUILD_LOG.md). Frozen: `--amend AM16` -> C02_FREEZE_AM16.md5.
Scope: per-table VPR of arm A13 (TabICLv2, n_estimators 8) from runs/C02-main/results/*__a13.json with the H1 table_vpr rule, on the
10 tier-A tables whose A13 rows use the corrected neighbour set (196, 982, 46929, 46950 excluded: a13 not rerun after AM-11,
AM11_PROPOSAL.md l.94); count above 0.05, HL median with exact interval; paired sign count against A1 (no interval, no test);
A13r residual VPR and price (endpoints.py l.82) as descriptive checks; readings fixed in the plan. No fit, no GPU.
Disclosure: outcomes partly seen. (i) A13 rows exist since the frozen main run; (ii) E5 in secondary.json holds a full-size median
TabICLv2 VPR; (iii) before the plan the S32 ml-expert reported an unaudited A13 read-out to the controller (above 0.05 on most
evaluable tables). The table set, estimands and readings were fixed after (iii). Category: exploratory, post-freeze; H1, H1c, H2b
and every signed number are untouched. The paper reports AM-16 as a descriptive extension, not a test.

### AM-16 pre-run fix 1 (PRP4-S32 controller, 2026-12-09 ~12:45 IST): freeze audit FAIL corrected before any AM-16 quantity
research/revamp/audits/GATE_AM16_FREEZE_S32.md = FAIL: self-check (a) compared two identical computations (overlay vs main A1
rows) instead of the signed per-table H1 file; tables absent from both sides passed; two tests vacuous; G-2 table count and the
price definition unstated. Fixed: (a) now reads runs/C02-fig-h1-per-table/per_table.csv (TabPFN-3.5, 6 decimals, tolerance 5e-7),
absent tables fail except the hashed allowlist UCI-304 (no signed H1 value; A1 seeds 0 and 1 missing); G-2 on 9 tables, G-1/G-3 on
up to 10; price = endpoints.py:82 on seed-mean losses. Plan v1 kept at research/revamp/design/am16_staging/AM16_ANALYSIS_PLAN.v1.md.
Re-frozen: `--amend AM16R1` -> C02_FREEZE_AM16R1.md5. Re-audit before the run.

### AM-16 fix 2 (PRP4-S32 controller, 2026-12-09 ~13:10 IST): POST-RESULT deviation, evaluable rule (disclosed)
The first real run (kept as runs/C02-am16_asrun_superseded_F1/) marked table 42192 not evaluable by a stricter cell rule in the
script (one NaN feature-seed cell, juv_fel_count seed 0), while the plan defines "not evaluable" as no value under the H1 table_vpr
rule, which aggregates 42192. Found by the statistician after the values were seen (STAT_SIGNOFF_AM16_S32.md concern 1; X0036).
Fix: the evaluable set is decided by table_vpr only (Codex, 13 tests); frozen `--amend AM16F2`; rerun into runs/C02-am16. Not a
choice: the plan text decides. The paper reports the plan-conforming run and states the as-run values beside it (G-1 8 of 9;
G-2 2 above, 6 below on 8). Both fall in the same reading band (r >= 0.8).

### AM-17 (PRP4-S35 controller, 2026-12-09 ~16:50 IST): TabICLv2 a13 rerun on 196, 982, 46929, 46950 + AM-16 audit on 14 (OUTCOMES PARTLY SEEN)
Owner approval OI-039 (C1 of D0052). Plan research/revamp/design/AM17_ANALYSIS_PLAN.md v2.1 (md5 78c16b62eb5e7a98d435cd75f19ba211;
v1 in am17_staging/), statistician FIX then FIX-minor, both applied (research/revamp/audits/STAT_PLAN_AM17_S35.md). Script
analysis/revamp/main/analyze_am17.py and tests test_am17.py built by Codex, check (c) vacuous-pass bug fixed by the controller before
the hash (am17_staging/BUILD_LOG.md). Frozen: `--amend AM17` -> C02_FREEZE_AM17.md5 (3 files). No AM-17 GPU unit had run and no
AM-17 quantity had been computed. Disclosure (plan "Disclosure" (i)-(vi)): AM-16 values known; pre-correction A13 on the four tables
included in the E5 full-size median and the S32 ml-expert read-out; bands set after 9 of 10 known; signed H1 values visible.
Frozen wall of the 12 units 22,812.9 s (6.34 GPU-h) > the 4 GPU-h owner threshold: the timing unit runs first, then the owner decides.
AM-17 run notes (PRP4-S35, 2026-12-09 ~17:12 IST): environment drift fixed by OI-040 (.venv-am17, 0 lock differences; system Python
untouched). Deviation (procedural, disclosed): run_main.py has no seed selector, so 982 s0 (268.45 s) ran before the timing unit
982 s1 (81.12 s vs frozen 81.86 s; f = 0.991). Preflight PASS (config_md5 9f9b70e1..., constants_md5 8f578b48... = C02-am11;
flat_floor_used 6.377696990966797e-05 = runs/C02-am11/floors/982.json). Projection f x 22,812.9 s = 22,606 s = 6.28 GPU-h > 4 h:
stopped for the owner's budget answer. No AM-17 quantity computed.

### AM-18 / PG4 (PRP4-S38 controller, 2026-12-17 ~14:00 IST): neighbour-count sensitivity of H1 and H1c, k = 20 and 100 (EXPLORATORY, outcome of one 982 seed 0 cell seen by the planner)
Owner approval D0074 (PG4 run). Proposal research/revamp/design/AM18_PG4_PROPOSAL.md; the bands of s7 were signed with fixes by the statistician (audits/AM18_BANDS_STAT_SIGNOFF_S38.md) and the gate-auditor (audits/AM18_BANDS_GATE_AUDIT_S38.md); fixes applied in s2, s6, s7, s9. FINAL proposal md5 (bands fixed, not edited afterwards): 0abd6ec73a832b6eb533f2bbe97faa23. No PG4 unit has run for the study; no Holm slot; the registered k = 50 results and AM-12 are known (disclosure in s7). Reference run for the registered values: runs/C02-am11-overlay/analysis.json.
AM-18 implementation clarification (PRP4-S38, 2026-12-17, BEFORE any unit; proposal md5 unchanged): for a sign-reversed H1c cell (word DIFFERS, A1-A3 median < 0) `report_e1_sens.holds()` gives attribution 'none (holds)' because the class word equals the registered one, while s7.3 lists it as DEPENDENT. Ruling: such a cell is DEPENDENT when the matched-set median of A1-A3 is > 0 (registered sign), TABLE-SET otherwise; all other cells follow holds(). It never turns a ROBUST cell into another status. Staged by the lab-engineer in research/revamp/design/am18_staging/ (STAGING_REPORT.md); independent staged-code gate: audits/GATE_AM18_STAGED_S38.md. Self-check tables: cuda 982 and 196; LightGBM 982, 196, 1068 (implementer choice, before the run).

AM-18 RESULT (PRP4-S38, 2026-12-18 10:20 IST): GPU arm A1 (TabPFN-3.5, cuda) 78 units 07:42 to 10:11 IST, 0 errors; LightGBM arm 78 units on CPU 2026-12-17; self-check units A1 k=50 cuda on 982 and 196 and LightGBM k=50 on 982, 196, 1068, all bit-equal to the registered curves. The foreign-process guard stopped the first cuda launch at 2026-12-17 22:25 (ChatGPT desktop app on the GPU); the owner closed the app at about 07:40 on 2026-12-18; no unit ran before.
Report runs/C02-am18-pg4-analysis/E1_NN.md (md5 bbfd7a3c618b5df7f5c73172649e2672), e1_nn.json (md5 a6d36dac45844288499e3ff6d9a08db2); independent recomputation audits/AM18_PG4_NUMBERS_CHECK_S38.md (all items match).
H1: k=20 0.3372 [0.2668, 0.4113] SUPPORT (13 of 13 above 0.05); k=100 0.3323 [0.2439, 0.4058] SUPPORT (12 of 13); registered 0.3420 [0.2718, 0.4127]. H1c: k=20 0.2510 [0.1557, 0.3292] DIFFERS; k=100 0.2089 [0.0970, 0.3041] DIFFERS; registered 0.2348 [0.1403, 0.3221]. Stability shifts (table value at k minus k=50): H1 +0.0103 [-0.0034, 0.0230], -0.0082 [-0.0170, -0.0026]; H1c +0.0255 [0.0079, 0.0437], -0.0220 [-0.0498, -0.0148]. All four cells ROBUST; both hypothesis readings "robust at the two values tried". Wording used in the paper: classes reproduced, sizes not identical (three of four shift intervals exclude 0); class word without Holm and without the E6 gate; four readings unadjusted and correlated. No class changed, so no band edge case arose.

## Record AM-19 (PRP4-S40, 2026-12-18): a second confirmatory foundation model, LimiX-2 (arm A25), hypothesis H1x in its own family F2
Owner approval: Shlok 2026-12-18 ~14:40 IST ("Approve AM-19": the plan, LimiX-2, family F2 at alpha 0.05, H1c analogue estimation-only, the 1.63 GB download, a GPU-slot request); the go-ahead to START the GPU job is NOT yet given. Plan research/revamp/design/AM19_SECOND_MODEL_PROPOSAL.md, sections 1-10 (sections 7-10 binding, written after the independent sign-offs audits/AM19_BANDS_STAT_SIGNOFF_S40.md (statistician) and audits/AM19_BANDS_GATE_AUDIT_S40.md (gate-auditor), the staging gates audits/GATE_AM19_STAGED_S40.md, GATE_AM19_ADAPTER_S40.md and GATE_AM19_RECHECK_S40.md). FINAL plan md5 (bands fixed, not edited afterwards): fcd17ee776809ef84e34fde1aa6ae87b. Staged and applied files (md5): am19_limix.py b892571844b5fc51a1b5f25c42c43a44; am19_run.py 92398818e6a6dc1f91c0ed6bda3004c7; am19_report.py c78fdc5b9591904cd12401a6107b3e71; tests/test_am19.py 65d8ffe46be5425bf29ea9368f1d1ab7 (72 tests); LIMIX2_PIN.json c84b69bd8e37d7a57b91c1019ec5f88f; limix_source.md5 932db8c40a86a6842fc6bb50646204b9. Checkpoint stable-ai/LimiX-2 (HF commit de07b679e74a41b50b9de18251a8fa245e537440): 1625774719 bytes, sha256 ed01f7a0a18d25451bc9d1058b479ba6b68048aa1ebde06156c8fcfaf8b8fe81; weights licence (StableAI LimiX Non-Commercial v1.0) md5 0cb70dc4cafd3cd3262f465801503b57, attribution "Built with StableAI LimiX" required in the paper (s11). No AM-19 unit has run; the model was chosen with the TabPFN-3.5 and TabICLv2 outcomes known (disclosed). No frozen file edited; `freeze_c02.py --verify` 0 mismatch before this amendment.
AM-19b (PRP4-S40, 2026-12-18 ~23:45 IST, BEFORE any unit): guard-only change in am19_run.py (release condition 1) and one new test (73 tests); reason: DRR Night 1 never ran (launcher gave up 23:31, drr-night1-a4 failed) and DRR-S23 declared the GPU free and the slot AM-19's; condition 1 now also accepts "the newest drr-night1* job ended (any status), not alive, and DRR-S23's confirmation text via --drr-free-confirmed"; conditions 2 and 3 unchanged. No band, class word, statistic, threshold, unit or no-peek logic changed. Independent review audits/GATE_AM19B_GUARD_S40.md PASS. Re-frozen: `--amend AM19b` -> C02_FREEZE_AM19b.md5.
AM-19c (PRP4-S40, 2026-12-19 ~00:15 IST, BEFORE any unit completed): (1) code fix in am19_limix.py build_predictor: torch.cuda.init() before install_triton_shim() (a spec-less triton stub in sys.modules made torch's lazy CUDA registration raise "triton.__spec__ is None"); two tests (74 tests). Independent review audits/GATE_AM19C_BUILD_S40.md PASS. (2) Interpretation of abort rule A4 (plan 8.6) and A1 (plan 8.4), decided by the controller before any prediction existed: the two failed attempts of unit 982 seed 1 (launch 2026-12-18 23:36 IST; `DeferredCudaCallError: triton.__spec__ is None`) failed in model BUILD, before any fit or predict, for a code defect; they are VOID attempts and do not count towards A4's two attempts and do not trigger A1 (the model is loadable; the adapter was defective). The two ERROR files contain tracebacks only; no prediction, loss or violation rate was produced; no result file was opened. They are KEPT unmodified in runs/C02-am19/void_attempts_AM19c/ (md5 listed in this record) and listed in the AM-19 report. Disclosed to the owner and DRR-S23 in the report. Re-frozen: `--amend AM19c` -> C02_FREEZE_AM19c.md5.
AM-19d (PRP4-S40, 2026-12-19 ~17:05 IST, during the run; units already completed are unaffected): guard-only change. Owner (Shlok, chat, 2026-12-19 ~10:30-11:00 IST) decided AM-19 finishes all its GPU work before DRR's Night 1; DRR-S24 (relayed) and DRR-S23 (2026-12-19) confirmed the 19:30 IST hard stop is lifted. This SUPERSEDES the 19:30 IST hard-stop sentences of plan 8.5, 8.13 and 10.2. Code: am19_run.py gains HARD_STOP_CAP = 2026-12-21 00:00 IST, used in place of DEFAULT_HARD_STOP for the --hard-stop refusal (DEFAULT_HARD_STOP stays the default and the date base of HH:MM); one test (test_n2_n3...) updated. No band, class word, statistic, threshold, unit, seed, order, cost rule, 32 GPU-h budget or no-peek logic changed. Relaunch with the same arguments and --hard-stop '2026-12-20 23:00'. Independent review audits/GATE_AM19D_CAP_S40.md PASS (conditions: freeze amendment and this record; both done). Re-frozen: `--amend AM19d` -> C02_FREEZE_AM19d.md5.
AM-19 budget decision (PRP4-S40, 2026-12-20 ~05:55 IST; operating parameter, no code or frozen file changed): after table 46950 took 15,227 s per unit (projected 9,664 s) the running-ratio projection no longer fitted the 32 GPU-h budget (about 22 GPU h used; 27 of 39 main units done, 9 of 13 tables, no errors, none dropped). Plan rule A2 (stop and ask) was followed: the owner (Shlok, chat, 2026-12-20) chose to continue all remaining tables (46932, 46919, 1590, 46929) with --budget-gpu-h 48 and --hard-stop '2026-12-21 00:00' (within the AM-19d cap). The GPU was idle 05:51 to ~05:57. If a table does not fit the hard stop, a further guard amendment (cap) is needed and will be recorded here.
AM-19e (PRP4-S40, 2026-12-20 ~19:55 IST, GPU idle, after 36 of 39 main units): guard-only change. The driver stopped (no_fit) because the last table 46929 was projected to end 00:02:53, 3 minutes past the AM-19d cap of 2026-12-21 00:00. The owner delegated all decisions to the controller (OWNER_DELEGATION_2026-12-20.md; he wants all 13 tables). am19_run.py HARD_STOP_CAP -> 2026-12-21 12:00 IST; the one test's two date strings updated. No band, class word, statistic, threshold, unit, seed, order, cost rule, budget (CLI, 48 GPU h) or no-peek logic changed. Tests: 72 of 74 pass; the 2 others (test_refuses_cpu_for_the_real_model..., test_n4_environment_is_checked...) now fail only because they pass HH:MM hard stops (19:00, 19:30) that resolve to 2026-12-19, in the past on 2026-12-20; they passed at AM-19d (74 of 74); accepted by the reviewer as clock dependence. Independent review audits/GATE_AM19E_CAP_S40.md PASS. Re-frozen: `--amend AM19e` -> C02_FREEZE_AM19e.md5. Relaunch: same arguments, --hard-stop '2026-12-21 06:00', --budget-gpu-h 48.
AM-19 budget decision 2 (PRP4-S40, 2026-12-20 ~20:05 IST; operating parameter): after AM-19e the relaunch with --budget-gpu-h 48 printed 'table 46929 does not fit (budget 48.0)' because the budget rule projects the WHOLE plan at the running ratio with the 1.25 margin, not hours actually used (about 35.5 GPU h used by 19:45 IST). Under the owner's delegation (all decisions to the controller; he wants all 13 tables) the budget was raised to --budget-gpu-h 60 and --hard-stop '2026-12-21 06:00'; actual remaining need for 46929 is about 4.4 GPU h, so total actual about 40 GPU h. No code or frozen file changed.

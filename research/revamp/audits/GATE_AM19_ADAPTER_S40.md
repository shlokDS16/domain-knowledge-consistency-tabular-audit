# GATE AM-19 adapter review (LimiX-2, arm A25), S40, 2026-12-18

Reviewer: ml-expert (independent; did not write the adapter). Scope: `analysis/revamp/main/am19_limix.py` and its use in `am19_run.py`, against the frozen interface (`models.py`, `executors.py`, `engine.py`, `data_loader.py`) and `third_party/LimiX` (`inference/predictor.py`, `inference/v2_0/predictor.py`, `inference/v2_0/preprocess.py`, `model/v2_0/*`, `config/*_v2.json`, README l.385-460). No file other than this report was written. CPU only, one process at a time, real checkpoint never loaded, GPU untouched, `runs/C02-am19` untouched. Test scripts (kept outside the repo): `C:\Users\Shlok\AppData\Local\Temp\claude\s\577401554709\scratchpad\cpu_check*.py`. In those tests the 400M network was replaced by a kNN stand-in at the `_predict_noretrieval_in_batches` boundary (`third_party/LimiX/inference/v2_0/predictor.py:1097`); everything before and after it (real configs, real 32/8 preprocessing pipelines, label encoding, class permutations, softmax ensemble, bucket decoding, y de-standardisation) was the real code, on the real tier-A tables via `data_loader.load_table`.

## Verdict: FAIL (one blocking defect, fixable by a text change; everything else PASS or non-blocking)

The first GPU unit would die while building the model: `model/v2_0` imports `triton` unconditionally and `triton` is not installed. The plan's statement "triton/flash-attn not required (import of `inference.predictor` verified)" (AM19_SECOND_MODEL_PROPOSAL.md s8.9) rests on a check of the router module only, which never imports `model.v2_0`.

## Findings by question (1 to 6)

### (1) Call signature and task_type: PASS
- `LimiXPredictor(device=torch.device(...), model_path=..., inference_config=<json path str>, seed=, deterministic=, ckpt=)`: the router `inference/predictor.py:49-84` takes `model_path` from kwargs (l.42-43), pops `ckpt` (l.71) and re-injects it (l.83); `__init__` signature `v2_0/predictor.py:419-440` accepts all of these; a str config must be an existing file (l.120-125): `config_path()` gives one. Matches README l.385-460.
- `predict(x_train, y_train, x_test, task_type=...)` (`v2_0/predictor.py:2372-2379`); strings `"Classification"` / `"Regression"` (l.2415, 2467) equal `TASK_TYPE` (am19_limix.py:50). The adapter call at l.154 is correct for both tasks.
- Tier-A tables (`table_meta.json`, `data_loader.py:119`): 196 and 44972 regression, the other 11 classification, label `int` 0/1 with `1` = `pos`. Measured: n = 302 to 3000 (all capped at 3000), p = 7 to 64, 1 to 49 NaN-containing columns on 982, 196, 46950, 46929 only, high-cardinality categorical codes only on 1590 (40 levels), 196 (13), 46919 (7); categoricals arrive as float codes (`cat.codes`), exactly as for A1.
- Config files are the package defaults, no retrieval (`_reject_retrieval_config`, l.1573-1588). Classification config has **32** pipelines (`cls_default_noretrieval_v2.json`), regression **8**. The adapter comment (am19_limix.py:133) and plan s1 ("8 preprocessing pipelines by default") are right only for regression (N1).

### (2) Probability returned: PASS
- `LabelEncoder` sorts the training labels (`v2_0/predictor.py:2942-2945`); per-member class permutation is undone by `cls_output[..., perm]` (l.3004); `_ensemble_cls_outputs` softmaxes and averages (l.931-950) and returns `(n, n_classes)`, columns in sorted-label order. With labels {0.0, 1.0} column 1 = P(pos), the same as TabPFN `predict_proba[:, 1]` (`models.py:107`). End-to-end CPU check with the kNN stand-in: AUC 0.95 (982), 0.87 (46950), 0.89 (1590), 0.85 (46929), mean predicted positive rate within 0.01 to 0.04 of the true rate: column 1 is the positive class and the permutation round-trip is right.
- A training fold with one class: the adapter raises `ValueError` at fit (am19_limix.py:141-142); TabPFN would raise `IndexError` at `[:, 1]`. Same failure, no silent path. Stratified folds make it moot (smallest minority class 7 percent of 3000).
- Float labels (0.0/1.0) vs int: no effect (`LabelEncoder`, l.2259-2279 requires 2 to 10 classes, no NaN).

### (3) Regression scale: PASS
- The predictor standardises y with mean and `std(ddof=1)` internally (`v2_0/predictor.py:3181-3187`) and returns `output * y_std + y_mean` (l.3317), original scale. The frozen engine passes raw `ytr` to the TFM (`executors.py:187-195`, `models.py:101-108`) and scores RMSE on raw y (`endpoints.py:72-79`). Nothing is applied twice. CPU check (kNN stand-in, real decode): table 196 RMSE 2.83 against sd 7.55, 44972 consistent, so the scale is original.
- `_decode_reg_member_outputs` (l.3307-3317) has an unbound `output` unless `num_buckets > 1`; guarded by `transformer.py:322-323` (regression head exists only if `num_buckets > 1`) and by l.558. Not expected to bite.
- One-row chunk: `np.asarray(...).reshape(-1)` (am19_limix.py:160, 181) handles a 0-d result; tested for 1, 2, 3, 7 rows.

### (4) Chunking, joint preprocessing, determinism: PASS with documented limitation
- `predict()` re-preprocesses and re-forwards the full context for every call; no cache is used (`use_data_cache=False`, `get_xy_cls` l.2643-2664, `get_xy_reg` l.3123-3128; `_FROZEN_MODEL_CACHE` only with env `LIMIX_REUSE_FROZEN_MODEL`, l.514). `LimiXTFM.fit` stores only float copies of X and y (am19_limix.py:136-143). `unique_dataset_name` is never passed, so no dataset-keyed state exists. Predictor-held state (`label_encoder`, `class_permutations`, `y_mean`, step objects) is overwritten at each call. Each chunk is independent.
- `_chunks` verified for n = 0, 1, 2, 7, 37, 512, 513 with chunk 512/128 and shift 37: no empty chunk, rows in order, call counts as designed.
- Determinism of the CPU side: two calls on the same context and chunk returned bit-identical predictions on 1590, 46929, 42192, 44972 (QTx joblib threads, arpack SVD, KDI all seeded). GPU side: `torch.manual_seed(self.seed)` is reset before every forward (l.1180-1182, 2985-2986, 3243-3244); flash/SDPA forward has no atomics; remaining sources are autocast fp16 kernels and any OOM-induced batch halving (l.1248-1299, `model/v2_0/autobatch.py`), which can change shapes between two calls (see GPU list). `deterministic=False` is the default and `--limix-deterministic` exists as the fallback.
- RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT are set before the import (`prepare_import`, am19_limix.py:198-204). Nothing in the v2 inference path needs them; harmless.
- **Chunk dependence (transductive over the chunk), measured**, for the plan s9.1 text:
  - `FilterValidFeatures` drops columns constant or all-NaN over train plus chunk (`preprocess.py:1241-1253`); a chunk in which a column is all NaN loses that column (tested: width 10 to 9). Probability for 512-row chunks is nil; only a chunk of a few rows can do it.
  - `CategoricalFeatureEncoder` is fitted on train plus chunk (`preprocess.py:1412-1471`) and `get_categorical_features_indices` counts uniques over train plus chunk (`v2_0/predictor.py:2151-2166`): categories and one-hot width can change with the chunk (not observed on the tier-A tables).
  - **`PolynomialInteractionGenerator` is the first step of 8 of the 32 classification members and fits its standardiser on train plus chunk** (`preprocess.py:2339-2372` via `BasePreprocess.fit_transform`, called with the concatenated matrix at `v2_0/predictor.py:2622-2627`). On those members the preprocessed TRAIN block itself changes with the chunk: max absolute difference 185.5 (46929), 11.6 (1590), 256 (46929 member 29); the other 24 members change by less than 1e-6. Regression has no such member (44972: all 8 members identical to 1e-6 across chunks). `RebalanceFeatureDistribution` is fitted on train rows only (`preprocess.py:1880-1891`), MinMax scaling of the classification path on train only (`v2_0/predictor.py:2211-2230`).
  - Consequence: for classification the audited function is f(x | chunk), not f(x). Within one chunk all rows share the same scaling, so a curve inside a chunk is internally consistent; only a curve cut by a chunk boundary can show a jump. `curves()` (`engine.py:75-82`) lays 22 grid points per row consecutively and 512 mod 22 = 6, so about 1 curve in 23 is cut. Bound: at most 1/(23 x 21) = 0.2 percent of adjacent pairs can be touched, so at most about 0.1 percentage point of VPR even if every cut pair violated half the time; the H1x threshold is 5 points. Small, but it is a bias in the favourable direction for SUPPORT and must be stated (N3, N4).

### (5) Memory and VRAM: plausible, unmeasured; one gap
- Weights 400M x 4 B = 1.6 GB fp32 on the GPU (plus about 0.8 GB of transient fp16 weight copies under autocast, default dtype float16, `v2_0/predictor.py:1184-1189`); host load peak about 3.3 GB (ckpt dict plus built model; `del ckpt` at am19_limix.py:218), so `A25_LAUNCH_PEAK_GB = 5` is plausible and the 14 GB USS cap is generous.
- Pipelines are processed one at a time (`_collect_cls_member_outputs` l.2960-3064, `_collect_reg_member_outputs` l.3230-3277); only the CPU logits of each member are kept. The "8 pipelines held at once" fear does not apply; the cost is CPU preprocessing plus 32 forwards (classification) or 8 (regression) per call.
- Per-forward width of the transformed matrix (measured, n_train 2400, chunk 600): 46950 up to **360** columns, 1590 up to 257, 46929 up to 162, 982 up to 228 (p = 13). Widest members are the ones with polynomial interactions (up to 100 columns) plus SVD (up to 128) plus one-hot. Activation size depends on the unknown embed dim and `features_per_group` (in the checkpoint), so VRAM at (2912 rows, 360 columns) cannot be computed here. Built-in protection: SDPA with mask (flash-attn absent, `layer.py:450` falls back), `autobatch` halving in the model, and query-batch halving in the predictor (l.1253-1299), but at the cost of changed batch shapes (see the determinism check) and time.
- The 8 GB free-VRAM guard (MIN_FREE_VRAM_GB, plan s8.13) is plausible on a 12 GB card. Gap: the timing unit (982 seed 1) is the smallest table (n_train 241, widths below 230); it says nothing about peak VRAM or seconds per call at 46950/1590/1050 (N5).
- CPU preprocessing time per call (measured, 24 cores, kNN stand-in forwards): about 1.5 to 6 s for 32 members at n_train 2400 (46950 about 5.7 s, 1590 and 46929 about 1.8 s), 0.2 s for regression. Number of predictor calls per unit is at most (1 + 4 features x 9) x 5 folds + about 20 for the self-checks = about 205, so up to roughly 6,500 member forwards per classification unit.
- `LimiXPredictor.__init__` creates `/mnt/public/lijiansheng0830cache` (`v2_0/predictor.py:478`, 1343-1344), i.e. `C:\mnt\public\lijiansheng0830cache` on the current drive. Harmless, outside the project (N6). `fcntl` is only imported in `write_cache`, never reached with `use_data_cache=False`.

### (6) What would break or silently differ at the first GPU unit
- **B1 (blocking). `triton` is not installed in `prp4-p07` and is imported unconditionally.** `model/v2_0/operators/rmsnorm/__init__.py:4-5` imports `triton_rmsnorm.py:6` and `triton_qknorm.py:6` (`import triton`), reached from `model/v2_0/utils.py:11` and `model/v2_0/__init__.py:2`. Reproduced here with the exact `PYTHONPATH` of the dry run: `from model.v2_0 import loading` raises `ModuleNotFoundError: No module named 'triton'`, whereas `import inference.predictor` and `import inference.v2_0.predictor` succeed (they do not import `model.v2_0`), which is why S40 believed triton was not needed. The failure happens at `LimiXPredictor(...)` -> `_load_model_for_predictor` -> `utils/loading.py:load_from_checkpoint`, i.e. inside `build_predictor` on the first unit (abort rule A1 of the plan, "model fails to load", would then fire). Even with a stub import, `rmsnorm_impl` defaults to `'triton'` (`model/v2_0/loading.py:25`, `transformer.py:96`), and `TritonRMSNorm.forward` runs the Triton kernel on CUDA inputs (`triton_rmsnorm.py:126-137`), which a stub cannot do; the checkpoint config may or may not carry `rmsnorm_impl` (unknown without loading it). `pip index` lists `triton-windows` 3.9.0.post30 for this interpreter, but installing it needs a download (owner approval), a cp314/torch 2.11+cu130/sm_120 match and a JIT C toolchain, none verified. The path that needs none of that is below (fix B1): import-only stub plus `rmsnorm_impl='torch'`. Verified here: with the stub, `model.v2_0.loading` imports, and `build_rmsnorm(..., norm_impl='torch', norm_type='qknorm')` yields `RMSNormMixedPrecision` with the same state-dict keys (`weight`) as `TritonQKNorm`, so `load_state_dict` is unaffected. The numerical difference (eager fp32 RMSNorm vs Triton kernel) is rounding-level and must be recorded.
- NaN, constant columns, high-cardinality categoricals, small n: all handled on the tier-A tables (NaN passes through to the model, 982 emits NaN-bearing matrices as designed; constant columns are dropped by `FilterValidFeatures`; 40-level codes are numeric ordinal as for A1; n_train 241 and 242 on 982 ran through all 32 members; `svd`, `kdi_uni`, `QTx` all ran on Python 3.14). Label dtype float is fine.
- Not verifiable without the checkpoint: fp16 overflow in autocast (non-finite output would be a failed attempt by design, `limix_predict`), real `reg_output` structure (`parse_reg_output`, l.3245-3266, assumes a list), `num_buckets`, SDPA-with-mask on sm_120 without flash-attn.

## Required fixes

Blocking:

**B1. Make the model loadable without Triton (am19_limix.py).** Add these two helpers above `build_predictor` and change `build_predictor`; keep everything else.

```python
def install_triton_shim():
    """LimiX's model package imports triton unconditionally (model/v2_0/operators/rmsnorm/__init__.py:4-5 -> triton_rmsnorm.py:6, triton_qknorm.py:6) although
    only rmsnorm_impl='triton' ever calls it. Triton is not installed in prp4-p07 and flash-attn is absent (SDPA fallback, model/v2_0/layer.py:450). Installs an
    import-only stub (never called, because rmsnorm_impl is forced to 'torch' by force_torch_rmsnorm). Returns True when the stub was installed."""
    if "triton" in sys.modules:
        return False
    try:
        import triton  # noqa: F401
        return False
    except ImportError:
        pass
    import types
    tr, tl = types.ModuleType("triton"), types.ModuleType("triton.language")
    tr.jit = lambda f=None, **k: (f if f is not None else (lambda g: g))
    tr.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
    tl.constexpr = object
    tr.language = tl
    sys.modules["triton"], sys.modules["triton.language"] = tr, tl
    return True


def force_torch_rmsnorm(cfg):
    """Sets rmsnorm_impl = 'torch' at the top level of the checkpoint config and in every nested dict that carries the key (model/v2_0/loading.py:25,
    layer.py:1329 read it); the torch RMSNorm has the same state-dict keys as the Triton one. Returns the number of nested keys that were not 'torch'."""
    n = 0

    def walk(o):
        nonlocal n
        if isinstance(o, dict):
            for k in list(o):
                if k == "rmsnorm_impl":
                    if o[k] != "torch":
                        n += 1
                    o[k] = "torch"
                else:
                    walk(o[k])
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    if cfg.get("rmsnorm_impl") != "torch":
        n += 1
    cfg["rmsnorm_impl"] = "torch"
    walk(cfg)
    return n
```

In `build_predictor`, replace

```python
    prepare_import(limix_root)
    import torch
    from model.version import resolve_arch_version
    from inference.predictor import LimiXPredictor
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(resolve_arch_version(ckpt))
    pred = LimiXPredictor(device=torch.device(device), model_path=ckpt_path, inference_config=str(config_path(task, limix_root)), seed=int(seed),
                          deterministic=bool(deterministic), ckpt=ckpt)
    del ckpt
    return pred, limix_meta(task, seed, device, arch, deterministic, pred, limix_root)
```

by

```python
    prepare_import(limix_root)
    shim = install_triton_shim()
    import torch
    from model.version import resolve_arch_version
    from inference.predictor import LimiXPredictor
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(resolve_arch_version(ckpt))
    rms_changed = force_torch_rmsnorm(ckpt["config"])
    pred = LimiXPredictor(device=torch.device(device), model_path=ckpt_path, inference_config=str(config_path(task, limix_root)), seed=int(seed),
                          deterministic=bool(deterministic), ckpt=ckpt)
    del ckpt
    meta = limix_meta(task, seed, device, arch, deterministic, pred, limix_root)
    meta.update(triton_shim=bool(shim), rmsnorm_impl="torch", rmsnorm_keys_changed=int(rms_changed))
    return pred, meta
```

and add `"rmsnorm_impl", "triton_shim"` to the key list copied by `status_record` (am19_run.py:464). Add to the test file a subprocess test that runs `install_triton_shim()` and then imports `model.v2_0.loading` with `PYTHONPATH` as in the dry run (the check I ran). Replace the sentence in plan s8.9, "`triton`/flash-attn not required (import of `inference.predictor` verified on 2026-12-18)", by: "`triton` is not installed and `model/v2_0` imports it unconditionally: `am19_limix.install_triton_shim()` installs an import-only stub and `force_torch_rmsnorm()` sets `rmsnorm_impl='torch'` in the checkpoint config in memory (same state-dict keys; the checkpoint file and its sha256 are untouched); flash-attn is absent and the SDPA fallback is used (`model/v2_0/layer.py:450`); both are recorded per unit (`triton_shim`, `rmsnorm_impl`)." The plan is staged and unfrozen, so this is an edit before the hash, not an amendment after it. If the owner prefers real Triton, that is a separate approval (download) and a separate verification; do not do both.

Non-blocking:

**N1. Pipeline count text.** am19_limix.py:133, replace `# LimiX pipelines (8 by default); read back like TabPFN's n_estimators_` by `# LimiX pipelines: 32 (classification config) or 8 (regression config); read back like TabPFN's n_estimators_`. Plan s1 row "Design family", replace "8 preprocessing pipelines by default" by "32 (classification) or 8 (regression) preprocessing pipelines by default". `StubPredictor.n_estimators = 8` is fine (a stand-in).

**N2. Record the knobs that the package defaults set.** In `limix_meta` add `softmax_temperature=getattr(predictor, "softmax_temperature", None), mix_precision=getattr(predictor, "mix_precision", None), test_batch_mode=getattr(predictor, "test_batch_mode", None), test_batch_size=getattr(predictor, "test_batch_size", None), seed_predictor=getattr(predictor, "seed", None)` and pass `mix_precision` through `build_predictor(..., mix_precision=True)` to `LimiXPredictor(... mix_precision=bool(mix_precision))`, so that an fp32 retry after a non-finite fp16 output needs a flag (`--limix-fp32`), not a code edit. Defaults stay the registered ones (temperature 0.9, fp16 autocast on CUDA).

**N3. Chunk alignment with the grid width (decision for the owner, before the freeze).** Registering `CHUNK = 506` (23 x 22, the grid has 21 quantiles plus the own value, `engine.py:58-64`) instead of 512 removes the cut-curve effect for all `curves()` calls; the 200-row loss pass is one chunk either way. Cost: the plan text "chunk 512" (s4, s8.1) becomes 506 and the `CHUNK_ALT = 128` / shift 37 self-check stays. If not adopted, add to the limitations text: "about one grid curve in 23 spans two chunks of a transductive preprocessing; at most 0.2 percent of adjacent pairs are touched, at most 0.1 percentage point of VPR".

**N4. State the transductive limitation in the plan s9.1 and the paper.** Text: "For classification, 8 of the 32 pipelines of the default configuration fit a feature standardiser on the training rows together with the query chunk (`PolynomialInteractionGenerator`, `preprocess.py:2339-2372`), so the probability of a row depends slightly on the other rows of its chunk of 512; the registered estimand is the chunk-512 value. Regression pipelines are chunk-independent up to 1e-6 (measured on table 44972)." The self-check d0 (iii) measures the net effect on the real model; report d0 for every unit (already in the sidecar).

**N5. Make the timing unit informative about the big tables.** After the timing unit and before the projection is accepted (plan s8.5), run one call (fold 0, one 512-row chunk, k = 4 features not needed) at table 46950 (n_train 2400, widths up to 360) and at 1590 on the same process type, log seconds and peak VRAM (`torch.cuda.max_memory_allocated`) and the predictor's `last_query_batch_diagnostics` (`v2_0/predictor.py:1137-1152`: `num_oom_retries`, `minimum_test_batch_size`). Project cost as 205 calls x seconds per call x tables, not only from the 982/A1 ratio, which extrapolates from the smallest table (n_train 241). Owner go-ahead for this extra GPU call is part of the same slot.

**N6. Stray directory.** Add to `LIMIX2_PIN.json` notes that the run creates the empty directory `C:\mnt\public\lijiansheng0830cache` (`v2_0/predictor.py:478`); no other file write by LimiX in this configuration. Optional: delete it after the run.

**N7. Deterministic fallback.** If `--limix-deterministic` is ever used, `set_deterministic` (`v2_0/predictor.py:262-280`) sets `CUBLAS_WORKSPACE_CONFIG` after calling `torch.use_deterministic_algorithms(True)`; it works only if no cuBLAS handle exists yet. In `build_predictor` add before `import torch`: `if deterministic: os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")`. Not needed on the default path.

## What only the first GPU unit can verify

1. That the model builds and `load_state_dict` succeeds after fix B1 (checkpoint config keys: `arch_version` = 2.0, `num_buckets` > 1, `rmsnorm_impl` value before the patch, nested `rmsnorm_impl` keys; `rms_changed` count in the record).
2. Peak VRAM and seconds per call and per member forward at the widest members (46950: 360 columns, 2912 rows; 1590 and 1050 at 257 and about 200), whether autobatch or query-batch halving is triggered (`last_query_batch_diagnostics`), and whether SDPA with a mask runs on sm_120 without flash-attn.
3. Finite outputs under fp16 autocast, for both tasks; the real `reg_output` structure and the bucket decode on CUDA (`get_reg_pred_result`, `inference_utils.mean`).
4. The three self-check numbers: determinism (ii) against 10 x the TabPFN-derived A1 floor (which may be tight if any OOM retry changes shapes between two calls), chunk invariance d0 (iii), and the size of the Polynomial-standardiser effect on real probabilities.
5. Host memory peak (`A25_LAUNCH_PEAK_GB`, USS cap) and the timing-unit wall time against the 8 GPU h projection.
6. The cost projection itself (N5): total calls and seconds on the large tables.
7. Pairing of the x grids with the AM-11 overlay (driver check, unchanged) and that no A1 floor is missing (driver refusal, unchanged).

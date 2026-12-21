"""AM-19 adapter and self-checks for LimiX-2 (arm A25). STAGED, not applied, not frozen (plan research/revamp/design/AM19_SECOND_MODEL_PROPOSAL.md s1-s7).

Two parts, both free of any violation-pair-rate (VPR) function (a test reads this file's syntax tree and refuses any identifier or import containing 'vpr'):

1. ADAPTER. `LimiXTFM` gives the frozen suite the same interface it gets from the A1 TabPFN wrapper (fit(X, y); predict(X) for regression; predict_proba(X)
   with P(class 1) in column 1 for classification) on top of `LimiXPredictor.predict(X_train, y_train, X_test, task_type)` (third_party/LimiX, inference/v2_0).
   The predictor re-reads and re-preprocesses the training context at every call, so queries are evaluated in chunks of `CHUNK` = 512 rows (registered; the
   frozen A1 wrapper uses 128). Config: the package defaults `reg_default_noretrieval_v2.json` / `cls_default_noretrieval_v2.json`, no retrieval, no tuning.
   `limix_predict` mirrors models.tfm_predict (RAM guard between chunks).
2. SELF-CHECKS of plan s8.1 (abort rule A1), loss, determinism and chunk invariance only, run on every unit by the driver and binding on the timing unit (982 seed 1):
   (i) loss of A25 strictly below the constant arm A20 of the frozen runs/C02-main rows; (ii) the same fitted model and grid input called twice differ by at most 10 x floor_abs_p99;
   (iii) the same input at chunk 128, chunk 512 and chunk 512 shifted by 37 rows: d0 (the largest absolute difference to the chunk-512 predictions) at most 0.01 of the range of the checked predictions.
   The registered estimand is the chunk-512 value whatever d0 is. Nothing here computes, prints or returns a violation rate.
3. PINS: checkpoint size and sha256 (hash cached in a stamp file), the two configs' md5, the source tree md5 (limix_source.md5) and LIMIX2_PIN.json (plan s8.12), and `StubPredictor`
   (a kNN stand-in for tests and the wiring check, never a result).

Heavy packages (numpy, torch, the LimiX package) are imported inside functions only; importing this module imports the standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file()), HERE.parents[2])

CHUNK = 512                    # registered query chunk (plan s4: the predictor re-reads the context at every call)
CHUNK_ALT = 128                # the chunk of the A1 wrapper (models.BS), used only by the invariance self-check
CKPT_PATH = "C:/Users/Shlok/.cache/huggingface/limix2/LimiX-2.ckpt"
CKPT_BYTES = 1625774719
CKPT_SHA256 = "ed01f7a0a18d25451bc9d1058b479ba6b68048aa1ebde06156c8fcfaf8b8fe81"
HF_REPO = "stable-ai/LimiX-2"
HF_COMMIT = "de07b679e74a41b50b9de18251a8fa245e537440"
LICENCE_PATH = "C:/Users/Shlok/.cache/huggingface/limix2/LICENSE"
LICENCE_MD5 = "0cb70dc4cafd3cd3262f465801503b57"       # StableAI LimiX Non-Commercial License v1.0; s11: attribution 'Built with StableAI LimiX' when disclosing research
PIN_FILE = HERE / "LIMIX2_PIN.json"
SOURCE_MD5_FILE = HERE / "limix_source.md5"
SHIFT = 37                     # constants.STOP_RULE_SHIFTS[0] (plan s8.1 iii)
D0_DIAG_REL = 0.01             # constants.STOP_RULE_D0_MAX_REL (checked against constants.py by the driver): printed as a diagnostic since plan s9.1
D0_ABORT_REL = 0.10            # plan s9.1: d0 above 0.10 of the prediction range is a gross failure = abort rule A1
DETERMINISM_FLOOR_FACTOR = 10.0   # plan s8.1 (ii): at most 10 x floor_abs_p99
LIMIX_ROOT = ROOT / "third_party" / "LimiX"
EXTRA_SITE = "C:/Users/Shlok/envs/prp4-am19-extra"      # nvtx and kditransform (verified in S40)
CONFIG_FILES = {"reg": "reg_default_noretrieval_v2.json", "clf": "cls_default_noretrieval_v2.json"}
TASK_TYPE = {"reg": "Regression", "clf": "Classification"}
DIST_ENV = {"RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500"}


# ------------------------------------------------------------------------------------------------------------------ pins (checkpoint, configs)
def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check_checkpoint(path=CKPT_PATH, size=CKPT_BYTES, sha=CKPT_SHA256, stamp=None):
    """Size and sha256 of the checkpoint, the way models.PINS / check_pins pin the other models; raises RuntimeError on any difference. `stamp` (a json path):
    after one full hash the (size, mtime_ns, sha256) are written there, and a later call whose file has the same size and mtime skips the 1.6 GB hash. Returns
    dict(path, bytes, sha256, hashed, stamp_used)."""
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f"CHECKPOINT MISSING: {p}")
    st = p.stat()
    if st.st_size != size:
        raise RuntimeError(f"CHECKPOINT SIZE MISMATCH: {p} has {st.st_size} bytes, pinned {size}")
    want = sha.lower()
    if stamp is not None and Path(stamp).is_file():
        try:
            s = json.loads(Path(stamp).read_text(encoding="utf-8"))
            if s.get("bytes") == st.st_size and s.get("mtime_ns") == st.st_mtime_ns and s.get("sha256") == want:
                return dict(path=str(p), bytes=st.st_size, sha256=want, hashed=False, stamp_used=True)
        except Exception:  # noqa: BLE001
            pass
    got = sha256_file(p).lower()
    if got != want:
        raise RuntimeError(f"CHECKPOINT SHA256 MISMATCH: {p}: {got} != {want}")
    if stamp is not None:
        Path(stamp).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(stamp) + ".tmp")
        tmp.write_text(json.dumps(dict(path=str(p), bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=got)), encoding="utf-8")
        os.replace(tmp, stamp)
    return dict(path=str(p), bytes=st.st_size, sha256=got, hashed=True, stamp_used=False)


def config_path(task, root=None):
    return Path(root or LIMIX_ROOT) / "config" / CONFIG_FILES[task]


def config_md5(task, root=None):
    return md5_file(config_path(task, root))


# ------------------------------------------------------------------------------------------------------------------ seeding
def set_unit_seed(seed):
    """Deterministic seeding of python, numpy and (when already imported) torch, once per unit. Does not switch on torch.use_deterministic_algorithms
    (the predictor's own `deterministic` option does; the determinism self-check (b) decides whether that is needed)."""
    import numpy as np
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))


class NonFinitePrediction(RuntimeError):
    """Plan s8.6: non-finite predictions are a failed attempt."""


# ------------------------------------------------------------------------------------------------------------------ the wrapper
class LimiXTFM:
    """fit / predict / predict_proba on top of one shared predictor object (one model load per unit process). The wrapper holds only the training context; every
    query chunk goes through predictor.predict(X_train, y_train, X_chunk, task_type), which re-reads the context."""
    def __init__(self, predictor, task, chunk=CHUNK, guard=None, shift=0):
        if task not in TASK_TYPE:
            raise ValueError(f"task must be 'reg' or 'clf', got {task!r}")
        if int(chunk) < 1:
            raise ValueError("chunk must be positive")
        self.predictor, self.task, self.chunk, self.guard = predictor, task, int(chunk), guard
        self.shift = int(shift)                                # first chunk of `shift` rows, then chunks of `chunk` (the shifted-batch probe of plan s8.1 iii)
        self.n_estimators_ = int(getattr(predictor, "n_estimators", -1) or -1)    # LimiX pipelines: 32 (classification config) or 8 (regression config); read back like TabPFN's n_estimators_
        self.n_calls = 0

    def fit(self, X, y):
        import numpy as np
        self.X_ = np.asarray(X, dtype=float).copy()
        self.y_ = np.asarray(y, dtype=float).copy()
        self.classes_ = np.unique(self.y_) if self.task == "clf" else None
        if self.task == "clf" and len(self.classes_) != 2:
            raise ValueError(f"A25 audits a binary probability: {len(self.classes_)} class(es) in the training fold")
        return self

    def _chunks(self, X):
        import numpy as np
        X = np.asarray(X, dtype=float)
        edges = ([0, min(self.shift, len(X))] if self.shift else [0]) + list(range(self.shift + self.chunk if self.shift else self.chunk, len(X), self.chunk)) + [len(X)]
        edges = sorted(set(e for e in edges if 0 <= e <= len(X)))
        for a, b in zip(edges[:-1], edges[1:]):
            if self.guard is not None:
                self.guard()
            self.n_calls += 1
            yield self.predictor.predict(self.X_, self.y_, X[a:b], task_type=TASK_TYPE[self.task])

    def predict(self, X):
        import numpy as np
        if self.task != "reg":
            raise RuntimeError("predict is the regression path; use predict_proba")
        return np.concatenate([np.asarray(o, dtype=float).reshape(-1) for o in self._chunks(X)]) if len(X) else np.zeros(0)

    def predict_proba(self, X):
        import numpy as np
        if self.task != "clf":
            raise RuntimeError("predict_proba is the classification path")
        outs = [np.asarray(o, dtype=float) for o in self._chunks(X)]
        if not outs:
            return np.zeros((0, 2))
        p = np.concatenate(outs, axis=0)
        if p.ndim != 2 or p.shape[1] != 2:
            raise RuntimeError(f"expected (n, 2) probabilities from the predictor, got {p.shape}")
        return p                                               # column 1 = the larger label (LabelEncoder order), as predict_proba of A1


def limix_predict(model, X, task, guard=None):
    """The A1 prediction rule (models.tfm_predict): mean prediction (regression) or P(class 1) (classification) as a float vector. The model does its own chunking."""
    import numpy as np
    X = np.asarray(X, dtype=float)
    if guard is not None:
        guard()
    out = np.asarray(model.predict_proba(X)[:, 1] if task == "clf" else model.predict(X), dtype=float).reshape(-1)
    if not np.all(np.isfinite(out)):
        raise NonFinitePrediction(f"{int((~np.isfinite(out)).sum())} non-finite prediction(s) of {len(out)}: a failed attempt (plan s8.6), never replaced by a value of 0")
    return out


def limix_fit(predictor, task, state=None, chunk=CHUNK, guard=None, shift=0):
    """fit_fn for the frozen suite, the A25 counterpart of executors.tfm_fit: fit(Xtr, ytr) -> predict(X) -> vector. `state` receives the resolved pipelines."""
    def fit(Xtr, ytr):
        m = LimiXTFM(predictor, task, chunk, guard, shift).fit(Xtr, ytr)
        if state is not None:
            state["n_estimators_resolved"] = m.n_estimators_
        return lambda X: limix_predict(m, X, task, guard)
    return fit


# ------------------------------------------------------------------------------------------------------------------ the real predictor (never built by a test)
def prepare_import(limix_root=None, extra_site=None):
    """Environment of the LimiX import (README): RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT, then the package on sys.path (appended, so no frozen module is shadowed)."""
    for k, v in DIST_ENV.items():
        os.environ[k] = v
    for p in (str(limix_root or LIMIX_ROOT), str(extra_site or EXTRA_SITE)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.append(p)


def install_triton_shim():
    """LimiX's model package imports triton unconditionally (model/v2_0/operators/rmsnorm/__init__.py:4-5 -> triton_rmsnorm.py:6, triton_qknorm.py:6) although
    only rmsnorm_impl='triton' ever calls it. Triton is not installed in prp4-p07 and flash-attn is absent (SDPA fallback, model/v2_0/layer.py:450). Installs an
    import-only stub (never called, because rmsnorm_impl is forced to 'torch' by force_torch_rmsnorm). Returns True when the stub was installed (plan s10.1)."""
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
    layer.py:1329 read it); the torch RMSNorm has the same state-dict keys as the Triton one. Returns the number of keys that were not 'torch' (plan s10.1)."""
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


def build_predictor(task, seed, device, ckpt_path=CKPT_PATH, deterministic=False, limix_root=None, mix_precision=True):
    """The real LimiX-2 predictor (400M parameters, loaded on the CPU, moved to `device` at the first forward). ONLY called by the driver, on the GPU, after the pins
    passed. Returns (predictor, meta) with the record fields seed, versions, arch_version, model sha256 (the pinned value, verified by check_checkpoint), config md5,
    and (plan s10.1) triton_shim, rmsnorm_impl and rmsnorm_keys_changed (the in-memory config patch; the checkpoint file is untouched)."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # gate N7: must exist before the first cuBLAS handle
    prepare_import(limix_root)
    import torch
    if str(device).startswith("cuda"):                                   # AM-19c: torch registers its lazy CUDA calls (_register_triton_kernels) at the first CUDA use and calls importlib.util.find_spec("triton"),
        torch.cuda.init()                                                # which raises ValueError when a stub without a spec is already in sys.modules; initialise CUDA first, install the stub after
    shim = install_triton_shim()
    from model.version import resolve_arch_version
    from inference.predictor import LimiXPredictor
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(resolve_arch_version(ckpt))
    rms_changed = force_torch_rmsnorm(ckpt["config"])
    pred = LimiXPredictor(device=torch.device(device), model_path=ckpt_path, inference_config=str(config_path(task, limix_root)), seed=int(seed),
                          deterministic=bool(deterministic), mix_precision=bool(mix_precision), ckpt=ckpt)
    del ckpt
    meta = limix_meta(task, seed, device, arch, deterministic, pred, limix_root)
    meta.update(triton_shim=bool(shim), rmsnorm_impl="torch", rmsnorm_keys_changed=int(rms_changed))
    return pred, meta


def limix_meta(task, seed, device, arch_version, deterministic=False, predictor=None, limix_root=None):
    import numpy as np
    from importlib import metadata

    def ver(n):
        try:
            return metadata.version(n)
        except metadata.PackageNotFoundError:
            return None
    return dict(seed=int(seed), device=str(device), arch_version=arch_version, model_sha256=CKPT_SHA256, model_bytes=CKPT_BYTES, task=task,
                config_file=CONFIG_FILES[task], config_md5=config_md5(task, limix_root), chunk=CHUNK, deterministic=bool(deterministic),
                n_pipelines=int(getattr(predictor, "n_estimators", -1) or -1), softmax_temperature=getattr(predictor, "softmax_temperature", None), mix_precision=getattr(predictor, "mix_precision", None),
                test_batch_mode=getattr(predictor, "test_batch_mode", None), test_batch_size=getattr(predictor, "test_batch_size", None), seed_predictor=getattr(predictor, "seed", None), predictor_module=(type(predictor).__module__ if predictor is not None else None),
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, torch=ver("torch"), limix=ver("limix"), kditransform=ver("kditransform"), nvtx=ver("nvtx")))


# ------------------------------------------------------------------------------------------------------------------ self-checks (plan s8.1: loss, determinism, chunk invariance)
def check_loss_against_a20(a25_loss, a20_loss):
    """(i) The outer-fold mean loss of A25 must be BELOW that of the constant arm A20 (frozen runs/C02-main rows). Not finite, or not strictly below, fails."""
    import numpy as np
    v, c = (None if a25_loss is None else float(a25_loss)), (None if a20_loss is None else float(a20_loss))
    ok = bool(v is not None and c is not None and np.isfinite(v) and np.isfinite(c) and v < c)
    return dict(loss_a25=v, loss_a20=c, passed=ok)


def check_determinism(p1, p2, floor_abs_p99, factor=DETERMINISM_FLOOR_FACTOR):
    """(ii) The same fitted model and grid input called twice: maximum absolute difference at most factor x floor_abs_p99."""
    import numpy as np
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    d = float(np.max(np.abs(p1 - p2))) if p1.shape == p2.shape and len(p1) else float("inf")
    tol = None if floor_abs_p99 is None else float(factor) * float(floor_abs_p99)
    return dict(max_abs_diff=d, tol_abs=tol, bit_equal=bool(p1.shape == p2.shape and np.array_equal(p1, p2)), passed=bool(tol is not None and np.isfinite(d) and d <= tol))


def check_chunk_invariance(p_small, p_ref, p_shift, abort_rel=D0_ABORT_REL, diag_rel=D0_DIAG_REL):
    """(iii) The same input predicted at chunk 128, chunk 512 and chunk 512 shifted by 37 rows. d0 = the maximum absolute difference of the predictions (each against the chunk-512
    prediction). Plan s9.1: LimiX-2's preprocessing is transductive over the query chunk, so a small difference is expected; `passed` is the gross-failure test d0 <= 0.10 x the range of the
    checked (chunk-512) predictions; `diag_passed` (0.01 of the range, the frozen STOP_RULE_D0_MAX_REL) is printed only. The registered estimand is the chunk-512 value whatever d0 is."""
    import numpy as np
    a, r, b = np.asarray(p_small, float), np.asarray(p_ref, float), np.asarray(p_shift, float)
    if not (a.shape == r.shape == b.shape) or not len(r):
        return dict(d0=float("inf"), prediction_range=None, tol_abs=None, passed=False, diag_passed=False, d_128=None, d_shift=None)
    rng = float(np.max(r) - np.min(r))
    d1, d2 = float(np.max(np.abs(a - r))), float(np.max(np.abs(b - r)))
    d0 = max(d1, d2)
    fin = bool(np.isfinite(d0))
    return dict(d0=d0, d_128=d1, d_shift=d2, prediction_range=rng, d0_share=(d0 / rng if rng > 0 else (0.0 if d0 == 0 else float("inf"))), tol_abs=abort_rel * rng, tol_share=abort_rel,
                diag_tol_abs=diag_rel * rng, diag_tol_share=diag_rel, passed=bool(fin and d0 <= abort_rel * rng), diag_passed=bool(fin and d0 <= diag_rel * rng))


def selfcheck_summary(loss_check, det_check, chunk_check):
    """Abort rule A1 (plan s8.1): failure of (i), (ii) or d0 above 0.01 of the range. Keys carry no violation-rate quantity."""
    passed = bool(loss_check.get("passed")) and bool(det_check.get("passed")) and bool(chunk_check.get("passed"))
    return dict(loss=loss_check, determinism=det_check, chunk=chunk_check, passed=passed, abort_rule_a1=not passed)


# ------------------------------------------------------------------------------------------------------------------ pins: licence, source tree, checkpoint
def source_files(limix_root=None):
    """The files hashed into limix_source.md5 (plan s8.12): inference/, model/, limix/, utils/ *.py, LICENSE.txt and the two default configs, sorted relative paths."""
    root = Path(limix_root or LIMIX_ROOT)
    out = []
    for d in ("inference", "model", "limix", "utils"):
        if (root / d).is_dir():
            out += [p.relative_to(root).as_posix() for p in (root / d).rglob("*.py") if "__pycache__" not in p.parts]
    for f in ["LICENSE.txt"] + [f"config/{c}" for c in CONFIG_FILES.values()]:
        if (root / f).is_file():
            out.append(f)
    return sorted(set(out))


def source_md5_lines(limix_root=None):
    root = Path(limix_root or LIMIX_ROOT)
    return [f"{md5_file(root / f)}  {f}" for f in source_files(limix_root)]


def write_source_md5(path=None, limix_root=None):
    lines = source_md5_lines(limix_root)
    Path(path or SOURCE_MD5_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def check_source_md5(path=None, limix_root=None):
    """Recompute and compare with limix_source.md5; returns the list of differences (empty = identical). A missing file counts as a difference."""
    p = Path(path or SOURCE_MD5_FILE)
    if not p.is_file():
        return [f"{p} missing"]
    want = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    got = source_md5_lines(limix_root)
    return sorted(set(want) ^ set(got))


def check_pins(pin=None, limix_root=None, ckpt_path=CKPT_PATH, stamp=None, source_md5=None, licence_path=LICENCE_PATH):
    """Everything the run is pinned to (plan s8.6, s8.12): checkpoint size and sha256 (hash cached in `stamp`), the two configs' md5 and the source tree md5 recorded in
    LIMIX2_PIN.json / limix_source.md5. Raises RuntimeError at the first difference; returns a summary dict."""
    pin = pin if pin is not None else json.loads(PIN_FILE.read_text(encoding="utf-8"))
    ck = check_checkpoint(ckpt_path, pin["file_bytes"], pin["sha256"], stamp)
    bad = [f"{t}: {config_md5(t, limix_root)} != {pin['config_md5'][t]}" for t in CONFIG_FILES if config_md5(t, limix_root) != pin["config_md5"][t]]
    if bad:
        raise RuntimeError("CONFIG MD5 MISMATCH: " + "; ".join(bad))
    diff = check_source_md5(source_md5, limix_root)
    if diff:
        raise RuntimeError("LIMIX SOURCE MD5 MISMATCH: " + "; ".join(diff[:6]))
    return dict(checkpoint=ck, config_md5=pin["config_md5"], source_md5_ok=True, licence_md5=pin.get("licence_md5"))


PIN_NOTES = ("plan s10.1: triton is not installed and model/v2_0 imports it unconditionally; am19_limix.install_triton_shim() installs an import-only stub and force_torch_rmsnorm() sets "
             "rmsnorm_impl='torch' in the in-memory checkpoint config (checkpoint file and sha256 untouched); per unit the run record carries triton_shim, rmsnorm_impl, rmsnorm_keys_changed. "
             "flash-attn is absent (SDPA fallback). LimiXPredictor creates the empty directory C:/mnt/public/lijiansheng0830cache (v2_0/predictor.py:478); no other file write by LimiX in this configuration.")


def build_pin(interpreter, pip_freeze, extra_freeze=None, limix_root=None, licence_path=LICENCE_PATH):
    """Content of LIMIX2_PIN.json (plan s8.9, s8.12)."""
    return dict(repo_id=HF_REPO, hf_commit=HF_COMMIT, file="LimiX-2.ckpt", file_path=CKPT_PATH, file_bytes=CKPT_BYTES, sha256=CKPT_SHA256,
                licence="StableAI LimiX Non-Commercial License v1.0 (Sept 2026); section 11: attribution 'Built with StableAI LimiX'", licence_path=licence_path, licence_md5=LICENCE_MD5,
                config_md5={t: config_md5(t, limix_root) for t in CONFIG_FILES}, limix_source_md5_file="limix_source.md5", interpreter=interpreter,
                pip_freeze=pip_freeze, extra_site=EXTRA_SITE, extra_site_freeze=extra_freeze or [], chunk=CHUNK, shift=SHIFT, not_redistributed=True, notes=PIN_NOTES)


# ------------------------------------------------------------------------------------------------------------------ stand-in predictor (wiring checks only)
class StubPredictor:
    """NOT a model of the study. A kNN stand-in with the LimiXPredictor.predict signature, used by the tests and by the driver's --stub-predictor wiring check. Classification
    returns an (n, 2) probability array. Results made with it are never reported (the driver refuses it for runs/C02-am19)."""
    n_estimators = 8

    def __init__(self, seed=0, noise=0.0):
        self.seed, self.noise, self.calls = int(seed), float(noise), 0

    def predict(self, x_train, y_train, x_test, task_type="Regression"):
        import numpy as np
        from sklearn.neighbors import KNeighborsRegressor
        self.calls += 1
        xt = np.nan_to_num(np.asarray(x_train, float))
        mu, sd = xt.mean(0), np.where(xt.std(0) == 0, 1, xt.std(0))
        m = KNeighborsRegressor(min(15, len(xt))).fit((xt - mu) / sd, np.asarray(y_train, float))
        p = m.predict((np.nan_to_num(np.asarray(x_test, float)) - mu) / sd)
        if task_type == "Classification":
            p = np.clip(p, 0.02, 0.98)
            return np.stack([1 - p, p], 1)
        return p

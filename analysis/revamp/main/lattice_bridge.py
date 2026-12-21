"""Arm A11b: calibrated lattice (pytorch-lattice 0.2.0) behind a persistent worker subprocess (AM-03, owner approval OI-035).

pytorch-lattice 0.2.0 needs a CPU torch for Python 3.12, so it lives in its own venv (LATTICE_PY, default C:/Users/Shlok/envs/prp4-lattice312). The
worker (lattice_worker.py) is started lazily, kept for the whole process, and killed at exit (atexit), on timeout, and when the parent's pipe closes.
Only numpy arrays (as .npy byte strings) and plain scalars cross the pipe; the pipe is a private local channel between this process and its own child.

Interface copied from models.fit_lipschitz: fit_lattice(task, Xtr, ytr, mono, cfg=None, cat=None) -> predict(X) (probability for 'clf', value for
'reg'); lattice_space(K) mirrors models.nets_space(K) (slot 0 = author defaults, then K-1 Sobol draws, seed 0, same four dimensions).
Mapping of the plan's search dimensions to pytorch-lattice 0.2.0 (see the S18 report for source lines):
  lr          -> Adam learning rate (author default 1e-3, Classifier.fit)
  wd          -> Adam weight_decay (author default: none)
  width       -> num_keypoints of every NumericalCalibrator (FeatureConfig default 5; draws 5/10/20)
  depth       -> number of stages of the composition: 2 = calibrators then lattice (author default, no output calibrator),
                 3 = additionally an output calibrator (output_calibration_num_keypoints = 10)
  lattice_size per feature stays 2 (author default): the kernel has lattice_size**d entries, so 3 is infeasible for d > 14 and 2 costs minutes per fit beyond d = 20.
Training (author defaults of Classifier.fit): epochs 50, batch 64, Adam; deviations: shuffle with a seeded generator, regression targets min-max
scaled to [0, 1] (the lattice kernel starts in [0, 1]) with MSE, classification BCE-with-logits (as Classifier). Interpolation SIMPLEX (the
Classifier default; HYPERCUBE is exponential in d). Median imputation fit on the training rows (plan s185); columns constant in training are dropped."""
import atexit
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import weakref
from io import BytesIO

import numpy as np

LATTICE_PY = os.environ.get("C02_LATTICE_PY", "C:/Users/Shlok/envs/prp4-lattice312/Scripts/python.exe")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lattice_worker.py")
MAX_FEATURES = 20                    # kernel 2**d doubles; measured fit time ~16x per +4 features (d=20: 27 s, d=24: 470 s at n=3000); wider = named limitation
FIT_TIMEOUT_S = float(os.environ.get("C02_LATTICE_FIT_TIMEOUT", "1800"))
PRED_TIMEOUT_S = 300.0
THREADS = int(os.environ.get("C02_LATTICE_THREADS", "4"))
# seed: models.S.seed (0 unless the unit sets it), as for the sibling nets

DEFAULTS = dict(lr=1e-3, wd=0.0, num_keypoints=5, depth=2, epochs=50, batch_size=64)


class LatticeError(RuntimeError):
    """The worker reported an error, died or timed out."""


class LatticeTooWide(RuntimeError):
    """More features than a single calibrated lattice can hold (2**d kernel); the plan's A11b has no ensemble variant."""


def _enc(a):
    bio = BytesIO()
    np.save(bio, np.ascontiguousarray(a), allow_pickle=False)
    return bio.getvalue()


def _dec(b):
    return np.load(BytesIO(b), allow_pickle=False)


class _Worker:
    def __init__(self):
        self.proc = None
        self.q = None
        self.lock = threading.Lock()
        self.err = None

    def _start(self):
        if not os.path.exists(LATTICE_PY):
            raise LatticeError(f"lattice venv python not found: {LATTICE_PY}")
        import tempfile
        self.err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([LATTICE_PY, "-I", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, bufsize=-1,
                                     env={**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS)})
        self.q = queue.Queue()
        threading.Thread(target=self._reader, args=(self.proc, self.q), daemon=True).start()

    @staticmethod
    def _reader(proc, q):
        out = proc.stdout
        try:
            while True:
                h = out.read(8)
                if len(h) < 8:
                    break
                n = struct.unpack(">Q", h)[0]
                buf = b""
                while len(buf) < n:
                    c = out.read(n - len(buf))
                    if not c:
                        q.put(None)
                        return
                    buf += c
                q.put(pickle.loads(buf))   # trusted: written by our own worker process
        except Exception:  # noqa: BLE001
            pass
        q.put(None)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def kill(self):
        p, self.proc = self.proc, None
        if p is not None:
            # a venv python.exe on Windows is a launcher that starts the real interpreter as a child: kill the whole tree
            try:
                import psutil
                for ch in psutil.Process(p.pid).children(recursive=True):
                    try:
                        ch.kill()
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
            try:
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass
            for f in (p.stdin, p.stdout):
                try:
                    f.close()
                except Exception:  # noqa: BLE001
                    pass

    def stderr_tail(self):
        try:
            self.err.seek(0)
            return self.err.read()[-600:].decode("utf8", "replace")
        except Exception:  # noqa: BLE001
            return ""

    def call(self, req, timeout):
        with self.lock:
            if not self.alive():
                self.kill()
                self._start()
            b = pickle.dumps(req, protocol=4)
            try:
                self.proc.stdin.write(struct.pack(">Q", len(b)) + b)
                self.proc.stdin.flush()
            except Exception as e:  # noqa: BLE001
                tail = self.stderr_tail()
                self.kill()
                raise LatticeError(f"worker pipe broken: {e!r} {tail}")
            try:
                r = self.q.get(timeout=timeout)
            except queue.Empty:
                self.kill()
                raise LatticeError(f"worker timeout after {timeout:.0f} s (killed)")
            if r is None:
                tail = self.stderr_tail()
                self.kill()
                raise LatticeError(f"worker died: {tail}")
            if not r.get("ok"):
                raise LatticeError(r.get("error", "unknown worker error"))
            return r


_W = _Worker()
atexit.register(_W.kill)


def worker_pid():
    return _W.proc.pid if _W.alive() else None


def worker_pids():
    """PID of the launcher plus every descendant (the real interpreter), for the cleanup tests."""
    if not _W.alive():
        return []
    import psutil
    return [_W.proc.pid] + [c.pid for c in psutil.Process(_W.proc.pid).children(recursive=True)]


def shutdown():
    """Kill the worker now (tests, end of a run). A later call starts a fresh one."""
    _W.kill()


def ping():
    return _W.call(dict(op="ping"), 120)


def _free(mid):
    try:
        if _W.alive():
            _W.call(dict(op="free", id=mid), 30)
    except Exception:  # noqa: BLE001
        pass


def resolve_cfg(cfg):
    """Author defaults overridden by the search config (keys lr, wd, width, depth as in models.nets_space, or num_keypoints / depth directly)."""
    c = dict(DEFAULTS)
    cfg = dict(cfg or {})
    for k in ("lr", "wd", "epochs", "batch_size", "num_keypoints", "depth"):
        if k in cfg:
            c[k] = cfg[k]
    c["output_keypoints"] = 10 if int(c["depth"]) >= 3 else None
    return c


def _epochs(default):
    import models as M
    return 3 if M.S.fast else default


def effective_features(X):
    """Number of columns that are non-constant (after dropping non-finite values): the d of the lattice's 2**d kernel."""
    X = np.asarray(X, float)
    return int(sum(len(np.unique(X[:, j][np.isfinite(X[:, j])])) > 1 for j in range(X.shape[1])))


def fit_lattice(task, Xtr, ytr, mono, cfg=None, cat=None, epochs=None, model="lattice"):
    """A11b: calibrated lattice fitted in the worker; returns pred(X) -> probabilities ('clf') or values ('reg'). mono: +1 / -1 / 0 per column
    (or '+', '-'); cat: optional bool mask of categorical columns (treated as categorical calibrators, unconstrained). Raises LatticeTooWide when the
    number of non-constant columns exceeds MAX_FEATURES."""
    import models as M
    Xtr = np.asarray(Xtr, float)
    ytr = np.asarray(ytr, float)
    nconst = effective_features(Xtr)
    if model == "lattice" and nconst > MAX_FEATURES:
        raise LatticeTooWide(f"{nconst} non-constant features > {MAX_FEATURES}: a single calibrated lattice has 2**d parameters")
    c = resolve_cfg(cfg)
    c["epochs"] = int(epochs) if epochs is not None else _epochs(c["epochs"])
    M.guard()
    r = _W.call(dict(op="fit", task=task, X=_enc(Xtr), y=_enc(ytr), mono=_enc(np.asarray([_s(s) for s in mono], dtype=np.int8)),
                     cat=None if cat is None else _enc(np.asarray(cat, bool)), cfg=c, model=model, seed=int(M.S.seed), threads=THREADS, max_kernel=2 ** MAX_FEATURES),
                FIT_TIMEOUT_S)
    mid = int(r["id"])

    def pred(X):
        M.guard()
        o = _W.call(dict(op="predict", id=mid, X=_enc(np.asarray(X, float))), PRED_TIMEOUT_S)
        return _dec(o["y"]).astype(float)
    pred.n_features_used = int(r["n_features_used"])
    pred.cfg = c
    weakref.finalize(pred, _free, mid)
    return pred


def fit_calibrated_linear(task, Xtr, ytr, mono, cfg=None, cat=None, epochs=None):
    """A11e (exploratory, descriptive): pytorch-lattice 0.2.0 CalibratedLinear (per-feature monotone piecewise-linear calibrators, then a linear layer
    with sign-constrained coefficients, optional output calibrator). Same protocol, defaults, imputation and training as fit_lattice; no feature cap
    because the model has no 2**d kernel. Never pooled with A11b."""
    return fit_lattice(task, Xtr, ytr, mono, cfg, cat, epochs, model="linear")


def _s(s):
    if s in (0, None, "0", ""):
        return 0
    return 1 if s in (1, "+", "increasing", True) else -1


def lattice_space(K):
    """Author defaults (slot 0 = {}) plus K-1 scrambled-Sobol draws, seed 0, over learning rate (log), width (num_keypoints 5/10/20), depth (2 or 3
    stages) and weight decay (log); same unit-cube points and bounds as models.nets_space."""
    import models as M
    return M.sobol_cfgs(K, lambda u: dict(lr=M._lu(u[0], 1e-3, 1e-2), num_keypoints=[5, 10, 20][min(2, int(u[1] * 3))], depth=[2, 3][int(u[2] > 0.5)],
                                          wd=M._lu(u[3], 1e-6, 1e-2)), 4)


def linear_space(K):
    """A11e search space: the same K configurations as lattice_space (defaults, then Sobol seed 0 over lr (log), num_keypoints = width, depth 2/3 =
    output calibrator no/yes, weight decay (log))."""
    return lattice_space(K)

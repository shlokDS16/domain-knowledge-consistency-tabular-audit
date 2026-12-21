"""Worker for arm A11b (calibrated lattice, pytorch-lattice 0.2.0). Runs ONLY inside the Python 3.12 venv prp4-lattice312 (CPU torch 2.5.1), started
by lattice_bridge.py; it never imports anything from this project. Protocol on stdin/stdout: frames of [8-byte big-endian length][pickle (protocol 4) of
a dict of str/int/float/list/bytes]; every numpy array travels as an .npy byte string (np.save, allow_pickle=False), so the numpy versions of the
two interpreters need not match (main venv: numpy 2.4.2 / Python 3.14; this venv: numpy 1.26.4 / Python 3.12). Ops: ping, fit (model 'lattice' = A11b CalibratedLattice, 'linear' = A11e CalibratedLinear), predict, free, exit.
stdout is reserved for frames (library prints go to stderr). The worker exits when stdin reaches EOF (parent gone). AM-03, plan s2 A11b."""
import io
import os
import pickle
import struct
import sys

_OUT = sys.stdout.buffer
_IN = sys.stdin.buffer
sys.stdout = sys.stderr        # tqdm / print noise must not corrupt the frame stream

MISSING = -123456789           # pytorch_lattice.classifier.MISSING_INPUT_VALUE
MODELS = {}
_NEXT = [1]


def read_frame():
    h = _IN.read(8)
    if len(h) < 8:
        return None
    n = struct.unpack(">Q", h)[0]
    buf = b""
    while len(buf) < n:
        c = _IN.read(n - len(buf))
        if not c:
            return None
        buf += c
    return pickle.loads(buf)


def write_frame(obj):
    b = pickle.dumps(obj, protocol=4)
    _OUT.write(struct.pack(">Q", len(b)) + b)
    _OUT.flush()


def enc(a):
    import numpy as np
    bio = io.BytesIO()
    np.save(bio, np.ascontiguousarray(a), allow_pickle=False)
    return bio.getvalue()


def dec(b):
    import numpy as np
    return np.load(io.BytesIO(b), allow_pickle=False)


class Fitted:
    pass


def _build_inputs(m, X):
    """Median-impute (training medians), drop the columns that were constant in training, map categorical columns to the training-category index
    (an unseen category becomes MISSING, which the categorical calibrator maps to a learned value)."""
    import numpy as np
    X = np.array(X, dtype=float, copy=True)[:, m.keep]
    bad = ~np.isfinite(X)
    if bad.any():
        X = np.where(bad, m.med[None, :], X)
    for j, cats in m.cats.items():
        col = X[:, j]
        out = np.full(len(col), float(MISSING))
        for k, c in enumerate(cats):
            out[col == c] = k
        X[:, j] = out
    return X


def _sign(s):
    if s in (0, None, "0"):
        return 0
    return 1 if s in (1, "+", "increasing") else -1


def op_fit(r):
    import numpy as np
    import torch
    from pytorch_lattice.enums import Interpolation, InputKeypointsInit, LatticeInit, Monotonicity
    from pytorch_lattice.models import CalibratedLattice, CalibratedLinear
    from pytorch_lattice.models.features import CategoricalFeature, NumericalFeature

    torch.set_num_threads(int(r.get("threads", 4)))
    seed = int(r.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, y = dec(r["X"]).astype(float), dec(r["y"]).astype(float)
    task = r["task"]
    p = X.shape[1]
    mono = [_sign(s) for s in dec(r["mono"]).tolist()] if r.get("mono") is not None else [0] * p
    cat = dec(r["cat"]).astype(bool) if r.get("cat") is not None else np.zeros(p, bool)
    c = r["cfg"]
    m = Fitted()
    m.task = task
    Xn = np.where(np.isfinite(X), X, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(Xn, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xi = np.where(np.isnan(Xn), med[None, :], Xn)
    m.keep = np.array([len(np.unique(Xi[:, j])) > 1 for j in range(p)])
    if not m.keep.any():
        raise ValueError("no non-constant feature")
    m.med = med[m.keep]
    cat_k = cat[m.keep]
    mono_k = [s for s, k in zip(mono, m.keep) if k]
    Xk = Xi[:, m.keep]
    d = int(m.keep.sum())
    m.cats = {j: sorted(np.unique(Xk[:, j]).tolist()) for j in range(d) if cat_k[j]}
    kind = r.get("model", "lattice")
    if kind == "lattice" and 2 ** d > int(r.get("max_kernel", 2 ** 24)):
        raise ValueError(f"lattice kernel 2^{d} exceeds the cap")
    Z = _build_inputs(m, X)
    feats = []
    for j in range(d):
        name = f"f{j}"
        if j in m.cats:
            feats.append(CategoricalFeature(feature_name=name, categories=list(range(len(m.cats[j]))), missing_input_value=MISSING, lattice_size=2))
        else:
            mo = {1: Monotonicity.INCREASING, -1: Monotonicity.DECREASING}.get(mono_k[j])
            feats.append(NumericalFeature(feature_name=name, data=Z[:, j], num_keypoints=int(c["num_keypoints"]), monotonicity=mo,
                                          input_keypoints_init=InputKeypointsInit.QUANTILES, missing_input_value=None, lattice_size=2))
    okp = c.get("output_keypoints")
    okp = None if okp in (None, 0) else int(okp)
    if kind == "linear":      # A11e: CalibratedLinear(features, output_min, output_max, use_bias, output_calibration_num_keypoints)
        net = CalibratedLinear(feats, None, None, True, okp)
    else:
        net = CalibratedLattice(feats, True, None, None, LatticeInit.LINEAR, Interpolation.SIMPLEX, okp)
    if task == "clf":
        ya, yb = 0.0, 1.0
        tgt = y
    else:
        ya, yb = float(y.min()), float(y.max())
        if yb == ya:
            yb = ya + 1.0
        tgt = (y - ya) / (yb - ya)
    T = torch.tensor(tgt, dtype=torch.double)[:, None]
    D = torch.tensor(Z, dtype=torch.double)
    opt = torch.optim.Adam(net.parameters(recurse=True), lr=float(c["lr"]), weight_decay=float(c["wd"]))
    lf = torch.nn.BCEWithLogitsLoss() if task == "clf" else torch.nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    bs = int(c.get("batch_size", 64))
    net.train()
    for _ in range(int(c["epochs"])):
        perm = torch.randperm(len(D), generator=g)
        for i in range(0, len(D), bs):
            ix = perm[i:i + bs]
            opt.zero_grad()
            lf(net(D[ix]), T[ix]).backward()
            opt.step()
            net.apply_constraints()
    net.eval()
    m.net, m.ya, m.yb = net, ya, yb
    mid = _NEXT[0]
    _NEXT[0] += 1
    MODELS[mid] = m
    return dict(ok=True, id=mid, n_features_used=d, kernel_size=(2 ** d if kind == "lattice" else 0))


def op_predict(r):
    import numpy as np
    import torch
    m = MODELS[int(r["id"])]
    Z = _build_inputs(m, dec(r["X"]).astype(float))
    with torch.no_grad():
        o = m.net(torch.tensor(Z, dtype=torch.double)).numpy().reshape(-1).astype(float)
    if m.task == "clf":
        o = 1.0 / (1.0 + np.exp(-o))
    else:
        o = o * (m.yb - m.ya) + m.ya
    return dict(ok=True, y=enc(o))


def main():
    while True:
        r = read_frame()
        if r is None:
            return
        op = r.get("op")
        try:
            if op == "ping":
                import importlib.metadata as im
                import torch
                out = dict(ok=True, torch=torch.__version__, lattice=im.version("pytorch-lattice"), pid=os.getpid(), py=sys.version.split()[0])
            elif op == "fit":
                out = op_fit(r)
            elif op == "predict":
                out = op_predict(r)
            elif op == "free":
                MODELS.pop(int(r["id"]), None)
                out = dict(ok=True)
            elif op == "exit":
                write_frame(dict(ok=True))
                return
            else:
                out = dict(ok=False, error=f"unknown op {op}")
        except Exception as e:  # noqa: BLE001
            out = dict(ok=False, error=repr(e)[:500])
        write_frame(out)


if __name__ == "__main__":
    main()

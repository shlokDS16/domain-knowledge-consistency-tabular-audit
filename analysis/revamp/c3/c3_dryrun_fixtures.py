"""Deterministic dry-run fixtures for analyze_c3.py (CONF_PLAN_v4.md Section 7, dry run; test TA20). Synthetic tables only.

A1 curves: run_c3.run_table_fixture with models.StubTFM (kNN stand-in, never a study model). A13 curves: the same with a 7-neighbour
StubTFM variant. W3 rule fields and losses, and the A2 outer predictions, are synthetic draws from a seeded RandomState. Nothing here is a
result; the output only proves the analysis pipeline end to end.

Run: python -I analysis/revamp/c3/analyze_c3.py dry-run --make-fixtures
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402
import run_c3 as R  # noqa: E402

TABLES = [(9001 + i, "clf" if i % 3 else "reg") for i in range(12)]
T_RSTAR = 1_800_000_000


def _stub13():
    import models as M

    class Stub13(M.StubTFM):
        def fit(self, X, y):
            from sklearn.neighbors import KNeighborsRegressor
            self.sc_ = (X.mean(0), np.where(X.std(0) == 0, 1, X.std(0)))
            self.m_ = KNeighborsRegressor(min(7, len(X))).fit((X - self.sc_[0]) / self.sc_[1], y)
            return self
    return Stub13


def _csv(rows, cols) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue().encode("utf-8")


def make_fixtures(root: Path) -> None:
    import c3_draw as D
    import executors as EX
    import models as M
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    c3 = root / C.C3_DIR
    run = root / "runs" / "C3-main"
    c3.mkdir(parents=True)
    run.mkdir(parents=True)
    rs = np.random.RandomState(20261210)
    sign_rows, frames = [], []
    for did, task in TABLES:
        for idx, (name, s) in enumerate((("x0", "+"), ("x1", "-"), ("x4", "+"), ("x2", "+"))):
            if name == "x2" and did % 2:
                continue
            sign_rows.append(dict(id=did, name=f"fx{did}", task=task, pos_label="1" if task == "clf" else "", feature_index=idx, feature=name,
                                  sign=s, class_v1="D" if idx % 2 == 0 else "B", class_v2="D", cut="", k_pass=len(TABLES)))
        frames.append(dict(id=did, name=f"fx{did}", task=task, n_instances=150, n_eligible=5))
    (c3 / "C3_SIGNS.csv").write_bytes(_csv(sign_rows, ("id", "name", "task", "pos_label", "feature_index", "feature", "sign", "class_v1",
                                                       "class_v2", "cut", "k_pass")))
    (c3 / "C3_FRAMES.csv").write_bytes(_csv(frames, ("id", "name", "task", "n_instances", "n_eligible")))
    (c3 / "C3_SIGN_SUMMARY.json").write_bytes(R.canon(dict(K_pass=len(TABLES), n_tables=len(TABLES), validators={}, rejections={})))
    d_a = D.write_manifest(["research/revamp/c3/C3_SIGNS.csv", "research/revamp/c3/C3_FRAMES.csv"], root, C.MANIFEST_A)
    d_b = D.write_manifest([C.MANIFEST_A, "research/revamp/c3/C3_SIGN_SUMMARY.json"], root, C.MANIFEST_B)
    ids = [d for d, _ in TABLES]
    (c3 / "C3_RECEIPTS_A.json").write_bytes(R.canon(dict(digest=d_a, records=[], T_A=T_RSTAR - 2 * 86400)))
    (c3 / "C3_RECEIPTS_B.json").write_bytes(R.canon(dict(digest=d_b, records=[], T_B=T_RSTAR - 86400, R_star=123456, R_star_time=T_RSTAR)))
    (c3 / "C3_DRAW_LOG.json").write_bytes(R.canon(dict(run_set=ids, R_star=123456, R_star_time=T_RSTAR, round_used=123456,
                                                         round_used_time=T_RSTAR, fallback=False, k_pass=len(TABLES), T_B=T_RSTAR - 86400)))
    ots = dict(A=dict(verified=True, block_height=1, block_hash="00" * 32, block_time=T_RSTAR - 3 * 86400),
               B=dict(verified=True, block_height=2, block_hash="00" * 32, block_time=T_RSTAR - 10_000))
    (c3 / "C3_OTS_RECORD.md").write_text("# fixture\n\n```json\n" + json.dumps(ots, sort_keys=True) + "\n```\n", encoding="utf-8")
    s13 = _stub13()
    complete = {}
    for did, task in TABLES:
        tb = R.fixture_table(did, task)
        rec = R.load_only(did, tb, sign_rows, run)
        feats = [dict(name=f["name"], column=f["column"], index=f["index"], sign=f["sign"], cls=f["class"], cut=f["cut"])
                 for f in rec["features"]]
        R.run_table_fixture(did, tb, feats, run, M.StubTFM)
        R.run_table_fixture(did, tb, feats, run, s13, prefix="A13_")
        (run / "floors").mkdir(exist_ok=True)
        (run / "floors" / f"{did}.json").write_bytes(R.canon(dict(floor_abs_p99=1e-6)))
        folds = EX.make_folds(task, tb["y"], tb["X"], 0)
        w3, preds = [], {}
        for k, (tr, te) in enumerate(folds):
            base = 0.30 + 0.2 * rs.rand()
            losses = dict(A2=base * (1 + 0.01 * rs.randn()), A4=base * (1 + 0.03 * rs.rand()), A6=base * (1 + 0.03 * rs.rand()),
                          A17=base * (1 + 0.03 * rs.rand()))
            g = min(("A4", "A6", "A17"), key=lambda a: losses[a] + 0.01 * rs.randn())
            r_choice = "A2" if rs.rand() < 0.7 else g
            w3.append(dict(fold=k, task=task, outer_n=int(len(te)), outer_losses=losses, rule=dict(R=r_choice, G=g),
                           oracle="A2" if losses["A2"] <= losses[g] else g))
            m = M.StubTFM(task, 2, 0).fit(tb["X"][tr], tb["y"][tr])
            a1 = m.predict_proba(tb["X"][te])[:, 1] if task == "clf" else m.predict(tb["X"][te])
            a2 = a1 + 0.01 * rs.randn(len(te))
            if task == "clf":
                a2 = np.clip(a2, 0.02, 0.98)
            preds.update({f"k{k}_A1": a1, f"k{k}_A2": a2, f"k{k}_y": tb["y"][te], f"k{k}_ytrain": tb["y"][tr]})
        (run / "sealed" / str(did) / "w3.json").write_bytes(R.canon(dict(folds=w3)))
        R.write_npz(run / "sealed" / str(did) / "w3_outer_preds.npz", preds)
        complete[str(did)] = dict(status="complete")
    shutil.rmtree(run / "ckpt")
    (run / "COMPLETE.json").write_bytes(R.canon(dict(tables=complete)))
    with open(run / "progress.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for did in ids:
            for ev in ("start", "end"):
                f.write(json.dumps(dict(table=str(did), event=ev, code_state="A"), sort_keys=True, separators=(",", ":")) + "\n")
        f.write(json.dumps(dict(table=str(ids[2]), event="end", code_state="AM1"), sort_keys=True, separators=(",", ":")) + "\n")
    _seal(root, run)


def _seal(root: Path, run: Path) -> None:
    """List every file under sealed/ and floors/ in the run's SEALED.sha256 through c3_seal.write_sealed (same bytes), so that the fixture
    passes c3_seal.sealed_state; any listing or access log left by the fixture builders is dropped first."""
    import c3_seal as S
    for n in ("SEALED.sha256", "SEALED_ACCESS.jsonl"):
        (run / n).unlink(missing_ok=True)
    old = S.ROOT
    S.ROOT = Path(root)
    try:
        for q in sorted(run.rglob("*")):
            if q.is_file() and q.relative_to(run).parts[0] in ("sealed", "floors"):
                S.write_sealed(q.relative_to(root).as_posix(), q.read_bytes())
    finally:
        S.ROOT = old

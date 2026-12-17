"""C-3 confirmatory analysis (CONF_PLAN_v4.md 6.4 to 6.9 and Section 10.4, with the statistician's fixes S1 to S6 of
research/revamp/audits/STAT_SIGNOFF_C3_v4.md). No network.

Subcommands
  analyze   (default) preflight, then the per-table values from the sealed W1, W3, W4 files, the six tests, the graphical Holm procedure
            (Bretz et al. 2009, Algorithm 1), the classes of 6.6, the joint rows of 6.7, the estimation block of 6.8 and the decider routes
            of Section 3. Writes <run>/analysis.json (canonical) and <run>/analysis.log.
  scan-text the R3, R20 and R2 checks of Section 8 on a directory of .tex files (needs no outcome).
  dry-run   builds the deterministic StubTFM dry-run fixtures (tests/fixtures/dryrun) with --make-fixtures, then runs `analyze` on them and
            writes runs/C3-dryrun/dryrun_output.json.

Frozen imports (never copied or edited): stats_exact (signed_rank_exact, hl_interval, family_attainable, brute_force_p), endpoints
(curve_vpr, dedup_rows, loss), am15_flips (flip_counts, threshold_pair), repairs.grid_pava_readoff, analyze_am15_rule (_series_for_unit,
estimate).

Sealed-file layout read here (what run_c3.py must write; Section 10.5):
  sealed/<id>/w1_curves.npz   f{j}_k{k}_x, f{j}_k{k}_F (rows x grid), f{j}_k{k}_own (int, index into the row of x; -1 = missing own value),
                              f{j}_k{k}_y (probe labels; binary: 1 = the frame's positive label), k{k}_ytrain (training labels of fold k),
                              optional A3_f{j}_k{k}_x / _F (LightGBM A3 curves, S4); j = position in features/<id>.json.
  sealed/<id>/w4_curves.npz   the same f{j}_k{k}_x / _F / _own keys for A13.
  sealed/<id>/w3.json         {"folds": [{fold, task, outer_n, outer_losses: {A2, A4, A6, A17, ...}, rule: {R, G}, ...}] } (AM-15B layout).
  sealed/<id>/w3_outer_preds.npz  k{k}_A1, k{k}_A2, k{k}_y, k{k}_ytrain.
  features/<id>.json          {"id", "task", "features": [{"name", "column", "sign", "index", "class", "cut"}]}.
  floors/<id>.json            {"floor_abs_p99": ...}.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import io
import itertools
import json
import math
import re
import shutil
import sys
import tempfile
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FROZEN = ROOT / "analysis" / "revamp" / "main"
STAGING = ROOT / "research" / "revamp" / "design" / "am15_staging"
for _p in (str(HERE), str(FROZEN), str(STAGING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c3_constants as C  # noqa: E402
import c3_seal as S  # noqa: E402
import stats_exact as SE  # noqa: E402
import endpoints as EP  # noqa: E402
import repairs as RP  # noqa: E402
import am15_flips as F  # noqa: E402
import analyze_am15_rule as AR  # noqa: E402

E1_TOL = 1e-3
MIN_PAIRS = 5
FIXTURES = HERE / "tests" / "fixtures" / "dryrun"
NE, SUP, REF, INC = "NOT EVALUABLE", "SUPPORT", "REFUTE", "INCONCLUSIVE"
B1, B2, NS2 = "BELOW 1 %", "BELOW 2 %", "NOT SHOWN BELOW 2 %"
NT, NA, BEATS, NSB = "NOT TESTED", "NOT ATTAINABLE", "BEATS BOTH FIXED ACTIONS", "NOT SHOWN TO BEAT BOTH FIXED ACTIONS"
EST_ONLY = "ESTIMATION ONLY"
PRIMARY = {"H1": ("vpr_a1", C.VPR_ANCHOR), "H2": ("vpr_a13", C.VPR_ANCHOR), "H3": ("dfr", C.SEPI_DFR)}


class Refusal(SystemExit):
    pass


_LOG: list[str] = []


def log(line: str) -> None:
    _LOG.append(f"{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {line}")


def refuse(code: int, msg: str, log_path: Path | None = None):
    line = f"REFUSE exit={code}: {msg}"
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
    print(line, file=sys.stderr)
    raise Refusal(code)


def clean(o):
    """JSON-safe: numpy to Python, non-finite floats to None, tuples to lists, sets to sorted lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (set, frozenset)):
        return sorted(clean(v) for v in o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def canon(obj) -> bytes:
    return (json.dumps(clean(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def md5_file(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _fenced_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    m = re.search(r"```json\s*\n(.*?)\n```", path.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1)) if m else None


# ------------------------------------------------------------------------------------------------ preflight (10.4)
def freeze_md5_ok(rel: str, root: Path = ROOT) -> tuple[bool, str, str | None]:
    """Current md5 of <rel> equals its latest entry in the C02 freeze lists (base, then amendments in name order)."""
    dec = root / "research" / "revamp" / "decisions"
    lists = [dec / "C02_FREEZE.md5"] + sorted(dec.glob("C02_FREEZE_*.md5"))
    last = None
    for p in lists:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                d, r = line.split("  ", 1)
                if r == rel:
                    last = d
    now = md5_file(root / rel) if (root / rel).is_file() else "MISSING"
    return (last is not None and now == last), now, last


WHO = "analyze_c3"
OPENED_PURPOSES = ("identity", "analysis")          # 12.5 M2: an identity or analysis read counts as opening an outcome
ANALYSIS_CODE = ("analysis/revamp/c3/analyze_c3.py", "analysis/revamp/c3/tests/")


@contextlib.contextmanager
def seal_root(root):
    """c3_seal resolves every sealed path against its module attribute ROOT; point it at the project root of this run (tests: a fixture copy)."""
    old = S.ROOT
    S.ROOT = Path(root)
    try:
        yield
    finally:
        S.ROOT = old


def _jsonl(p: Path) -> list[dict]:
    out = []
    if p.is_file():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    continue
    return out


def _utc(s):
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def _complete_utc(cp: Path, js: dict) -> str:
    """UTC of COMPLETE.json: its own `utc` field if it has one, else the file's modification time (same format as the access log)."""
    if js.get("utc"):
        return str(js["utc"])
    return dt.datetime.fromtimestamp(cp.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def code_states(progress: Path) -> dict:
    """code_state per table from progress.jsonl (records carry table, event, code_state): the sorted set of the states of the table's units."""
    out: dict[str, set] = {}
    for r in _jsonl(progress):
        if r.get("table") is not None and r.get("code_state") is not None:
            out.setdefault(str(r["table"]), set()).add(str(r["code_state"]))
    return {k: sorted(v) for k, v in sorted(out.items())}


def preflight(args) -> dict:
    """10.4 FINAL. Exit 2 on any failure, before any sealed outcome file is opened.
    - both stage manifests re-hash through c3_draw.accept_rehash (R-C2: an accepted amended run-code hash sets amended_run_code and
      run_code_amendments, not commitment_void); a mismatch that is not accepted exits 2 unless C3_VOID_LOG.jsonl records it, which sets
      commitment_void; any void-log entry is a recorded change and sets commitment_void;
    - a void-log entry of kind analysis_after_outcomes sets analysis_exploratory (and commitment_void); so does an entry that changes
      analyze_c3.py or a file under analysis/revamp/c3/tests/ later than COMPLETE.json or than the first identity or analysis read in
      SEALED_ACCESS.jsonl, whichever is earlier, read or not (F4, 6.9 item 2; 12.5 M2);
    - c3_seal.sealed_state: a sealed file that does not re-hash (missing, changed, unlisted) exits 2; every access entry before COMPLETE.json
      other than resume, identity and retire goes to sealed_access_warnings;
    - COMPLETE.json lists every table of the run set as complete, breached or dropped;
    - C3_OTS_RECORD.md (fenced json with an entry per stage, keys A and B) must exist for both stages, else exit 2 unless --unattested: a
      failed or missing stage-A verification sets stageA_not_externally_attested; a failed or missing stage-B verification, or a stage-B block
      time less than OTS_MARGIN_S before the time of the round used, sets stageB_not_externally_attested;
    - the md5 of analysis/revamp/main/constants.py equals its freeze entry."""
    import c3_draw as D
    root, c3, run = Path(args.root), Path(args.root) / args.c3_dir, Path(args.root) / args.run_dir
    run_rel = Path(args.run_dir).as_posix()
    lp = run / "analysis.log"
    unattested = bool(getattr(args, "unattested", False))
    void_rel = f"{args.c3_dir}/C3_VOID_LOG.jsonl"
    mans = {st: c3 / Path(C.MANIFESTS[st]).name for st in "AB"}
    commitment_void, used = False, set()
    for st in "AB":
        if not mans[st].is_file():
            refuse(2, f"stage {st} manifest missing", lp)
        res = D.accept_rehash(f"{args.c3_dir}/{mans[st].name}", f"{args.c3_dir}/C3_AMENDMENTS.jsonl", C.LEDGER, root=root, receipts_dir=c3)
        for m in res["mismatches"]:
            if not D.void_recorded(m["path"], void_rel, root):
                refuse(2, f"stage {st}: {m['path']} does not re-hash ({m['reason']}) and is not recorded in C3_VOID_LOG.jsonl", lp)
            commitment_void = True
        used.update(res["run_code_amendments"])
    voids = _jsonl(root / void_rel)
    commitment_void = commitment_void or bool(voids)
    exploratory = any(v.get("kind") == "analysis_after_outcomes" for v in voids)
    if (root / C.LEDGER).is_file():
        late = [c for c in D.ledger_chain_check(root / C.LEDGER) if c["late_insert"]]
    else:
        late = []
    for p in ("C3_DRAW_LOG.json", "C3_RECEIPTS_B.json"):
        if not (c3 / p).is_file():
            refuse(2, f"{p} missing", lp)
    drawlog = json.loads((c3 / "C3_DRAW_LOG.json").read_text(encoding="utf-8"))
    rb = json.loads((c3 / "C3_RECEIPTS_B.json").read_text(encoding="utf-8"))
    run_set = [int(i) for i in drawlog["run_set"]]
    cp = run / "COMPLETE.json"
    if not cp.is_file():
        refuse(2, "COMPLETE.json missing", lp)
    cjs = json.loads(cp.read_text(encoding="utf-8"))
    complete = cjs["tables"]
    missing = [i for i in run_set if str(i) not in complete or complete[str(i)].get("status") not in ("complete", "breached", "dropped")]
    if missing:
        refuse(2, f"COMPLETE.json does not list tables {missing} as complete, breached or dropped", lp)
    with seal_root(root):
        state = S.sealed_state(run_rel)
    if not state["ok"]:
        refuse(2, f"sealed files do not re-hash to SEALED.sha256: missing {state['missing'][:3]}, changed {state['changed'][:3]}, "
                  f"unlisted {state['unlisted'][:3]}", lp)
    warnings_sealed = S.access_warnings(state, _complete_utc(cp, cjs))
    # F4 (6.9 item 2; statistician code check D1): a recorded change of the analysis code later than COMPLETE.json OR later than the first
    # identity or analysis read sets analysis_exploratory, whether or not anything was read: t_ref = min(t_complete, t_open).
    refs = [_utc(_complete_utc(cp, cjs))]
    if S.outcome_opened(state):
        refs += [t for t in (_utc(e.get("utc")) for e in state["access"] if e.get("purpose") in OPENED_PURPOSES) if t is not None]
    refs = [t for t in refs if t is not None]
    t_ref = min(refs) if refs else None
    for v in voids:
        names = [v.get("path"), v.get("file"), *(v.get("files") or [])]
        if any(isinstance(n, str) and (n == ANALYSIS_CODE[0] or n.startswith(ANALYSIS_CODE[1])) for n in names):
            t = _utc(v.get("utc"))
            if t is None or t_ref is None or t > t_ref:
                exploratory = True
    t_round = int(drawlog.get("round_used_time", rb.get("R_star_time")))
    ots = _fenced_json(c3 / "C3_OTS_RECORD.md") or {}
    flags, notes = {}, {}
    for st in "AB":
        e = ots.get(st) if isinstance(ots, dict) else None
        if not isinstance(e, dict) or not e:
            if not unattested:
                refuse(2, f"no entry for stage {st} in C3_OTS_RECORD.md and --unattested not given", lp)
            flags[st], notes[st] = True, "no entry; run with --unattested: not externally attested"
        elif not e.get("verified"):
            flags[st], notes[st] = True, "verification failed: not externally attested"
        elif st == "B":
            margin = t_round - int(e["block_time"])
            flags[st] = margin < C.OTS_MARGIN_S
            notes[st] = f"verified, block {e.get('block_height')}, margin {margin} s" + (" below OTS_MARGIN_S: not externally attested" if flags[st] else "")
        else:
            flags[st], notes[st] = False, f"verified, block {e.get('block_height')}"
    ok, now, listed = freeze_md5_ok(C.MAIN_CONSTANTS, ROOT)
    if not ok:
        refuse(2, f"{C.MAIN_CONSTANTS} md5 {now} differs from its freeze entry {listed}", lp)
    return dict(stage_a_sha256=sha256_file(mans["A"]), stage_b_sha256=sha256_file(mans["B"]), T_B=rb.get("T_B"), R_star=drawlog.get("R_star", rb.get("R_star")),
                round_used=drawlog.get("round_used"), round_used_time=t_round, fallback=bool(drawlog.get("fallback", False)),
                K_pass=drawlog.get("k_pass"), run_set=run_set, commitment_void=commitment_void, analysis_exploratory=exploratory,
                amended_run_code=len(used), run_code_amendments=sorted(used), stageA_not_externally_attested=flags["A"],
                stageB_not_externally_attested=flags["B"], unattested=unattested and any("--unattested" in n for n in notes.values()),
                attestation_notes=notes, sealed_access_warnings=warnings_sealed, chain_late_inserts=late, constants_md5=now,
                code_state=code_states(run / "progress.jsonl"), complete=complete)


# ------------------------------------------------------------------------------------------------ per-table values (6.4)
def feature_values(folds: list[dict], sign: int, task: str, floor, documented_cut=None) -> dict:
    """folds: [{x, F, own, y, ytrain}]. VPR (frozen curve_vpr), DFR and PFR (frozen flip_counts at the base-rate cut), S2 cuts, S5, S6 and the
    slope sign, pooled over folds as counts."""
    acc = dict(pairs=0, viol=0, rows=0, flip_rows=0, flip_pairs=0, n_excl=0, n_flat=0, n_rows=0, s5=0, rows_own=0, errA1=0, errA2=0,
               slope_sum=0.0, flip_rows_alt=0, flip_rows_p75=0, flip_rows_doc=0)
    for fd in folds:
        x, Fc = np.asarray(fd["x"], float), np.asarray(fd["F"], float)
        c, c_alt = F.threshold_pair(task, fd["ytrain"])
        vr = EP.curve_vpr(x, Fc, sign, E1_TOL, MIN_PAIRS, floor)
        fc = F.flip_counts(x, Fc, sign, c, E1_TOL, floor)
        acc["pairs"] += vr["pairs"]
        acc["viol"] += vr["viol_pairs"]
        acc["n_excl"] += vr["n_excl"]
        acc["n_flat"] += vr["n_flat"]
        acc["n_rows"] += vr["n_rows"]
        acc["rows"] += fc["rows"]
        acc["flip_rows"] += fc["flip_rows"]
        acc["flip_pairs"] += fc["flip_pairs"]
        acc["flip_rows_alt"] += F.flip_counts(x, Fc, sign, c_alt, E1_TOL, floor)["flip_rows"]
        if task == "reg":
            acc["flip_rows_p75"] += F.flip_counts(x, Fc, sign, float(np.percentile(np.asarray(fd["ytrain"], float), 75)), E1_TOL, floor)["flip_rows"]
        if documented_cut is not None:
            acc["flip_rows_doc"] += F.flip_counts(x, Fc, sign, float(documented_cut), E1_TOL, floor)["flip_rows"]
        own = np.asarray(fd["own"], int)
        y = np.asarray(fd["y"], float)
        for r, (xs, fs) in enumerate(EP.dedup_rows(x, Fc)):
            if len(xs) - 1 < max(MIN_PAIRS, 1):
                continue
            rg = float(np.max(fs) - np.min(fs))
            if floor is not None and rg < 100.0 * floor:
                continue
            lo_pos, hi_pos = fs[0] >= c, fs[-1] >= c
            wrong = (lo_pos and not hi_pos) if sign == 1 else ((not lo_pos) and hi_pos)
            beyond = sign * (fs[-1] - fs[0]) < -E1_TOL * rg
            acc["s5"] += int(wrong and beyond)
            acc["slope_sum"] += float(fs[-1] - fs[0])
            if own[r] < 0:
                continue
            v_own = x[r, own[r]]
            if not np.isfinite(v_own):
                continue
            hit = np.where(np.isclose(xs, v_own, rtol=0, atol=1e-9))[0]
            if not len(hit):
                raise RuntimeError(f"row {r}: own value not on grid")
            j = int(hit[0])
            f1 = float(fs[j])
            f2 = float(RP.grid_pava_readoff(fs[None, :], [j], sign)[0])
            truth = (y[r] == 1.0) if task == "clf" else (y[r] >= c)
            acc["rows_own"] += 1
            acc["errA1"] += int((f1 >= c) != truth)
            acc["errA2"] += int((f2 >= c) != truth)
    rows = acc["rows"]
    out = dict(acc)
    out.update(vpr=acc["viol"] / acc["pairs"] if acc["pairs"] else float("nan"),
               dfr=acc["flip_rows"] / rows if rows else float("nan"), pfr=acc["flip_pairs"] / acc["pairs"] if acc["pairs"] else float("nan"),
               dfr_alt=acc["flip_rows_alt"] / rows if rows else float("nan"),
               dfr_p75=(acc["flip_rows_p75"] / rows if rows else float("nan")) if task == "reg" else None,
               dfr_doc=(acc["flip_rows_doc"] / rows if rows else float("nan")) if documented_cut is not None else None,
               s5=acc["s5"] / rows if rows else float("nan"),
               s6=(acc["errA1"] - acc["errA2"]) / acc["rows_own"] if acc["rows_own"] else float("nan"),
               slope_disagrees=bool(rows and sign * acc["slope_sum"] / rows < 0))
    return out


def _npz_folds(z, j, prefix="") -> list[dict]:
    out = []
    k = 0
    while f"{prefix}f{j}_k{k}_x" in z.files:
        out.append(dict(x=z[f"{prefix}f{j}_k{k}_x"], F=z[f"{prefix}f{j}_k{k}_F"], own=z[f"f{j}_k{k}_own"] if f"f{j}_k{k}_own" in z.files
                        else np.full(len(z[f"{prefix}f{j}_k{k}_x"]), -1), y=z[f"f{j}_k{k}_y"] if f"f{j}_k{k}_y" in z.files else None,
                        ytrain=z[f"k{k}_ytrain"] if f"k{k}_ytrain" in z.files else None))
        k += 1
    return out


def _median(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def _sealed_reader(run_dir):
    """(read, has) for a run directory under c3_seal.ROOT: every read of a file of the run goes through c3_seal.open_sealed with
    purpose "analysis" (logged before the read); `has` only tests existence."""
    run_dir = Path(run_dir).resolve()
    base = run_dir.relative_to(Path(S.ROOT).resolve()).as_posix()

    def read(rel: str) -> bytes:
        return S.open_sealed(f"{base}/{rel}", WHO, "analysis")

    def has(rel: str) -> bool:
        return (run_dir / rel).is_file()
    return read, has


def _npz(data: bytes):
    return np.load(io.BytesIO(data))


def table_values(did, run_dir: Path, complete: dict | None = None) -> dict:
    """Per-table values from the sealed files of run_dir (<root>/runs/<name>); when c3_seal.ROOT is not that root (unit tests on a
    temporary run directory) it is pointed there for the duration of the call."""
    run_dir = Path(run_dir).resolve()
    try:
        run_dir.relative_to(Path(S.ROOT).resolve())
        inside = True
    except ValueError:
        inside = False
    if inside:
        return _table_values(did, run_dir, complete)
    with seal_root(run_dir.parents[1]):
        return _table_values(did, run_dir, complete)


def _table_values(did, run_dir: Path, complete: dict | None = None) -> dict:
    """Per table: vpr_a1, vpr_a13, dfr, s5, s6, s6j, regret, d_A2, d_G, zero_A2, zero_G, per-feature details, task, minority share and
    usability per test (6.9 item 1). Table values are numpy.median over the table's features (even count: mean of the middle two)."""
    run_dir = Path(run_dir)
    did = int(did)
    read, has = _sealed_reader(run_dir)
    fj = json.loads(read(f"features/{did}.json"))
    task, feats = fj["task"], fj["features"]
    st = (complete or {}).get(str(did), {"status": "complete"})
    failed_arms = set(st.get("arms_failed", []))
    dropped = st.get("status") == "dropped" or bool(st.get("negative_control_failed")) or not feats
    floor = float(json.loads(read(f"floors/{did}.json"))["floor_abs_p99"]) if has(f"floors/{did}.json") else None
    out = dict(id=did, task=task, n_features=len(feats), minority_share=fj.get("minority_share"), features={}, floor=floor,
               usable=dict(H1=False, H2=False, H3=False, H4=False))
    vals = {k: [] for k in ("vpr_a1", "vpr_a13", "dfr", "s5", "s6", "pfr", "dfr_alt", "dfr_p75", "vpr_a3", "dfr_a3")}
    doc = []
    w1 = f"sealed/{did}/w1_curves.npz"
    if not dropped and "A1" not in failed_arms and has(w1):
        z = _npz(read(w1))
        ok = True
        for j, f in enumerate(feats):
            folds = _npz_folds(z, j)
            if len(folds) != 5:
                ok = False
                break
            fv = feature_values(folds, int(f["sign"]), task, floor, f.get("cut") if f.get("cut") not in (None, "") else None)
            a3 = _npz_folds(z, j, "A3_")
            if a3:
                for d in a3:
                    d["own"] = np.full(len(d["x"]), -1)
                f3 = feature_values(a3, int(f["sign"]), task, floor)
                fv.update(vpr_a3=f3["vpr"], dfr_a3=f3["dfr"])
            out["features"][f["name"]] = dict(sign=int(f["sign"]), cls=f.get("class"), **{k: fv[k] for k in (
                "vpr", "dfr", "pfr", "dfr_alt", "dfr_p75", "dfr_doc", "s5", "s6", "slope_disagrees", "rows", "n_rows", "n_excl", "n_flat")},
                vpr_a3=fv.get("vpr_a3"), dfr_a3=fv.get("dfr_a3"))
            for k_out, k_in in (("vpr_a1", "vpr"), ("dfr", "dfr"), ("s5", "s5"), ("s6", "s6"), ("pfr", "pfr"), ("dfr_alt", "dfr_alt"),
                                ("dfr_p75", "dfr_p75"), ("vpr_a3", "vpr_a3"), ("dfr_a3", "dfr_a3")):
                vals[k_out].append(fv.get(k_in))
            if fv.get("dfr_doc") is not None:
                doc.append(fv["dfr_doc"])
        out["usable"]["H1"] = out["usable"]["H3"] = ok
    w4 = f"sealed/{did}/w4_curves.npz"
    if not dropped and "A13" not in failed_arms and has(w4):
        z = _npz(read(w4))
        z1 = _npz(read(w1)) if has(w1) else None
        ok = True
        for j, f in enumerate(feats):
            folds = _npz_folds(z, j)
            if len(folds) != 5:
                ok = False
                break
            folds_y = _npz_folds(z1, j) if z1 is not None else folds
            for d, dy in zip(folds, folds_y):
                d["ytrain"] = d["ytrain"] if d["ytrain"] is not None else dy["ytrain"]
                d["y"] = d["y"] if d["y"] is not None else dy["y"]
            fv = feature_values(folds, int(f["sign"]), task, floor)
            vals["vpr_a13"].append(fv["vpr"])
            out["features"].setdefault(f["name"], {})["vpr_a13"] = fv["vpr"]
        out["usable"]["H2"] = ok
    for k, v in vals.items():
        out[k] = _median(v) if v else float("nan")
    out["dfr_doc"] = _median(doc) if doc else None
    out["slope_disagree_share"] = (float(np.mean([d["slope_disagrees"] for d in out["features"].values() if "slope_disagrees" in d]))
                                   if out["usable"]["H1"] else float("nan"))
    # W3: rule regret and contrasts (frozen AM-15B series and estimate), structural zeros from the stored choices (6.4, S5)
    out.update(regret=float("nan"), d_A2=float("nan"), d_G=float("nan"), zero_A2=False, zero_G=False, always_A2=float("nan"),
               always_G=float("nan"), s6j=float("nan"), price_a2=float("nan"))
    w3 = f"sealed/{did}/w3.json"
    arms = ("A2", "A4", "A6", "A17")
    if not dropped and not (failed_arms & set(arms)) and has(w3):
        folds = json.loads(read(w3))["folds"]               # per-fold keys beyond these (e.g. `oracle`) are tolerated
        good = len(folds) == 5 and all(f.get("rule") and f["rule"].get("R") and f["rule"].get("G") and all(a in f["outer_losses"] for a in arms)
                                       for f in folds)
        if good:
            series = AR._series_for_unit(folds)
            accv = []
            for f in folds:
                g = f["rule"]["G"]
                best = "A2" if f["outer_losses"]["A2"] <= f["outer_losses"][g] else g
                accv.append(f["rule"]["R"] == best)
            series["accuracy"] = float(np.mean(accv))
            pt = AR.estimate({str(did): [dict(losses=series, n_rows=0)]}, bootstrap_n=1)["per_table"][str(did)]
            zero_a2 = all(f["rule"]["R"] == "A2" for f in folds)
            zero_g = all(f["rule"]["R"] == f["rule"]["G"] for f in folds)
            out.update(regret=pt["regret"], d_A2=0.0 if zero_a2 else pt["R_vs_T"], d_G=0.0 if zero_g else pt["R_vs_G"], zero_A2=zero_a2,
                       zero_G=zero_g, always_A2=pt["always_T"], always_G=pt["always_G"], oracle=pt["oracle"], rule_accuracy=pt["accuracy"])
            out["usable"]["H4"] = True
    wp = f"sealed/{did}/w3_outer_preds.npz"
    if not dropped and has(wp) and "A2" not in failed_arms:
        z = _npz(read(wp))
        e1 = e2 = n = 0
        ys, p1, p2 = [], [], []
        k = 0
        while f"k{k}_A1" in z.files:
            c = F.threshold_pair(task, z[f"k{k}_ytrain"])[0]
            y, a1, a2 = z[f"k{k}_y"], z[f"k{k}_A1"], z[f"k{k}_A2"]
            truth = (y == 1.0) if task == "clf" else (y >= c)
            e1 += int(((a1 >= c) != truth).sum())
            e2 += int(((a2 >= c) != truth).sum())
            n += len(y)
            ys.append(y), p1.append(a1), p2.append(a2)
            k += 1
        if n:
            out["s6j"] = (e1 - e2) / n
            yy, q1, q2 = np.concatenate(ys), np.concatenate(p1), np.concatenate(p2)
            out["price_a2"] = EP.price(EP.loss(task, yy, q2), EP.loss(task, yy, q1))
    return out


# ------------------------------------------------------------------------------------------------ tests (6.5.1, S2, S5)
def p_primary(x, bar, alternative) -> dict:
    """Exact signed-rank test of x - bar. The differences are rounded to C.DIFF_DECIMALS (12) decimal places before the frozen
    signed_rank_exact drops zeros and forms midranks, so decimal ties and decimal zeros are not split by float error (statistician code
    check D2); NaN stays NaN and is dropped there."""
    d = np.round(np.asarray(x, float) - float(bar), C.DIFF_DECIMALS)
    r = SE.signed_rank_exact(d, alternative, null=0.0)
    return dict(p=r["p"], m=r["m"], n_dropped=r["n_dropped"])


def p_sign_less(d) -> dict:
    """Exact one-sided sign test, zeros not favourable: p = P(Bin(n, 1/2) >= #{d < 0}), n = number of finite d (exact integer sums)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = int(len(d))
    k = int((d < 0).sum())
    p = sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n if n else 1.0
    return dict(p=float(p), n=n, n_neg=k, n_zero=int((d == 0).sum()), n_pos=int((d > 0).sum()))


def p_h4c(d_A2, d_G) -> dict:
    """Intersection-union: p = max(p_A2, p_G). n_4c = tables where both d_A2 and d_G are finite (one number for both contrasts, S5)."""
    a, g = np.asarray(d_A2, float), np.asarray(d_G, float)
    both = np.isfinite(a) & np.isfinite(g)
    ra, rg = p_sign_less(a[both]), p_sign_less(g[both])
    return dict(p=max(ra["p"], rg["p"]), n_4c=int(both.sum()), A2=ra, G=rg)


def update_graph(w: dict, g: dict, active: list, j: str) -> tuple[dict, dict]:
    """Bretz et al. (2009) Algorithm 1 step after rejecting j: w_l += w_j g_jl; g_lk = (g_lk + g_lj g_jk) / (1 - g_lj g_jl) (0 when the
    denominator is at most 1e-12); removed nodes get weight 0 and no edges."""
    nodes = list(C.NODES)
    nw = {l: w[l] + w[j] * g[j][l] for l in active}
    ng = {}
    for l in active:
        ng[l] = {}
        for k in active:
            if k == l:
                ng[l][k] = 0.0
                continue
            den = 1.0 - g[l][j] * g[j][l]
            ng[l][k] = (g[l][k] + g[l][j] * g[j][k]) / den if den > 1e-12 else 0.0
    w2 = {n: nw.get(n, 0.0) for n in nodes}
    g2 = {i: {k: (ng[i][k] if (i in ng and k in ng[i]) else 0.0) for k in nodes} for i in nodes}
    return w2, g2


def graphical_holm(p: dict, w0: dict = None, g0: dict = None, alpha: float = C.ALPHA_C3) -> dict:
    """Bretz et al. (2009) Algorithm 1: among unrejected nodes with weight > 0 reject H_j with p_j <= w_j alpha + P_TOL (several: smallest
    p_j / (w_j alpha) first, ties by node order); then w_l += w_j g_jl and g_lk = (g_lk + g_lj g_jk) / (1 - g_lj g_jl)."""
    w = dict(C.GRAPH_W if w0 is None else w0)
    g = {i: dict(r) for i, r in (C.GRAPH_G if g0 is None else g0).items()}
    nodes = list(C.NODES)
    active, rejected, level, trace = list(nodes), [], {}, []
    while True:
        cand = [n for n in active if w[n] > 0 and p[n] <= w[n] * alpha + C.P_TOL]
        if not cand:
            break
        j = min(cand, key=lambda n: (p[n] / (w[n] * alpha), nodes.index(n)))
        level[j] = w[j] * alpha
        rejected.append(j)
        trace.append(dict(step=len(rejected), rejected=j, p=p[j], level=level[j], weights_before={n: w[n] for n in active}))
        active.remove(j)
        w, g = update_graph(w, g, active, j)
    return dict(rejected=rejected, level_at_rejection=level, final_weights=w, trace=trace)


def final_level(node: str, gh: dict, alpha: float = C.ALPHA_C3):
    """S4: rejected -> level at rejection; unrejected -> final weight x alpha; None when that weight is 0."""
    if node in gh["level_at_rejection"]:
        return gh["level_at_rejection"][node]
    w = gh["final_weights"].get(node, 0.0)
    return w * alpha if w > 0 else None


def attainable(n: int, level) -> bool:
    """S4: an exact one-sided test with n usable values can reach `level` iff 2^-n <= level + P_TOL."""
    return level is not None and n > 0 and 2.0 ** (-n) <= level + C.P_TOL


# ------------------------------------------------------------------------------------------------ classes (6.6, S1, S3)
def _n_above(x, bar) -> int:
    return int((np.asarray(x, float) > bar).sum())


def above60(n_above: int, n: int) -> bool:
    return 5 * n_above > 3 * n


def atmost40(n_above: int, n: int) -> bool:
    return 5 * n_above <= 2 * n


def class_primary(x, bar, rejected, m, n_usable) -> str:
    if m < C.K_MIN_EVAL:
        return NE
    na = _n_above(x, bar)
    if rejected and above60(na, n_usable):
        return SUP
    hl = SE.hl_interval(np.asarray(x, float), C.CI_TWO_SIDED)
    if hl["est"] <= bar and (hl["hi"] <= bar or atmost40(na, n_usable)):
        return REF
    return INC


def class_h4(regret, rejected, m_b, m_a, final_level_a, n_usable) -> tuple[str, str]:
    """rejected: set of rejected node names. Returns (class, note)."""
    if m_b < C.K_MIN_EVAL:
        return NE, ""
    n1, n2 = _n_above(regret, C.BAR_4A), _n_above(regret, C.BAR_4B)
    if {"H4b", "H4a"} <= set(rejected) and atmost40(n1, n_usable):
        return B1, ""
    if "H4b" in rejected and atmost40(n2, n_usable):
        if m_a < C.K_MIN_EVAL:
            return B2, "1 % NOT EVALUABLE"
        if not attainable(m_a, final_level_a):
            return B2, "1 % NOT ATTAINABLE"
        return B2, "1 % not shown"
    if "H4b" in rejected:
        return NS2, "pseudo-median below 2 %, more than 40 % of tables above 2 %"
    return NS2, ""


def class_h4c(n_4c, class_h4, h4a_rejected, h4a_not_evaluable, final_weight_c, rejected_c, d_A2, d_G) -> tuple[str, str]:
    if n_4c < C.K_MIN_EVAL or class_h4 == NE or h4a_not_evaluable:
        return NE, ""
    if not h4a_rejected:
        return NT, "not tested (its gate, regret below 1 %, was not passed)"
    if not rejected_c and not attainable(n_4c, final_weight_c * C.ALPHA_C3 if final_weight_c else None):
        return NA, f"2^-{n_4c} exceeds the final local level"
    if rejected_c:
        return BEATS, ""
    a, g = _median(list(np.asarray(d_A2, float))), _median(list(np.asarray(d_G, float)))
    return NSB, "lower median d: " + ("always A2" if a <= g else "always tree (G)")


def bounds(x, final_level, side) -> dict:
    """One-sided exact HL bound at the node's final level t (hl_interval(x, 1 - 2t): lower end for 'greater', upper end for 'less'); none
    when the final weight is 0; plus the two-sided 95 % interval."""
    x = np.asarray(x, float)
    two = SE.hl_interval(x, C.CI_TWO_SIDED)
    one = None
    if final_level is not None:
        h = SE.hl_interval(x, 1 - 2 * final_level)
        one = dict(level=final_level, bound=h["lo"] if side == "greater" else h["hi"], side=side, coverage=h["coverage"])
    return dict(one_sided=one, two_sided_95=two)


# ------------------------------------------------------------------------------------------------ estimation (6.8)
def _hl(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    two = SE.hl_interval(v, 0.95)
    one = SE.hl_interval(v, 0.90)
    return dict(n=len(v), est=two["est"], lo95=two["lo"], hi95=two["hi"], one_sided_lo95=one["lo"], one_sided_hi95=one["hi"])


def estimation(values: dict, frames: list | None = None, sign_summary: dict | None = None) -> dict:
    """Every item of 6.8 (no verdict word)."""
    T = values
    def col(k, tables=None, key=None):
        ids = tables if tables is not None else sorted(T)
        return [T[i].get(k) for i in ids if (key is None or T[i]["usable"][key])]
    h1 = [i for i in sorted(T) if T[i]["usable"]["H1"]]
    both = [i for i in h1 if T[i]["usable"]["H2"]]
    clf = [i for i in h1 if T[i]["task"] == "clf"]
    reg = [i for i in h1 if T[i]["task"] == "reg"]
    rare = [i for i in clf if T[i].get("minority_share") is not None and float(T[i]["minority_share"]) < 0.10]
    common = [i for i in clf if T[i].get("minority_share") is not None and float(T[i]["minority_share"]) >= 0.10]
    h4 = [i for i in sorted(T) if T[i]["usable"]["H4"]]
    feats = [(i, f) for i in h1 for f in T[i]["features"].values() if "vpr" in f]
    out = dict(
        s5=_hl(col("s5", h1)), s5_share_above_report_bar=(float(np.mean([T[i]["s5"] > C.S5_REPORT_BAR for i in h1])) if h1 else None),
        s6_per100=_hl([100 * v for v in col("s6", h1)]), s6j_per100=_hl([100 * v for v in col("s6j", h4)]),
        reversals_removed=_hl(col("dfr", h1)), pfr=_hl(col("pfr", h1)),
        vpr_a13_minus_a1=_hl([T[i]["vpr_a13"] - T[i]["vpr_a1"] for i in both]),
        s2=dict(dfr_alt_cut=_hl(col("dfr_alt", h1)), dfr_p75_reg=_hl(col("dfr_p75", reg)),
                dfr_documented=_hl([T[i]["dfr_doc"] for i in h1 if T[i].get("dfr_doc") is not None])),
        s4=dict(vpr_a3=_hl(col("vpr_a3", h1)), dfr_a3=_hl(col("dfr_a3", h1)),
                vpr_a1_minus_a3=_hl([T[i]["vpr_a1"] - T[i]["vpr_a3"] for i in h1 if np.isfinite(T[i].get("vpr_a3", float("nan")))])),
        slope_disagreement=dict(per_table=_hl(col("slope_disagree_share", h1)),
                                pooled_share=(float(np.mean([f["slope_disagrees"] for _, f in feats])) if feats else None)),
        price_a2_vs_a1=_hl(col("price_a2", h4)),
        class_strata={c: dict(vpr_a1_features=_hl([f["vpr"] for _, f in feats if f.get("cls") == c]),
                              n_features=sum(1 for _, f in feats if f.get("cls") == c)) for c in ("D", "B", "mixed")},
        task_split=dict(clf=dict(n=len(clf), dfr=_hl(col("dfr", clf)), s5=_hl(col("s5", clf))),
                        reg=dict(n=len(reg), dfr=_hl(col("dfr", reg)), s5=_hl(col("s5", reg)))),
        minority_split=dict(below_10=dict(n=len(rare), dfr=_hl(col("dfr", rare)), vpr_a1=_hl(col("vpr_a1", rare))),
                            at_least_10=dict(n=len(common), dfr=_hl(col("dfr", common)), vpr_a1=_hl(col("vpr_a1", common)))),
        tables_per_task={t: sum(1 for i in T if T[i]["task"] == t) for t in ("clf", "reg")},
        tables_per_n_features={str(k): sum(1 for i in T if T[i]["n_features"] == k) for k in range(0, C.MAX_SIGNED_FEATURES + 1)},
    )
    for name, key in (("A2", "d_A2"), ("G", "d_G")):
        d = np.asarray(col(key, h4), float)
        d = d[np.isfinite(d)]
        out[f"h4c_contrast_{name}"] = dict(n_below=int((d < 0).sum()), n_zero=int((d == 0).sum()), n_above=int((d > 0).sum()), hl=_hl(d))
    for name, key in (("regret", "regret"), ("always_A2", "always_A2"), ("always_tree", "always_G")):
        r = np.asarray(col(key, h4), float)
        r = r[np.isfinite(r)]
        out[f"h4_{name}"] = dict(hl=_hl(r), share_above_1pct=(float(np.mean(r > C.BAR_4A)) if len(r) else None),
                                 share_above_2pct=(float(np.mean(r > C.BAR_4B)) if len(r) else None),
                                 largest=(float(r.max()) if len(r) else None))
    if frames is not None:
        acc = {int(i) for i in T}
        prof = {}
        for lab, rows in (("accepted", [f for f in frames if int(f["id"]) in acc]), ("not_run_or_rejected", [f for f in frames if int(f["id"]) not in acc])):
            prof[lab] = dict(n=len(rows), median_n_instances=_median([float(f["n_instances"]) for f in rows]),
                             median_n_eligible=_median([float(f["n_eligible"]) for f in rows]),
                             tasks={t: sum(1 for f in rows if f["task"] == t) for t in ("clf", "reg")})
        out["metadata_profile"] = prof
    if sign_summary is not None:
        out["yield"] = dict(k_pass=sign_summary.get("K_pass"), pool=C.POOL_N,
                            share=(sign_summary.get("K_pass") / C.POOL_N) if sign_summary.get("K_pass") is not None else None)
        out["validation_record"] = sign_summary.get("validators")
        out["rejection_reasons"] = sign_summary.get("rejections")
    return out


# ------------------------------------------------------------------------------------------------ joint rows (6.7) and routes (3)
JOINT = (
    "H-C3.1, .2, .3 SUPPORT; H-C3.4 BELOW 1 %",
    "as above with H-C3.4 BELOW 2 %",
    "H-C3.4c BEATS BOTH",
    "H-C3.4c NOT TESTED, NOT ATTAINABLE or NOT SHOWN",
    "H-C3.1 SUPPORT, H-C3.3 INCONCLUSIVE or REFUTE",
    "H-C3.1 REFUTE",
    "H-C3.2 REFUTE with H-C3.1 SUPPORT",
    "H-C3.4 NOT SHOWN BELOW 2 %",
    "A primary rejected with class INCONCLUSIVE",
    "S6 lower bound not above 0",
    "7 to 11 accepted tables",
    "Fewer than 7 accepted tables",
)
OTHER = "Any other pattern"


def joint_rows(classes, extras) -> list[str]:
    """Every matching row of 6.7, in table order; 'Any other pattern' only when none matches. extras: K, rejected (list), s6_lower."""
    c = classes
    K = extras.get("K", 0)
    prim = all(c.get(h) == SUP for h in ("H1", "H2", "H3"))
    rej = set(extras.get("rejected", []))
    s6lo = extras.get("s6_lower")
    hits = [
        prim and c.get("H4") == B1,
        prim and c.get("H4") == B2,
        c.get("H4c") == BEATS,
        c.get("H4c") in (NT, NA, NSB),
        c.get("H1") == SUP and c.get("H3") in (INC, REF),
        c.get("H1") == REF,
        c.get("H2") == REF and c.get("H1") == SUP,
        c.get("H4") == NS2,
        any(h in rej and c.get(h) == INC for h in ("H1", "H2", "H3")),
        s6lo is not None and not s6lo > 0,
        C.K_MIN_EVAL <= K < C.K_DECIDER,
        K < C.K_MIN_EVAL,
    ]
    rows = [r for r, h in zip(JOINT, hits) if h]
    return rows or [OTHER]


def routes(classes, K, s5) -> dict:
    """Section 3 routes, printed for the vote, never used to change a class. s5: dict with est and one_sided_lo95 (or None)."""
    c = classes
    h4 = c.get("H4") in (B1, B2)
    e1 = K >= C.K_DECIDER and h4 and c.get("H3") == SUP and c.get("H2") == SUP and c.get("H1") != REF
    s5ok = bool(s5) and s5.get("est") is not None and s5["est"] >= C.S5_REPORT_BAR and (s5.get("one_sided_lo95") or 0) > 0
    e2 = K >= C.K_DECIDER and all(c.get(h) == SUP for h in ("H1", "H2", "H3")) and s5ok and h4
    cx = c.get("H1") == SUP and h4
    return dict(E1=bool(e1), E2=bool(e2), Codex=bool(cx), K=K, note="printed for the vote; never changes a class")


# ------------------------------------------------------------------------------------------------ text scan (Section 8 R3, R20, R2)
def _sentences(text: str) -> list[str]:
    t = re.sub(r"(?<!\\)%.*", "", text)          # LaTeX comments (keeps \%)
    t = re.sub(r"\s+", " ", t)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\\])", t) if s.strip()]


def _norm_tex(s: str) -> str:
    s = s.replace("\\%", "%").replace("~", " ").replace("``", '"').replace("''", '"')
    s = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", s)
    return re.sub(r"\s+", " ", s).lower()


SUMMARY_FILE_RE = re.compile(r"(abstract|conclusion|summary|highlight|graphical|caption|cover|response|slide)", re.I)
C3_CONTEXT_RE = re.compile(r"(\bC-?3\b|H-C3|regret|selection rule|the rule)", re.I)


def scan_text(tex_dir) -> list[dict]:
    """R3: RECOMMEND_PATTERNS within 25 words of 'rule' or 'selection'. R20: each '2 %' / '2%' / '2\\%' in a C-3 context needs the convention
    wording in the same or the next sentence. R2: each summary file (name matches SUMMARY_FILE_RE) carries the cross-family sentence."""
    hits = []
    conv = _norm_tex(C.CONVENTION_WORDING)
    cross = _norm_tex(C.CROSS_FAMILY_SENTENCE)
    for p in sorted(Path(tex_dir).rglob("*.tex")):
        raw = p.read_text(encoding="utf-8", errors="replace")
        sents = _sentences(raw)
        norm = [_norm_tex(s) for s in sents]
        # R3 on the whole file as one word stream (the 25-word window crosses sentence ends)
        full = " ".join(norm)
        spans = [(m.start(), m.end()) for m in re.finditer(r"[a-z0-9%'-]+", full)]
        starts = [x for x, _ in spans]
        anchors = [i for i, (x, y) in enumerate(spans) if full[x:y].startswith(("rule", "selection"))]
        sent_end = np.cumsum([len(x) + 1 for x in norm])
        for pat in C.RECOMMEND_PATTERNS:
            for m in re.finditer(pat, full, re.I):
                wi = int(np.searchsorted(starts, m.start(), side="right")) - 1
                if any(abs(wi - x) <= C.RECOMMEND_WINDOW_WORDS for x in anchors):
                    si = min(int(np.searchsorted(sent_end, m.start(), side="right")), len(sents) - 1)
                    hits.append(dict(rule="R3", file=p.name, sentence=si, pattern=pat, text=sents[si][:300]))
        for si, s in enumerate(norm):
            if re.search(r"\b2\s?%", s):
                ctx = " ".join(norm[max(0, si - 1):si + 1])
                if C3_CONTEXT_RE.search(ctx):
                    near = " ".join(norm[si:si + 2])
                    if conv not in near:
                        hits.append(dict(rule="R20", file=p.name, sentence=si, pattern="2 %", text=sents[si][:300]))
        if SUMMARY_FILE_RE.search(p.stem) and cross not in _norm_tex(raw):
            hits.append(dict(rule="R2", file=p.name, sentence=None, pattern="cross-family sentence missing", text=""))
    return hits


# ------------------------------------------------------------------------------------------------ main
def run_tests(T: dict, K: int) -> tuple[dict, dict, dict, dict]:
    """Returns (tests, classes, graph, extras)."""
    ids = sorted(T)
    use = {h: [i for i in ids if T[i]["usable"][u]] for h, u in (("H1", "H1"), ("H2", "H2"), ("H3", "H3"), ("H4", "H4"))}
    tests, p = {}, {}
    for h, (key, bar) in PRIMARY.items():
        x = np.asarray([T[i][key] for i in use[h]], float)
        r = p_primary(x, bar, "greater")
        ev = bool(SE.family_attainable(r["m"], k=C.HOLM_K_C3, alpha=C.ALPHA_C3))
        tests[h] = dict(p=r["p"], m=r["m"], n_dropped=r["n_dropped"], n_usable=len(x), evaluable=ev, tables=use[h], x=x)
        p[h] = r["p"] if ev else C.P_NOT_EVALUABLE
    rg = np.asarray([T[i]["regret"] for i in use["H4"]], float)
    for h, bar in (("H4b", C.BAR_4B), ("H4a", C.BAR_4A)):
        r = p_primary(rg, bar, "less")
        ev = bool(SE.family_attainable(r["m"], k=C.HOLM_K_C3, alpha=C.ALPHA_C3))
        tests[h] = dict(p=r["p"], m=r["m"], n_dropped=r["n_dropped"], n_usable=len(rg), evaluable=ev, tables=use["H4"], x=rg)
        p[h] = r["p"] if ev else C.P_NOT_EVALUABLE
    dA2 = np.asarray([T[i]["d_A2"] for i in use["H4"]], float)
    dG = np.asarray([T[i]["d_G"] for i in use["H4"]], float)
    r4c = p_h4c(dA2, dG)
    ev4c = r4c["n_4c"] >= C.K_MIN_EVAL and tests["H4b"]["evaluable"] and tests["H4a"]["evaluable"]
    tests["H4c"] = dict(p=r4c["p"], n_4c=r4c["n_4c"], A2=r4c["A2"], G=r4c["G"], evaluable=ev4c, tables=use["H4"])
    p["H4c"] = r4c["p"] if ev4c else C.P_NOT_EVALUABLE
    confirm = K >= C.K_MIN_EVAL
    gh = graphical_holm(p) if confirm else dict(rejected=[], level_at_rejection={}, final_weights=dict(C.GRAPH_W), trace=[])
    rej = set(gh["rejected"])
    classes = {}
    for h, (key, bar) in PRIMARY.items():
        t = tests[h]
        classes[h] = class_primary(t["x"], bar, h in rej, t["m"], t["n_usable"]) if confirm else EST_ONLY
    lvl_a = final_level("H4a", gh)
    if confirm:
        classes["H4"], note4 = class_h4(rg, rej, tests["H4b"]["m"], tests["H4a"]["m"], lvl_a, len(rg))
        classes["H4c"], note4c = class_h4c(r4c["n_4c"], classes["H4"], "H4a" in rej, not tests["H4a"]["evaluable"],
                                           gh["final_weights"].get("H4c", 0.0), "H4c" in rej, dA2, dG)
    else:
        classes["H4"], note4, classes["H4c"], note4c = EST_ONLY, "", EST_ONLY, ""
    side = {"H1": "greater", "H2": "greater", "H3": "greater", "H4b": "less", "H4a": "less"}
    warnings = []
    for h in C.NODES:
        t = tests[h]
        lv = final_level(h, gh)
        t["final_level"] = lv
        t["rejected"] = h in rej
        if h == "H4c":
            t["bounds"] = {c: bounds(d[np.isfinite(d)], lv, "less") for c, d in (("A2", dA2), ("G", dG))}
            continue
        t["bounds"] = bounds(t["x"], lv, side[h])
        one = t["bounds"]["one_sided"]
        bar = PRIMARY[h][1] if h in PRIMARY else (C.BAR_4B if h == "H4b" else C.BAR_4A)
        if one is not None and one["bound"] is not None and t["evaluable"]:
            disagree = (t["rejected"] and ((side[h] == "greater" and not one["bound"] > bar) or (side[h] == "less" and not one["bound"] < bar))) or \
                       (not t["rejected"] and ((side[h] == "greater" and one["bound"] > bar) or (side[h] == "less" and one["bound"] < bar)))
            if disagree:
                warnings.append(f"{h}: test and one-sided HL bound disagree; the test decides")
    for h in C.NODES:
        tests[h]["class"] = classes.get(h) if h in classes else classes["H4"] if h in ("H4b", "H4a") else None
        tests[h].pop("x", None)
    tests["H4b"]["note"] = tests["H4a"]["note"] = note4
    tests["H4c"]["class"], tests["H4c"]["note"] = classes["H4c"], note4c
    return tests, classes, gh, dict(rejected=sorted(rej), warnings=warnings)


def analyze(args) -> dict:
    root = Path(args.root)
    run = root / args.run_dir
    c3 = root / args.c3_dir
    with seal_root(root):
        return _analyze(args, root, run, c3)


def _analyze(args, root, run, c3) -> dict:
    meta = preflight(args)
    log(f"preflight ok: stage A {meta['stage_a_sha256']}, stage B {meta['stage_b_sha256']}, run set {meta['run_set']}")
    T = {}
    for i in meta["run_set"]:
        T[i] = table_values(i, run, meta["complete"])
    K = len(meta["run_set"])
    tests, classes, gh, extras = run_tests(T, K)
    frames = None
    if (c3 / "C3_FRAMES.csv").is_file():
        with open(c3 / "C3_FRAMES.csv", encoding="utf-8", newline="") as f:
            frames = list(csv.DictReader(f))
    ss = json.loads((c3 / "C3_SIGN_SUMMARY.json").read_text(encoding="utf-8")) if (c3 / "C3_SIGN_SUMMARY.json").is_file() else None
    est = estimation(T, frames, ss)
    s6lo = (est["s6_per100"] or {}).get("lo95")
    jr = joint_rows(classes, dict(K=K, rejected=extras["rejected"], s6_lower=s6lo))
    k_route = min(tests[h]["n_usable"] for h in ("H1", "H2", "H3", "H4b"))
    rt = routes(classes, k_route, est["s5"])
    import platform
    states = meta["code_state"]
    out = dict(meta=dict(stage_a_sha256=meta["stage_a_sha256"], stage_b_sha256=meta["stage_b_sha256"], T_B=meta["T_B"], R_star=meta["R_star"],
                         round_used=meta["round_used"], round_used_is_fallback=meta["fallback"], K_pass=meta["K_pass"], K=K,
                         run_set=meta["run_set"], commitment_void=meta["commitment_void"],
                         stageA_not_externally_attested=meta["stageA_not_externally_attested"],
                         stageB_not_externally_attested=meta["stageB_not_externally_attested"], unattested=meta["unattested"],
                         attestation_notes=meta["attestation_notes"], amended_run_code=meta["amended_run_code"],
                         run_code_amendments=meta["run_code_amendments"], code_state={str(i): states.get(str(i), []) for i in meta["run_set"]},
                         analysis_exploratory=meta["analysis_exploratory"], sealed_access_warnings=meta["sealed_access_warnings"],
                         chain_late_inserts=meta["chain_late_inserts"], constants_md5=meta["constants_md5"], holm_k=C.HOLM_K_C3,
                         alpha=C.ALPHA_C3, versions=dict(python=platform.python_version(), numpy=np.__version__),
                         route_K_note="routes use the smallest usable count among H1, H2, H3, H4b"),
               tables={str(i): T[i] for i in sorted(T)}, tests=tests, classes=classes,
               graph_trace=dict(rejected=gh["rejected"], level_at_rejection=gh["level_at_rejection"], final_weights=gh["final_weights"],
                                steps=gh["trace"]),
               estimation=est, joint_rows=jr, routes=rt, warnings=extras["warnings"])
    return out


def write_outputs(out: dict, run: Path, out_name: str = "analysis.json") -> Path:
    run.mkdir(parents=True, exist_ok=True)
    p = run / out_name
    p.write_bytes(canon(out))
    with open(run / "analysis.log", "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(_LOG) + "\n")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyze", choices=("analyze", "scan-text", "dry-run"))
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--run-dir", default="runs/C3-main")
    ap.add_argument("--c3-dir", default=C.C3_DIR)
    ap.add_argument("--unattested", action="store_true")
    ap.add_argument("--tex-dir", default="paper/c02_kbs")
    ap.add_argument("--make-fixtures", action="store_true")
    ap.add_argument("--out", default="runs/C3-dryrun/dryrun_output.json")
    a = ap.parse_args(argv)
    if a.cmd == "scan-text":
        print(json.dumps(scan_text(Path(a.root) / a.tex_dir), indent=1))
        return 0
    if a.cmd == "dry-run":
        import c3_dryrun_fixtures as DF
        if a.make_fixtures:
            DF.make_fixtures(FIXTURES)
        tmp = Path(tempfile.mkdtemp(prefix="c3-dryrun-"))
        try:
            shutil.copytree(FIXTURES, tmp / "dry")
            a.root, a.run_dir, a.c3_dir = str(tmp / "dry"), "runs/C3-main", C.C3_DIR
            out = analyze(a)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        dest = ROOT / a.out
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(canon(out))
        (dest.parent / "dryrun.log").write_text("\n".join(_LOG) + "\n", encoding="utf-8")
        print(hashlib.sha256(canon(out)).hexdigest())
        return 0
    out = analyze(a)
    write_outputs(out, Path(a.root) / a.run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

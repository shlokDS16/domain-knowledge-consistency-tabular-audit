"""C-3 frame script (CONF_PLAN_FINAL.md 6.10 items 5, 6 and 8, Section 10.3 and delta D3; Section 7 step 3). Network: OpenML only.

For every table of the 51-table final list: the OpenML feature record (cached), the qualities, the target label counts (from the feature
record when it carries per-value counts, else from the target column alone of the OpenML parquet file), the positive label (minority;
ties: first in OpenML nominal order), the eligible columns in OpenML index order, the two frame-control positions and texts (13.1), the feasibility flag and
the frame sentence, and the aliases of every eligible column (rules A1 to A4 of 6.10 item 8, from OpenML metadata only). Writes
research/revamp/c3/C3_LABEL_COUNTS.json, C3_FRAMES.csv and C3_ALIASES.csv (id, column, alias, rule). Refusal = exit 2 with one log line and
no output file; in particular the script refuses, before reading or writing anything else, once C3_STAGE_A.sha256 exists (stage A is the
freeze; frames and aliases are stage-A items).

Controller ruling PRP4-S36 (table 41147): when the OpenML JSON feature record cannot be fetched, the feature names and types are read from
the header of the study's local ARFF copy data/c3/raw/openml_arff/dataset_<id>.arff (listed, with its SHA-256, in data/c3/manifest_c3.jsonl);
the header carries no labels or values; is_ignore and is_row_identifier come from the OpenML description; the frame row records
feature_source="arff_header". When the parquet target column cannot be read (41147: truncated upstream), the label counts come from the
target column alone of the same manifest-listed ARFF (label_count_path "target_column_arff").

Run: python -I analysis/revamp/c3/c3_label_frame.py [--out research/revamp/c3] [--stage-a <path of C3_STAGE_A.sha256>]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402

REQUIRED_FIELDS = ("index", "name", "data_type", "is_target", "is_ignore", "is_row_identifier")
ALIAS_COLUMNS = ("id", "column", "alias", "rule")
FRAME_COLUMNS = ("id", "name", "task", "target", "pos_label", "label_count_path", "n_instances", "minority_share", "feasible", "n_eligible",
                 "eligible_json", "ctrl_a_pos", "ctrl_b_pos", "ctrl_a_text", "ctrl_b_text", "frame_sentence", "description_sha256",
                 "feature_source")
ARFF_DIR = "data/c3/raw/openml_arff"
DATA_MANIFEST = "data/c3/manifest_c3.jsonl"
FETCH_ERRORS = (urllib.error.URLError, OSError, KeyError, ValueError, TimeoutError)
LOG = None


class Refusal(SystemExit):
    pass


def refuse(code: int, msg: str):
    line = f"REFUSE exit={code}: {msg}"
    if LOG is not None:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
    print(line, file=sys.stderr)
    raise Refusal(code)


def canon(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _get_json(url: str) -> dict:
    """The only network read of this script besides _download (both mocked in tests)."""
    req = urllib.request.Request(url, headers={"User-Agent": "c3-frame-script"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "c3-frame-script"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def _flag(v) -> bool:
    return str(v).strip().lower() == "true"


def local_arff(did: int, root: Path | None = None) -> Path | None:
    """The study's local ARFF copy of table did, only if data/c3/manifest_c3.jsonl lists it and its SHA-256 matches (else None)."""
    root = Path(root or ROOT)
    rel = f"{ARFF_DIR}/dataset_{int(did)}.arff"
    man = root / DATA_MANIFEST
    if not (root / rel).is_file() or not man.is_file():
        return None
    want = [json.loads(x).get("sha256") for x in man.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x).get("path") == rel]
    if not want:
        return None
    h = hashlib.sha256()
    with open(root / rel, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != want[-1]:
        refuse(2, f"table {did}: {rel} does not match its manifest SHA-256")
    return root / rel


_ATTR_RE = re.compile(r"""^@attribute\s+('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|\S+)\s+(.+?)\s*$""", re.IGNORECASE)


def _unquote(tok: str) -> str:
    tok = tok.strip()
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
        return re.sub(r"\\(.)", r"\1", tok[1:-1])
    return tok


def _split_nominal(body: str) -> list[str]:
    out, cur, q, i = [], "", None, 0
    while i < len(body):
        ch = body[i]
        if q:
            if ch == "\\" and i + 1 < len(body):
                cur += body[i:i + 2]
                i += 2
                continue
            if ch == q:
                q = None
            cur += ch
        elif ch in "'\"":
            q = ch
            cur += ch
        elif ch == ",":
            out.append(_unquote(cur))
            cur = ""
        else:
            cur += ch
        i += 1
    if cur.strip():
        out.append(_unquote(cur))
    return out


def arff_header_features(path: Path, desc: dict) -> list[dict]:
    """Feature record from the ARFF header only (lines before @data; no value is read): index (header order), name, data_type (numeric,
    nominal, string or date), nominal_value, is_target (the description's default target), is_ignore and is_row_identifier (the description's
    ignore_attribute and row_id_attribute)."""
    def _names(v):
        if v is None:
            return set()
        return {str(x) for x in (v if isinstance(v, list) else str(v).split(","))}
    target, ignore, rowid = str(desc.get("default_target_attribute") or ""), _names(desc.get("ignore_attribute")), _names(desc.get("row_id_attribute"))
    feats = []
    with open(path, encoding="utf-8", errors="strict") as f:
        for line in f:
            t = line.strip()
            if t.lower().startswith("@data"):
                break
            m = _ATTR_RE.match(t)
            if not m:
                continue
            name, typ = _unquote(m.group(1)), m.group(2).strip()
            rec = dict(index=str(len(feats)), name=name)
            if typ.startswith("{"):
                rec["data_type"] = "nominal"
                rec["nominal_value"] = _split_nominal(typ[1:typ.rindex("}")])
            else:
                low = typ.split()[0].lower()
                rec["data_type"] = {"numeric": "numeric", "real": "numeric", "integer": "numeric", "string": "string", "date": "date"}.get(low)
                if rec["data_type"] is None:
                    refuse(2, f"{path.name}: unknown ARFF type {typ[:40]!r} for attribute {name!r}")
            rec.update(is_target=str(name == target).lower(), is_ignore=str(name in ignore).lower(),
                       is_row_identifier=str(name in rowid).lower())
            feats.append(rec)
    if not feats:
        refuse(2, f"{path.name}: no @attribute line before @data")
    return feats


def _first_field(t: str) -> str:
    """The first value of a dense ARFF row (quoted or not), without parsing the rest of the row."""
    if t[0] in "'\"":
        j = 1
        while j < len(t) and t[j] != t[0]:
            j += 2 if t[j] == "\\" else 1
        return _unquote(t[:j + 1])
    return t.split(",", 1)[0].strip()


def arff_target_counts(path: Path, target: str) -> dict[str, int]:
    """Counts of the target column alone of a dense ARFF file (the column is located by its header position; '?' is missing)."""
    names = [f["name"] for f in arff_header_features(path, dict(default_target_attribute=target))]
    if target not in names:
        refuse(2, f"{path.name}: target {target!r} not in the header")
    pos = names.index(target)
    counts: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip().lower().startswith("@data"):
                break
        for line in f:
            t = line.strip()
            if not t or t.startswith("%"):
                continue
            if t.startswith("{"):
                refuse(2, f"{path.name}: sparse ARFF rows are not supported")
            v = _split_nominal(t)[pos] if pos else _first_field(t)
            if v == "?":
                continue
            counts[v] = counts.get(v, 0) + 1
    return counts


def fetch_feature_record(did: int, cache: dict) -> list[dict]:
    """OpenML JSON feature record (data/features/<did>), cached under cache['features'][str(did)]; every feature must carry the six fields.
    If the fetch fails and the manifest-listed local ARFF exists, the record comes from its header (cache['feature_source'][did] =
    'arff_header', ruling PRP4-S36); otherwise the fetch error stops the script."""
    store = cache.setdefault("features", {})
    src = cache.setdefault("feature_source", {})
    key = str(int(did))
    if key not in store:
        try:
            js = _get_json(f"{C.OPENML_API}/data/features/{key}")
            store[key] = js["data_features"]["feature"]
            src[key] = "openml_json"
        except FETCH_ERRORS as e:
            path = local_arff(did)
            if path is None:
                raise
            if LOG is not None:
                with open(LOG, "a", encoding="utf-8", newline="\n") as f:
                    f.write(f"NOTE table {did}: OpenML feature record not fetched ({type(e).__name__}); names and types from the ARFF header\n")
            store[key] = arff_header_features(path, fetch_description(did, cache))
            src[key] = "arff_header"
    feats = store[key]
    for f in feats:
        miss = [k for k in REQUIRED_FIELDS if k not in f]
        if miss:
            refuse(2, f"table {did}: feature record lacks {miss} for feature {f.get('name')!r}")
    return sorted(feats, key=lambda f: int(f["index"]))


def fetch_description(did: int, cache: dict) -> dict:
    store = cache.setdefault("description", {})
    key = str(int(did))
    if key not in store:
        store[key] = _get_json(f"{C.OPENML_API}/data/{key}")["data_set_description"]
    return store[key]


def fetch_qualities(did: int, cache: dict) -> dict:
    """NumberOfInstances and, when present, MinorityClassSize (binary tables) from data/qualities/<did>."""
    store = cache.setdefault("qualities", {})
    key = str(int(did))
    if key not in store:
        q = _get_json(f"{C.OPENML_API}/data/qualities/{key}")["data_qualities"]["quality"]
        store[key] = {d["name"]: d.get("value") for d in q if d.get("name") in ("NumberOfInstances", "MinorityClassSize")}
    out = {}
    for k, v in store[key].items():
        try:
            out[k] = int(float(v))
        except (TypeError, ValueError):
            out[k] = None
    return out


def _target_feature(features: list[dict]) -> dict:
    t = [f for f in features if _flag(f["is_target"])]
    if len(t) != 1:
        refuse(2, f"expected exactly one target feature, found {len(t)}")
    return t[0]


def _record_counts(feat: dict) -> dict | None:
    """Per-value counts carried by the feature record: a field that maps every nominal value to an integer count."""
    nominal = [str(v) for v in feat.get("nominal_value", []) or []]
    if not nominal:
        return None
    for k, v in feat.items():
        if isinstance(v, dict) and set(map(str, v)) == set(nominal):
            try:
                return {str(a): int(b) for a, b in v.items()}
            except (TypeError, ValueError):
                continue
    return None


def _read_target_column(data: bytes, column: str) -> list:
    import pyarrow as pa
    import pyarrow.parquet as pq
    tab = pq.read_table(pa.BufferReader(data), columns=[column])
    return tab.column(column).to_pylist()


def label_counts(did, features, parquet_url) -> tuple[dict[str, int], str, str | None]:
    """Counts of the target values: path 'metadata' (feature record) or 'target_column' (parquet, column projection on the target only);
    when the parquet cannot be fetched or read and the manifest-listed local ARFF exists, 'target_column_arff' (its target column alone)."""
    tgt = _target_feature(features)
    rec = _record_counts(tgt)
    if rec is not None:
        return rec, "metadata", None
    try:
        data = _download(parquet_url)
        vals = _read_target_column(data, tgt["name"])
    except Exception as e:  # noqa: BLE001  (truncated or unreadable parquet, or a failed download)
        path = local_arff(did)
        if path is None:
            raise
        if LOG is not None:
            with open(LOG, "a", encoding="utf-8", newline="\n") as f:
                f.write(f"NOTE table {did}: parquet target column not read ({type(e).__name__}); counts from the ARFF target column\n")
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        return arff_target_counts(path, tgt["name"]), "target_column_arff", h
    counts: dict[str, int] = {}
    for v in vals:
        if v is None:
            continue
        counts[str(v)] = counts.get(str(v), 0) + 1
    return counts, "target_column", sha256_bytes(data)


def positive_label(counts: dict, nominal_order: list) -> str:
    """The minority class; on a tie, the first in OpenML nominal order (values not in the order come after, by string order)."""
    order = [str(v) for v in nominal_order] + sorted(k for k in counts if k not in [str(v) for v in nominal_order])
    lo = min(counts.values())
    return next(k for k in order if counts.get(k) == lo)


def eligible_columns(features, target) -> list[tuple[int, str, str]]:
    """6.10 item 6: numeric, not target, not ignore, not row identifier, not the default target; OpenML index order."""
    out = []
    for f in sorted(features, key=lambda f: int(f["index"])):
        for k in REQUIRED_FIELDS:
            if k not in f:
                refuse(2, f"feature {f.get('name')!r} lacks {k}")
        if f["data_type"] != "numeric" or _flag(f["is_target"]) or _flag(f["is_ignore"]) or _flag(f["is_row_identifier"]):
            continue
        if f["name"] == target:
            continue
        out.append((int(f["index"]), f["name"], f["data_type"]))
    return out


def control_positions(did: int, n_cols: int) -> tuple[int, int]:
    """h = int(SHA-256 hex of '<did>|ctrl', 16); ctrl_a at h mod (n_cols + 1); ctrl_b at (h >> 64) mod (n_cols + 2) in the list after ctrl_a."""
    h = int(hashlib.sha256(f"{int(did)}|ctrl".encode()).hexdigest(), 16)
    return h % (n_cols + 1), (h >> 64) % (n_cols + 2)


def feasible(counts, n_instances) -> bool:
    """6.9 item 4: minority share x min(n_instances, 3000) >= 25 (integer-exact: min_count x min(n, 3000) >= 25 x total)."""
    total = sum(counts.values())
    if total <= 0:
        return False
    return min(counts.values()) * min(int(n_instances), C.ROW_CAP) >= C.FEASIBLE_MIN_ROWS * total


def frame_sentence(task, pos, target) -> str:
    return C.FRAME_SENTENCE[task].format(pos=pos, target=target)


def control_texts(task, pos, target) -> tuple[str, str]:
    """The ctrl_a and ctrl_b descriptions of a table (13.1: the regression controls follow the binary pattern 'a score constructed so that
    higher values mean higher/lower <target>'); recorded in C3_FRAMES.csv so the frozen frames carry the exact wording."""
    a, b = C.CONTROL_TEXT[task]
    return a.format(pos=pos, target=target), b.format(pos=pos, target=target)


_SEP = re.compile(r"[_.\-/]")


def _norm(text: str) -> str:
    import c3_signs as S   # the one normalisation of 6.10 item 8 (NFKC, quotes, dashes, hyphenation, lower case, whitespace)
    return S.normalise(text)


def _a2(text: str) -> str:
    return re.sub(r"\s+", " ", _SEP.sub(" ", text)).strip()


def _split_name(raw: str) -> str:
    """A3: the raw name split at lower-to-upper case boundaries and at letter-digit boundaries (both directions)."""
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", raw)
    t = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", t)
    return re.sub(r"(?<=\d)(?=[A-Za-z])", " ", t)


def _column_names(features) -> list[str]:
    out = []
    for f in features:
        out.append(f["name"] if isinstance(f, dict) else (f if isinstance(f, str) else f[1]))
    return out


def aliases(features, description) -> dict[str, list[tuple[str, str]]]:
    """6.10 item 8, rules A1 to A4, per eligible column (features: the eligible list of tuples (index, name, type), feature records or
    names). Order A1, A2, A3, A4; a duplicate keeps its first rule; an alias shorter than ALIAS_MIN_CHARS is dropped, an A4 alias shorter
    than ALIAS_A4_MIN_CHARS too.
    A1 the normalised name; A2 A1 with '_', '.', '-', '/' replaced by a space and spaces collapsed; A3 the raw name split at lower-to-upper
    case and letter-digit boundaries, normalised and treated as A2; A4 from the description (NFKC, lower case, line ends kept): for each
    whole-word occurrence of A1 or A2 followed after optional spaces by ':', '=', '-' or '(', the text after that character up to the first
    '.', ';', ',', '(', ')' or line end, trimmed, normalised and cut to its first ALIAS_MAX_WORDS words."""
    import c3_signs as S
    desc = unicodedata.normalize("NFKC", str(description or "")).lower()
    out: dict[str, list[tuple[str, str]]] = {}
    for name in _column_names(features):
        a1 = _norm(name)
        a2 = _a2(a1)
        a3 = _a2(_norm(_split_name(name)))
        cands = [(a1, "A1"), (a2, "A2"), (a3, "A3")]
        for key in (a1, a2):
            if not key:
                continue
            for m in re.finditer(r"(?<![^\W_])" + re.escape(key) + r"(?![^\W_])[ \t]*[:=\-(]([^.;,()\r\n]*)", desc):
                words = _norm(m.group(1)).split()[:C.ALIAS_MAX_WORDS]
                cands.append((" ".join(words), "A4"))
        res: list[tuple[str, str]] = []
        for al, rule in cands:
            if len(al) < (C.ALIAS_A4_MIN_CHARS if rule == "A4" else C.ALIAS_MIN_CHARS) or any(al == x for x, _ in res):
                continue
            res.append((al, rule))
        out[name] = res
    return out


def alias_rows(row: dict, description) -> list[dict]:
    """C3_ALIASES.csv rows of one frame row (eligible columns in index order)."""
    elig = json.loads(row["eligible_json"])
    return [dict(id=row["id"], column=n, alias=al, rule=rule) for n, lst in aliases(elig, description).items() for al, rule in lst]


def frame_row(rec: dict, cache: dict) -> tuple[dict, dict]:
    did = int(rec["id"])
    task = rec["task"]
    feats = fetch_feature_record(did, cache)
    desc = fetch_description(did, cache)
    qual = fetch_qualities(did, cache)
    tgt = _target_feature(feats)
    target = desc.get("default_target_attribute") or tgt["name"]
    n_inst = qual.get("NumberOfInstances")
    if n_inst is None:
        refuse(2, f"table {did}: NumberOfInstances missing")
    counts_rec = {}
    if task == "clf":
        counts, path, fsha = label_counts(did, feats, desc.get("parquet_url"))
        if len(counts) != 2:
            refuse(2, f"table {did}: binary table with {len(counts)} label values")
        pos = positive_label(counts, tgt.get("nominal_value", []) or [])
        share = min(counts.values()) / sum(counts.values())
        feas = feasible(counts, n_inst)
        mcs = qual.get("MinorityClassSize")
        mismatch = mcs is not None and mcs != min(counts.values())
        counts_rec = dict(counts=counts, path=path, parquet_sha256=fsha, minority_class_size_openml=mcs, mismatch_logged=bool(mismatch),
                          pos_label=pos)
        if mismatch and LOG is not None:
            with open(LOG, "a", encoding="utf-8", newline="\n") as f:
                f.write(f"NOTE table {did}: OpenML MinorityClassSize {mcs} differs from label counts {min(counts.values())}; counts decide\n")
    else:
        pos, path, share, feas = "", "", "", True
    elig = eligible_columns(feats, target)
    a, b = control_positions(did, len(elig))
    ta, tb = control_texts(task, pos, target)
    row = dict(id=did, name=rec["name"], task=task, target=target, pos_label=pos, label_count_path=path, n_instances=n_inst,
               minority_share=(f"{share:.6f}" if share != "" else ""), feasible=str(bool(feas)).lower(), n_eligible=len(elig),
               eligible_json=json.dumps([list(e) for e in elig], separators=(",", ":"), ensure_ascii=False), ctrl_a_pos=a, ctrl_b_pos=b,
               ctrl_a_text=ta, ctrl_b_text=tb, frame_sentence=frame_sentence(task, pos, target), description_sha256=sha256_bytes(str(desc.get("description", "")).encode("utf-8")),
               feature_source=cache.get("feature_source", {}).get(str(did), "openml_json"))
    return row, counts_rec


def read_final_list(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["removal_reason"].strip()]
    return sorted(rows, key=lambda r: int(r["id"]))


def write_frames(rows: list[dict], path: Path, columns=FRAME_COLUMNS) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    path.write_bytes(buf.getvalue().encode("utf-8"))


def main(argv=None):
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=C.C3_DIR)
    ap.add_argument("--list", default="research/revamp/design/c3_eligibility_final.csv")
    ap.add_argument("--stage-a", default=None, help="path of C3_STAGE_A.sha256 (default: <out>/C3_STAGE_A.sha256)")
    a = ap.parse_args(argv)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    LOG = out / "c3_label_frame.log"
    stage_a = Path(a.stage_a) if a.stage_a else out / "C3_STAGE_A.sha256"
    if stage_a.exists():       # D3: nothing is read or written once stage A exists (no log file either: the refusal goes to stderr)
        LOG = None
        refuse(2, f"{stage_a.name} exists: frames and aliases are frozen in stage A")
    lst = Path(a.list) if Path(a.list).is_absolute() else ROOT / a.list
    recs = read_final_list(lst)
    if len(recs) != C.POOL_N:
        refuse(2, f"final list has {len(recs)} rows, expected {C.POOL_N}")
    cache_path = out / "c3_openml_frames_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    rows, counts, arows = [], {}, []
    for rec in recs:
        r, c = frame_row(rec, cache)
        rows.append(r)
        arows += alias_rows(r, fetch_description(int(r["id"]), cache).get("description", ""))
        if c:
            counts[str(r["id"])] = c
    out.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(canon(cache))
    (out / "C3_LABEL_COUNTS.json").write_bytes(canon(counts))
    write_frames(rows, out / "C3_FRAMES.csv")
    write_frames(arows, out / "C3_ALIASES.csv", ALIAS_COLUMNS)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"OK {len(rows)} tables; {sum(1 for r in rows if r['n_eligible'] > 0)} with at least one eligible column; {len(arows)} aliases\n")


if __name__ == "__main__":
    main()

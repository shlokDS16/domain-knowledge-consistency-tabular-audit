"""C-3 sign derivation (CONF_PLAN_FINAL.md 6.10 item 8; Section 10.3 and delta D7; Section 7 step 9). No network.

Reads only the units of validator_raw/ that have a `<id>.done` marker (answers, transcripts), the post-lock canary results, the source
snapshots (sources/INDEX.csv and the extracted texts), C3_FRAMES.csv, C3_ALIASES.csv and the OpenML descriptions of the frame cache, and
writes C3_SIGNS.csv, C3_REJECTIONS.csv and C3_SIGN_SUMMARY.json (canonical bytes). `_staging/` is never opened. `_interrupted/` is opened
only to count interruptions and to compare the SHA-256 of each discarded answer with the answer of the rerun; no discarded answer enters a
decision.

Passage check (6.10 item 8): the normalised passage is a substring of the normalised description or cited source, and ONE sentence of it
holds both a whole-word match of a frozen alias of the column and a whole-word match of a DIRECTION_LEXICON entry. The validator's `term`
and `cue` are not arguments of the check and change no decision.

Run: python -I analysis/revamp/c3/c3_signs.py
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402
import c3_validate as V  # noqa: E402  (parse_output, scan_transcript, source_ref, column_list; no network at import)

SIGN_COLUMNS = ("id", "name", "task", "pos_label", "feature_index", "feature", "sign", "class_v1", "class_v2", "citation_v1", "passage_v1",
                "citation_v2", "passage_v2", "cut", "cut_passage", "cut_validator", "k_pass")
REJECT_COLUMNS = ("id", "name", "task", "reason", "detail")
QUOTES = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "“": '"', "”": '"', "„": '"',
          "‟": '"', "″": '"', "«": '"', "»": '"'}
DASHES = {"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-", "­": ""}


def normalise(text: str) -> str:
    """Unicode NFKC, typographic quotes and dashes to ASCII, line-end hyphenation removed, lower case, whitespace collapsed."""
    t = unicodedata.normalize("NFKC", text or "")
    for a, b in {**QUOTES, **DASHES}.items():
        t = t.replace(a, b)
    t = re.sub(r"(\w)-[ \t]*\r?\n[ \t]*(\w)", r"\1\2", t)
    t = t.lower()
    return re.sub(r"\s+", " ", t).strip()


@functools.lru_cache(maxsize=4096)
def _word_re(entry: str):
    return re.compile(r"(?<![^\W_])" + re.escape(entry) + r"(?![^\W_])")


def has_word(text: str, entry: str) -> bool:
    """Whole-word match of a word or phrase: the entry occurs bounded on each side by the start or end of the text or by a character that
    is not a letter or digit (so 'age' does not match inside 'percentage'; a phrase entry matches only as that phrase)."""
    return bool(entry) and _word_re(entry).search(text or "") is not None


def sentences(norm: str) -> list[str]:
    """Sentences of a normalised passage: split after '.', '?', '!' or ';' followed by a space, and at its ends."""
    return [s.strip() for s in re.split(r"(?<=[.?!;]) ", norm or "") if s.strip()]


def _alias_names(aliases_col) -> list[str]:
    out = []
    for a in aliases_col or []:
        t = normalise(a[0] if isinstance(a, (tuple, list)) else a)
        if t and t not in out:
            out.append(t)
    return out


def passage_passes(passage, aliases_col, description_norm, source_texts_norm) -> tuple[bool, str]:
    """(i) the normalised passage is a substring of the normalised description or of a normalised source text; (ii) one sentence of the
    passage contains a whole-word alias of the column and a whole-word DIRECTION_LEXICON entry. Returns (ok, 'ok') or the failing part:
    not_in_source, no_alias (no sentence names the column), no_direction_word (no sentence has a lexicon entry), not_same_sentence (both
    occur, never in one sentence). The validator's term and cue are not arguments."""
    p = normalise(passage)
    if not p or not (p in (description_norm or "") or any(p in s for s in source_texts_norm if s)):
        return False, "not_in_source"
    names = _alias_names(aliases_col)
    sents = sentences(p)
    has_a = [any(has_word(s, a) for a in names) for s in sents]
    has_d = [any(has_word(s, d) for d in C.DIRECTION_LEXICON) for s in sents]
    if not any(has_a):
        return False, "no_alias"
    if not any(has_d):
        return False, "no_direction_word"
    if not any(a and d for a, d in zip(has_a, has_d)):
        return False, "not_same_sentence"
    return True, "ok"


def _entries(parsed) -> dict:
    return {e["column"]: e for e in (parsed or [])}


def validator_table_status(parsed, frame_row, transcript_flags) -> str:
    """'void' if malformed or not exactly the supplied columns; 'frame_control_failed' if ctrl_a is not + or ctrl_b is not -; 'void' if the
    transcript shows tool, file or web activity; else 'ok'."""
    if parsed is None:
        return "void"
    supplied = {c["name"] for c in V.column_list(frame_row)}
    ent = _entries(parsed)
    if set(ent) != supplied:
        return "void"
    if any(ent[c]["sign"] != C.CONTROL_EXPECTED[c] for c in C.CONTROL_NAMES):
        return "frame_control_failed"
    if transcript_flags:
        return "void"
    return "ok"


def sign_feature(a1: dict, a2: dict, pass1: bool, pass2: bool) -> str | None:
    """6.10 item 8 (b) and (c): both give the same non-none sign and each supplies a passage of its own that passes. Missing -> unsigned."""
    if not a1 or not a2:
        return None
    s1, s2 = a1.get("sign"), a2.get("sign")
    if s1 != s2 or s1 not in ("+", "-"):
        return None
    return s1 if (pass1 and pass2) else None


def _check_entry(e, description_norm, sources, aliases_col) -> tuple[bool, str]:
    ref = V.source_ref(e.get("citation", ""))
    txt = sources.get("texts", {}).get(ref) if ref else None
    ok, why = passage_passes(e.get("passage", ""), aliases_col, description_norm, [txt] if txt else [])
    if not ok and why == "not_in_source" and ref and txt is None:
        why = "source_unavailable"
    return ok, why


def table_decision(frame_row, out_v1, out_v2, sources, aliases=None) -> dict:
    """out_v: dict(status=..., parsed=..., canary=bool). sources: dict(description_norm=str, texts={request_url: normalised text or None}).
    aliases: {column: [alias or (alias, rule), ...]} of this table (C3_ALIASES.csv). Returns accepted flag, signed features in OpenML index order, and the first applicable rejection reason."""
    did = int(frame_row["id"])
    res = dict(id=did, name=frame_row["name"], task=frame_row["task"], accepted=False, signed=[], reason="", detail="")
    elig = json.loads(frame_row["eligible_json"])
    st = {"V1": out_v1["status"], "V2": out_v2["status"]}
    if not elig:
        res["reason"] = "no eligible column"
        return res
    if str(frame_row["feasible"]).lower() != "true":
        res["reason"] = "infeasible minority"
        return res
    if not (out_v1.get("canary") and out_v2.get("canary")):
        res.update(reason="frame control failed", detail="canary not passed")
        return res
    fc = [v for v in ("V1", "V2") if st[v] == "frame_control_failed"]
    if fc:
        res.update(reason="frame control failed", detail="both" if len(fc) == 2 else fc[0])
        return res
    vd = [v for v in ("V1", "V2") if st[v] != "ok"]
    if vd:
        res.update(reason="validator output void (tool use or malformed)", detail="both" if len(vd) == 2 else vd[0])
        return res
    e1, e2 = _entries(out_v1["parsed"]), _entries(out_v2["parsed"])
    dn = sources.get("description_norm", "")
    agreeing, why = 0, []
    for idx, name, _t in elig:
        a1, a2 = e1.get(name), e2.get(name)
        if not (a1 and a2 and a1["sign"] == a2["sign"] and a1["sign"] in ("+", "-")):
            continue
        agreeing += 1
        p1, w1 = _check_entry(a1, dn, sources, (aliases or {}).get(name))
        p2, w2 = _check_entry(a2, dn, sources, (aliases or {}).get(name))
        s = sign_feature(a1, a2, p1, p2)
        if s is None:
            why += [w for w, p in ((w1, p1), (w2, p2)) if not p]
            continue
        cut = cut_p = cut_v = ""
        for vname, e in (("V1", a1), ("V2", a2)):
            c = e.get("cut")
            if c and normalise(c["passage"]) and (normalise(c["passage"]) in dn or any(
                    normalise(c["passage"]) in (t or "") for t in [sources.get("texts", {}).get(V.source_ref(e.get("citation", "")))])):
                cut, cut_p, cut_v = repr(float(c["value"])), c["passage"], vname
                break
        res["signed"].append(dict(feature_index=int(idx), feature=name, sign=s, class_v1=a1["class"], class_v2=a2["class"],
                                  citation_v1=a1["citation"], passage_v1=a1["passage"], citation_v2=a2["citation"], passage_v2=a2["passage"],
                                  cut=cut, cut_passage=cut_p, cut_validator=cut_v))
    if res["signed"]:
        res["accepted"] = True
        return res
    if agreeing == 0:
        res["reason"] = "no agreeing sign"
    elif "source_unavailable" in why:
        res.update(reason="source unavailable", detail=";".join(sorted(set(why))))
    else:
        res.update(reason="passage check failed", detail=";".join(sorted(set(why))))
    return res


def _csv_bytes(rows, cols) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue().encode("utf-8")


PASS_PARTS = ("not_in_source", "no_alias", "no_direction_word", "not_same_sentence")


def derive(frames, outputs, sources_by_table, canary, aliases=None, interruptions=None) -> tuple[bytes, bytes, bytes]:
    """Pure function of its inputs -> (C3_SIGNS.csv, C3_REJECTIONS.csv, C3_SIGN_SUMMARY.json) bytes. aliases: {id: {column: [alias, ...]}}.
    interruptions: dict(interruptions=int, tables_rerun=int, reruns_differ=int) from load_inputs (zeros when None)."""
    aliases = aliases or {}
    decisions = []
    per_v = {v: dict(canary=bool(canary.get(v)), frame_control_failures=0, void=0, passages=0, passages_failed=0, answered=0, none=0,
                     failed_by_part={k: 0 for k in PASS_PARTS}, source_unavailable=0) for v in C.VALIDATORS}
    disagreements = 0
    for fr in sorted(frames, key=lambda r: int(r["id"])):
        did = int(fr["id"])
        ov = {}
        for v in C.VALIDATORS:
            o = outputs[did][v]
            status = validator_table_status(o["parsed"], fr, o["flags"])
            ov[v] = dict(status=status, parsed=o["parsed"], canary=bool(canary.get(v)))
            per_v[v]["frame_control_failures"] += status == "frame_control_failed"
            per_v[v]["void"] += status == "void"
            if o["parsed"]:
                for e in o["parsed"]:
                    if e["column"] in C.CONTROL_NAMES:
                        continue
                    per_v[v]["answered"] += 1
                    per_v[v]["none"] += e["sign"] == "none"
                    if e["sign"] in ("+", "-"):
                        per_v[v]["passages"] += 1
                        ok, why = _check_entry(e, sources_by_table[did].get("description_norm", ""), sources_by_table[did],
                                               aliases.get(did, {}).get(e["column"]))
                        per_v[v]["passages_failed"] += not ok
                        if not ok:
                            per_v[v]["source_unavailable"] += why == "source_unavailable"
                            per_v[v]["failed_by_part"]["not_in_source" if why == "source_unavailable" else why] += 1
        if ov["V1"]["parsed"] and ov["V2"]["parsed"]:
            e1, e2 = _entries(ov["V1"]["parsed"]), _entries(ov["V2"]["parsed"])
            disagreements += sum(1 for c in e1 if c not in C.CONTROL_NAMES and c in e2 and e1[c]["sign"] != e2[c]["sign"])
        decisions.append(table_decision(fr, ov["V1"], ov["V2"], sources_by_table[did], aliases.get(did, {})))
    acc = [d for d in decisions if d["accepted"]]
    k_pass = len(acc)
    sign_rows, rej_rows = [], []
    frame_by_id = {int(f["id"]): f for f in frames}
    for d in acc:
        for s in sorted(d["signed"], key=lambda s: s["feature_index"]):
            sign_rows.append(dict(id=d["id"], name=d["name"], task=d["task"], pos_label=frame_by_id[d["id"]]["pos_label"], k_pass=k_pass, **s))
    for d in decisions:
        if not d["accepted"]:
            rej_rows.append(dict(id=d["id"], name=d["name"], task=d["task"], reason=d["reason"], detail=d["detail"]))
    reasons = {r: sum(1 for d in decisions if d["reason"] == r) for r in C.REJECTION_REASONS}
    for v in per_v.values():
        v["share_passages_failed"] = (v["passages_failed"] / v["passages"]) if v["passages"] else None
        v["share_failed_by_part"] = {k: ((n / v["passages"]) if v["passages"] else None) for k, n in v["failed_by_part"].items()}
        v["share_none"] = (v["none"] / v["answered"]) if v["answered"] else None
    it = dict(interruptions=0, tables_rerun=0, reruns_differ=0)
    it.update(interruptions or {})
    summary = dict(K_pass=k_pass, n_tables=len(decisions), yield_share=k_pass / len(decisions) if decisions else None,
                   rejections=reasons, validators=per_v, disagreements=disagreements, accepted_ids=[d["id"] for d in acc],
                   interruptions=it["interruptions"], tables_rerun=it["tables_rerun"], reruns_differ=it["reruns_differ"])
    return _csv_bytes(sign_rows, SIGN_COLUMNS), _csv_bytes(rej_rows, REJECT_COLUMNS), V.canon(summary)


def read_aliases(path: Path) -> dict:
    """C3_ALIASES.csv (id, column, alias, rule) -> {id: {column: [alias, ...]}} in file order."""
    out: dict = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["id"]), {}).setdefault(r["column"], []).append(r["alias"])
    return out


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def interruption_stats(raw: Path) -> dict:
    """Counts from validator_raw/_interrupted/<id>_<n>/: interruptions, distinct tables rerun, and the interruptions whose discarded
    answers differ (SHA-256 of the bytes) from the rerun's answer of the same validator. The discarded bytes are only hashed."""
    inter = raw / V.INTERRUPTED
    dirs = sorted(d for d in inter.iterdir() if d.is_dir()) if inter.is_dir() else []
    ids, differ = set(), 0
    for d in dirs:
        did = d.name.rsplit("_", 1)[0]
        ids.add(did)
        diff = False
        for v in C.VALIDATORS:
            old, new = d / f"{did}_{v}.json", raw / f"{did}_{v}.json"
            if old.is_file() and new.is_file() and _sha_file(old) != _sha_file(new):
                diff = True
        differ += diff
    return dict(interruptions=len(dirs), tables_rerun=len(ids), reruns_differ=differ)


def load_inputs(c3dir: Path, raw_dir: Path | None = None):
    c3dir = Path(c3dir)
    raw = Path(raw_dir) if raw_dir else c3dir / "validator_raw"
    frames = V.load_frames(c3dir / "C3_FRAMES.csv")
    cache = json.loads((c3dir / "c3_openml_frames_cache.json").read_text(encoding="utf-8"))
    index = V.read_index(c3dir / "sources")
    texts = {}
    for ref, r in index.items():
        texts[ref] = normalise((ROOT / r["text_path"]).read_text(encoding="utf-8")) if r["outcome"] == "ok" else None
    outputs, srcs = {}, {}
    for fr in frames:
        did = int(fr["id"])
        outputs[did] = {}
        if not (raw / f"{did}.done").is_file():
            V.refuse(2, f"table {did} has no .done marker; only completed units are read")
        for v in C.VALIDATORS:
            rp, tp = raw / f"{did}_{v}.json", raw / f"{did}_{v}.transcript.jsonl"
            if not (rp.is_file() and tp.is_file()):
                V.refuse(2, f"missing raw output or transcript for table {did} {v}")
            outputs[did][v] = dict(parsed=V.parse_output(rp.read_bytes()), flags=V.scan_transcript(v, tp.read_bytes()))
        srcs[did] = dict(description_norm=normalise(cache["description"][str(did)].get("description", "")), texts=texts)
    canary = {}
    for v in C.VALIDATORS:
        p = c3dir / "canary" / "post_lock" / f"{v}.json"
        canary[v] = p.is_file() and bool(json.loads(p.read_text(encoding="utf-8")).get("passed"))
    aliases = read_aliases(c3dir / "C3_ALIASES.csv")
    return frames, outputs, srcs, canary, aliases, interruption_stats(raw)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=C.C3_DIR)
    ap.add_argument("--out", default=None, help="directory for the three output files (default: --dir)")
    a = ap.parse_args(argv)
    d = Path(a.dir) if Path(a.dir).is_absolute() else ROOT / a.dir
    o = (Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out) if a.out else d
    signs, rej, summ = derive(*load_inputs(d))
    o.mkdir(parents=True, exist_ok=True)
    (o / "C3_SIGNS.csv").write_bytes(signs)
    (o / "C3_REJECTIONS.csv").write_bytes(rej)
    (o / "C3_SIGN_SUMMARY.json").write_bytes(summ)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Write the C02 pre-registration freeze (plan s9): md5 of every file in a file list.

Usage: python -I tools/freeze_c02.py research/revamp/reports/FREEZE_FILELIST_C02.txt --who PRP4-S14
       python -I tools/freeze_c02.py --verify
       python -I tools/freeze_c02.py --amend AM01 --files <changed frozen files> --reason "..." --who <session>

--amend writes C02_FREEZE_<LABEL>.md5 (header names the amendment, lists only the changed files); --verify applies the base list, then every
amendment list in name order, and reports a file whose hash matches neither. C02_FREEZE.md and C02_FREEZE.md5 are never rewritten.

Writes research/revamp/decisions/C02_FREEZE.md (the file the main-study loader checks) and C02_FREEZE.md5
(md5sum format). Refuses to overwrite an existing freeze; after the freeze, changes are dated amendments (plan s9).
--verify recomputes every hash and exits 1 on any mismatch.
"""
import argparse
import datetime as dt
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEC = ROOT / "research" / "revamp" / "decisions"
MD = DEC / "C02_FREEZE.md"
SUMS = DEC / "C02_FREEZE.md5"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_sums(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        digest, rel = line.split("  ", 1)
        rows.append((digest, rel))
    return rows


def verify():
    """Base list C02_FREEZE.md5, then every amendment list C02_FREEZE_*.md5 in name order. A file passes when its current hash equals its hash in
    the base list or in any amendment list that names it; a file whose hash matches none of its entries is a mismatch. A file that passes only
    on a superseded (earlier-list) hash is also printed as a NOTE (not counted)."""
    lists = [("base", _read_sums(SUMS))] + [(p.stem.replace("C02_FREEZE_", ""), _read_sums(p)) for p in sorted(DEC.glob("C02_FREEZE_*.md5"))]
    entries = {}
    for name, rows in lists:
        for digest, rel in rows:
            entries.setdefault(rel, []).append((digest, name))
    bad = 0
    for rel, ent in entries.items():
        now = md5(ROOT / rel) if (ROOT / rel).is_file() else "MISSING"
        hit = [n for d, n in ent if d == now]
        if not hit:
            bad += 1
            print(f"MISMATCH {rel}: current {now}; listed {[(n, d) for d, n in ent]}")
        elif hit[-1] != ent[-1][1]:
            print(f"NOTE {rel}: matches {hit[-1]} only; superseded by {ent[-1][1]}")
    print(f"verify: lists {[n for n, _ in lists]}, {len(entries)} files, {bad} mismatch(es)")
    return 1 if bad else 0


def amend(label, files, reason, who, add=False):
    """Write research/revamp/decisions/C02_FREEZE_<label>.md5 with a header naming the amendment and listing only the given files.
    With add=True (--add, GATE DATA S17 F-D1/F-D2) files outside the base list are brought under hash control by this amendment."""
    out = DEC / f"C02_FREEZE_{label}.md5"
    if out.exists():
        sys.exit(f"{out.name} exists; amendments are never rewritten")
    missing = [r for r in files if not (ROOT / r).is_file()]
    if missing:
        sys.exit(f"missing files: {missing}")
    base = {rel for _, rel in _read_sums(SUMS)}
    unknown = [r for r in files if r not in base]
    if unknown and not add:
        sys.exit(f"not in the base freeze list (an amendment re-hashes frozen files only; pass --add to bring new files under hash control): {unknown}")
    if unknown:
        reason = f"{reason} [adds to hash control: {', '.join(sorted(unknown))}]"
    ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")
    head = [f"# C02 freeze amendment {label} ({ist}, {who}): {reason}",
            f"# Lists only the files {label} changed; C02_FREEZE.md and C02_FREEZE.md5 are never rewritten. `--verify` reads the base list, then each amendment list in name order."]
    out.write_text("\n".join(head) + "\n" + "".join(f"{md5(ROOT / r)}  {r}" + "\n" for r in sorted(set(files))), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({len(set(files))} files)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filelist", nargs="?")
    ap.add_argument("--who", default="controller")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--amend", metavar="LABEL", help="write C02_FREEZE_<LABEL>.md5 for the files given as filelist (one per line) or via --files")
    ap.add_argument("--files", nargs="*", default=[], help="files changed by the amendment (with --amend)")
    ap.add_argument("--reason", default="post-freeze code amendment")
    ap.add_argument("--add", action="store_true", help="with --amend: allow files outside the base list (brought under hash control)")
    a = ap.parse_args()
    if a.verify:
        sys.exit(verify())
    if a.amend:
        files = [f.replace("\\", "/") for f in a.files]
        if a.filelist:
            files += [l.strip().replace("\\", "/") for l in Path(a.filelist).read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#")]
        amend(a.amend, files, a.reason, a.who, add=a.add)
        return
    if MD.exists() or SUMS.exists():
        sys.exit("freeze exists; changes after the freeze are dated amendments (plan s9)")
    rels = [l.strip().replace("\\", "/") for l in Path(a.filelist).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    missing = [r for r in rels if not (ROOT / r).is_file()]
    if missing:
        sys.exit(f"missing files: {missing}")
    rows = [(md5(ROOT / r), r) for r in sorted(set(rels))]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        head = "unknown"
    ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")
    DEC.mkdir(parents=True, exist_ok=True)
    SUMS.write_text("".join(f"{d}  {r}\n" for d, r in rows), encoding="utf-8")
    body = [f"# C02 pre-registration freeze (plan s9)", "",
            f"Frozen {ist} by {a.who}; git HEAD {head} (working tree uncommitted; hashes are of the files on disk).",
            f"Files: {len(rows)}. Hash list: research/revamp/decisions/C02_FREEZE.md5 (md5 of that list: {md5(SUMS)}).",
            "No held-out table was opened or downloaded before this file existed. After the freeze, every change is a dated",
            "amendment with a reason (plan s9). Verify: `python -I tools/freeze_c02.py --verify`.", "",
            "| md5 | file |", "|---|---|"] + [f"| {d} | {r} |" for d, r in rows]
    MD.write_text("\n".join(body) + "\n", encoding="utf-8")
    print(f"wrote {MD.relative_to(ROOT)} ({len(rows)} files)")


if __name__ == "__main__":
    main()

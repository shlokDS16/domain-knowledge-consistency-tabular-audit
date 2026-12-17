"""AM-11: save the five PRE-AM11 (frozen) source files as the reference the staged tests compare the patched code against.
Run ONCE, from the project root, BEFORE the patch is applied:
    python research/revamp/design/am11_staging/tests/make_frozen_reference.py
It copies analysis/revamp/main/{engine,models,executors,roster,analyze_main}.py to tests/fixtures/pre_am11/ and writes pre_am11.md5.json, after checking
that each file's md5 is the one recorded in the freeze lists (research/revamp/decisions/C02_FREEZE*.md5, last entry wins). It refuses if a file does not match
(i.e. if the patch has already been applied). Reads the frozen tree; writes only under tests/fixtures/."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file())
MAIN = ROOT / "analysis" / "revamp" / "main"
FILES = ["engine.py", "models.py", "executors.py", "roster.py", "analyze_main.py"]
OUT = HERE / "fixtures" / "pre_am11"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def recorded():
    rec = {}
    dec = ROOT / "research" / "revamp" / "decisions"
    for f in [dec / "C02_FREEZE.md5"] + sorted(dec.glob("C02_FREEZE_AM*.md5")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                d, rel = line.split("  ", 1)
                rec[rel.strip()] = d
    return rec


def main():
    rec, man = recorded(), {}
    OUT.mkdir(parents=True, exist_ok=True)
    for n in FILES:
        src = MAIN / n
        want = rec.get(f"analysis/revamp/main/{n}")
        if want is None or md5(src) != want:
            sys.exit(f"refusing: {src} does not match the freeze record ({want}); is the patch already applied?")
        shutil.copyfile(src, OUT / n)
        man[n] = dict(md5=md5(OUT / n), sha256=hashlib.sha256((OUT / n).read_bytes()).hexdigest())
    (HERE / "fixtures" / "pre_am11.md5.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("saved", len(man), "files to", OUT)


if __name__ == "__main__":
    main()

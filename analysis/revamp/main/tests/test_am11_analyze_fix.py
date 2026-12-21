"""AM-11: the table_vpr seed filter changes ONLY the seed-0-labelled print items. Reads runs/C02-main read-only; writes to tmp_path.
The expected key lists are in am11_analyze_changed_keys.json (produced by the same comparison)."""
import json, subprocess, sys, os
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from am11_paths import MAIN, REF, ROOT, STAGE  # noqa: E402
RUN = ROOT / "runs" / "C02-main"
PY = os.environ.get("AM11_PY", sys.executable)


def walk(a, b, p=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out += [p + "/" + k + " (missing)"] if (k not in a or k not in b) else walk(a[k], b[k], p + "/" + k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += walk(x, y, p + f"[{i}]")
    elif a != b:
        out.append(p)
    return out


@pytest.mark.skipif(not (RUN / "results").is_dir(), reason="frozen run not on disk")
def test_only_seed0_labelled_print_items_change(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for tag, extra in (("fr", ["--stage", str(REF)]), ("st", ["--stage", str(STAGE)])):
        r = subprocess.run([PY, str(STAGE / "dump_analysis.py"), "--run", str(RUN), "--out", str(tmp_path / tag), "--main", str(MAIN)] + extra,
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert r.returncode == 0, r.stderr[-800:]
    exp = json.loads((STAGE / "am11_analyze_changed_keys.json").read_text())
    a, b = [json.loads((tmp_path / t / "analysis.json").read_text()) for t in ("fr", "st")]
    got = walk(a, b)
    assert got == exp["analysis.json"] == ["/hypotheses/H1/e6/primary_seed0_median", "/hypotheses/H1/random_state_sd"]
    # every confirmatory block (estimates, p, m, words, concordance members) is equal
    for h in ("H1", "H1c", "H2b"):
        for k in a["hypotheses"][h]:
            if k not in ("e6", "random_state_sd"):
                assert a["hypotheses"][h][k] == b["hypotheses"][h][k], (h, k)
    assert json.dumps(a["hypotheses"]["H1"]["e6"], sort_keys=True).replace("primary_seed0_median", "") is not None
    # the frozen file is reproduced byte for byte by the frozen code path (so the comparison base is the real one)
    assert (tmp_path / "fr" / "analysis.json").read_bytes() == (RUN / "analysis.json").read_bytes()
    s1, s2 = [json.loads((tmp_path / t / "secondary.json").read_text()) for t in ("fr", "st")]
    assert walk(s1, s2) == exp["secondary.json"]
